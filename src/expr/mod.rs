mod ops;
mod pair;
mod reductions;

pub use ops::{CompiledPairExpr, Reduction};

use std::collections::HashMap;

use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rayon::prelude::*;

use crate::buffer::{buffer_to_f64_vec, buffer_to_i64_vec};
use ops::{EvalStack, ExprInstr, MathOp, VEC_CHUNK};
use pair::{check_len, flatten_square_matrix, is_cheap_select_ast};
use reductions::{
    fill_reductions_f64_chunk, fill_reductions_f64_row, fill_reductions_i64_chunk,
    fill_reductions_i64_row, validate_i64_lookup_slots,
};

enum ExprTask<'py> {
    Eval(Bound<'py, PyAny>),
    Emit(ExprInstr),
    WhereThen {
        a: Bound<'py, PyAny>,
        b: Bound<'py, PyAny>,
    },
    WhereElse {
        jz_pos: usize,
        b: Bound<'py, PyAny>,
    },
    WhereEnd {
        jmp_pos: usize,
    },
}

const EXPR_VEC_STACK: usize = 16;

#[derive(Clone, PartialEq, Eq, Hash)]
enum VnKey {
    Const(u64),
    Gene(usize),
    Reduction(usize),
    Pair(usize),
    Unary(MathOp, usize),
    Binary(MathOp, usize, usize),
    Select(usize, usize, usize),
}

enum VnNode {
    Const(f64),
    Gene(usize),
    Reduction(usize),
    Pair(usize),
    Unary(MathOp, usize),
    Binary(MathOp, usize, usize),
    Select(usize, usize, usize),
}

#[derive(Clone, Debug)]
pub struct CompiledExpr {
    reductions: Vec<Reduction>,
    code: Vec<ExprInstr>,
    n_temps: usize,
    can_batch_vec: bool,
    base_work: usize,
    pair_ops: usize,
}

#[derive(Clone, Debug)]
pub struct CompiledMultiExpr {
    reductions: Vec<Reduction>,
    programs: Vec<Vec<ExprInstr>>,
    n_temps: usize,
    can_batch_vec: bool,
    base_work: usize,
    pair_ops: usize,
}

fn peephole_expr_pass(code: Vec<ExprInstr>) -> Vec<ExprInstr> {
    let n = code.len();
    if n < 2 {
        return code;
    }
    let mut is_target = vec![false; n + 1];
    for ins in &code {
        match *ins {
            ExprInstr::JumpIfZero(t) | ExprInstr::Jump(t) if t <= n => {
                is_target[t] = true;
            }
            _ => {}
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut old_to_new = vec![0usize; n + 1];
    let mut p = 0usize;
    while p < n {
        old_to_new[p] = out.len();
        if p + 4 <= n && !is_target[p + 1] && !is_target[p + 2] && !is_target[p + 3] {
            if let (
                ExprInstr::Math(mop),
                ExprInstr::Const(v1),
                ExprInstr::Const(v0),
                ExprInstr::Select,
            ) = (&code[p], &code[p + 1], &code[p + 2], &code[p + 3])
            {
                if mop.is_comparison()
                    && v1.to_bits() == 1.0f64.to_bits()
                    && v0.to_bits() == 0.0f64.to_bits()
                {
                    out.push(ExprInstr::Math(*mop));
                    p += 4;
                    continue;
                }
            }
        }
        if p + 2 <= n && !is_target[p + 1] {
            let fused = match (&code[p], &code[p + 1]) {
                (ExprInstr::Const(v), ExprInstr::Math(MathOp::Pow)) if *v == 2.0 => {
                    Some(ExprInstr::Math(MathOp::Square))
                }
                (ExprInstr::Const(v), ExprInstr::Math(MathOp::Pow)) if *v == 3.0 => {
                    Some(ExprInstr::Math(MathOp::Cube))
                }
                _ => None,
            };
            if let Some(ins) = fused {
                out.push(ins);
                p += 2;
                continue;
            }
        }
        out.push(code[p].clone());
        p += 1;
    }
    old_to_new[n] = out.len();
    for ins in &mut out {
        if let ExprInstr::JumpIfZero(t) | ExprInstr::Jump(t) = ins {
            *t = old_to_new[*t];
        }
    }
    out
}

fn peephole_expr_code(code: Vec<ExprInstr>) -> Vec<ExprInstr> {
    peephole_expr_pass(peephole_expr_pass(code))
}

/// Apply bottom-up DAG value-numbering CSE and constant-operand specialization across
/// one or more jump-free expression programs sharing the same `reductions` table.
/// Leaves programs containing jumps untouched.
fn cse_programs(programs: Vec<Vec<ExprInstr>>) -> (Vec<Vec<ExprInstr>>, usize) {
    if programs.iter().any(|prog| {
        prog.iter()
            .any(|ins| matches!(ins, ExprInstr::Jump(_) | ExprInstr::JumpIfZero(_)))
    }) {
        return (programs, 0);
    }

    let mut vn_map: HashMap<VnKey, usize> = HashMap::new();
    let mut nodes: Vec<VnNode> = Vec::new();
    let mut pairs: Vec<CompiledPairExpr> = Vec::new();
    let mut ref_counts: Vec<usize> = Vec::new();
    let mut roots: Vec<usize> = Vec::with_capacity(programs.len());
    let mut has_const_bin = false;

    for prog in &programs {
        let mut sym_stack: Vec<usize> = Vec::new();
        for ins in prog {
            let (key, node_opt, is_shareable) = match ins {
                ExprInstr::Const(v) => (VnKey::Const(v.to_bits()), VnNode::Const(*v), false),
                ExprInstr::Gene(i) => (VnKey::Gene(*i), VnNode::Gene(*i), false),
                ExprInstr::Reduction(r) => (VnKey::Reduction(*r), VnNode::Reduction(*r), false),
                ExprInstr::PairwiseSum(p) => {
                    let pid = pairs.len();
                    pairs.push(p.clone());
                    (VnKey::Pair(pid), VnNode::Pair(pid), false)
                }
                ExprInstr::Math(mop) => {
                    if mop.is_unary() {
                        let Some(a) = sym_stack.pop() else {
                            return (programs, 0);
                        };
                        (VnKey::Unary(*mop, a), VnNode::Unary(*mop, a), true)
                    } else {
                        let (Some(b), Some(a)) = (sym_stack.pop(), sym_stack.pop()) else {
                            return (programs, 0);
                        };
                        if matches!(nodes[a], VnNode::Const(_))
                            || matches!(nodes[b], VnNode::Const(_))
                        {
                            has_const_bin = true;
                        }
                        (VnKey::Binary(*mop, a, b), VnNode::Binary(*mop, a, b), true)
                    }
                }
                ExprInstr::Select => {
                    let Some(b) = sym_stack.pop() else {
                        return (programs, 0);
                    };
                    let Some(a) = sym_stack.pop() else {
                        return (programs, 0);
                    };
                    let Some(c) = sym_stack.pop() else {
                        return (programs, 0);
                    };
                    (VnKey::Select(c, a, b), VnNode::Select(c, a, b), true)
                }
                ExprInstr::MathRhsConst(_, _)
                | ExprInstr::MathLhsConst(_, _)
                | ExprInstr::LoadTemp(_)
                | ExprInstr::StoreTemp(_)
                | ExprInstr::Jump(_)
                | ExprInstr::JumpIfZero(_) => return (programs, 0),
            };
            let vid = if let Some(&existing) = vn_map.get(&key) {
                if is_shareable {
                    ref_counts[existing] += 1;
                }
                existing
            } else {
                let id = nodes.len();
                nodes.push(node_opt);
                ref_counts.push(usize::from(is_shareable));
                vn_map.insert(key, id);
                id
            };
            sym_stack.push(vid);
        }
        if sym_stack.len() != 1 {
            return (programs, 0);
        }
        roots.push(sym_stack[0]);
    }

    if !has_const_bin && !ref_counts.iter().any(|&c| c >= 2) {
        return (programs, 0);
    }

    // Assign temp slots to shared internal nodes and emit non-recursively.
    let mut temp_slot: Vec<Option<usize>> = vec![None; nodes.len()];
    let mut n_temps = 0usize;
    for (id, &rc) in ref_counts.iter().enumerate() {
        if rc >= 2 {
            temp_slot[id] = Some(n_temps);
            n_temps += 1;
        }
    }

    let mut emitted_temp = vec![false; n_temps];
    let mut new_progs = Vec::with_capacity(roots.len());
    enum EmitStep {
        Visit(usize),
        Post(usize),
    }
    let mut work: Vec<EmitStep> = Vec::new();
    for root in roots {
        let mut out = Vec::new();
        work.push(EmitStep::Visit(root));
        while let Some(step) = work.pop() {
            match step {
                EmitStep::Visit(vid) => {
                    if let Some(slot) = temp_slot[vid] {
                        if emitted_temp[slot] {
                            out.push(ExprInstr::LoadTemp(slot));
                            continue;
                        }
                    }
                    match &nodes[vid] {
                        VnNode::Const(_)
                        | VnNode::Gene(_)
                        | VnNode::Reduction(_)
                        | VnNode::Pair(_) => {
                            work.push(EmitStep::Post(vid));
                        }
                        VnNode::Unary(_, a) => {
                            work.push(EmitStep::Post(vid));
                            work.push(EmitStep::Visit(*a));
                        }
                        VnNode::Binary(_, a, b) => {
                            work.push(EmitStep::Post(vid));
                            if matches!(nodes[*b], VnNode::Const(_)) {
                                work.push(EmitStep::Visit(*a));
                            } else if matches!(nodes[*a], VnNode::Const(_)) {
                                work.push(EmitStep::Visit(*b));
                            } else {
                                work.push(EmitStep::Visit(*b));
                                work.push(EmitStep::Visit(*a));
                            }
                        }
                        VnNode::Select(c, a, b) => {
                            work.push(EmitStep::Post(vid));
                            work.push(EmitStep::Visit(*b));
                            work.push(EmitStep::Visit(*a));
                            work.push(EmitStep::Visit(*c));
                        }
                    }
                }
                EmitStep::Post(vid) => {
                    match &nodes[vid] {
                        VnNode::Const(v) => out.push(ExprInstr::Const(*v)),
                        VnNode::Gene(i) => out.push(ExprInstr::Gene(*i)),
                        VnNode::Reduction(r) => out.push(ExprInstr::Reduction(*r)),
                        VnNode::Pair(pid) => out.push(ExprInstr::PairwiseSum(pairs[*pid].clone())),
                        VnNode::Unary(mop, _) => {
                            out.push(ExprInstr::Math(*mop));
                        }
                        VnNode::Binary(mop, a, b) => {
                            if let VnNode::Const(cb) = nodes[*b] {
                                out.push(ExprInstr::MathRhsConst(*mop, cb));
                            } else if let VnNode::Const(ca) = nodes[*a] {
                                out.push(ExprInstr::MathLhsConst(*mop, ca));
                            } else {
                                out.push(ExprInstr::Math(*mop));
                            }
                        }
                        VnNode::Select(_, _, _) => {
                            out.push(ExprInstr::Select);
                        }
                    }
                    if let Some(slot) = temp_slot[vid] {
                        if !emitted_temp[slot] {
                            emitted_temp[slot] = true;
                            out.push(ExprInstr::StoreTemp(slot));
                        }
                    }
                }
            }
        }
        new_progs.push(out);
    }
    (new_progs, n_temps)
}

fn check_expr_batch_vec(code: &[ExprInstr]) -> bool {
    let mut depth = 0usize;
    let mut max_depth = 0usize;
    for ins in code {
        match ins {
            ExprInstr::Jump(_) | ExprInstr::JumpIfZero(_) | ExprInstr::PairwiseSum(_) => {
                return false;
            }
            ExprInstr::StoreTemp(_)
            | ExprInstr::MathRhsConst(_, _)
            | ExprInstr::MathLhsConst(_, _) => {
                if depth < 1 {
                    return false;
                }
            }
            ExprInstr::Select => {
                if depth < 3 {
                    return false;
                }
                depth -= 2;
            }
            ExprInstr::Math(mop) => {
                if mop.is_unary() {
                    if depth < 1 {
                        return false;
                    }
                } else {
                    if depth < 2 {
                        return false;
                    }
                    depth -= 1;
                }
            }
            ExprInstr::Const(_)
            | ExprInstr::Gene(_)
            | ExprInstr::Reduction(_)
            | ExprInstr::LoadTemp(_) => {
                depth += 1;
                if depth > max_depth {
                    max_depth = depth;
                }
            }
        }
    }
    depth == 1 && max_depth <= EXPR_VEC_STACK
}

fn expr_work_stats(code: &[ExprInstr]) -> (usize, usize) {
    let mut base = 0usize;
    let mut pair_ops = 0usize;
    for ins in code {
        match ins {
            ExprInstr::Math(mop)
            | ExprInstr::MathRhsConst(mop, _)
            | ExprInstr::MathLhsConst(mop, _) => base += mop.work_cost(),
            ExprInstr::PairwiseSum(p) => pair_ops += p.code.len().max(1),
            _ => base += 1,
        }
    }
    (base, pair_ops)
}

fn exec_expr_vec_code_f64(
    code: &[ExprInstr],
    pop_chunk: &[f64],
    n_genes: usize,
    len: usize,
    regs: &[[f64; VEC_CHUNK]],
    temps: &mut [[f64; VEC_CHUNK]],
    sbuf: &mut [[f64; VEC_CHUNK]; EXPR_VEC_STACK],
) {
    let mut sp = 0usize;
    for ins in code {
        match ins {
            ExprInstr::Const(v) => {
                sbuf[sp][..len].fill(*v);
                sp += 1;
            }
            ExprInstr::Gene(idx) => {
                let dst = &mut sbuf[sp][..len];
                let g_idx = *idx;
                if g_idx < n_genes {
                    for (k, d) in dst.iter_mut().enumerate() {
                        *d = pop_chunk[k * n_genes + g_idx];
                    }
                } else {
                    dst.fill(f64::NAN);
                }
                sp += 1;
            }
            ExprInstr::Reduction(r) => {
                sbuf[sp][..len].copy_from_slice(&regs[*r][..len]);
                sp += 1;
            }
            ExprInstr::LoadTemp(t) => {
                sbuf[sp][..len].copy_from_slice(&temps[*t][..len]);
                sp += 1;
            }
            ExprInstr::StoreTemp(t) => {
                temps[*t][..len].copy_from_slice(&sbuf[sp - 1][..len]);
            }
            ExprInstr::Math(mop) => {
                if mop.is_unary() {
                    mop.apply_vec_unary(&mut sbuf[sp - 1][..len]);
                } else {
                    let (lo, hi) = sbuf.split_at_mut(sp - 1);
                    mop.apply_vec_binary(&mut lo[sp - 2][..len], &hi[0][..len]);
                    sp -= 1;
                }
            }
            ExprInstr::MathRhsConst(mop, c) => {
                mop.apply_vec_rhs_const(&mut sbuf[sp - 1][..len], *c);
            }
            ExprInstr::MathLhsConst(mop, c) => {
                mop.apply_vec_lhs_const(*c, &mut sbuf[sp - 1][..len]);
            }
            ExprInstr::Select => {
                let (lo, hi) = sbuf.split_at_mut(sp - 2);
                let dst_c = &mut lo[sp - 3][..len];
                let src_a = &hi[0][..len];
                let src_b = &hi[1][..len];
                for ((c, &a), &b) in dst_c.iter_mut().zip(src_a).zip(src_b) {
                    *c = if *c == 0.0 { b } else { a };
                }
                sp -= 2;
            }
            ExprInstr::Jump(_) | ExprInstr::JumpIfZero(_) | ExprInstr::PairwiseSum(_) => {}
        }
    }
}

fn exec_expr_vec_code_i64(
    code: &[ExprInstr],
    pop_chunk: &[i64],
    n_genes: usize,
    len: usize,
    regs: &[[f64; VEC_CHUNK]],
    temps: &mut [[f64; VEC_CHUNK]],
    sbuf: &mut [[f64; VEC_CHUNK]; EXPR_VEC_STACK],
) {
    let mut sp = 0usize;
    for ins in code {
        match ins {
            ExprInstr::Const(v) => {
                sbuf[sp][..len].fill(*v);
                sp += 1;
            }
            ExprInstr::Gene(idx) => {
                let dst = &mut sbuf[sp][..len];
                let g_idx = *idx;
                if g_idx < n_genes {
                    for (k, d) in dst.iter_mut().enumerate() {
                        *d = pop_chunk[k * n_genes + g_idx] as f64;
                    }
                } else {
                    dst.fill(f64::NAN);
                }
                sp += 1;
            }
            ExprInstr::Reduction(r) => {
                sbuf[sp][..len].copy_from_slice(&regs[*r][..len]);
                sp += 1;
            }
            ExprInstr::LoadTemp(t) => {
                sbuf[sp][..len].copy_from_slice(&temps[*t][..len]);
                sp += 1;
            }
            ExprInstr::StoreTemp(t) => {
                temps[*t][..len].copy_from_slice(&sbuf[sp - 1][..len]);
            }
            ExprInstr::Math(mop) => {
                if mop.is_unary() {
                    mop.apply_vec_unary(&mut sbuf[sp - 1][..len]);
                } else {
                    let (lo, hi) = sbuf.split_at_mut(sp - 1);
                    mop.apply_vec_binary(&mut lo[sp - 2][..len], &hi[0][..len]);
                    sp -= 1;
                }
            }
            ExprInstr::MathRhsConst(mop, c) => {
                mop.apply_vec_rhs_const(&mut sbuf[sp - 1][..len], *c);
            }
            ExprInstr::MathLhsConst(mop, c) => {
                mop.apply_vec_lhs_const(*c, &mut sbuf[sp - 1][..len]);
            }
            ExprInstr::Select => {
                let (lo, hi) = sbuf.split_at_mut(sp - 2);
                let dst_c = &mut lo[sp - 3][..len];
                let src_a = &hi[0][..len];
                let src_b = &hi[1][..len];
                for ((c, &a), &b) in dst_c.iter_mut().zip(src_a).zip(src_b) {
                    *c = if *c == 0.0 { b } else { a };
                }
                sp -= 2;
            }
            ExprInstr::Jump(_) | ExprInstr::JumpIfZero(_) | ExprInstr::PairwiseSum(_) => {}
        }
    }
}

impl CompiledExpr {
    fn intern_reduction(reductions: &mut Vec<Reduction>, red: Reduction) -> usize {
        if let Some(pos) = reductions.iter().position(|r| *r == red) {
            pos
        } else {
            reductions.push(red);
            reductions.len() - 1
        }
    }

    pub fn from_py(obj: &Bound<'_, PyAny>, slots: &[Vec<i64>]) -> PyResult<Self> {
        Self::compile(obj, slots, true)
    }

    pub fn from_py_discrete_unbounded(obj: &Bound<'_, PyAny>, n_genes: usize) -> PyResult<Self> {
        let empty_slots = vec![vec![]; n_genes];
        Self::compile(obj, &empty_slots, true)
    }

    pub fn from_py_real(obj: &Bound<'_, PyAny>, n_genes: usize) -> PyResult<Self> {
        let empty_slots = vec![vec![]; n_genes];
        Self::compile(obj, &empty_slots, false)
    }

    fn compile(
        root_obj: &Bound<'_, PyAny>,
        slots: &[Vec<i64>],
        allow_gene_lookup: bool,
    ) -> PyResult<Self> {
        let mut reductions = Vec::new();
        let raw = Self::compile_into(root_obj, slots, allow_gene_lookup, &mut reductions)?;
        let peeped = peephole_expr_code(raw);
        let (mut progs, n_temps) = cse_programs(vec![peeped]);
        let code = progs.pop().unwrap_or_default();
        let can_batch_vec = check_expr_batch_vec(&code);
        let (base_work, pair_ops) = expr_work_stats(&code);
        Ok(Self {
            reductions,
            code,
            n_temps,
            can_batch_vec,
            base_work,
            pair_ops,
        })
    }

    fn compile_into(
        root_obj: &Bound<'_, PyAny>,
        slots: &[Vec<i64>],
        allow_gene_lookup: bool,
        reductions: &mut Vec<Reduction>,
    ) -> PyResult<Vec<ExprInstr>> {
        let n_genes = slots.len();
        let mut code = Vec::new();
        let mut work = vec![ExprTask::Eval(root_obj.clone())];

        while let Some(task) = work.pop() {
            match task {
                ExprTask::Emit(instr) => code.push(instr),
                ExprTask::WhereThen { a, b } => {
                    let jz_pos = code.len();
                    code.push(ExprInstr::JumpIfZero(0));
                    work.push(ExprTask::WhereElse { jz_pos, b });
                    work.push(ExprTask::Eval(a));
                }
                ExprTask::WhereElse { jz_pos, b } => {
                    let jmp_pos = code.len();
                    code.push(ExprInstr::Jump(0));
                    code[jz_pos] = ExprInstr::JumpIfZero(code.len());
                    work.push(ExprTask::WhereEnd { jmp_pos });
                    work.push(ExprTask::Eval(b));
                }
                ExprTask::WhereEnd { jmp_pos } => {
                    code[jmp_pos] = ExprInstr::Jump(code.len());
                }
                ExprTask::Eval(obj) => {
                    let t = obj.cast::<PyTuple>()?;
                    if t.is_empty() {
                        return Err(PyValueError::new_err("Empty Expr tuple"));
                    }
                    let op: String = t.get_item(0)?.extract()?;
                    if let Some(mop) = MathOp::from_unary(&op) {
                        check_len(t, 2, &op)?;
                        work.push(ExprTask::Emit(ExprInstr::Math(mop)));
                        work.push(ExprTask::Eval(t.get_item(1)?));
                        continue;
                    }
                    if let Some(mop) = MathOp::from_binary(&op) {
                        check_len(t, 3, &op)?;
                        work.push(ExprTask::Emit(ExprInstr::Math(mop)));
                        work.push(ExprTask::Eval(t.get_item(2)?));
                        work.push(ExprTask::Eval(t.get_item(1)?));
                        continue;
                    }
                    match op.as_str() {
                        "const" => {
                            check_len(t, 2, &op)?;
                            code.push(ExprInstr::Const(t.get_item(1)?.extract()?));
                        }
                        "gene" => {
                            check_len(t, 2, &op)?;
                            let idx: usize = t.get_item(1)?.extract()?;
                            if idx >= n_genes {
                                return Err(PyValueError::new_err(format!(
                                    "Gene index {idx} out of bounds for {n_genes} genes"
                                )));
                            }
                            code.push(ExprInstr::Gene(idx));
                        }
                        "sum" => {
                            check_len(t, 1, &op)?;
                            let idx = Self::intern_reduction(reductions, Reduction::Sum);
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "dot" | "dot_nz" => {
                            check_len(t, 2, &op)?;
                            let weights: Vec<f64> = t.get_item(1)?.extract()?;
                            if weights.len() != n_genes {
                                return Err(PyValueError::new_err(format!(
                                    "{op} weights length {} != n_genes {n_genes}",
                                    weights.len()
                                )));
                            }
                            let red = if op == "dot" {
                                Reduction::Dot(weights)
                            } else {
                                Reduction::DotNz(weights)
                            };
                            let idx = Self::intern_reduction(reductions, red);
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "sum_lookup" => {
                            check_len(t, 2, &op)?;
                            if !allow_gene_lookup {
                                return Err(PyValueError::new_err(
                                    "sum_lookup and tour_lookup (and lookup_genes) are only supported on integer GA",
                                ));
                            }
                            let table: Vec<f64> = t.get_item(1)?.extract()?;
                            validate_i64_lookup_slots(table.len(), slots, &op)?;
                            let idx =
                                Self::intern_reduction(reductions, Reduction::SumLookup(table));
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "tour_lookup" => {
                            check_len(t, 2, &op)?;
                            if !allow_gene_lookup {
                                return Err(PyValueError::new_err(
                                    "sum_lookup and tour_lookup (and lookup_genes) are only supported on integer GA",
                                ));
                            }
                            let matrix: Vec<Vec<f64>> = t.get_item(1)?.extract()?;
                            let (table, stride) = flatten_square_matrix(matrix, slots, true, &op)?;
                            let idx = Self::intern_reduction(
                                reductions,
                                Reduction::TourLookup { table, stride },
                            );
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "count_distinct" => {
                            check_len(t, 1, &op)?;
                            let idx = Self::intern_reduction(reductions, Reduction::CountDistinct);
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "count_distinct_lookup" => {
                            check_len(t, 2, &op)?;
                            if !allow_gene_lookup {
                                return Err(PyValueError::new_err(
                                    "count_distinct(lookup) is only supported on integer GA",
                                ));
                            }
                            let table: Vec<i64> = t.get_item(1)?.extract()?;
                            validate_i64_lookup_slots(table.len(), slots, &op)?;
                            let idx = Self::intern_reduction(
                                reductions,
                                Reduction::CountDistinctLookup(table),
                            );
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "group_count_max" => {
                            check_len(t, 1, &op)?;
                            if !allow_gene_lookup {
                                return Err(PyValueError::new_err(
                                    "group_count_max is only supported on integer GA",
                                ));
                            }
                            let idx = Self::intern_reduction(reductions, Reduction::GroupCountMax);
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "group_count_max_lookup" => {
                            check_len(t, 2, &op)?;
                            if !allow_gene_lookup {
                                return Err(PyValueError::new_err(
                                    "group_count_max is only supported on integer GA",
                                ));
                            }
                            let table: Vec<i64> = t.get_item(1)?.extract()?;
                            validate_i64_lookup_slots(table.len(), slots, &op)?;
                            let idx = Self::intern_reduction(
                                reductions,
                                Reduction::GroupCountMaxLookup(table),
                            );
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "group_sum_max" => {
                            check_len(t, 3, &op)?;
                            let slot_groups: Vec<i64> = t.get_item(1)?.extract()?;
                            if slot_groups.len() != n_genes {
                                return Err(PyValueError::new_err(format!(
                                    "group_sum_max slot_groups length {} != n_genes {n_genes}",
                                    slot_groups.len()
                                )));
                            }
                            let weights_opt: Option<Vec<f64>> = t.get_item(2)?.extract()?;
                            let weights = match weights_opt {
                                Some(w) => {
                                    if w.len() != n_genes {
                                        return Err(PyValueError::new_err(format!(
                                            "group_sum_max weights length {} != n_genes {n_genes}",
                                            w.len()
                                        )));
                                    }
                                    w
                                }
                                None => vec![1.0; n_genes],
                            };
                            let mut map: HashMap<i64, i32> = HashMap::new();
                            let mut dense_groups = Vec::with_capacity(n_genes);
                            for &g in &slot_groups {
                                if g < 0 {
                                    dense_groups.push(-1);
                                } else {
                                    let next_id = map.len() as i32;
                                    let d = *map.entry(g).or_insert(next_id);
                                    dense_groups.push(d);
                                }
                            }
                            let n_groups = map.len();
                            let idx = Self::intern_reduction(
                                reductions,
                                Reduction::GroupSumMax {
                                    dense_groups,
                                    weights,
                                    n_groups,
                                },
                            );
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "bin_load_max" => {
                            check_len(t, 2, &op)?;
                            if !allow_gene_lookup {
                                return Err(PyValueError::new_err(
                                    "bin_load_max is only supported on integer GA",
                                ));
                            }
                            let weights: Vec<f64> = t.get_item(1)?.extract()?;
                            if weights.len() != n_genes {
                                return Err(PyValueError::new_err(format!(
                                    "bin_load_max weights length {} != n_genes {n_genes}",
                                    weights.len()
                                )));
                            }
                            let idx =
                                Self::intern_reduction(reductions, Reduction::BinLoadMax(weights));
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "quad_form" => {
                            check_len(t, 2, &op)?;
                            let matrix: Vec<Vec<f64>> = t.get_item(1)?.extract()?;
                            if matrix.len() != n_genes {
                                return Err(PyValueError::new_err(format!(
                                    "quad_form matrix size {} != n_genes {n_genes}",
                                    matrix.len()
                                )));
                            }
                            let (flat, n) = flatten_square_matrix(matrix, slots, false, &op)?;
                            let all_finite = flat.iter().all(|v| v.is_finite());
                            let idx = Self::intern_reduction(
                                reductions,
                                Reduction::QuadForm {
                                    matrix: flat,
                                    n,
                                    all_finite,
                                },
                            );
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "where" => {
                            check_len(t, 4, &op)?;
                            let c = t.get_item(1)?;
                            let a = t.get_item(2)?;
                            let b = t.get_item(3)?;
                            let mut budget = 32usize;
                            if is_cheap_select_ast(&a, &mut budget)
                                && is_cheap_select_ast(&b, &mut budget)
                            {
                                work.push(ExprTask::Emit(ExprInstr::Select));
                                work.push(ExprTask::Eval(b));
                                work.push(ExprTask::Eval(a));
                                work.push(ExprTask::Eval(c));
                            } else {
                                work.push(ExprTask::WhereThen { a, b });
                                work.push(ExprTask::Eval(c));
                            }
                        }
                        "pairwise_sum" => {
                            check_len(t, 2, &op)?;
                            let p = CompiledPairExpr::from_py(
                                &t.get_item(1)?,
                                slots,
                                allow_gene_lookup,
                            )?;
                            code.push(ExprInstr::PairwiseSum(p));
                        }
                        _ => return Err(PyValueError::new_err(format!("Unknown Expr op: {op:?}"))),
                    }
                }
            }
        }
        Ok(code)
    }

    #[inline]
    pub fn work_per_ind(&self, n_genes: usize) -> usize {
        let pair_cost = if self.pair_ops > 0 {
            let pairs = n_genes.saturating_mul(n_genes.saturating_sub(1)) / 2;
            self.pair_ops.saturating_add(3).saturating_mul(pairs)
        } else {
            0
        };
        self.base_work
            .saturating_add(self.reductions.len().saturating_mul(n_genes))
            .saturating_add(pair_cost)
            .max(1)
    }

    #[inline]
    pub fn should_parallelize(&self, n_pop: usize, n_genes: usize, par_threshold: usize) -> bool {
        n_pop >= par_threshold
            || (n_pop >= 64
                && n_pop.saturating_mul(self.work_per_ind(n_genes))
                    >= par_threshold.saturating_mul(64))
    }

    pub fn eval_slice_f64(&self, pop: &[f64], n_genes: usize, out: &mut [f64]) {
        if self.can_batch_vec && n_genes > 0 {
            let mut sbuf = [[0.0f64; VEC_CHUNK]; EXPR_VEC_STACK];
            let mut stack_regs = [[0.0f64; VEC_CHUNK]; 4];
            let mut heap_regs;
            let regs: &mut [[f64; VEC_CHUNK]] = if self.reductions.len() <= 4 {
                &mut stack_regs[..self.reductions.len()]
            } else {
                heap_regs = vec![[0.0f64; VEC_CHUNK]; self.reductions.len()];
                &mut heap_regs
            };
            let mut stack_temps = [[0.0f64; VEC_CHUNK]; 8];
            let mut heap_temps;
            let temps: &mut [[f64; VEC_CHUNK]] = if self.n_temps <= 8 {
                &mut stack_temps[..self.n_temps]
            } else {
                heap_temps = vec![[0.0f64; VEC_CHUNK]; self.n_temps];
                &mut heap_temps
            };
            let chunk_elems = VEC_CHUNK * n_genes;
            for (pop_chunk, out_chunk) in pop.chunks(chunk_elems).zip(out.chunks_mut(VEC_CHUNK)) {
                let len = out_chunk.len();
                if !self.reductions.is_empty() {
                    fill_reductions_f64_chunk(&self.reductions, pop_chunk, n_genes, len, regs);
                }
                exec_expr_vec_code_f64(&self.code, pop_chunk, n_genes, len, regs, temps, &mut sbuf);
                out_chunk.copy_from_slice(&sbuf[0][..len]);
            }
            return;
        }
        let mut stack = EvalStack::new();
        let mut temps = vec![0.0f64; self.n_temps];
        for (ind, dst) in pop.chunks_exact(n_genes).zip(out.iter_mut()) {
            *dst = self.eval_f64_with(ind, &mut stack, &mut temps);
        }
    }

    pub fn eval_slice_i64(&self, pop: &[i64], n_genes: usize, out: &mut [f64]) {
        if self.can_batch_vec && n_genes > 0 {
            let mut sbuf = [[0.0f64; VEC_CHUNK]; EXPR_VEC_STACK];
            let mut stack_regs = [[0.0f64; VEC_CHUNK]; 4];
            let mut heap_regs;
            let regs: &mut [[f64; VEC_CHUNK]] = if self.reductions.len() <= 4 {
                &mut stack_regs[..self.reductions.len()]
            } else {
                heap_regs = vec![[0.0f64; VEC_CHUNK]; self.reductions.len()];
                &mut heap_regs
            };
            let mut stack_temps = [[0.0f64; VEC_CHUNK]; 8];
            let mut heap_temps;
            let temps: &mut [[f64; VEC_CHUNK]] = if self.n_temps <= 8 {
                &mut stack_temps[..self.n_temps]
            } else {
                heap_temps = vec![[0.0f64; VEC_CHUNK]; self.n_temps];
                &mut heap_temps
            };
            let chunk_elems = VEC_CHUNK * n_genes;
            for (pop_chunk, out_chunk) in pop.chunks(chunk_elems).zip(out.chunks_mut(VEC_CHUNK)) {
                let len = out_chunk.len();
                let bad_mask = if !self.reductions.is_empty() {
                    fill_reductions_i64_chunk(&self.reductions, pop_chunk, n_genes, len, regs)
                } else {
                    0
                };
                exec_expr_vec_code_i64(&self.code, pop_chunk, n_genes, len, regs, temps, &mut sbuf);
                out_chunk.copy_from_slice(&sbuf[0][..len]);
                if bad_mask != 0 {
                    for (k, dst) in out_chunk.iter_mut().enumerate() {
                        if (bad_mask >> k) & 1 != 0 {
                            *dst = f64::NAN;
                        }
                    }
                }
            }
            return;
        }
        let mut stack = EvalStack::new();
        let mut temps = vec![0.0f64; self.n_temps];
        for (ind, dst) in pop.chunks_exact(n_genes).zip(out.iter_mut()) {
            *dst = self.eval_i64_with(ind, &mut stack, &mut temps);
        }
    }

    #[inline]
    fn eval_i64_with(&self, ind: &[i64], stack: &mut EvalStack, temps: &mut [f64]) -> f64 {
        if self.reductions.is_empty() {
            return self.eval_vm_i64(ind, &[], stack, temps);
        }
        let mut stack_regs = [0.0f64; 16];
        let mut heap_regs;
        let regs: &mut [f64] = if self.reductions.len() <= stack_regs.len() {
            &mut stack_regs[..self.reductions.len()]
        } else {
            heap_regs = vec![0.0f64; self.reductions.len()];
            &mut heap_regs
        };
        if !fill_reductions_i64_row(&self.reductions, ind, regs) {
            return f64::NAN;
        }
        self.eval_vm_i64(ind, regs, stack, temps)
    }

    #[inline]
    fn eval_f64_with(&self, ind: &[f64], stack: &mut EvalStack, temps: &mut [f64]) -> f64 {
        if self.reductions.is_empty() {
            return self.eval_vm_f64(ind, &[], stack, temps);
        }
        let mut stack_regs = [0.0f64; 16];
        let mut heap_regs;
        let regs: &mut [f64] = if self.reductions.len() <= stack_regs.len() {
            &mut stack_regs[..self.reductions.len()]
        } else {
            heap_regs = vec![0.0f64; self.reductions.len()];
            &mut heap_regs
        };
        fill_reductions_f64_row(&self.reductions, ind, regs);
        self.eval_vm_f64(ind, regs, stack, temps)
    }

    #[inline]
    fn eval_vm_i64(
        &self,
        ind: &[i64],
        regs: &[f64],
        stack: &mut EvalStack,
        temps: &mut [f64],
    ) -> f64 {
        Self::exec_vm_i64(&self.code, ind, regs, stack, temps)
    }

    #[inline]
    fn exec_vm_i64(
        code: &[ExprInstr],
        ind: &[i64],
        regs: &[f64],
        stack: &mut EvalStack,
        temps: &mut [f64],
    ) -> f64 {
        stack.clear();
        let mut pc = 0usize;
        while pc < code.len() {
            match &code[pc] {
                ExprInstr::Const(v) => stack.push(*v),
                ExprInstr::Gene(idx) => {
                    stack.push(ind.get(*idx).map(|&g| g as f64).unwrap_or(f64::NAN))
                }
                ExprInstr::Reduction(idx) => {
                    stack.push(regs.get(*idx).copied().unwrap_or(f64::NAN))
                }
                ExprInstr::LoadTemp(t) => stack.push(temps[*t]),
                ExprInstr::StoreTemp(t) => temps[*t] = stack.top(),
                ExprInstr::Math(mop) => mop.apply(stack),
                ExprInstr::MathRhsConst(mop, c) => {
                    let a = stack.pop();
                    stack.push(mop.apply_rhs_const(a, *c));
                }
                ExprInstr::MathLhsConst(mop, c) => {
                    let b = stack.pop();
                    stack.push(mop.apply_lhs_const(*c, b));
                }
                ExprInstr::Select => {
                    let b = stack.pop();
                    let a = stack.pop();
                    let c = stack.pop();
                    stack.push(if c == 0.0 { b } else { a });
                }
                ExprInstr::JumpIfZero(target) => {
                    if stack.pop() == 0.0 {
                        pc = *target;
                        continue;
                    }
                }
                ExprInstr::Jump(target) => {
                    pc = *target;
                    continue;
                }
                ExprInstr::PairwiseSum(p) => {
                    stack.push(p.eval_sum_i64(ind));
                }
            }
            pc += 1;
        }
        stack.pop()
    }

    #[inline]
    fn eval_vm_f64(
        &self,
        ind: &[f64],
        regs: &[f64],
        stack: &mut EvalStack,
        temps: &mut [f64],
    ) -> f64 {
        Self::exec_vm_f64(&self.code, ind, regs, stack, temps)
    }

    #[inline]
    fn exec_vm_f64(
        code: &[ExprInstr],
        ind: &[f64],
        regs: &[f64],
        stack: &mut EvalStack,
        temps: &mut [f64],
    ) -> f64 {
        stack.clear();
        let mut pc = 0usize;
        while pc < code.len() {
            match &code[pc] {
                ExprInstr::Const(v) => stack.push(*v),
                ExprInstr::Gene(idx) => stack.push(ind.get(*idx).copied().unwrap_or(f64::NAN)),
                ExprInstr::Reduction(idx) => {
                    stack.push(regs.get(*idx).copied().unwrap_or(f64::NAN))
                }
                ExprInstr::LoadTemp(t) => stack.push(temps[*t]),
                ExprInstr::StoreTemp(t) => temps[*t] = stack.top(),
                ExprInstr::Math(mop) => mop.apply(stack),
                ExprInstr::MathRhsConst(mop, c) => {
                    let a = stack.pop();
                    stack.push(mop.apply_rhs_const(a, *c));
                }
                ExprInstr::MathLhsConst(mop, c) => {
                    let b = stack.pop();
                    stack.push(mop.apply_lhs_const(*c, b));
                }
                ExprInstr::Select => {
                    let b = stack.pop();
                    let a = stack.pop();
                    let c = stack.pop();
                    stack.push(if c == 0.0 { b } else { a });
                }
                ExprInstr::JumpIfZero(target) => {
                    if stack.pop() == 0.0 {
                        pc = *target;
                        continue;
                    }
                }
                ExprInstr::Jump(target) => {
                    pc = *target;
                    continue;
                }
                ExprInstr::PairwiseSum(p) => {
                    stack.push(p.eval_sum_f64(ind));
                }
            }
            pc += 1;
        }
        stack.pop()
    }
}

impl CompiledMultiExpr {
    pub fn from_py(objs: Vec<Bound<'_, PyAny>>, slots: &[Vec<i64>]) -> PyResult<Self> {
        Self::compile(objs, slots, true)
    }

    pub fn from_py_discrete_unbounded(
        objs: Vec<Bound<'_, PyAny>>,
        n_genes: usize,
    ) -> PyResult<Self> {
        let empty_slots = vec![vec![]; n_genes];
        Self::compile(objs, &empty_slots, true)
    }

    pub fn from_py_real(objs: Vec<Bound<'_, PyAny>>, n_genes: usize) -> PyResult<Self> {
        let empty_slots = vec![vec![]; n_genes];
        Self::compile(objs, &empty_slots, false)
    }

    fn compile(
        objs: Vec<Bound<'_, PyAny>>,
        slots: &[Vec<i64>],
        allow_gene_lookup: bool,
    ) -> PyResult<Self> {
        let mut reductions = Vec::new();
        let mut raw_progs = Vec::with_capacity(objs.len());
        for obj in objs {
            let raw = CompiledExpr::compile_into(&obj, slots, allow_gene_lookup, &mut reductions)?;
            raw_progs.push(peephole_expr_code(raw));
        }
        let (programs, n_temps) = cse_programs(raw_progs);
        let can_batch_vec = programs.iter().all(|p| check_expr_batch_vec(p));
        let mut base_work = 0usize;
        let mut pair_ops = 0usize;
        for p in &programs {
            let (bw, po) = expr_work_stats(p);
            base_work = base_work.saturating_add(bw);
            pair_ops = pair_ops.saturating_add(po);
        }
        Ok(Self {
            reductions,
            programs,
            n_temps,
            can_batch_vec,
            base_work,
            pair_ops,
        })
    }

    #[inline]
    pub fn work_per_ind(&self, n_genes: usize) -> usize {
        let pair_cost = if self.pair_ops > 0 {
            let pairs = n_genes.saturating_mul(n_genes.saturating_sub(1)) / 2;
            self.pair_ops.saturating_add(3).saturating_mul(pairs)
        } else {
            0
        };
        self.base_work
            .saturating_add(self.reductions.len().saturating_mul(n_genes))
            .saturating_add(pair_cost)
            .max(1)
    }

    #[inline]
    pub fn should_parallelize(&self, n_pop: usize, n_genes: usize, par_threshold: usize) -> bool {
        n_pop >= par_threshold
            || (n_pop >= 64
                && n_pop.saturating_mul(self.work_per_ind(n_genes))
                    >= par_threshold.saturating_mul(64))
    }

    pub fn eval_rows_f64(&self, pop: &[f64], n_genes: usize, out_rows: &mut [Vec<f64>]) {
        let m = self.programs.len();
        if self.can_batch_vec && n_genes > 0 {
            let mut sbuf = [[0.0f64; VEC_CHUNK]; EXPR_VEC_STACK];
            let mut stack_regs = [[0.0f64; VEC_CHUNK]; 4];
            let mut heap_regs;
            let regs: &mut [[f64; VEC_CHUNK]] = if self.reductions.len() <= 4 {
                &mut stack_regs[..self.reductions.len()]
            } else {
                heap_regs = vec![[0.0f64; VEC_CHUNK]; self.reductions.len()];
                &mut heap_regs
            };
            let mut stack_temps = [[0.0f64; VEC_CHUNK]; 8];
            let mut heap_temps;
            let temps: &mut [[f64; VEC_CHUNK]] = if self.n_temps <= 8 {
                &mut stack_temps[..self.n_temps]
            } else {
                heap_temps = vec![[0.0f64; VEC_CHUNK]; self.n_temps];
                &mut heap_temps
            };
            let chunk_elems = VEC_CHUNK * n_genes;
            for (pop_chunk, rows_chunk) in
                pop.chunks(chunk_elems).zip(out_rows.chunks_mut(VEC_CHUNK))
            {
                let len = rows_chunk.len();
                if !self.reductions.is_empty() {
                    fill_reductions_f64_chunk(&self.reductions, pop_chunk, n_genes, len, regs);
                }
                for row in rows_chunk.iter_mut() {
                    if row.len() != m {
                        row.resize(m, 0.0);
                    }
                }
                for (obj_idx, prog) in self.programs.iter().enumerate() {
                    exec_expr_vec_code_f64(prog, pop_chunk, n_genes, len, regs, temps, &mut sbuf);
                    for (k, row) in rows_chunk.iter_mut().enumerate() {
                        row[obj_idx] = sbuf[0][k];
                    }
                }
            }
            return;
        }
        let mut stack = EvalStack::new();
        let mut temps = vec![0.0f64; self.n_temps];
        let mut regs = vec![0.0f64; self.reductions.len()];
        for (ind, dst_row) in pop.chunks_exact(n_genes).zip(out_rows.iter_mut()) {
            if !self.reductions.is_empty() {
                fill_reductions_f64_row(&self.reductions, ind, &mut regs);
            }
            dst_row.clear();
            dst_row.reserve(m);
            for prog in &self.programs {
                dst_row.push(CompiledExpr::exec_vm_f64(
                    prog, ind, &regs, &mut stack, &mut temps,
                ));
            }
        }
    }

    pub fn eval_rows_i64(&self, pop: &[i64], n_genes: usize, out_rows: &mut [Vec<f64>]) {
        let m = self.programs.len();
        if self.can_batch_vec && n_genes > 0 {
            let mut sbuf = [[0.0f64; VEC_CHUNK]; EXPR_VEC_STACK];
            let mut stack_regs = [[0.0f64; VEC_CHUNK]; 4];
            let mut heap_regs;
            let regs: &mut [[f64; VEC_CHUNK]] = if self.reductions.len() <= 4 {
                &mut stack_regs[..self.reductions.len()]
            } else {
                heap_regs = vec![[0.0f64; VEC_CHUNK]; self.reductions.len()];
                &mut heap_regs
            };
            let mut stack_temps = [[0.0f64; VEC_CHUNK]; 8];
            let mut heap_temps;
            let temps: &mut [[f64; VEC_CHUNK]] = if self.n_temps <= 8 {
                &mut stack_temps[..self.n_temps]
            } else {
                heap_temps = vec![[0.0f64; VEC_CHUNK]; self.n_temps];
                &mut heap_temps
            };
            let chunk_elems = VEC_CHUNK * n_genes;
            for (pop_chunk, rows_chunk) in
                pop.chunks(chunk_elems).zip(out_rows.chunks_mut(VEC_CHUNK))
            {
                let len = rows_chunk.len();
                let bad_mask = if !self.reductions.is_empty() {
                    fill_reductions_i64_chunk(&self.reductions, pop_chunk, n_genes, len, regs)
                } else {
                    0
                };
                for row in rows_chunk.iter_mut() {
                    if row.len() != m {
                        row.resize(m, 0.0);
                    }
                }
                for (obj_idx, prog) in self.programs.iter().enumerate() {
                    exec_expr_vec_code_i64(prog, pop_chunk, n_genes, len, regs, temps, &mut sbuf);
                    for (k, row) in rows_chunk.iter_mut().enumerate() {
                        row[obj_idx] = sbuf[0][k];
                    }
                }
                if bad_mask != 0 {
                    for (k, row) in rows_chunk.iter_mut().enumerate() {
                        if (bad_mask >> k) & 1 != 0 {
                            row.fill(f64::NAN);
                        }
                    }
                }
            }
            return;
        }
        let mut stack = EvalStack::new();
        let mut temps = vec![0.0f64; self.n_temps];
        let mut regs = vec![0.0f64; self.reductions.len()];
        for (ind, dst_row) in pop.chunks_exact(n_genes).zip(out_rows.iter_mut()) {
            let ok = if !self.reductions.is_empty() {
                fill_reductions_i64_row(&self.reductions, ind, &mut regs)
            } else {
                true
            };
            dst_row.clear();
            dst_row.reserve(m);
            if !ok {
                dst_row.resize(m, f64::NAN);
                continue;
            }
            for prog in &self.programs {
                dst_row.push(CompiledExpr::exec_vm_i64(
                    prog, ind, &regs, &mut stack, &mut temps,
                ));
            }
        }
    }

    pub fn eval_violations_f64<F: Fn(f64) -> f64>(
        &self,
        pop: &[f64],
        n_genes: usize,
        viol_fn: F,
        out: &mut [f64],
    ) {
        if self.can_batch_vec && n_genes > 0 {
            let mut sbuf = [[0.0f64; VEC_CHUNK]; EXPR_VEC_STACK];
            let mut stack_regs = [[0.0f64; VEC_CHUNK]; 4];
            let mut heap_regs;
            let regs: &mut [[f64; VEC_CHUNK]] = if self.reductions.len() <= 4 {
                &mut stack_regs[..self.reductions.len()]
            } else {
                heap_regs = vec![[0.0f64; VEC_CHUNK]; self.reductions.len()];
                &mut heap_regs
            };
            let mut stack_temps = [[0.0f64; VEC_CHUNK]; 8];
            let mut heap_temps;
            let temps: &mut [[f64; VEC_CHUNK]] = if self.n_temps <= 8 {
                &mut stack_temps[..self.n_temps]
            } else {
                heap_temps = vec![[0.0f64; VEC_CHUNK]; self.n_temps];
                &mut heap_temps
            };
            let chunk_elems = VEC_CHUNK * n_genes;
            for (pop_chunk, out_chunk) in pop.chunks(chunk_elems).zip(out.chunks_mut(VEC_CHUNK)) {
                let len = out_chunk.len();
                out_chunk.fill(0.0);
                if !self.reductions.is_empty() {
                    fill_reductions_f64_chunk(&self.reductions, pop_chunk, n_genes, len, regs);
                }
                for prog in &self.programs {
                    exec_expr_vec_code_f64(prog, pop_chunk, n_genes, len, regs, temps, &mut sbuf);
                    for (k, dst) in out_chunk.iter_mut().enumerate() {
                        *dst += viol_fn(sbuf[0][k]);
                    }
                }
            }
            return;
        }
        let mut stack = EvalStack::new();
        let mut temps = vec![0.0f64; self.n_temps];
        let mut regs = vec![0.0f64; self.reductions.len()];
        for (ind, dst) in pop.chunks_exact(n_genes).zip(out.iter_mut()) {
            if !self.reductions.is_empty() {
                fill_reductions_f64_row(&self.reductions, ind, &mut regs);
            }
            let mut sum_v = 0.0;
            for prog in &self.programs {
                sum_v += viol_fn(CompiledExpr::exec_vm_f64(
                    prog, ind, &regs, &mut stack, &mut temps,
                ));
            }
            *dst = sum_v;
        }
    }

    pub fn eval_violations_i64<F: Fn(f64) -> f64>(
        &self,
        pop: &[i64],
        n_genes: usize,
        viol_fn: F,
        out: &mut [f64],
    ) {
        if self.can_batch_vec && n_genes > 0 {
            let mut sbuf = [[0.0f64; VEC_CHUNK]; EXPR_VEC_STACK];
            let mut stack_regs = [[0.0f64; VEC_CHUNK]; 4];
            let mut heap_regs;
            let regs: &mut [[f64; VEC_CHUNK]] = if self.reductions.len() <= 4 {
                &mut stack_regs[..self.reductions.len()]
            } else {
                heap_regs = vec![[0.0f64; VEC_CHUNK]; self.reductions.len()];
                &mut heap_regs
            };
            let mut stack_temps = [[0.0f64; VEC_CHUNK]; 8];
            let mut heap_temps;
            let temps: &mut [[f64; VEC_CHUNK]] = if self.n_temps <= 8 {
                &mut stack_temps[..self.n_temps]
            } else {
                heap_temps = vec![[0.0f64; VEC_CHUNK]; self.n_temps];
                &mut heap_temps
            };
            let chunk_elems = VEC_CHUNK * n_genes;
            for (pop_chunk, out_chunk) in pop.chunks(chunk_elems).zip(out.chunks_mut(VEC_CHUNK)) {
                let len = out_chunk.len();
                out_chunk.fill(0.0);
                let bad_mask = if !self.reductions.is_empty() {
                    fill_reductions_i64_chunk(&self.reductions, pop_chunk, n_genes, len, regs)
                } else {
                    0
                };
                for prog in &self.programs {
                    exec_expr_vec_code_i64(prog, pop_chunk, n_genes, len, regs, temps, &mut sbuf);
                    for (k, dst) in out_chunk.iter_mut().enumerate() {
                        *dst += viol_fn(sbuf[0][k]);
                    }
                }
                if bad_mask != 0 {
                    let nan_viol = self.programs.len() as f64 * viol_fn(f64::NAN);
                    for (k, dst) in out_chunk.iter_mut().enumerate() {
                        if (bad_mask >> k) & 1 != 0 {
                            *dst = nan_viol;
                        }
                    }
                }
            }
            return;
        }
        let mut stack = EvalStack::new();
        let mut temps = vec![0.0f64; self.n_temps];
        let mut regs = vec![0.0f64; self.reductions.len()];
        for (ind, dst) in pop.chunks_exact(n_genes).zip(out.iter_mut()) {
            let ok = if !self.reductions.is_empty() {
                fill_reductions_i64_row(&self.reductions, ind, &mut regs)
            } else {
                true
            };
            if !ok {
                *dst = self.programs.len() as f64 * viol_fn(f64::NAN);
                continue;
            }
            let mut sum_v = 0.0;
            for prog in &self.programs {
                sum_v += viol_fn(CompiledExpr::exec_vm_i64(
                    prog, ind, &regs, &mut stack, &mut temps,
                ));
            }
            *dst = sum_v;
        }
    }
}

enum EvalPop {
    Empty,
    Discrete(Vec<i64>, usize),
    Real(Vec<f64>, usize),
}

fn extract_eval_population(
    population: &Bound<'_, PyAny>,
    discrete: Option<bool>,
) -> PyResult<EvalPop> {
    if !population.is_instance_of::<PyList>() && !population.is_instance_of::<PyTuple>() {
        if let Ok(buf) = PyUntypedBuffer::get(population) {
            if buf.dimensions() != 2 {
                return Err(PyTypeError::new_err(format!(
                    "Expected 2D population array, got {}D",
                    buf.dimensions()
                )));
            }
            let shape = buf.shape();
            let (n_rows, n_genes) = (shape[0], shape[1]);
            if n_rows == 0 {
                return Ok(EvalPop::Empty);
            }
            if n_genes == 0 {
                return Err(PyValueError::new_err("population rows cannot be empty"));
            }
            let py = population.py();
            match discrete {
                Some(true) => {
                    if let Some(res) = buffer_to_i64_vec(py, &buf) {
                        return Ok(EvalPop::Discrete(res?, n_genes));
                    }
                    return Err(PyTypeError::new_err(
                        "Expected integer 2D array when discrete=True",
                    ));
                }
                Some(false) => {
                    if let Some(res) = buffer_to_f64_vec(py, &buf) {
                        return Ok(EvalPop::Real(res?, n_genes));
                    }
                }
                None => {
                    if let Some(res) = buffer_to_i64_vec(py, &buf) {
                        return Ok(EvalPop::Discrete(res?, n_genes));
                    }
                    if let Some(res) = buffer_to_f64_vec(py, &buf) {
                        return Ok(EvalPop::Real(res?, n_genes));
                    }
                }
            }
        }
    }

    let rows: Vec<Vec<Bound<'_, PyAny>>> = population
        .try_iter()?
        .map(|row_res| {
            let row = row_res?;
            row.try_iter()?.collect::<PyResult<Vec<Bound<'_, PyAny>>>>()
        })
        .collect::<PyResult<_>>()?;
    if rows.is_empty() {
        return Ok(EvalPop::Empty);
    }
    let n_genes = rows[0].len();
    if n_genes == 0 {
        return Err(PyValueError::new_err("population rows cannot be empty"));
    }
    for (i, r) in rows.iter().enumerate() {
        if r.len() != n_genes {
            return Err(PyValueError::new_err(format!(
                "population row {i} has length {}, expected {n_genes}",
                r.len()
            )));
        }
    }
    let use_discrete = match discrete {
        Some(flag) => flag,
        None => rows.iter().all(|r| {
            r.iter().all(|item| {
                !item.is_instance_of::<pyo3::types::PyFloat>() && item.extract::<i64>().is_ok()
            })
        }),
    };
    if use_discrete {
        let mut flat = Vec::with_capacity(rows.len() * n_genes);
        for r in &rows {
            for item in r {
                if item.is_instance_of::<pyo3::types::PyFloat>() {
                    return Err(PyTypeError::new_err(
                        "Expected integer gene values when discrete=True, got float",
                    ));
                }
                flat.push(item.extract::<i64>()?);
            }
        }
        Ok(EvalPop::Discrete(flat, n_genes))
    } else {
        let mut flat = Vec::with_capacity(rows.len() * n_genes);
        for r in &rows {
            for item in r {
                flat.push(item.extract::<f64>()?);
            }
        }
        Ok(EvalPop::Real(flat, n_genes))
    }
}

#[pyfunction]
#[pyo3(signature = (expr, population, discrete=None, parallel_threshold=4096))]
pub(crate) fn eval_expr_batch(
    expr: Bound<'_, PyAny>,
    population: Bound<'_, PyAny>,
    discrete: Option<bool>,
    parallel_threshold: usize,
) -> PyResult<Vec<f64>> {
    let t = expr.cast::<PyTuple>()?;
    if t.is_empty() {
        return Err(PyValueError::new_err("Empty Expr tuple"));
    }
    match extract_eval_population(&population, discrete)? {
        EvalPop::Empty => Ok(vec![]),
        EvalPop::Discrete(flat, n_genes) => {
            let compiled = CompiledExpr::from_py_discrete_unbounded(&expr, n_genes)?;
            let n_pop = flat.len() / n_genes;
            let mut out = vec![0.0f64; n_pop];
            if compiled.should_parallelize(n_pop, n_genes, parallel_threshold) {
                out.par_chunks_mut(64)
                    .zip(flat.par_chunks(64 * n_genes))
                    .for_each(|(out_chunk, pop_chunk)| {
                        compiled.eval_slice_i64(pop_chunk, n_genes, out_chunk);
                    });
            } else {
                compiled.eval_slice_i64(&flat, n_genes, &mut out);
            }
            Ok(out)
        }
        EvalPop::Real(flat, n_genes) => {
            let compiled = CompiledExpr::from_py_real(&expr, n_genes)?;
            let n_pop = flat.len() / n_genes;
            let mut out = vec![0.0f64; n_pop];
            if compiled.should_parallelize(n_pop, n_genes, parallel_threshold) {
                out.par_chunks_mut(64)
                    .zip(flat.par_chunks(64 * n_genes))
                    .for_each(|(out_chunk, pop_chunk)| {
                        compiled.eval_slice_f64(pop_chunk, n_genes, out_chunk);
                    });
            } else {
                compiled.eval_slice_f64(&flat, n_genes, &mut out);
            }
            Ok(out)
        }
    }
}

#[pyfunction]
#[pyo3(signature = (exprs, population, discrete=None, parallel_threshold=4096))]
pub(crate) fn eval_multi_expr_batch(
    exprs: Vec<Bound<'_, PyAny>>,
    population: Bound<'_, PyAny>,
    discrete: Option<bool>,
    parallel_threshold: usize,
) -> PyResult<Vec<Vec<f64>>> {
    if exprs.is_empty() {
        return Err(PyValueError::new_err("exprs cannot be empty"));
    }
    for e in &exprs {
        let t = e.cast::<PyTuple>()?;
        if t.is_empty() {
            return Err(PyValueError::new_err("Empty Expr tuple"));
        }
    }
    match extract_eval_population(&population, discrete)? {
        EvalPop::Empty => Ok(vec![]),
        EvalPop::Discrete(flat, n_genes) => {
            let compiled = CompiledMultiExpr::from_py_discrete_unbounded(exprs, n_genes)?;
            let n_pop = flat.len() / n_genes;
            let mut out = vec![Vec::new(); n_pop];
            if compiled.should_parallelize(n_pop, n_genes, parallel_threshold) {
                out.par_chunks_mut(64)
                    .zip(flat.par_chunks(64 * n_genes))
                    .for_each(|(rows_chunk, pop_chunk)| {
                        compiled.eval_rows_i64(pop_chunk, n_genes, rows_chunk);
                    });
            } else {
                compiled.eval_rows_i64(&flat, n_genes, &mut out);
            }
            Ok(out)
        }
        EvalPop::Real(flat, n_genes) => {
            let compiled = CompiledMultiExpr::from_py_real(exprs, n_genes)?;
            let n_pop = flat.len() / n_genes;
            let mut out = vec![Vec::new(); n_pop];
            if compiled.should_parallelize(n_pop, n_genes, parallel_threshold) {
                out.par_chunks_mut(64)
                    .zip(flat.par_chunks(64 * n_genes))
                    .for_each(|(rows_chunk, pop_chunk)| {
                        compiled.eval_rows_f64(pop_chunk, n_genes, rows_chunk);
                    });
            } else {
                compiled.eval_rows_f64(&flat, n_genes, &mut out);
            }
            Ok(out)
        }
    }
}
