use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use super::ops::{CompiledPairExpr, EvalStack, MathOp, PairInstr, VEC_CHUNK, VEC_STACK_CAP};

pub(super) fn is_cheap_select_ast(obj: &Bound<'_, PyAny>, budget: &mut usize) -> bool {
    if *budget == 0 {
        return false;
    }
    let Ok(t) = obj.cast::<PyTuple>() else {
        return false;
    };
    if t.is_empty() {
        return false;
    }
    let Ok(op_item) = t.get_item(0) else {
        return false;
    };
    let Ok(op) = op_item.extract::<&str>() else {
        return false;
    };
    *budget -= 1;
    match op {
        "pairwise_sum" | "sin" | "cos" | "exp" | "log" => false,
        "const"
        | "gene"
        | "sum"
        | "dot"
        | "dot_nz"
        | "sum_lookup"
        | "tour_lookup"
        | "count_distinct"
        | "count_distinct_lookup"
        | "group_count_max"
        | "group_count_max_lookup"
        | "group_sum_max"
        | "bin_load_max"
        | "quad_form"
        | "idx_i"
        | "idx_j"
        | "gene_i"
        | "gene_j"
        | "lookup_pos"
        | "lookup_genes" => true,
        "neg" | "abs" | "sqrt" => {
            t.len() == 2
                && t.get_item(1)
                    .map(|c| is_cheap_select_ast(&c, budget))
                    .unwrap_or(false)
        }
        "pow" => {
            if t.len() != 3 {
                return false;
            }
            let is_small_int_pow = t
                .get_item(2)
                .ok()
                .and_then(|e| e.cast::<PyTuple>().ok().cloned())
                .map(|et| {
                    et.len() == 2
                        && et
                            .get_item(0)
                            .ok()
                            .is_some_and(|k| k.extract::<&str>().ok() == Some("const"))
                        && matches!(
                            et.get_item(1).and_then(|v| v.extract::<f64>()).ok(),
                            Some(v) if v == 2.0 || v == 3.0
                        )
                })
                .unwrap_or(false);
            is_small_int_pow
                && t.get_item(1)
                    .map(|c1| is_cheap_select_ast(&c1, budget))
                    .unwrap_or(false)
        }
        "add" | "sub" | "mul" | "div" | "min" | "max" | "lt" | "le" | "gt" | "ge" | "eq" | "ne" => {
            t.len() == 3
                && t.get_item(1)
                    .map(|c1| is_cheap_select_ast(&c1, budget))
                    .unwrap_or(false)
                && t.get_item(2)
                    .map(|c2| is_cheap_select_ast(&c2, budget))
                    .unwrap_or(false)
        }
        "where" => {
            t.len() == 4
                && t.get_item(1)
                    .map(|c| is_cheap_select_ast(&c, budget))
                    .unwrap_or(false)
                && t.get_item(2)
                    .map(|a| is_cheap_select_ast(&a, budget))
                    .unwrap_or(false)
                && t.get_item(3)
                    .map(|b| is_cheap_select_ast(&b, budget))
                    .unwrap_or(false)
        }
        _ => false,
    }
}

pub(super) fn check_len(t: &Bound<'_, PyTuple>, expected: usize, op: &str) -> PyResult<()> {
    if t.len() != expected {
        return Err(PyValueError::new_err(format!(
            "Expr op {op:?} expected {expected} tuple elements, got {}",
            t.len()
        )));
    }
    Ok(())
}

pub(super) fn flatten_square_matrix(
    matrix: Vec<Vec<f64>>,
    slots: &[Vec<i64>],
    check_slots: bool,
    op: &str,
) -> PyResult<(Vec<f64>, usize)> {
    let n = matrix.len();
    if n == 0 {
        return Err(PyValueError::new_err(format!(
            "{op} matrix cannot be empty"
        )));
    }
    if !check_slots && n < slots.len() {
        return Err(PyValueError::new_err(format!(
            "{op} matrix size {n} < n_genes {}",
            slots.len()
        )));
    }
    let mut flat = Vec::with_capacity(n * n);
    for (r, row) in matrix.into_iter().enumerate() {
        if row.len() != n {
            return Err(PyValueError::new_err(format!(
                "{op} row {r} length {} != {n}",
                row.len()
            )));
        }
        flat.extend(row);
    }
    if check_slots {
        for (j, slot) in slots.iter().enumerate() {
            for &v in slot {
                if v < 0 || (v as usize) >= n {
                    return Err(PyValueError::new_err(format!(
                        "{op} index {v} in slot {j} out of bounds for matrix size {n}"
                    )));
                }
            }
        }
    }
    Ok((flat, n))
}

enum PairTask<'py> {
    Eval(Bound<'py, PyAny>),
    Emit(PairInstr),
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

impl CompiledPairExpr {
    pub(super) fn from_py(
        root_obj: &Bound<'_, PyAny>,
        slots: &[Vec<i64>],
        allow_gene_lookup: bool,
    ) -> PyResult<Self> {
        let mut code = Vec::new();
        let mut work = vec![PairTask::Eval(root_obj.clone())];

        while let Some(task) = work.pop() {
            match task {
                PairTask::Emit(instr) => code.push(instr),
                PairTask::WhereThen { a, b } => {
                    let jz_pos = code.len();
                    code.push(PairInstr::JumpIfZero(0));
                    work.push(PairTask::WhereElse { jz_pos, b });
                    work.push(PairTask::Eval(a));
                }
                PairTask::WhereElse { jz_pos, b } => {
                    let jmp_pos = code.len();
                    code.push(PairInstr::Jump(0));
                    code[jz_pos] = PairInstr::JumpIfZero(code.len());
                    work.push(PairTask::WhereEnd { jmp_pos });
                    work.push(PairTask::Eval(b));
                }
                PairTask::WhereEnd { jmp_pos } => {
                    code[jmp_pos] = PairInstr::Jump(code.len());
                }
                PairTask::Eval(obj) => {
                    let t = obj.cast::<PyTuple>()?;
                    if t.is_empty() {
                        return Err(PyValueError::new_err("Empty PairExpr tuple"));
                    }
                    let op: String = t.get_item(0)?.extract()?;
                    if let Some(mop) = MathOp::from_unary(&op) {
                        check_len(t, 2, &op)?;
                        work.push(PairTask::Emit(PairInstr::Math(mop)));
                        work.push(PairTask::Eval(t.get_item(1)?));
                        continue;
                    }
                    if let Some(mop) = MathOp::from_binary(&op) {
                        check_len(t, 3, &op)?;
                        work.push(PairTask::Emit(PairInstr::Math(mop)));
                        work.push(PairTask::Eval(t.get_item(2)?));
                        work.push(PairTask::Eval(t.get_item(1)?));
                        continue;
                    }
                    match op.as_str() {
                        "const" => {
                            check_len(t, 2, &op)?;
                            code.push(PairInstr::Const(t.get_item(1)?.extract()?));
                        }
                        "idx_i" => {
                            check_len(t, 1, &op)?;
                            code.push(PairInstr::IdxI);
                        }
                        "idx_j" => {
                            check_len(t, 1, &op)?;
                            code.push(PairInstr::IdxJ);
                        }
                        "gene_i" => {
                            check_len(t, 1, &op)?;
                            code.push(PairInstr::GeneI);
                        }
                        "gene_j" => {
                            check_len(t, 1, &op)?;
                            code.push(PairInstr::GeneJ);
                        }
                        "lookup_pos" | "lookup_genes" => {
                            check_len(t, 2, &op)?;
                            let check_slots = op == "lookup_genes";
                            if check_slots && !allow_gene_lookup {
                                return Err(PyValueError::new_err(
                                    "sum_lookup and tour_lookup (and lookup_genes) are only supported on integer GA",
                                ));
                            }
                            let matrix: Vec<Vec<f64>> = t.get_item(1)?.extract()?;
                            let (table, stride) =
                                flatten_square_matrix(matrix, slots, check_slots, &op)?;
                            code.push(if check_slots {
                                PairInstr::LookupGenes { table, stride }
                            } else {
                                PairInstr::LookupPos { table, stride }
                            });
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
                                work.push(PairTask::Emit(PairInstr::Select));
                                work.push(PairTask::Eval(b));
                                work.push(PairTask::Eval(a));
                                work.push(PairTask::Eval(c));
                            } else {
                                work.push(PairTask::WhereThen { a, b });
                                work.push(PairTask::Eval(c));
                            }
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "Unknown PairExpr op: {op:?}"
                            )))
                        }
                    }
                }
            }
        }
        let code = Self::peephole_pass(Self::peephole_pass(code));
        let can_vectorize = Self::check_vectorizable(&code);
        Ok(Self {
            code,
            can_vectorize,
        })
    }

    fn peephole_pass(code: Vec<PairInstr>) -> Vec<PairInstr> {
        let n = code.len();
        if n < 2 {
            return code;
        }
        let mut is_target = vec![false; n + 1];
        for ins in &code {
            match *ins {
                PairInstr::JumpIfZero(t) | PairInstr::Jump(t) if t <= n => {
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
                    PairInstr::Math(mop),
                    PairInstr::Const(v1),
                    PairInstr::Const(v0),
                    PairInstr::Select,
                ) = (&code[p], &code[p + 1], &code[p + 2], &code[p + 3])
                {
                    if mop.is_comparison()
                        && v1.to_bits() == 1.0f64.to_bits()
                        && v0.to_bits() == 0.0f64.to_bits()
                    {
                        out.push(PairInstr::Math(*mop));
                        p += 4;
                        continue;
                    }
                }
            }
            if p + 3 <= n && !is_target[p + 1] && !is_target[p + 2] {
                let fused3 = match (&code[p], &code[p + 1], &code[p + 2]) {
                    (PairInstr::GeneI, PairInstr::GeneJ, PairInstr::Math(MathOp::Sub)) => {
                        Some(PairInstr::SubGenes)
                    }
                    (PairInstr::GeneI, PairInstr::GeneJ, PairInstr::Math(MathOp::Eq)) => {
                        Some(PairInstr::EqGenes)
                    }
                    (PairInstr::GeneI, PairInstr::GeneJ, PairInstr::Math(MathOp::Ne)) => {
                        Some(PairInstr::NeGenes)
                    }
                    (PairInstr::IdxJ, PairInstr::IdxI, PairInstr::Math(MathOp::Sub)) => {
                        Some(PairInstr::SubIdxJI)
                    }
                    (PairInstr::IdxI, PairInstr::IdxJ, PairInstr::Math(MathOp::Sub)) => {
                        Some(PairInstr::SubIdxIJ)
                    }
                    (
                        PairInstr::LookupPos {
                            table: pt,
                            stride: ps,
                        },
                        PairInstr::LookupGenes {
                            table: gt,
                            stride: gs,
                        },
                        PairInstr::Math(MathOp::Mul),
                    )
                    | (
                        PairInstr::LookupGenes {
                            table: gt,
                            stride: gs,
                        },
                        PairInstr::LookupPos {
                            table: pt,
                            stride: ps,
                        },
                        PairInstr::Math(MathOp::Mul),
                    ) => Some(PairInstr::MulLookupPosGenes {
                        pos_table: pt.clone(),
                        pos_stride: *ps,
                        gene_table: gt.clone(),
                        gene_stride: *gs,
                    }),
                    _ => None,
                };
                if let Some(ins) = fused3 {
                    out.push(ins);
                    p += 3;
                    continue;
                }
            }
            if p + 2 <= n && !is_target[p + 1] {
                let fused2 = match (&code[p], &code[p + 1]) {
                    (PairInstr::SubGenes, PairInstr::Math(MathOp::Abs)) => {
                        Some(PairInstr::AbsSubGenes)
                    }
                    (PairInstr::SubIdxJI | PairInstr::SubIdxIJ, PairInstr::Math(MathOp::Abs)) => {
                        Some(PairInstr::AbsSubIdx)
                    }
                    (PairInstr::Const(v), PairInstr::Math(MathOp::Pow)) if *v == 2.0 => {
                        Some(PairInstr::Math(MathOp::Square))
                    }
                    (PairInstr::Const(v), PairInstr::Math(MathOp::Pow)) if *v == 3.0 => {
                        Some(PairInstr::Math(MathOp::Cube))
                    }
                    _ => None,
                };
                if let Some(ins) = fused2 {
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
            if let PairInstr::JumpIfZero(t) | PairInstr::Jump(t) = ins {
                *t = old_to_new[*t];
            }
        }
        out
    }

    fn check_vectorizable(code: &[PairInstr]) -> bool {
        let mut depth = 0usize;
        let mut max_depth = 0usize;
        for ins in code {
            match ins {
                PairInstr::Jump(_) | PairInstr::JumpIfZero(_) => return false,
                PairInstr::Select => {
                    if depth < 3 {
                        return false;
                    }
                    depth -= 2;
                }
                PairInstr::Math(mop) => {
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
                _ => {
                    depth += 1;
                    if depth > max_depth {
                        max_depth = depth;
                    }
                }
            }
        }
        depth == 1 && max_depth <= VEC_STACK_CAP
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn exec_vec_chunk(
        &self,
        len: usize,
        i_buf: &[usize; VEC_CHUNK],
        j_buf: &[usize; VEC_CHUNK],
        gi_f: &[f64; VEC_CHUNK],
        gj_f: &[f64; VEC_CHUNK],
        genes_i64: Option<(&[i64; VEC_CHUNK], &[i64; VEC_CHUNK])>,
        sbuf: &mut [[f64; VEC_CHUNK]; VEC_STACK_CAP],
    ) -> f64 {
        let mut sp = 0usize;
        for ins in &self.code {
            match ins {
                PairInstr::Const(v) => {
                    sbuf[sp][..len].fill(*v);
                    sp += 1;
                }
                PairInstr::IdxI => {
                    for (d, &iv) in sbuf[sp][..len].iter_mut().zip(&i_buf[..len]) {
                        *d = iv as f64;
                    }
                    sp += 1;
                }
                PairInstr::IdxJ => {
                    for (d, &jv) in sbuf[sp][..len].iter_mut().zip(&j_buf[..len]) {
                        *d = jv as f64;
                    }
                    sp += 1;
                }
                PairInstr::GeneI => {
                    sbuf[sp][..len].copy_from_slice(&gi_f[..len]);
                    sp += 1;
                }
                PairInstr::GeneJ => {
                    sbuf[sp][..len].copy_from_slice(&gj_f[..len]);
                    sp += 1;
                }
                PairInstr::SubGenes => {
                    let dst = &mut sbuf[sp][..len];
                    for k in 0..len {
                        dst[k] = gi_f[k] - gj_f[k];
                    }
                    sp += 1;
                }
                PairInstr::AbsSubGenes => {
                    let dst = &mut sbuf[sp][..len];
                    for k in 0..len {
                        dst[k] = (gi_f[k] - gj_f[k]).abs();
                    }
                    sp += 1;
                }
                PairInstr::EqGenes => {
                    let dst = &mut sbuf[sp][..len];
                    for k in 0..len {
                        dst[k] = f64::from(gi_f[k] == gj_f[k]);
                    }
                    sp += 1;
                }
                PairInstr::NeGenes => {
                    let dst = &mut sbuf[sp][..len];
                    for k in 0..len {
                        dst[k] = f64::from(gi_f[k] != gj_f[k]);
                    }
                    sp += 1;
                }
                PairInstr::SubIdxJI => {
                    let dst = &mut sbuf[sp][..len];
                    for k in 0..len {
                        dst[k] = (j_buf[k] as f64) - (i_buf[k] as f64);
                    }
                    sp += 1;
                }
                PairInstr::SubIdxIJ => {
                    let dst = &mut sbuf[sp][..len];
                    for k in 0..len {
                        dst[k] = (i_buf[k] as f64) - (j_buf[k] as f64);
                    }
                    sp += 1;
                }
                PairInstr::AbsSubIdx => {
                    let dst = &mut sbuf[sp][..len];
                    for k in 0..len {
                        dst[k] = ((j_buf[k] as f64) - (i_buf[k] as f64)).abs();
                    }
                    sp += 1;
                }
                PairInstr::LookupPos { table, stride } => {
                    let dst = &mut sbuf[sp][..len];
                    let s = *stride;
                    for k in 0..len {
                        dst[k] = i_buf[k]
                            .checked_mul(s)
                            .and_then(|base| base.checked_add(j_buf[k]))
                            .and_then(|idx| table.get(idx))
                            .copied()
                            .unwrap_or(f64::NAN);
                    }
                    sp += 1;
                }
                PairInstr::LookupGenes { table, stride } => {
                    let dst = &mut sbuf[sp][..len];
                    if let Some((gi_i, gj_i)) = genes_i64 {
                        let s = *stride;
                        for k in 0..len {
                            let iu = gi_i[k] as usize;
                            let ju = gj_i[k] as usize;
                            dst[k] = if iu < s && ju < s {
                                table[iu * s + ju]
                            } else {
                                f64::NAN
                            };
                        }
                    } else {
                        dst.fill(f64::NAN);
                    }
                    sp += 1;
                }
                PairInstr::MulLookupPosGenes {
                    pos_table,
                    pos_stride,
                    gene_table,
                    gene_stride,
                } => {
                    let dst = &mut sbuf[sp][..len];
                    if let Some((gi_i, gj_i)) = genes_i64 {
                        let ps = *pos_stride;
                        let gs = *gene_stride;
                        for k in 0..len {
                            let pv = i_buf[k]
                                .checked_mul(ps)
                                .and_then(|base| base.checked_add(j_buf[k]))
                                .and_then(|idx| pos_table.get(idx))
                                .copied()
                                .unwrap_or(f64::NAN);
                            let iu = gi_i[k] as usize;
                            let ju = gj_i[k] as usize;
                            let gv = if iu < gs && ju < gs {
                                gene_table[iu * gs + ju]
                            } else {
                                f64::NAN
                            };
                            dst[k] = pv * gv;
                        }
                    } else {
                        dst.fill(f64::NAN);
                    }
                    sp += 1;
                }
                PairInstr::Math(mop) => {
                    if mop.is_unary() {
                        mop.apply_vec_unary(&mut sbuf[sp - 1][..len]);
                    } else {
                        let (lo, hi) = sbuf.split_at_mut(sp - 1);
                        mop.apply_vec_binary(&mut lo[sp - 2][..len], &hi[0][..len]);
                        sp -= 1;
                    }
                }
                PairInstr::Select => {
                    let (lo, hi) = sbuf.split_at_mut(sp - 2);
                    let dst_c = &mut lo[sp - 3][..len];
                    let src_a = &hi[0][..len];
                    let src_b = &hi[1][..len];
                    for ((c, &a), &b) in dst_c.iter_mut().zip(src_a).zip(src_b) {
                        *c = if *c == 0.0 { b } else { a };
                    }
                    sp -= 2;
                }
                PairInstr::JumpIfZero(_) | PairInstr::Jump(_) => {}
            }
        }
        let mut chunk_sum = 0.0f64;
        for &v in &sbuf[0][..len] {
            chunk_sum += v;
        }
        chunk_sum
    }

    #[inline]
    pub(super) fn eval_with_stack(
        &self,
        stack: &mut EvalStack,
        i: usize,
        j: usize,
        gi_f: f64,
        gj_f: f64,
        genes_i64: Option<(i64, i64)>,
    ) -> f64 {
        stack.clear();
        let mut pc = 0usize;
        while pc < self.code.len() {
            match &self.code[pc] {
                PairInstr::Const(v) => stack.push(*v),
                PairInstr::IdxI => stack.push(i as f64),
                PairInstr::IdxJ => stack.push(j as f64),
                PairInstr::GeneI => stack.push(gi_f),
                PairInstr::GeneJ => stack.push(gj_f),
                PairInstr::SubGenes => stack.push(gi_f - gj_f),
                PairInstr::AbsSubGenes => stack.push((gi_f - gj_f).abs()),
                PairInstr::EqGenes => stack.push(f64::from(gi_f == gj_f)),
                PairInstr::NeGenes => stack.push(f64::from(gi_f != gj_f)),
                PairInstr::SubIdxJI => stack.push((j as f64) - (i as f64)),
                PairInstr::SubIdxIJ => stack.push((i as f64) - (j as f64)),
                PairInstr::AbsSubIdx => stack.push(((j as f64) - (i as f64)).abs()),
                PairInstr::LookupPos { table, stride } => {
                    let val = i
                        .checked_mul(*stride)
                        .and_then(|base| base.checked_add(j))
                        .and_then(|idx| table.get(idx))
                        .copied()
                        .unwrap_or(f64::NAN);
                    stack.push(val);
                }
                PairInstr::LookupGenes { table, stride } => {
                    let val = if let Some((gi, gj)) = genes_i64 {
                        let iu = gi as usize;
                        let ju = gj as usize;
                        if iu < *stride && ju < *stride {
                            table[iu * stride + ju]
                        } else {
                            f64::NAN
                        }
                    } else {
                        f64::NAN
                    };
                    stack.push(val);
                }
                PairInstr::MulLookupPosGenes {
                    pos_table,
                    pos_stride,
                    gene_table,
                    gene_stride,
                } => {
                    let val = if let Some((gi, gj)) = genes_i64 {
                        let pv = i
                            .checked_mul(*pos_stride)
                            .and_then(|base| base.checked_add(j))
                            .and_then(|idx| pos_table.get(idx))
                            .copied()
                            .unwrap_or(f64::NAN);
                        let iu = gi as usize;
                        let ju = gj as usize;
                        let gv = if iu < *gene_stride && ju < *gene_stride {
                            gene_table[iu * gene_stride + ju]
                        } else {
                            f64::NAN
                        };
                        pv * gv
                    } else {
                        f64::NAN
                    };
                    stack.push(val);
                }
                PairInstr::Math(mop) => mop.apply(stack),
                PairInstr::Select => {
                    let b = stack.pop();
                    let a = stack.pop();
                    let c = stack.pop();
                    stack.push(if c == 0.0 { b } else { a });
                }
                PairInstr::JumpIfZero(target) => {
                    if stack.pop() == 0.0 {
                        pc = *target;
                        continue;
                    }
                }
                PairInstr::Jump(target) => {
                    pc = *target;
                    continue;
                }
            }
            pc += 1;
        }
        stack.pop()
    }

    #[inline]
    pub fn eval_sum_i64(&self, ind: &[i64]) -> f64 {
        if ind.len() < 2 {
            return 0.0;
        }
        if self.can_vectorize {
            let mut i_buf = [0usize; VEC_CHUNK];
            let mut j_buf = [0usize; VEC_CHUNK];
            let mut gi_f = [0.0f64; VEC_CHUNK];
            let mut gj_f = [0.0f64; VEC_CHUNK];
            let mut gi_i = [0i64; VEC_CHUNK];
            let mut gj_i = [0i64; VEC_CHUNK];
            let mut sbuf = [[0.0f64; VEC_CHUNK]; VEC_STACK_CAP];
            let mut count = 0usize;
            let mut total = 0.0f64;
            for (i, &gi) in ind.iter().enumerate() {
                let gif = gi as f64;
                for (j, &gj) in ind.iter().enumerate().skip(i + 1) {
                    i_buf[count] = i;
                    j_buf[count] = j;
                    gi_f[count] = gif;
                    gj_f[count] = gj as f64;
                    gi_i[count] = gi;
                    gj_i[count] = gj;
                    count += 1;
                    if count == VEC_CHUNK {
                        total += self.exec_vec_chunk(
                            count,
                            &i_buf,
                            &j_buf,
                            &gi_f,
                            &gj_f,
                            Some((&gi_i, &gj_i)),
                            &mut sbuf,
                        );
                        count = 0;
                    }
                }
            }
            if count > 0 {
                total += self.exec_vec_chunk(
                    count,
                    &i_buf,
                    &j_buf,
                    &gi_f,
                    &gj_f,
                    Some((&gi_i, &gj_i)),
                    &mut sbuf,
                );
            }
            return total;
        }
        let mut stack = EvalStack::new();
        let mut total = 0.0f64;
        for (i, &gi) in ind.iter().enumerate() {
            let gif = gi as f64;
            for (j, &gj) in ind.iter().enumerate().skip(i + 1) {
                total += self.eval_with_stack(&mut stack, i, j, gif, gj as f64, Some((gi, gj)));
            }
        }
        total
    }

    #[inline]
    pub fn eval_sum_f64(&self, ind: &[f64]) -> f64 {
        if ind.len() < 2 {
            return 0.0;
        }
        if self.can_vectorize {
            let mut i_buf = [0usize; VEC_CHUNK];
            let mut j_buf = [0usize; VEC_CHUNK];
            let mut gi_f = [0.0f64; VEC_CHUNK];
            let mut gj_f = [0.0f64; VEC_CHUNK];
            let mut sbuf = [[0.0f64; VEC_CHUNK]; VEC_STACK_CAP];
            let mut count = 0usize;
            let mut total = 0.0f64;
            for (i, &gi) in ind.iter().enumerate() {
                for (j, &gj) in ind.iter().enumerate().skip(i + 1) {
                    i_buf[count] = i;
                    j_buf[count] = j;
                    gi_f[count] = gi;
                    gj_f[count] = gj;
                    count += 1;
                    if count == VEC_CHUNK {
                        total += self
                            .exec_vec_chunk(count, &i_buf, &j_buf, &gi_f, &gj_f, None, &mut sbuf);
                        count = 0;
                    }
                }
            }
            if count > 0 {
                total += self.exec_vec_chunk(count, &i_buf, &j_buf, &gi_f, &gj_f, None, &mut sbuf);
            }
            return total;
        }
        let mut stack = EvalStack::new();
        let mut total = 0.0f64;
        for (i, &gi) in ind.iter().enumerate() {
            for (j, &gj) in ind.iter().enumerate().skip(i + 1) {
                total += self.eval_with_stack(&mut stack, i, j, gi, gj, None);
            }
        }
        total
    }
}
