use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

#[derive(Clone, Copy, Debug)]
enum MathOp {
    Neg,
    Abs,
    Sin,
    Cos,
    Exp,
    Sqrt,
    Log,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Min,
    Max,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl MathOp {
    #[inline]
    fn from_unary(op: &str) -> Option<Self> {
        match op {
            "neg" => Some(Self::Neg),
            "abs" => Some(Self::Abs),
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "exp" => Some(Self::Exp),
            "sqrt" => Some(Self::Sqrt),
            "log" => Some(Self::Log),
            _ => None,
        }
    }

    #[inline]
    fn from_binary(op: &str) -> Option<Self> {
        match op {
            "add" => Some(Self::Add),
            "sub" => Some(Self::Sub),
            "mul" => Some(Self::Mul),
            "div" => Some(Self::Div),
            "pow" => Some(Self::Pow),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "lt" => Some(Self::Lt),
            "le" => Some(Self::Le),
            "gt" => Some(Self::Gt),
            "ge" => Some(Self::Ge),
            "eq" => Some(Self::Eq),
            "ne" => Some(Self::Ne),
            _ => None,
        }
    }

    #[inline]
    fn is_unary(self) -> bool {
        matches!(
            self,
            Self::Neg | Self::Abs | Self::Sin | Self::Cos | Self::Exp | Self::Sqrt | Self::Log
        )
    }

    #[inline]
    fn apply_vec_unary(self, top: &mut [f64]) {
        match self {
            Self::Neg => {
                for v in top {
                    *v = -*v;
                }
            }
            Self::Abs => {
                for v in top {
                    *v = v.abs();
                }
            }
            Self::Sin => {
                for v in top {
                    *v = v.sin();
                }
            }
            Self::Cos => {
                for v in top {
                    *v = v.cos();
                }
            }
            Self::Exp => {
                for v in top {
                    *v = v.exp();
                }
            }
            Self::Sqrt => {
                for v in top {
                    *v = v.max(0.0).sqrt();
                }
            }
            Self::Log => {
                for v in top {
                    *v = v.ln();
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn apply_vec_binary(self, a: &mut [f64], b: &[f64]) {
        match self {
            Self::Add => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x += y;
                }
            }
            Self::Sub => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x -= y;
                }
            }
            Self::Mul => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x *= y;
                }
            }
            Self::Div => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x = if y == 0.0 { 0.0 } else { *x / y };
                }
            }
            Self::Pow => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x = x.powf(y);
                }
            }
            Self::Min => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x = x.min(y);
                }
            }
            Self::Max => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x = x.max(y);
                }
            }
            Self::Lt => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x = f64::from(*x < y);
                }
            }
            Self::Le => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x = f64::from(*x <= y);
                }
            }
            Self::Gt => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x = f64::from(*x > y);
                }
            }
            Self::Ge => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x = f64::from(*x >= y);
                }
            }
            Self::Eq => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x = f64::from(*x == y);
                }
            }
            Self::Ne => {
                for (x, &y) in a.iter_mut().zip(b) {
                    *x = f64::from(*x != y);
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn apply(self, stack: &mut EvalStack) {
        match self {
            Self::Neg => {
                let a = stack.pop();
                stack.push(-a);
            }
            Self::Abs => {
                let a = stack.pop();
                stack.push(a.abs());
            }
            Self::Sin => {
                let a = stack.pop();
                stack.push(a.sin());
            }
            Self::Cos => {
                let a = stack.pop();
                stack.push(a.cos());
            }
            Self::Exp => {
                let a = stack.pop();
                stack.push(a.exp());
            }
            Self::Sqrt => {
                let a = stack.pop();
                stack.push(a.max(0.0).sqrt());
            }
            Self::Log => {
                let a = stack.pop();
                stack.push(a.ln());
            }
            Self::Add => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(a + b);
            }
            Self::Sub => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(a - b);
            }
            Self::Mul => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(a * b);
            }
            Self::Div => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(if b == 0.0 { 0.0 } else { a / b });
            }
            Self::Pow => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(a.powf(b));
            }
            Self::Min => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(a.min(b));
            }
            Self::Max => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(a.max(b));
            }
            Self::Lt => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(f64::from(a < b));
            }
            Self::Le => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(f64::from(a <= b));
            }
            Self::Gt => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(f64::from(a > b));
            }
            Self::Ge => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(f64::from(a >= b));
            }
            Self::Eq => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(f64::from(a == b));
            }
            Self::Ne => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(f64::from(a != b));
            }
        }
    }
}

const INLINE_STACK_CAP: usize = 32;

struct EvalStack {
    inline: [f64; INLINE_STACK_CAP],
    len: usize,
    spill: Vec<f64>,
}

impl EvalStack {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [0.0; INLINE_STACK_CAP],
            len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
        self.spill.clear();
    }

    #[inline]
    fn push(&mut self, val: f64) {
        if self.len < INLINE_STACK_CAP {
            self.inline[self.len] = val;
            self.len += 1;
        } else {
            self.spill.push(val);
            self.len += 1;
        }
    }

    #[inline]
    fn pop(&mut self) -> f64 {
        self.len -= 1;
        if self.len < INLINE_STACK_CAP {
            self.inline[self.len]
        } else {
            self.spill.pop().unwrap_or(0.0)
        }
    }
}

const VEC_CHUNK: usize = 64;
const VEC_STACK_CAP: usize = 8;

#[derive(Clone, Debug)]
enum PairInstr {
    Const(f64),
    IdxI,
    IdxJ,
    GeneI,
    GeneJ,
    SubGenes,
    AbsSubGenes,
    EqGenes,
    NeGenes,
    SubIdxJI,
    SubIdxIJ,
    AbsSubIdx,
    LookupPos {
        table: Vec<f64>,
        stride: usize,
    },
    LookupGenes {
        table: Vec<f64>,
        stride: usize,
    },
    MulLookupPosGenes {
        pos_table: Vec<f64>,
        pos_stride: usize,
        gene_table: Vec<f64>,
        gene_stride: usize,
    },
    Math(MathOp),
    JumpIfZero(usize),
    Jump(usize),
}

#[derive(Clone, Debug)]
pub struct CompiledPairExpr {
    code: Vec<PairInstr>,
    can_vectorize: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Reduction {
    Sum,
    Dot(Vec<f64>),
    DotNz(Vec<f64>),
    SumLookup(Vec<f64>),
    TourLookup { table: Vec<f64>, stride: usize },
}

#[derive(Clone, Debug)]
enum ExprInstr {
    Const(f64),
    Gene(usize),
    Reduction(usize),
    Math(MathOp),
    JumpIfZero(usize),
    Jump(usize),
    PairwiseSum(CompiledPairExpr),
}

fn check_len(t: &Bound<'_, PyTuple>, expected: usize, op: &str) -> PyResult<()> {
    if t.len() != expected {
        return Err(PyValueError::new_err(format!(
            "Expr op {op:?} expected {expected} tuple elements, got {}",
            t.len()
        )));
    }
    Ok(())
}

fn flatten_square_matrix(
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
    fn from_py(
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
                            work.push(PairTask::WhereThen { a, b });
                            work.push(PairTask::Eval(c));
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
                PairInstr::JumpIfZero(t) | PairInstr::Jump(t) => {
                    if t <= n {
                        is_target[t] = true;
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::with_capacity(n);
        let mut old_to_new = vec![0usize; n + 1];
        let mut p = 0usize;
        while p < n {
            old_to_new[p] = out.len();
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
            match ins {
                PairInstr::JumpIfZero(t) | PairInstr::Jump(t) => {
                    *t = old_to_new[*t];
                }
                _ => {}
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
    fn eval_with_stack(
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

#[derive(Clone, Debug)]
pub struct CompiledExpr {
    reductions: Vec<Reduction>,
    code: Vec<ExprInstr>,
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

    pub fn from_py_real(obj: &Bound<'_, PyAny>, n_genes: usize) -> PyResult<Self> {
        let empty_slots = vec![vec![]; n_genes];
        Self::compile(obj, &empty_slots, false)
    }

    fn compile(
        root_obj: &Bound<'_, PyAny>,
        slots: &[Vec<i64>],
        allow_gene_lookup: bool,
    ) -> PyResult<Self> {
        let n_genes = slots.len();
        let mut reductions = Vec::new();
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
                            let idx = Self::intern_reduction(&mut reductions, Reduction::Sum);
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
                            let idx = Self::intern_reduction(&mut reductions, red);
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
                            for (j, slot) in slots.iter().enumerate() {
                                for &v in slot {
                                    if v < 0 || (v as usize) >= table.len() {
                                        return Err(PyValueError::new_err(format!(
                                            "sum_lookup index {v} in slot {j} out of bounds for table length {}",
                                            table.len()
                                        )));
                                    }
                                }
                            }
                            let idx = Self::intern_reduction(
                                &mut reductions,
                                Reduction::SumLookup(table),
                            );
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
                                &mut reductions,
                                Reduction::TourLookup { table, stride },
                            );
                            code.push(ExprInstr::Reduction(idx));
                        }
                        "where" => {
                            check_len(t, 4, &op)?;
                            let c = t.get_item(1)?;
                            let a = t.get_item(2)?;
                            let b = t.get_item(3)?;
                            work.push(ExprTask::WhereThen { a, b });
                            work.push(ExprTask::Eval(c));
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
        Ok(Self { reductions, code })
    }

    #[inline]
    pub fn eval(&self, ind: &[i64]) -> f64 {
        if self.reductions.is_empty() {
            return self.eval_vm_i64(ind, &[]);
        }
        let mut stack_regs = [0.0f64; 16];
        let mut heap_regs;
        let regs: &mut [f64] = if self.reductions.len() <= stack_regs.len() {
            &mut stack_regs[..self.reductions.len()]
        } else {
            heap_regs = vec![0.0f64; self.reductions.len()];
            &mut heap_regs
        };

        match self.reductions.as_slice() {
            [Reduction::SumLookup(t0), Reduction::SumLookup(t1)] => {
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                for &g in ind {
                    let idx = g as usize;
                    let (Some(&v0), Some(&v1)) = (t0.get(idx), t1.get(idx)) else {
                        return f64::NAN;
                    };
                    s0 += v0;
                    s1 += v1;
                }
                regs[0] = s0;
                regs[1] = s1;
            }
            [Reduction::DotNz(w0), Reduction::DotNz(w1)] => {
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                for (j, &g) in ind.iter().enumerate() {
                    if g != 0 {
                        s0 += w0.get(j).copied().unwrap_or(0.0);
                        s1 += w1.get(j).copied().unwrap_or(0.0);
                    }
                }
                regs[0] = s0;
                regs[1] = s1;
            }
            _ => {
                let n = ind.len();
                if n > 0 {
                    for (j, &g) in ind.iter().enumerate() {
                        let gf = g as f64;
                        let gu = g as usize;
                        let g_next = ind[(j + 1) % n] as usize;
                        for (r, reg) in self.reductions.iter().zip(regs.iter_mut()) {
                            match r {
                                Reduction::Sum => *reg += gf,
                                Reduction::Dot(w) => *reg += gf * w.get(j).copied().unwrap_or(0.0),
                                Reduction::DotNz(w) => {
                                    if g != 0 {
                                        *reg += w.get(j).copied().unwrap_or(0.0);
                                    }
                                }
                                Reduction::SumLookup(t) => {
                                    let Some(&v) = t.get(gu) else {
                                        return f64::NAN;
                                    };
                                    *reg += v;
                                }
                                Reduction::TourLookup { table, stride } => {
                                    if gu < *stride && g_next < *stride {
                                        *reg += table[gu * stride + g_next];
                                    } else {
                                        return f64::NAN;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        self.eval_vm_i64(ind, regs)
    }

    #[inline]
    pub fn eval_f64(&self, ind: &[f64]) -> f64 {
        if self.reductions.is_empty() {
            return self.eval_vm_f64(ind, &[]);
        }
        let mut stack_regs = [0.0f64; 16];
        let mut heap_regs;
        let regs: &mut [f64] = if self.reductions.len() <= stack_regs.len() {
            &mut stack_regs[..self.reductions.len()]
        } else {
            heap_regs = vec![0.0f64; self.reductions.len()];
            &mut heap_regs
        };
        for (j, &gf) in ind.iter().enumerate() {
            for (r, reg) in self.reductions.iter().zip(regs.iter_mut()) {
                match r {
                    Reduction::Sum => *reg += gf,
                    Reduction::Dot(w) => *reg += gf * w.get(j).copied().unwrap_or(0.0),
                    Reduction::DotNz(w) => {
                        if gf != 0.0 {
                            *reg += w.get(j).copied().unwrap_or(0.0);
                        }
                    }
                    Reduction::SumLookup(_) | Reduction::TourLookup { .. } => {}
                }
            }
        }
        self.eval_vm_f64(ind, regs)
    }

    #[inline]
    fn eval_vm_i64(&self, ind: &[i64], regs: &[f64]) -> f64 {
        let mut stack = EvalStack::new();
        let mut pc = 0usize;
        while pc < self.code.len() {
            match &self.code[pc] {
                ExprInstr::Const(v) => stack.push(*v),
                ExprInstr::Gene(idx) => {
                    stack.push(ind.get(*idx).map(|&g| g as f64).unwrap_or(f64::NAN))
                }
                ExprInstr::Reduction(idx) => {
                    stack.push(regs.get(*idx).copied().unwrap_or(f64::NAN))
                }
                ExprInstr::Math(mop) => mop.apply(&mut stack),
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
    fn eval_vm_f64(&self, ind: &[f64], regs: &[f64]) -> f64 {
        let mut stack = EvalStack::new();
        let mut pc = 0usize;
        while pc < self.code.len() {
            match &self.code[pc] {
                ExprInstr::Const(v) => stack.push(*v),
                ExprInstr::Gene(idx) => stack.push(ind.get(*idx).copied().unwrap_or(f64::NAN)),
                ExprInstr::Reduction(idx) => {
                    stack.push(regs.get(*idx).copied().unwrap_or(f64::NAN))
                }
                ExprInstr::Math(mop) => mop.apply(&mut stack),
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
