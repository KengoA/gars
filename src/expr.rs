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

#[derive(Clone, Debug)]
enum PairInstr {
    Const(f64),
    IdxI,
    IdxJ,
    GeneI,
    GeneJ,
    LookupPos { table: Vec<f64>, stride: usize },
    LookupGenes { table: Vec<f64>, stride: usize },
    Math(MathOp),
    JumpIfZero(usize),
    Jump(usize),
}

#[derive(Clone, Debug)]
pub struct CompiledPairExpr {
    code: Vec<PairInstr>,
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
        Ok(Self { code })
    }

    #[inline]
    pub fn eval(&self, i: usize, j: usize, gi: i64, gj: i64) -> f64 {
        let mut stack = EvalStack::new();
        let mut pc = 0usize;
        while pc < self.code.len() {
            match &self.code[pc] {
                PairInstr::Const(v) => stack.push(*v),
                PairInstr::IdxI => stack.push(i as f64),
                PairInstr::IdxJ => stack.push(j as f64),
                PairInstr::GeneI => stack.push(gi as f64),
                PairInstr::GeneJ => stack.push(gj as f64),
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
                    let iu = gi as usize;
                    let ju = gj as usize;
                    let val = if iu < *stride && ju < *stride {
                        table[iu * stride + ju]
                    } else {
                        f64::NAN
                    };
                    stack.push(val);
                }
                PairInstr::Math(mop) => mop.apply(&mut stack),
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
    pub fn eval_f64(&self, i: usize, j: usize, gi: f64, gj: f64) -> f64 {
        let mut stack = EvalStack::new();
        let mut pc = 0usize;
        while pc < self.code.len() {
            match &self.code[pc] {
                PairInstr::Const(v) => stack.push(*v),
                PairInstr::IdxI => stack.push(i as f64),
                PairInstr::IdxJ => stack.push(j as f64),
                PairInstr::GeneI => stack.push(gi),
                PairInstr::GeneJ => stack.push(gj),
                PairInstr::LookupPos { table, stride } => {
                    let val = i
                        .checked_mul(*stride)
                        .and_then(|base| base.checked_add(j))
                        .and_then(|idx| table.get(idx))
                        .copied()
                        .unwrap_or(f64::NAN);
                    stack.push(val);
                }
                PairInstr::LookupGenes { .. } => stack.push(f64::NAN),
                PairInstr::Math(mop) => mop.apply(&mut stack),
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
                    let mut total = 0.0;
                    for (i, &gi) in ind.iter().enumerate() {
                        for (j, &gj) in ind.iter().enumerate().skip(i + 1) {
                            total += p.eval(i, j, gi, gj);
                        }
                    }
                    stack.push(total);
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
                    let mut total = 0.0;
                    for (i, &gi) in ind.iter().enumerate() {
                        for (j, &gj) in ind.iter().enumerate().skip(i + 1) {
                            total += p.eval_f64(i, j, gi, gj);
                        }
                    }
                    stack.push(total);
                }
            }
            pc += 1;
        }
        stack.pop()
    }
}
