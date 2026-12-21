use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

#[derive(Clone, Debug)]
pub enum PairExpr {
    Const(f64),
    IdxI,
    IdxJ,
    GeneI,
    GeneJ,
    LookupPos { table: Vec<f64>, stride: usize },
    LookupGenes { table: Vec<f64>, stride: usize },
    Neg(Box<PairExpr>),
    Abs(Box<PairExpr>),
    Sin(Box<PairExpr>),
    Cos(Box<PairExpr>),
    Exp(Box<PairExpr>),
    Sqrt(Box<PairExpr>),
    Log(Box<PairExpr>),
    Add(Box<PairExpr>, Box<PairExpr>),
    Sub(Box<PairExpr>, Box<PairExpr>),
    Mul(Box<PairExpr>, Box<PairExpr>),
    Div(Box<PairExpr>, Box<PairExpr>),
    Pow(Box<PairExpr>, Box<PairExpr>),
    Min(Box<PairExpr>, Box<PairExpr>),
    Max(Box<PairExpr>, Box<PairExpr>),
    Lt(Box<PairExpr>, Box<PairExpr>),
    Le(Box<PairExpr>, Box<PairExpr>),
    Gt(Box<PairExpr>, Box<PairExpr>),
    Ge(Box<PairExpr>, Box<PairExpr>),
    Eq(Box<PairExpr>, Box<PairExpr>),
    Ne(Box<PairExpr>, Box<PairExpr>),
    Where(Box<PairExpr>, Box<PairExpr>, Box<PairExpr>),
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
pub enum Expr {
    Const(f64),
    Gene(usize),
    Reduction(usize),
    Neg(Box<Expr>),
    Abs(Box<Expr>),
    Sin(Box<Expr>),
    Cos(Box<Expr>),
    Exp(Box<Expr>),
    Sqrt(Box<Expr>),
    Log(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Pow(Box<Expr>, Box<Expr>),
    Min(Box<Expr>, Box<Expr>),
    Max(Box<Expr>, Box<Expr>),
    Lt(Box<Expr>, Box<Expr>),
    Le(Box<Expr>, Box<Expr>),
    Gt(Box<Expr>, Box<Expr>),
    Ge(Box<Expr>, Box<Expr>),
    Eq(Box<Expr>, Box<Expr>),
    Ne(Box<Expr>, Box<Expr>),
    Where(Box<Expr>, Box<Expr>, Box<Expr>),
    PairwiseSum(Box<PairExpr>),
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

impl PairExpr {
    pub fn from_py(obj: &Bound<'_, PyAny>, slots: &[Vec<i64>]) -> PyResult<Self> {
        let t = obj.cast::<PyTuple>()?;
        if t.is_empty() {
            return Err(PyValueError::new_err("Empty PairExpr tuple"));
        }
        let op: String = t.get_item(0)?.extract()?;
        match op.as_str() {
            "const" => {
                check_len(t, 2, &op)?;
                Ok(Self::Const(t.get_item(1)?.extract()?))
            }
            "idx_i" => {
                check_len(t, 1, &op)?;
                Ok(Self::IdxI)
            }
            "idx_j" => {
                check_len(t, 1, &op)?;
                Ok(Self::IdxJ)
            }
            "gene_i" => {
                check_len(t, 1, &op)?;
                Ok(Self::GeneI)
            }
            "gene_j" => {
                check_len(t, 1, &op)?;
                Ok(Self::GeneJ)
            }
            "lookup_pos" | "lookup_genes" => {
                check_len(t, 2, &op)?;
                let matrix: Vec<Vec<f64>> = t.get_item(1)?.extract()?;
                let check_slots = op == "lookup_genes";
                let (table, stride) = flatten_square_matrix(matrix, slots, check_slots, &op)?;
                Ok(if check_slots {
                    Self::LookupGenes { table, stride }
                } else {
                    Self::LookupPos { table, stride }
                })
            }
            "neg" | "abs" | "sin" | "cos" | "exp" | "sqrt" | "log" => {
                check_len(t, 2, &op)?;
                let a = Box::new(Self::from_py(&t.get_item(1)?, slots)?);
                Ok(match op.as_str() {
                    "neg" => Self::Neg(a),
                    "abs" => Self::Abs(a),
                    "sin" => Self::Sin(a),
                    "cos" => Self::Cos(a),
                    "exp" => Self::Exp(a),
                    "sqrt" => Self::Sqrt(a),
                    _ => Self::Log(a),
                })
            }
            "add" | "sub" | "mul" | "div" | "pow" | "min" | "max" | "lt" | "le" | "gt" | "ge"
            | "eq" | "ne" => {
                check_len(t, 3, &op)?;
                let a = Box::new(Self::from_py(&t.get_item(1)?, slots)?);
                let b = Box::new(Self::from_py(&t.get_item(2)?, slots)?);
                Ok(match op.as_str() {
                    "add" => Self::Add(a, b),
                    "sub" => Self::Sub(a, b),
                    "mul" => Self::Mul(a, b),
                    "div" => Self::Div(a, b),
                    "pow" => Self::Pow(a, b),
                    "min" => Self::Min(a, b),
                    "max" => Self::Max(a, b),
                    "lt" => Self::Lt(a, b),
                    "le" => Self::Le(a, b),
                    "gt" => Self::Gt(a, b),
                    "ge" => Self::Ge(a, b),
                    "eq" => Self::Eq(a, b),
                    _ => Self::Ne(a, b),
                })
            }
            "where" => {
                check_len(t, 4, &op)?;
                let c = Box::new(Self::from_py(&t.get_item(1)?, slots)?);
                let a = Box::new(Self::from_py(&t.get_item(2)?, slots)?);
                let b = Box::new(Self::from_py(&t.get_item(3)?, slots)?);
                Ok(Self::Where(c, a, b))
            }
            _ => Err(PyValueError::new_err(format!(
                "Unknown PairExpr op: {op:?}"
            ))),
        }
    }

    #[inline]
    pub fn eval(&self, i: usize, j: usize, gi: i64, gj: i64) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::IdxI => i as f64,
            Self::IdxJ => j as f64,
            Self::GeneI => gi as f64,
            Self::GeneJ => gj as f64,
            Self::LookupPos { table, stride } => unsafe { *table.get_unchecked(i * stride + j) },
            Self::LookupGenes { table, stride } => unsafe {
                *table.get_unchecked((gi as usize) * stride + (gj as usize))
            },
            Self::Neg(a) => -a.eval(i, j, gi, gj),
            Self::Abs(a) => a.eval(i, j, gi, gj).abs(),
            Self::Sin(a) => a.eval(i, j, gi, gj).sin(),
            Self::Cos(a) => a.eval(i, j, gi, gj).cos(),
            Self::Exp(a) => a.eval(i, j, gi, gj).exp(),
            Self::Sqrt(a) => a.eval(i, j, gi, gj).max(0.0).sqrt(),
            Self::Log(a) => {
                let v = a.eval(i, j, gi, gj);
                if v > 0.0 {
                    v.ln()
                } else {
                    0.0
                }
            }
            Self::Add(a, b) => a.eval(i, j, gi, gj) + b.eval(i, j, gi, gj),
            Self::Sub(a, b) => a.eval(i, j, gi, gj) - b.eval(i, j, gi, gj),
            Self::Mul(a, b) => a.eval(i, j, gi, gj) * b.eval(i, j, gi, gj),
            Self::Div(a, b) => {
                let d = b.eval(i, j, gi, gj);
                if d == 0.0 {
                    0.0
                } else {
                    a.eval(i, j, gi, gj) / d
                }
            }
            Self::Pow(a, b) => a.eval(i, j, gi, gj).powf(b.eval(i, j, gi, gj)),
            Self::Min(a, b) => a.eval(i, j, gi, gj).min(b.eval(i, j, gi, gj)),
            Self::Max(a, b) => a.eval(i, j, gi, gj).max(b.eval(i, j, gi, gj)),
            Self::Lt(a, b) => f64::from(a.eval(i, j, gi, gj) < b.eval(i, j, gi, gj)),
            Self::Le(a, b) => f64::from(a.eval(i, j, gi, gj) <= b.eval(i, j, gi, gj)),
            Self::Gt(a, b) => f64::from(a.eval(i, j, gi, gj) > b.eval(i, j, gi, gj)),
            Self::Ge(a, b) => f64::from(a.eval(i, j, gi, gj) >= b.eval(i, j, gi, gj)),
            Self::Eq(a, b) => f64::from(a.eval(i, j, gi, gj) == b.eval(i, j, gi, gj)),
            Self::Ne(a, b) => f64::from(a.eval(i, j, gi, gj) != b.eval(i, j, gi, gj)),
            Self::Where(c, a, b) => {
                if c.eval(i, j, gi, gj) != 0.0 {
                    a.eval(i, j, gi, gj)
                } else {
                    b.eval(i, j, gi, gj)
                }
            }
        }
    }

    #[inline]
    pub fn eval_f64(&self, i: usize, j: usize, gi: f64, gj: f64) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::IdxI => i as f64,
            Self::IdxJ => j as f64,
            Self::GeneI => gi,
            Self::GeneJ => gj,
            Self::LookupPos { table, stride } => unsafe { *table.get_unchecked(i * stride + j) },
            Self::LookupGenes { .. } => 0.0,
            Self::Neg(a) => -a.eval_f64(i, j, gi, gj),
            Self::Abs(a) => a.eval_f64(i, j, gi, gj).abs(),
            Self::Sin(a) => a.eval_f64(i, j, gi, gj).sin(),
            Self::Cos(a) => a.eval_f64(i, j, gi, gj).cos(),
            Self::Exp(a) => a.eval_f64(i, j, gi, gj).exp(),
            Self::Sqrt(a) => a.eval_f64(i, j, gi, gj).max(0.0).sqrt(),
            Self::Log(a) => {
                let v = a.eval_f64(i, j, gi, gj);
                if v > 0.0 {
                    v.ln()
                } else {
                    0.0
                }
            }
            Self::Add(a, b) => a.eval_f64(i, j, gi, gj) + b.eval_f64(i, j, gi, gj),
            Self::Sub(a, b) => a.eval_f64(i, j, gi, gj) - b.eval_f64(i, j, gi, gj),
            Self::Mul(a, b) => a.eval_f64(i, j, gi, gj) * b.eval_f64(i, j, gi, gj),
            Self::Div(a, b) => {
                let d = b.eval_f64(i, j, gi, gj);
                if d == 0.0 {
                    0.0
                } else {
                    a.eval_f64(i, j, gi, gj) / d
                }
            }
            Self::Pow(a, b) => a.eval_f64(i, j, gi, gj).powf(b.eval_f64(i, j, gi, gj)),
            Self::Min(a, b) => a.eval_f64(i, j, gi, gj).min(b.eval_f64(i, j, gi, gj)),
            Self::Max(a, b) => a.eval_f64(i, j, gi, gj).max(b.eval_f64(i, j, gi, gj)),
            Self::Lt(a, b) => f64::from(a.eval_f64(i, j, gi, gj) < b.eval_f64(i, j, gi, gj)),
            Self::Le(a, b) => f64::from(a.eval_f64(i, j, gi, gj) <= b.eval_f64(i, j, gi, gj)),
            Self::Gt(a, b) => f64::from(a.eval_f64(i, j, gi, gj) > b.eval_f64(i, j, gi, gj)),
            Self::Ge(a, b) => f64::from(a.eval_f64(i, j, gi, gj) >= b.eval_f64(i, j, gi, gj)),
            Self::Eq(a, b) => f64::from(a.eval_f64(i, j, gi, gj) == b.eval_f64(i, j, gi, gj)),
            Self::Ne(a, b) => f64::from(a.eval_f64(i, j, gi, gj) != b.eval_f64(i, j, gi, gj)),
            Self::Where(c, a, b) => {
                if c.eval_f64(i, j, gi, gj) != 0.0 {
                    a.eval_f64(i, j, gi, gj)
                } else {
                    b.eval_f64(i, j, gi, gj)
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompiledExpr {
    reductions: Vec<Reduction>,
    root: Expr,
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
        let mut reductions = Vec::new();
        let root = Expr::from_py(obj, slots, &mut reductions)?;
        Ok(Self { reductions, root })
    }

    pub fn from_py_real(obj: &Bound<'_, PyAny>, n_genes: usize) -> PyResult<Self> {
        let empty_slots = vec![vec![]; n_genes];
        let mut reductions = Vec::new();
        let root = Expr::from_py(obj, &empty_slots, &mut reductions)?;
        for r in &reductions {
            if matches!(r, Reduction::SumLookup(_) | Reduction::TourLookup { .. }) {
                return Err(PyValueError::new_err(
                    "sum_lookup and tour_lookup are only supported on integer GA",
                ));
            }
        }
        Ok(Self { reductions, root })
    }

    #[inline]
    pub fn eval(&self, ind: &[i64]) -> f64 {
        if self.reductions.is_empty() {
            return self.root.eval(ind, &[]);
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
                    s0 += unsafe { *t0.get_unchecked(idx) };
                    s1 += unsafe { *t1.get_unchecked(idx) };
                }
                regs[0] = s0;
                regs[1] = s1;
            }
            [Reduction::DotNz(w0), Reduction::DotNz(w1)] => {
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                for (j, &g) in ind.iter().enumerate() {
                    if g != 0 {
                        s0 += w0[j];
                        s1 += w1[j];
                    }
                }
                regs[0] = s0;
                regs[1] = s1;
            }
            _ => {
                let n = ind.len();
                for (j, &g) in ind.iter().enumerate() {
                    let gf = g as f64;
                    let gu = g as usize;
                    let g_next = ind[(j + 1) % n] as usize;
                    for (r, reg) in self.reductions.iter().zip(regs.iter_mut()) {
                        match r {
                            Reduction::Sum => *reg += gf,
                            Reduction::Dot(w) => *reg += gf * w[j],
                            Reduction::DotNz(w) => {
                                if g != 0 {
                                    *reg += w[j];
                                }
                            }
                            Reduction::SumLookup(t) => {
                                *reg += unsafe { *t.get_unchecked(gu) };
                            }
                            Reduction::TourLookup { table, stride } => {
                                *reg += unsafe { *table.get_unchecked(gu * stride + g_next) };
                            }
                        }
                    }
                }
            }
        }

        self.root.eval(ind, regs)
    }

    #[inline]
    pub fn eval_f64(&self, ind: &[f64]) -> f64 {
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
                    Reduction::Dot(w) => *reg += gf * w[j],
                    Reduction::DotNz(w) => {
                        if gf != 0.0 {
                            *reg += w[j];
                        }
                    }
                    Reduction::SumLookup(_) | Reduction::TourLookup { .. } => {}
                }
            }
        }
        self.root.eval_f64(ind, regs)
    }
}

impl Expr {
    fn from_py(
        obj: &Bound<'_, PyAny>,
        slots: &[Vec<i64>],
        reductions: &mut Vec<Reduction>,
    ) -> PyResult<Self> {
        let n_genes = slots.len();
        let t = obj.cast::<PyTuple>()?;
        if t.is_empty() {
            return Err(PyValueError::new_err("Empty Expr tuple"));
        }
        let op: String = t.get_item(0)?.extract()?;
        match op.as_str() {
            "const" => {
                check_len(t, 2, &op)?;
                Ok(Self::Const(t.get_item(1)?.extract()?))
            }
            "gene" => {
                check_len(t, 2, &op)?;
                let idx: usize = t.get_item(1)?.extract()?;
                if idx >= n_genes {
                    return Err(PyValueError::new_err(format!(
                        "Gene index {idx} out of bounds for {n_genes} genes"
                    )));
                }
                Ok(Self::Gene(idx))
            }
            "sum" => {
                check_len(t, 1, &op)?;
                let idx = CompiledExpr::intern_reduction(reductions, Reduction::Sum);
                Ok(Self::Reduction(idx))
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
                let idx = CompiledExpr::intern_reduction(reductions, red);
                Ok(Self::Reduction(idx))
            }
            "sum_lookup" => {
                check_len(t, 2, &op)?;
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
                let idx = CompiledExpr::intern_reduction(reductions, Reduction::SumLookup(table));
                Ok(Self::Reduction(idx))
            }
            "tour_lookup" => {
                check_len(t, 2, &op)?;
                let matrix: Vec<Vec<f64>> = t.get_item(1)?.extract()?;
                let (table, stride) = flatten_square_matrix(matrix, slots, true, &op)?;
                let idx = CompiledExpr::intern_reduction(
                    reductions,
                    Reduction::TourLookup { table, stride },
                );
                Ok(Self::Reduction(idx))
            }
            "neg" | "abs" | "sin" | "cos" | "exp" | "sqrt" | "log" => {
                check_len(t, 2, &op)?;
                let a = Box::new(Self::from_py(&t.get_item(1)?, slots, reductions)?);
                Ok(match op.as_str() {
                    "neg" => Self::Neg(a),
                    "abs" => Self::Abs(a),
                    "sin" => Self::Sin(a),
                    "cos" => Self::Cos(a),
                    "exp" => Self::Exp(a),
                    "sqrt" => Self::Sqrt(a),
                    _ => Self::Log(a),
                })
            }
            "add" | "sub" | "mul" | "div" | "pow" | "min" | "max" | "lt" | "le" | "gt" | "ge"
            | "eq" | "ne" => {
                check_len(t, 3, &op)?;
                let a = Box::new(Self::from_py(&t.get_item(1)?, slots, reductions)?);
                let b = Box::new(Self::from_py(&t.get_item(2)?, slots, reductions)?);
                Ok(match op.as_str() {
                    "add" => Self::Add(a, b),
                    "sub" => Self::Sub(a, b),
                    "mul" => Self::Mul(a, b),
                    "div" => Self::Div(a, b),
                    "pow" => Self::Pow(a, b),
                    "min" => Self::Min(a, b),
                    "max" => Self::Max(a, b),
                    "lt" => Self::Lt(a, b),
                    "le" => Self::Le(a, b),
                    "gt" => Self::Gt(a, b),
                    "ge" => Self::Ge(a, b),
                    "eq" => Self::Eq(a, b),
                    _ => Self::Ne(a, b),
                })
            }
            "where" => {
                check_len(t, 4, &op)?;
                let c = Box::new(Self::from_py(&t.get_item(1)?, slots, reductions)?);
                let a = Box::new(Self::from_py(&t.get_item(2)?, slots, reductions)?);
                let b = Box::new(Self::from_py(&t.get_item(3)?, slots, reductions)?);
                Ok(Self::Where(c, a, b))
            }
            "pairwise_sum" => {
                check_len(t, 2, &op)?;
                let p = Box::new(PairExpr::from_py(&t.get_item(1)?, slots)?);
                Ok(Self::PairwiseSum(p))
            }
            _ => Err(PyValueError::new_err(format!("Unknown Expr op: {op:?}"))),
        }
    }

    #[inline]
    fn eval(&self, ind: &[i64], regs: &[f64]) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::Gene(idx) => ind[*idx] as f64,
            Self::Reduction(idx) => regs[*idx],
            Self::Neg(a) => -a.eval(ind, regs),
            Self::Abs(a) => a.eval(ind, regs).abs(),
            Self::Sin(a) => a.eval(ind, regs).sin(),
            Self::Cos(a) => a.eval(ind, regs).cos(),
            Self::Exp(a) => a.eval(ind, regs).exp(),
            Self::Sqrt(a) => a.eval(ind, regs).max(0.0).sqrt(),
            Self::Log(a) => {
                let v = a.eval(ind, regs);
                if v > 0.0 {
                    v.ln()
                } else {
                    0.0
                }
            }
            Self::Add(a, b) => a.eval(ind, regs) + b.eval(ind, regs),
            Self::Sub(a, b) => a.eval(ind, regs) - b.eval(ind, regs),
            Self::Mul(a, b) => a.eval(ind, regs) * b.eval(ind, regs),
            Self::Div(a, b) => {
                let d = b.eval(ind, regs);
                if d == 0.0 {
                    0.0
                } else {
                    a.eval(ind, regs) / d
                }
            }
            Self::Pow(a, b) => a.eval(ind, regs).powf(b.eval(ind, regs)),
            Self::Min(a, b) => a.eval(ind, regs).min(b.eval(ind, regs)),
            Self::Max(a, b) => a.eval(ind, regs).max(b.eval(ind, regs)),
            Self::Lt(a, b) => f64::from(a.eval(ind, regs) < b.eval(ind, regs)),
            Self::Le(a, b) => f64::from(a.eval(ind, regs) <= b.eval(ind, regs)),
            Self::Gt(a, b) => f64::from(a.eval(ind, regs) > b.eval(ind, regs)),
            Self::Ge(a, b) => f64::from(a.eval(ind, regs) >= b.eval(ind, regs)),
            Self::Eq(a, b) => f64::from(a.eval(ind, regs) == b.eval(ind, regs)),
            Self::Ne(a, b) => f64::from(a.eval(ind, regs) != b.eval(ind, regs)),
            Self::Where(c, a, b) => {
                if c.eval(ind, regs) != 0.0 {
                    a.eval(ind, regs)
                } else {
                    b.eval(ind, regs)
                }
            }
            Self::PairwiseSum(p) => {
                let mut total = 0.0;
                for (i, &gi) in ind.iter().enumerate() {
                    for (j, &gj) in ind.iter().enumerate().skip(i + 1) {
                        total += p.eval(i, j, gi, gj);
                    }
                }
                total
            }
        }
    }

    #[inline]
    fn eval_f64(&self, ind: &[f64], regs: &[f64]) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::Gene(idx) => ind[*idx],
            Self::Reduction(idx) => regs[*idx],
            Self::Neg(a) => -a.eval_f64(ind, regs),
            Self::Abs(a) => a.eval_f64(ind, regs).abs(),
            Self::Sin(a) => a.eval_f64(ind, regs).sin(),
            Self::Cos(a) => a.eval_f64(ind, regs).cos(),
            Self::Exp(a) => a.eval_f64(ind, regs).exp(),
            Self::Sqrt(a) => a.eval_f64(ind, regs).max(0.0).sqrt(),
            Self::Log(a) => {
                let v = a.eval_f64(ind, regs);
                if v > 0.0 {
                    v.ln()
                } else {
                    0.0
                }
            }
            Self::Add(a, b) => a.eval_f64(ind, regs) + b.eval_f64(ind, regs),
            Self::Sub(a, b) => a.eval_f64(ind, regs) - b.eval_f64(ind, regs),
            Self::Mul(a, b) => a.eval_f64(ind, regs) * b.eval_f64(ind, regs),
            Self::Div(a, b) => {
                let d = b.eval_f64(ind, regs);
                if d == 0.0 {
                    0.0
                } else {
                    a.eval_f64(ind, regs) / d
                }
            }
            Self::Pow(a, b) => a.eval_f64(ind, regs).powf(b.eval_f64(ind, regs)),
            Self::Min(a, b) => a.eval_f64(ind, regs).min(b.eval_f64(ind, regs)),
            Self::Max(a, b) => a.eval_f64(ind, regs).max(b.eval_f64(ind, regs)),
            Self::Lt(a, b) => f64::from(a.eval_f64(ind, regs) < b.eval_f64(ind, regs)),
            Self::Le(a, b) => f64::from(a.eval_f64(ind, regs) <= b.eval_f64(ind, regs)),
            Self::Gt(a, b) => f64::from(a.eval_f64(ind, regs) > b.eval_f64(ind, regs)),
            Self::Ge(a, b) => f64::from(a.eval_f64(ind, regs) >= b.eval_f64(ind, regs)),
            Self::Eq(a, b) => f64::from(a.eval_f64(ind, regs) == b.eval_f64(ind, regs)),
            Self::Ne(a, b) => f64::from(a.eval_f64(ind, regs) != b.eval_f64(ind, regs)),
            Self::Where(c, a, b) => {
                if c.eval_f64(ind, regs) != 0.0 {
                    a.eval_f64(ind, regs)
                } else {
                    b.eval_f64(ind, regs)
                }
            }
            Self::PairwiseSum(p) => {
                let mut total = 0.0;
                for (i, &gi) in ind.iter().enumerate() {
                    for (j, &gj) in ind.iter().enumerate().skip(i + 1) {
                        total += p.eval_f64(i, j, gi, gj);
                    }
                }
                total
            }
        }
    }
}
