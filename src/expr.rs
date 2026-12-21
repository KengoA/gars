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
    Neg(Box<PairExpr>),
    Abs(Box<PairExpr>),
    Add(Box<PairExpr>, Box<PairExpr>),
    Sub(Box<PairExpr>, Box<PairExpr>),
    Mul(Box<PairExpr>, Box<PairExpr>),
    Div(Box<PairExpr>, Box<PairExpr>),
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

#[derive(Clone, Debug)]
pub enum Expr {
    Const(f64),
    Gene(usize),
    Sum,
    Dot(Vec<f64>),
    DotNz(Vec<f64>),
    SumLookup(Vec<f64>),
    Neg(Box<Expr>),
    Abs(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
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

impl PairExpr {
    pub fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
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
            "neg" | "abs" => {
                check_len(t, 2, &op)?;
                let a = Box::new(Self::from_py(&t.get_item(1)?)?);
                Ok(if op == "neg" {
                    Self::Neg(a)
                } else {
                    Self::Abs(a)
                })
            }
            "add" | "sub" | "mul" | "div" | "min" | "max" | "lt" | "le" | "gt" | "ge" | "eq"
            | "ne" => {
                check_len(t, 3, &op)?;
                let a = Box::new(Self::from_py(&t.get_item(1)?)?);
                let b = Box::new(Self::from_py(&t.get_item(2)?)?);
                Ok(match op.as_str() {
                    "add" => Self::Add(a, b),
                    "sub" => Self::Sub(a, b),
                    "mul" => Self::Mul(a, b),
                    "div" => Self::Div(a, b),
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
                let c = Box::new(Self::from_py(&t.get_item(1)?)?);
                let a = Box::new(Self::from_py(&t.get_item(2)?)?);
                let b = Box::new(Self::from_py(&t.get_item(3)?)?);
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
            Self::Neg(a) => -a.eval(i, j, gi, gj),
            Self::Abs(a) => a.eval(i, j, gi, gj).abs(),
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
}

impl Expr {
    pub fn from_py(obj: &Bound<'_, PyAny>, slots: &[Vec<i64>]) -> PyResult<Self> {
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
                Ok(Self::Sum)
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
                Ok(if op == "dot" {
                    Self::Dot(weights)
                } else {
                    Self::DotNz(weights)
                })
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
                Ok(Self::SumLookup(table))
            }
            "neg" | "abs" => {
                check_len(t, 2, &op)?;
                let a = Box::new(Self::from_py(&t.get_item(1)?, slots)?);
                Ok(if op == "neg" {
                    Self::Neg(a)
                } else {
                    Self::Abs(a)
                })
            }
            "add" | "sub" | "mul" | "div" | "min" | "max" | "lt" | "le" | "gt" | "ge" | "eq"
            | "ne" => {
                check_len(t, 3, &op)?;
                let a = Box::new(Self::from_py(&t.get_item(1)?, slots)?);
                let b = Box::new(Self::from_py(&t.get_item(2)?, slots)?);
                Ok(match op.as_str() {
                    "add" => Self::Add(a, b),
                    "sub" => Self::Sub(a, b),
                    "mul" => Self::Mul(a, b),
                    "div" => Self::Div(a, b),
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
            "pairwise_sum" => {
                check_len(t, 2, &op)?;
                let p = Box::new(PairExpr::from_py(&t.get_item(1)?)?);
                Ok(Self::PairwiseSum(p))
            }
            _ => Err(PyValueError::new_err(format!("Unknown Expr op: {op:?}"))),
        }
    }

    #[inline]
    pub fn eval(&self, ind: &[i64]) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::Gene(idx) => ind[*idx] as f64,
            Self::Sum => ind.iter().map(|&g| g as f64).sum(),
            Self::Dot(w) => ind.iter().zip(w).map(|(&g, &wi)| (g as f64) * wi).sum(),
            Self::DotNz(w) => ind
                .iter()
                .zip(w)
                .filter_map(|(&g, &wi)| if g != 0 { Some(wi) } else { None })
                .sum(),
            Self::SumLookup(table) => ind.iter().map(|&g| table[g as usize]).sum(),
            Self::Neg(a) => -a.eval(ind),
            Self::Abs(a) => a.eval(ind).abs(),
            Self::Add(a, b) => a.eval(ind) + b.eval(ind),
            Self::Sub(a, b) => a.eval(ind) - b.eval(ind),
            Self::Mul(a, b) => a.eval(ind) * b.eval(ind),
            Self::Div(a, b) => {
                let d = b.eval(ind);
                if d == 0.0 {
                    0.0
                } else {
                    a.eval(ind) / d
                }
            }
            Self::Min(a, b) => a.eval(ind).min(b.eval(ind)),
            Self::Max(a, b) => a.eval(ind).max(b.eval(ind)),
            Self::Lt(a, b) => f64::from(a.eval(ind) < b.eval(ind)),
            Self::Le(a, b) => f64::from(a.eval(ind) <= b.eval(ind)),
            Self::Gt(a, b) => f64::from(a.eval(ind) > b.eval(ind)),
            Self::Ge(a, b) => f64::from(a.eval(ind) >= b.eval(ind)),
            Self::Eq(a, b) => f64::from(a.eval(ind) == b.eval(ind)),
            Self::Ne(a, b) => f64::from(a.eval(ind) != b.eval(ind)),
            Self::Where(c, a, b) => {
                if c.eval(ind) != 0.0 {
                    a.eval(ind)
                } else {
                    b.eval(ind)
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
}
