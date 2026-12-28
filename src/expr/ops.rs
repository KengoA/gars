#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum MathOp {
    Neg,
    Abs,
    Square,
    Cube,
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
    pub(super) fn from_unary(op: &str) -> Option<Self> {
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
    pub(super) fn from_binary(op: &str) -> Option<Self> {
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
    pub(super) fn is_unary(self) -> bool {
        matches!(
            self,
            Self::Neg
                | Self::Abs
                | Self::Square
                | Self::Cube
                | Self::Sin
                | Self::Cos
                | Self::Exp
                | Self::Sqrt
                | Self::Log
        )
    }

    #[inline]
    pub(super) fn work_cost(self) -> usize {
        match self {
            Self::Sin | Self::Cos | Self::Exp | Self::Log | Self::Pow => 12,
            Self::Sqrt | Self::Div => 3,
            _ => 1,
        }
    }

    #[inline]
    pub(super) fn apply_vec_unary(self, top: &mut [f64]) {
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
            Self::Square => {
                for v in top {
                    *v *= *v;
                }
            }
            Self::Cube => {
                for v in top {
                    *v = *v * *v * *v;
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
                    *v = if *v < 0.0 { 0.0 } else { v.sqrt() };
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
    pub(super) fn apply_vec_binary(self, a: &mut [f64], b: &[f64]) {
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
    pub(super) fn apply_vec_rhs_const(self, top: &mut [f64], c: f64) {
        match self {
            Self::Add => {
                for x in top {
                    *x += c;
                }
            }
            Self::Sub => {
                for x in top {
                    *x -= c;
                }
            }
            Self::Mul => {
                for x in top {
                    *x *= c;
                }
            }
            Self::Div => {
                if c == 0.0 {
                    top.fill(0.0);
                } else {
                    for x in top {
                        *x /= c;
                    }
                }
            }
            Self::Pow => {
                for x in top {
                    *x = x.powf(c);
                }
            }
            Self::Min => {
                for x in top {
                    *x = x.min(c);
                }
            }
            Self::Max => {
                for x in top {
                    *x = x.max(c);
                }
            }
            Self::Lt => {
                for x in top {
                    *x = f64::from(*x < c);
                }
            }
            Self::Le => {
                for x in top {
                    *x = f64::from(*x <= c);
                }
            }
            Self::Gt => {
                for x in top {
                    *x = f64::from(*x > c);
                }
            }
            Self::Ge => {
                for x in top {
                    *x = f64::from(*x >= c);
                }
            }
            Self::Eq => {
                for x in top {
                    *x = f64::from(*x == c);
                }
            }
            Self::Ne => {
                for x in top {
                    *x = f64::from(*x != c);
                }
            }
            _ => {}
        }
    }

    #[inline]
    pub(super) fn apply_vec_lhs_const(self, c: f64, top: &mut [f64]) {
        match self {
            Self::Add => {
                for y in top {
                    *y += c;
                }
            }
            Self::Sub => {
                for y in top {
                    *y = c - *y;
                }
            }
            Self::Mul => {
                for y in top {
                    *y *= c;
                }
            }
            Self::Div => {
                for y in top {
                    *y = if *y == 0.0 { 0.0 } else { c / *y };
                }
            }
            Self::Pow => {
                for y in top {
                    *y = c.powf(*y);
                }
            }
            Self::Min => {
                for y in top {
                    *y = c.min(*y);
                }
            }
            Self::Max => {
                for y in top {
                    *y = c.max(*y);
                }
            }
            Self::Lt => {
                for y in top {
                    *y = f64::from(c < *y);
                }
            }
            Self::Le => {
                for y in top {
                    *y = f64::from(c <= *y);
                }
            }
            Self::Gt => {
                for y in top {
                    *y = f64::from(c > *y);
                }
            }
            Self::Ge => {
                for y in top {
                    *y = f64::from(c >= *y);
                }
            }
            Self::Eq => {
                for y in top {
                    *y = f64::from(c == *y);
                }
            }
            Self::Ne => {
                for y in top {
                    *y = f64::from(c != *y);
                }
            }
            _ => {}
        }
    }

    #[inline]
    pub(super) fn apply_rhs_const(self, a: f64, c: f64) -> f64 {
        match self {
            Self::Add => a + c,
            Self::Sub => a - c,
            Self::Mul => a * c,
            Self::Div => {
                if c == 0.0 {
                    0.0
                } else {
                    a / c
                }
            }
            Self::Pow => a.powf(c),
            Self::Min => a.min(c),
            Self::Max => a.max(c),
            Self::Lt => f64::from(a < c),
            Self::Le => f64::from(a <= c),
            Self::Gt => f64::from(a > c),
            Self::Ge => f64::from(a >= c),
            Self::Eq => f64::from(a == c),
            Self::Ne => f64::from(a != c),
            _ => a,
        }
    }

    #[inline]
    pub(super) fn apply_lhs_const(self, c: f64, b: f64) -> f64 {
        match self {
            Self::Add => c + b,
            Self::Sub => c - b,
            Self::Mul => c * b,
            Self::Div => {
                if b == 0.0 {
                    0.0
                } else {
                    c / b
                }
            }
            Self::Pow => c.powf(b),
            Self::Min => c.min(b),
            Self::Max => c.max(b),
            Self::Lt => f64::from(c < b),
            Self::Le => f64::from(c <= b),
            Self::Gt => f64::from(c > b),
            Self::Ge => f64::from(c >= b),
            Self::Eq => f64::from(c == b),
            Self::Ne => f64::from(c != b),
            _ => b,
        }
    }

    #[inline]
    pub(super) fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Lt | Self::Le | Self::Gt | Self::Ge | Self::Eq | Self::Ne
        )
    }

    #[inline]
    pub(super) fn apply(self, stack: &mut EvalStack) {
        match self {
            Self::Neg => {
                let a = stack.pop();
                stack.push(-a);
            }
            Self::Abs => {
                let a = stack.pop();
                stack.push(a.abs());
            }
            Self::Square => {
                let a = stack.pop();
                stack.push(a * a);
            }
            Self::Cube => {
                let a = stack.pop();
                stack.push(a * a * a);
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
                stack.push(if a < 0.0 { 0.0 } else { a.sqrt() });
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

pub(super) struct EvalStack {
    inline: [f64; INLINE_STACK_CAP],
    len: usize,
    spill: Vec<f64>,
}

impl EvalStack {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            inline: [0.0; INLINE_STACK_CAP],
            len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.len = 0;
        self.spill.clear();
    }

    #[inline]
    pub(super) fn push(&mut self, val: f64) {
        if self.len < INLINE_STACK_CAP {
            self.inline[self.len] = val;
            self.len += 1;
        } else {
            self.spill.push(val);
            self.len += 1;
        }
    }

    #[inline]
    pub(super) fn top(&self) -> f64 {
        let idx = self.len - 1;
        if idx < INLINE_STACK_CAP {
            self.inline[idx]
        } else {
            self.spill.last().copied().unwrap_or(0.0)
        }
    }

    #[inline]
    pub(super) fn pop(&mut self) -> f64 {
        self.len -= 1;
        if self.len < INLINE_STACK_CAP {
            self.inline[self.len]
        } else {
            self.spill.pop().unwrap_or(0.0)
        }
    }
}

pub(super) const VEC_CHUNK: usize = 64;
pub(super) const VEC_STACK_CAP: usize = 8;

#[derive(Clone, Debug)]
pub(super) enum PairInstr {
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
    Select,
    JumpIfZero(usize),
    Jump(usize),
}

#[derive(Clone, Debug)]
pub struct CompiledPairExpr {
    pub(super) code: Vec<PairInstr>,
    pub(super) can_vectorize: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Reduction {
    Sum,
    Dot(Vec<f64>),
    DotNz(Vec<f64>),
    SumLookup(Vec<f64>),
    TourLookup {
        table: Vec<f64>,
        stride: usize,
    },
    CountDistinct,
    CountDistinctLookup(Vec<i64>),
    GroupCountMax,
    GroupCountMaxLookup(Vec<i64>),
    GroupSumMax {
        dense_groups: Vec<i32>,
        weights: Vec<f64>,
        n_groups: usize,
    },
    BinLoadMax(Vec<f64>),
    QuadForm {
        matrix: Vec<f64>,
        n: usize,
        all_finite: bool,
    },
}

#[derive(Clone, Debug)]
pub(super) enum ExprInstr {
    Const(f64),
    Gene(usize),
    Reduction(usize),
    LoadTemp(usize),
    StoreTemp(usize),
    Math(MathOp),
    MathRhsConst(MathOp, f64),
    MathLhsConst(MathOp, f64),
    Select,
    JumpIfZero(usize),
    Jump(usize),
    PairwiseSum(CompiledPairExpr),
}
