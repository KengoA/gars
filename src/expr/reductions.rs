use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::ops::{Reduction, VEC_CHUNK};

pub(super) fn fill_reductions_f64_chunk(
    reductions: &[Reduction],
    pop_chunk: &[f64],
    n_genes: usize,
    len: usize,
    regs: &mut [[f64; VEC_CHUNK]],
) {
    match reductions {
        [Reduction::DotNz(w0), Reduction::DotNz(w1)] => {
            let (r0, rest) = regs.split_at_mut(1);
            let dst0 = &mut r0[0][..len];
            let dst1 = &mut rest[0][..len];
            for (k, ind) in pop_chunk.chunks_exact(n_genes).take(len).enumerate() {
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                for ((&gf, &a0), &a1) in ind.iter().zip(w0.iter()).zip(w1.iter()) {
                    let m = if gf != 0.0 { 1.0 } else { 0.0 };
                    s0 += m * a0;
                    s1 += m * a1;
                }
                dst0[k] = s0;
                dst1[k] = s1;
            }
        }
        [Reduction::DotNz(w0), Reduction::DotNz(w1), Reduction::DotNz(w2), Reduction::DotNz(w3)] => {
            for (k, ind) in pop_chunk.chunks_exact(n_genes).take(len).enumerate() {
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                let mut s2 = 0.0;
                let mut s3 = 0.0;
                for ((((&gf, &a0), &a1), &a2), &a3) in ind
                    .iter()
                    .zip(w0.iter())
                    .zip(w1.iter())
                    .zip(w2.iter())
                    .zip(w3.iter())
                {
                    let m = if gf != 0.0 { 1.0 } else { 0.0 };
                    s0 += m * a0;
                    s1 += m * a1;
                    s2 += m * a2;
                    s3 += m * a3;
                }
                regs[0][k] = s0;
                regs[1][k] = s1;
                regs[2][k] = s2;
                regs[3][k] = s3;
            }
        }
        _ => {
            for (r, reg) in reductions.iter().zip(regs.iter_mut()) {
                let dst = &mut reg[..len];
                match r {
                    Reduction::Sum => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = ind.iter().copied().sum();
                        }
                    }
                    Reduction::Dot(w) => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = ind.iter().zip(w.iter()).map(|(&gf, &wj)| gf * wj).sum();
                        }
                    }
                    Reduction::DotNz(w) => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            let mut acc = 0.0;
                            for (&gf, &wj) in ind.iter().zip(w.iter()) {
                                let m = if gf != 0.0 { 1.0 } else { 0.0 };
                                acc += m * wj;
                            }
                            *d = acc;
                        }
                    }
                    Reduction::CountDistinct => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = eval_count_distinct_f64(ind);
                        }
                    }
                    Reduction::GroupSumMax {
                        dense_groups,
                        weights,
                        n_groups,
                    } => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = eval_group_sum_max_f64(ind, dense_groups, weights, *n_groups);
                        }
                    }
                    Reduction::QuadForm {
                        matrix,
                        n,
                        all_finite,
                    } => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = eval_quad_form_f64(ind, matrix, *n, *all_finite);
                        }
                    }
                    Reduction::SumLookup(_)
                    | Reduction::TourLookup { .. }
                    | Reduction::CountDistinctLookup(_)
                    | Reduction::GroupCountMax
                    | Reduction::GroupCountMaxLookup(_)
                    | Reduction::BinLoadMax(_) => {
                        dst.fill(0.0);
                    }
                }
            }
        }
    }
}

#[inline]
fn eval_count_distinct_f64(ind: &[f64]) -> f64 {
    if ind.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    if ind.len() <= 32 {
        let mut seen = [0u64; 32];
        let mut len = 0usize;
        for &v in ind {
            let bits = (v + 0.0).to_bits();
            if !seen[..len].contains(&bits) {
                seen[len] = bits;
                len += 1;
            }
        }
        return len as f64;
    }
    let mut buf: Vec<u64> = ind.iter().map(|&v| (v + 0.0).to_bits()).collect();
    buf.sort_unstable();
    buf.dedup();
    buf.len() as f64
}

#[inline]
fn eval_count_distinct_i64(ind: &[i64]) -> f64 {
    if ind.len() <= 32 {
        let mut seen = [0i64; 32];
        let mut len = 0usize;
        for &g in ind {
            if !seen[..len].contains(&g) {
                seen[len] = g;
                len += 1;
            }
        }
        return len as f64;
    }
    let mut buf = ind.to_vec();
    buf.sort_unstable();
    buf.dedup();
    buf.len() as f64
}

#[inline]
fn eval_count_distinct_lookup_i64(ind: &[i64], table: &[i64]) -> Option<f64> {
    if ind.len() <= 32 {
        let mut seen = [0i64; 32];
        let mut len = 0usize;
        for &g in ind {
            let idx = usize::try_from(g).ok()?;
            let grp = *table.get(idx)?;
            if grp >= 0 && !seen[..len].contains(&grp) {
                seen[len] = grp;
                len += 1;
            }
        }
        return Some(len as f64);
    }
    let mut buf = Vec::with_capacity(ind.len());
    for &g in ind {
        let idx = usize::try_from(g).ok()?;
        let grp = *table.get(idx)?;
        if grp >= 0 {
            buf.push(grp);
        }
    }
    buf.sort_unstable();
    buf.dedup();
    Some(buf.len() as f64)
}

#[inline]
fn eval_group_count_max_i64(ind: &[i64], lookup: Option<&[i64]>) -> Option<f64> {
    if ind.len() <= 32 {
        let mut keys = [0i64; 32];
        let mut counts = [0u32; 32];
        let mut len = 0usize;
        let mut max_c = 0u32;
        for &g in ind {
            let grp = match lookup {
                Some(table) => {
                    let idx = usize::try_from(g).ok()?;
                    *table.get(idx)?
                }
                None => g,
            };
            if grp < 0 {
                continue;
            }
            if let Some(pos) = keys[..len].iter().position(|&k| k == grp) {
                counts[pos] += 1;
                if counts[pos] > max_c {
                    max_c = counts[pos];
                }
            } else {
                keys[len] = grp;
                counts[len] = 1;
                len += 1;
                if 1 > max_c {
                    max_c = 1;
                }
            }
        }
        return Some(max_c as f64);
    }
    let mut buf = Vec::with_capacity(ind.len());
    for &g in ind {
        let grp = match lookup {
            Some(table) => {
                let idx = usize::try_from(g).ok()?;
                *table.get(idx)?
            }
            None => g,
        };
        if grp >= 0 {
            buf.push(grp);
        }
    }
    if buf.is_empty() {
        return Some(0.0);
    }
    buf.sort_unstable();
    let mut max_c = 1usize;
    let mut cur_c = 1usize;
    for w in buf.windows(2) {
        if w[0] == w[1] {
            cur_c += 1;
            if cur_c > max_c {
                max_c = cur_c;
            }
        } else {
            cur_c = 1;
        }
    }
    Some(max_c as f64)
}

#[inline]
fn eval_group_sum_max_f64(
    ind: &[f64],
    dense_groups: &[i32],
    weights: &[f64],
    n_groups: usize,
) -> f64 {
    if n_groups == 0 {
        return 0.0;
    }
    let mut stack_sums = [0.0f64; 32];
    let mut heap_sums;
    let sums: &mut [f64] = if n_groups <= 32 {
        &mut stack_sums[..n_groups]
    } else {
        heap_sums = vec![0.0f64; n_groups];
        &mut heap_sums
    };
    for ((&v, &dg), &w) in ind.iter().zip(dense_groups.iter()).zip(weights.iter()) {
        if dg >= 0 {
            sums[dg as usize] += v * w;
        }
    }
    let mut best = f64::NEG_INFINITY;
    for &s in sums.iter() {
        if s.is_nan() {
            return f64::NAN;
        }
        if s > best {
            best = s;
        }
    }
    best
}

#[inline]
fn eval_group_sum_max_i64(
    ind: &[i64],
    dense_groups: &[i32],
    weights: &[f64],
    n_groups: usize,
) -> f64 {
    if n_groups == 0 {
        return 0.0;
    }
    let mut stack_sums = [0.0f64; 32];
    let mut heap_sums;
    let sums: &mut [f64] = if n_groups <= 32 {
        &mut stack_sums[..n_groups]
    } else {
        heap_sums = vec![0.0f64; n_groups];
        &mut heap_sums
    };
    for ((&g, &dg), &w) in ind.iter().zip(dense_groups.iter()).zip(weights.iter()) {
        if dg >= 0 {
            sums[dg as usize] += (g as f64) * w;
        }
    }
    let mut best = f64::NEG_INFINITY;
    for &s in sums.iter() {
        if s.is_nan() {
            return f64::NAN;
        }
        if s > best {
            best = s;
        }
    }
    best
}

#[inline]
fn eval_bin_load_max_i64(ind: &[i64], weights: &[f64]) -> f64 {
    if ind.len() <= 32 {
        let mut keys = [0i64; 32];
        let mut loads = [0.0f64; 32];
        let mut len = 0usize;
        for (&g, &w) in ind.iter().zip(weights.iter()) {
            if g < 0 {
                continue;
            }
            if let Some(pos) = keys[..len].iter().position(|&k| k == g) {
                loads[pos] += w;
            } else {
                keys[len] = g;
                loads[len] = w;
                len += 1;
            }
        }
        if len == 0 {
            return 0.0;
        }
        let mut best = f64::NEG_INFINITY;
        for &l in &loads[..len] {
            if l.is_nan() {
                return f64::NAN;
            }
            if l > best {
                best = l;
            }
        }
        return best;
    }
    let mut pairs: Vec<(i64, f64)> = ind
        .iter()
        .copied()
        .zip(weights.iter().copied())
        .filter(|&(b, _)| b >= 0)
        .collect();
    if pairs.is_empty() {
        return 0.0;
    }
    pairs.sort_unstable_by_key(|p| p.0);
    let mut cur_bin = pairs[0].0;
    let mut cur_sum = 0.0f64;
    let mut best = f64::NEG_INFINITY;
    for (b, w) in pairs {
        if b == cur_bin {
            cur_sum += w;
        } else {
            if cur_sum.is_nan() {
                return f64::NAN;
            }
            if cur_sum > best {
                best = cur_sum;
            }
            cur_bin = b;
            cur_sum = w;
        }
    }
    if cur_sum.is_nan() {
        return f64::NAN;
    }
    if cur_sum > best {
        best = cur_sum;
    }
    best
}

#[inline]
fn eval_quad_form_f64(ind: &[f64], matrix: &[f64], n: usize, all_finite: bool) -> f64 {
    let mut total = 0.0f64;
    for (i, &xi) in ind.iter().take(n).enumerate() {
        if all_finite && xi == 0.0 {
            continue;
        }
        let row = &matrix[i * n..(i + 1) * n];
        let mut inner = 0.0f64;
        for (&mij, &xj) in row.iter().zip(ind.iter()) {
            inner += mij * xj;
        }
        total += xi * inner;
    }
    total
}

#[inline]
fn eval_quad_form_i64(ind: &[i64], matrix: &[f64], n: usize, all_finite: bool) -> f64 {
    let mut total = 0.0f64;
    for (i, &gi) in ind.iter().take(n).enumerate() {
        if all_finite && gi == 0 {
            continue;
        }
        let xi = gi as f64;
        let row = &matrix[i * n..(i + 1) * n];
        let mut inner = 0.0f64;
        for (&mij, &gj) in row.iter().zip(ind.iter()) {
            inner += mij * (gj as f64);
        }
        total += xi * inner;
    }
    total
}

pub(super) fn fill_reductions_i64_chunk(
    reductions: &[Reduction],
    pop_chunk: &[i64],
    n_genes: usize,
    len: usize,
    regs: &mut [[f64; VEC_CHUNK]],
) -> u64 {
    let mut bad_mask = 0u64;
    match reductions {
        [Reduction::SumLookup(t0), Reduction::SumLookup(t1)] => {
            let (r0, rest) = regs.split_at_mut(1);
            let dst0 = &mut r0[0][..len];
            let dst1 = &mut rest[0][..len];
            for (k, ind) in pop_chunk.chunks_exact(n_genes).take(len).enumerate() {
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                let mut ok = true;
                for &g in ind {
                    if let Ok(idx) = usize::try_from(g) {
                        if let (Some(&v0), Some(&v1)) = (t0.get(idx), t1.get(idx)) {
                            s0 += v0;
                            s1 += v1;
                        } else {
                            ok = false;
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    dst0[k] = s0;
                    dst1[k] = s1;
                } else {
                    bad_mask |= 1u64 << k;
                }
            }
        }
        [Reduction::DotNz(w0), Reduction::DotNz(w1)] => {
            let (r0, rest) = regs.split_at_mut(1);
            let dst0 = &mut r0[0][..len];
            let dst1 = &mut rest[0][..len];
            for (k, ind) in pop_chunk.chunks_exact(n_genes).take(len).enumerate() {
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                for ((&g, &a0), &a1) in ind.iter().zip(w0.iter()).zip(w1.iter()) {
                    let m = if g != 0 { 1.0 } else { 0.0 };
                    s0 += m * a0;
                    s1 += m * a1;
                }
                dst0[k] = s0;
                dst1[k] = s1;
            }
        }
        [Reduction::DotNz(w0), Reduction::DotNz(w1), Reduction::DotNz(w2)] => {
            for (k, ind) in pop_chunk.chunks_exact(n_genes).take(len).enumerate() {
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                let mut s2 = 0.0;
                for (((&g, &a0), &a1), &a2) in
                    ind.iter().zip(w0.iter()).zip(w1.iter()).zip(w2.iter())
                {
                    let m = if g != 0 { 1.0 } else { 0.0 };
                    s0 += m * a0;
                    s1 += m * a1;
                    s2 += m * a2;
                }
                regs[0][k] = s0;
                regs[1][k] = s1;
                regs[2][k] = s2;
            }
        }
        [Reduction::DotNz(w0), Reduction::DotNz(w1), Reduction::DotNz(w2), Reduction::DotNz(w3)] => {
            for (k, ind) in pop_chunk.chunks_exact(n_genes).take(len).enumerate() {
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                let mut s2 = 0.0;
                let mut s3 = 0.0;
                for ((((&g, &a0), &a1), &a2), &a3) in ind
                    .iter()
                    .zip(w0.iter())
                    .zip(w1.iter())
                    .zip(w2.iter())
                    .zip(w3.iter())
                {
                    let m = if g != 0 { 1.0 } else { 0.0 };
                    s0 += m * a0;
                    s1 += m * a1;
                    s2 += m * a2;
                    s3 += m * a3;
                }
                regs[0][k] = s0;
                regs[1][k] = s1;
                regs[2][k] = s2;
                regs[3][k] = s3;
            }
        }
        _ => {
            for (r, reg) in reductions.iter().zip(regs.iter_mut()) {
                let dst = &mut reg[..len];
                match r {
                    Reduction::Sum => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = ind.iter().map(|&g| g as f64).sum();
                        }
                    }
                    Reduction::Dot(w) => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = ind
                                .iter()
                                .zip(w.iter())
                                .map(|(&g, &wj)| (g as f64) * wj)
                                .sum();
                        }
                    }
                    Reduction::DotNz(w) => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            let mut acc = 0.0;
                            for (&g, &wj) in ind.iter().zip(w.iter()) {
                                let m = if g != 0 { 1.0 } else { 0.0 };
                                acc += m * wj;
                            }
                            *d = acc;
                        }
                    }
                    Reduction::SumLookup(t) => {
                        for (k, (d, ind)) in dst
                            .iter_mut()
                            .zip(pop_chunk.chunks_exact(n_genes))
                            .enumerate()
                        {
                            let mut acc = 0.0;
                            let mut ok = true;
                            for &g in ind {
                                if let Some(&v) = usize::try_from(g).ok().and_then(|idx| t.get(idx))
                                {
                                    acc += v;
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                *d = acc;
                            } else {
                                bad_mask |= 1u64 << k;
                            }
                        }
                    }
                    Reduction::TourLookup { table, stride } => {
                        let s = *stride;
                        let tbl = &table[..s * s];
                        for (k, (d, ind)) in dst
                            .iter_mut()
                            .zip(pop_chunk.chunks_exact(n_genes))
                            .enumerate()
                        {
                            let Some(first) = usize::try_from(ind[0]).ok().filter(|&f| f < s)
                            else {
                                bad_mask |= 1u64 << k;
                                continue;
                            };
                            let mut acc = 0.0;
                            let mut cur = first;
                            let mut ok = true;
                            for &g_next in &ind[1..] {
                                if let Some(nxt) = usize::try_from(g_next).ok().filter(|&x| x < s) {
                                    acc += tbl[cur * s + nxt];
                                    cur = nxt;
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                acc += tbl[cur * s + first];
                                *d = acc;
                            } else {
                                bad_mask |= 1u64 << k;
                            }
                        }
                    }
                    Reduction::CountDistinct => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = eval_count_distinct_i64(ind);
                        }
                    }
                    Reduction::CountDistinctLookup(t) => {
                        for (k, (d, ind)) in dst
                            .iter_mut()
                            .zip(pop_chunk.chunks_exact(n_genes))
                            .enumerate()
                        {
                            if let Some(val) = eval_count_distinct_lookup_i64(ind, t) {
                                *d = val;
                            } else {
                                bad_mask |= 1u64 << k;
                            }
                        }
                    }
                    Reduction::GroupCountMax => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = eval_group_count_max_i64(ind, None).unwrap_or(0.0);
                        }
                    }
                    Reduction::GroupCountMaxLookup(t) => {
                        for (k, (d, ind)) in dst
                            .iter_mut()
                            .zip(pop_chunk.chunks_exact(n_genes))
                            .enumerate()
                        {
                            if let Some(val) = eval_group_count_max_i64(ind, Some(t)) {
                                *d = val;
                            } else {
                                bad_mask |= 1u64 << k;
                            }
                        }
                    }
                    Reduction::GroupSumMax {
                        dense_groups,
                        weights,
                        n_groups,
                    } => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = eval_group_sum_max_i64(ind, dense_groups, weights, *n_groups);
                        }
                    }
                    Reduction::BinLoadMax(w) => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = eval_bin_load_max_i64(ind, w);
                        }
                    }
                    Reduction::QuadForm {
                        matrix,
                        n,
                        all_finite,
                    } => {
                        for (d, ind) in dst.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                            *d = eval_quad_form_i64(ind, matrix, *n, *all_finite);
                        }
                    }
                }
            }
        }
    }
    bad_mask
}

#[inline]
pub(super) fn fill_reductions_f64_row(reductions: &[Reduction], ind: &[f64], regs: &mut [f64]) {
    for (r, reg) in reductions.iter().zip(regs.iter_mut()) {
        match r {
            Reduction::Sum => *reg = ind.iter().copied().sum(),
            Reduction::Dot(w) => {
                *reg = ind.iter().zip(w.iter()).map(|(&gf, &wj)| gf * wj).sum();
            }
            Reduction::DotNz(w) => {
                let mut acc = 0.0;
                for (&gf, &wj) in ind.iter().zip(w.iter()) {
                    let m = if gf != 0.0 { 1.0 } else { 0.0 };
                    acc += m * wj;
                }
                *reg = acc;
            }
            Reduction::CountDistinct => *reg = eval_count_distinct_f64(ind),
            Reduction::GroupSumMax {
                dense_groups,
                weights,
                n_groups,
            } => {
                *reg = eval_group_sum_max_f64(ind, dense_groups, weights, *n_groups);
            }
            Reduction::QuadForm {
                matrix,
                n,
                all_finite,
            } => {
                *reg = eval_quad_form_f64(ind, matrix, *n, *all_finite);
            }
            Reduction::SumLookup(_)
            | Reduction::TourLookup { .. }
            | Reduction::CountDistinctLookup(_)
            | Reduction::GroupCountMax
            | Reduction::GroupCountMaxLookup(_)
            | Reduction::BinLoadMax(_) => *reg = 0.0,
        }
    }
}

#[inline]
pub(super) fn fill_reductions_i64_row(
    reductions: &[Reduction],
    ind: &[i64],
    regs: &mut [f64],
) -> bool {
    if ind.is_empty() {
        regs.fill(0.0);
        return true;
    }
    for (r, reg) in reductions.iter().zip(regs.iter_mut()) {
        match r {
            Reduction::Sum => *reg = ind.iter().map(|&g| g as f64).sum(),
            Reduction::Dot(w) => {
                *reg = ind
                    .iter()
                    .zip(w.iter())
                    .map(|(&g, &wj)| (g as f64) * wj)
                    .sum();
            }
            Reduction::DotNz(w) => {
                let mut acc = 0.0;
                for (&g, &wj) in ind.iter().zip(w.iter()) {
                    let m = if g != 0 { 1.0 } else { 0.0 };
                    acc += m * wj;
                }
                *reg = acc;
            }
            Reduction::SumLookup(t) => {
                let mut acc = 0.0;
                for &g in ind {
                    let Some(&v) = usize::try_from(g).ok().and_then(|idx| t.get(idx)) else {
                        return false;
                    };
                    acc += v;
                }
                *reg = acc;
            }
            Reduction::TourLookup { table, stride } => {
                let s = *stride;
                let tbl = &table[..s * s];
                let Some(first) = usize::try_from(ind[0]).ok().filter(|&f| f < s) else {
                    return false;
                };
                let mut acc = 0.0;
                let mut cur = first;
                for &g_next in &ind[1..] {
                    let Some(nxt) = usize::try_from(g_next).ok().filter(|&x| x < s) else {
                        return false;
                    };
                    acc += tbl[cur * s + nxt];
                    cur = nxt;
                }
                acc += tbl[cur * s + first];
                *reg = acc;
            }
            Reduction::CountDistinct => *reg = eval_count_distinct_i64(ind),
            Reduction::CountDistinctLookup(t) => {
                let Some(val) = eval_count_distinct_lookup_i64(ind, t) else {
                    return false;
                };
                *reg = val;
            }
            Reduction::GroupCountMax => *reg = eval_group_count_max_i64(ind, None).unwrap_or(0.0),
            Reduction::GroupCountMaxLookup(t) => {
                let Some(val) = eval_group_count_max_i64(ind, Some(t)) else {
                    return false;
                };
                *reg = val;
            }
            Reduction::GroupSumMax {
                dense_groups,
                weights,
                n_groups,
            } => {
                *reg = eval_group_sum_max_i64(ind, dense_groups, weights, *n_groups);
            }
            Reduction::BinLoadMax(w) => *reg = eval_bin_load_max_i64(ind, w),
            Reduction::QuadForm {
                matrix,
                n,
                all_finite,
            } => {
                *reg = eval_quad_form_i64(ind, matrix, *n, *all_finite);
            }
        }
    }
    true
}

pub(super) fn validate_i64_lookup_slots(
    table_len: usize,
    slots: &[Vec<i64>],
    op: &str,
) -> PyResult<()> {
    for (j, slot) in slots.iter().enumerate() {
        for &v in slot {
            if v < 0 || (v as usize) >= table_len {
                return Err(PyValueError::new_err(format!(
                    "{op} index {v} in slot {j} out of bounds for table length {table_len}"
                )));
            }
        }
    }
    Ok(())
}
