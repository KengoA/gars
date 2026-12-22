use crate::nsga2::{crowd_from_sorted_ranks, non_dominated_sort};

/// Generate Das-Dennis uniform reference points on the `(n_obj - 1)`-simplex.
/// Uses a two-layer Deb-Jain construction automatically when `n_obj > 5` and
/// `n_partitions >= 6` to avoid combinatorial explosion.
pub(crate) fn das_dennis(n_obj: usize, n_partitions: usize) -> Vec<Vec<f64>> {
    if n_obj == 0 {
        return vec![];
    }
    if n_obj == 1 {
        return vec![vec![1.0]];
    }
    if n_obj > 15 {
        let mut pts = das_dennis_single(n_obj, 1);
        pts.push(vec![1.0 / n_obj as f64; n_obj]);
        return pts;
    }
    if n_obj > 5 && n_partitions >= 6 {
        let outer = das_dennis_single(n_obj, 3);
        let inner = das_dennis_single(n_obj, 2);
        let mut combined = outer;
        let center = 0.5 / n_obj as f64;
        for pt in inner {
            combined.push(pt.into_iter().map(|v| 0.5 * v + center).collect());
        }
        return combined;
    }
    das_dennis_single(n_obj, n_partitions)
}

fn das_dennis_single(n_obj: usize, n_partitions: usize) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    let mut cur = vec![0usize; n_obj];
    fn rec(
        idx: usize,
        left: usize,
        n_obj: usize,
        h: usize,
        cur: &mut [usize],
        out: &mut Vec<Vec<f64>>,
    ) {
        if idx + 1 == n_obj {
            cur[idx] = left;
            out.push(cur.iter().map(|&c| c as f64 / h as f64).collect());
            return;
        }
        for k in 0..=left {
            cur[idx] = k;
            rec(idx + 1, left - k, n_obj, h, cur, out);
        }
    }
    rec(0, n_partitions, n_obj, n_partitions, &mut cur, &mut out);
    out
}

/// Solve `A * x = b` via Gaussian elimination with partial pivoting.
#[allow(clippy::needless_range_loop)]
fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (row, r_vec) in a.iter().enumerate().skip(col + 1) {
            let v = r_vec[col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / diag;
            for k in col..n {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

#[inline]
fn perp_distance(point: &[f64], dir: &[f64], dir_norm_sq: f64) -> f64 {
    let dot: f64 = point.iter().zip(dir.iter()).map(|(&u, &v)| u * v).sum();
    let proj = dot / dir_norm_sq;
    let sq: f64 = point
        .iter()
        .zip(dir.iter())
        .map(|(&u, &v)| {
            let d = u - proj * v;
            d * d
        })
        .sum();
    let d = sq.sqrt();
    if d.is_nan() {
        f64::INFINITY
    } else {
        d
    }
}

pub(crate) fn nsga3_select_survivors(
    rng: &mut fastrand::Rng,
    objs_max: &[Vec<f64>],
    cvs: Option<&[f64]>,
    n_keep: usize,
    ref_points: &[Vec<f64>],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let (fronts, _) = non_dominated_sort(objs_max, cvs);
    let mut kept = Vec::with_capacity(n_keep);
    let mut kept_ranks = Vec::with_capacity(n_keep);

    let mut split_front: Option<(usize, &[usize])> = None;
    for (rank, front) in fronts.iter().enumerate() {
        if kept.len() + front.len() <= n_keep {
            for &idx in front {
                kept.push(idx);
                kept_ranks.push(rank);
            }
            if kept.len() == n_keep {
                break;
            }
        } else {
            split_front = Some((rank, front.as_slice()));
            break;
        }
    }

    let Some((split_rank, last_front)) = split_front else {
        let crowd = crowd_from_sorted_ranks(&kept, &kept_ranks, objs_max);
        return (kept, kept_ranks, crowd);
    };
    let need = n_keep - kept.len();
    if need == 0 || last_front.is_empty() || ref_points.is_empty() {
        let crowd = crowd_from_sorted_ranks(&kept, &kept_ranks, objs_max);
        return (kept, kept_ranks, crowd);
    }

    // Pool = kept (F_0..F_{l-1}) + last_front (F_l)
    let n_pre = kept.len();
    let mut pool = Vec::with_capacity(n_pre + last_front.len());
    pool.extend_from_slice(&kept);
    pool.extend_from_slice(last_front);

    let n_obj = objs_max[pool[0]].len();
    let n_pool = pool.len();
    // Convert maximized objectives to minimization in a single flat buffer (n_pool * n_obj).
    let mut z = Vec::with_capacity(n_pool * n_obj);
    for &idx in &pool {
        for &v in &objs_max[idx] {
            z.push(-v);
        }
    }

    // Determine normalization subset: prefer feasible & finite members so infeasible
    // outliers do not distort the ideal point or hyperplane intercepts.
    let mut norm_indices: Vec<usize> = pool
        .iter()
        .enumerate()
        .filter_map(|(pos, &idx)| {
            let is_feas = cvs.is_none_or(|cv| cv[idx] <= 0.0 && !cv[idx].is_nan());
            let row = &z[pos * n_obj..(pos + 1) * n_obj];
            if is_feas && row.iter().all(|v| v.is_finite()) {
                Some(pos)
            } else {
                None
            }
        })
        .collect();
    if norm_indices.is_empty() {
        norm_indices = (0..n_pool)
            .filter(|&pos| {
                z[pos * n_obj..(pos + 1) * n_obj]
                    .iter()
                    .all(|v| v.is_finite())
            })
            .collect();
        if norm_indices.is_empty() {
            norm_indices = (0..n_pool).collect();
        }
    }

    let mut ideal = vec![f64::INFINITY; n_obj];
    for &pos in &norm_indices {
        let row = &z[pos * n_obj..(pos + 1) * n_obj];
        for (m, &val) in row.iter().enumerate() {
            if val.is_finite() && val < ideal[m] {
                ideal[m] = val;
            }
        }
    }
    for v in &mut ideal {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    for row in z.chunks_exact_mut(n_obj) {
        for (m, val) in row.iter_mut().enumerate() {
            *val -= ideal[m];
        }
    }

    // Find extreme points for hyperplane intercepts using norm_indices.
    let mut extreme_rows = vec![vec![0.0f64; n_obj]; n_obj];
    #[allow(clippy::needless_range_loop)]
    for m in 0..n_obj {
        let mut best_asf = f64::INFINITY;
        let mut best_i = norm_indices[0];
        for &pos in &norm_indices {
            let row = &z[pos * n_obj..(pos + 1) * n_obj];
            let mut max_ratio = f64::NEG_INFINITY;
            for (k, &val) in row.iter().enumerate() {
                let w = if k == m { 1.0 } else { 1e-6 };
                let r = val / w;
                if r > max_ratio {
                    max_ratio = r;
                }
            }
            if max_ratio < best_asf {
                best_asf = max_ratio;
                best_i = pos;
            }
        }
        extreme_rows[m].copy_from_slice(&z[best_i * n_obj..(best_i + 1) * n_obj]);
    }

    let mut intercepts = vec![0.0f64; n_obj];
    let mut use_fallback = true;
    if let Some(a) = solve_linear(extreme_rows, vec![1.0; n_obj]) {
        if a.iter().all(|&v| v.is_finite() && v > 1e-12) {
            for (m, &av) in a.iter().enumerate() {
                intercepts[m] = 1.0 / av;
            }
            use_fallback = false;
        }
    }
    if use_fallback {
        for m in 0..n_obj {
            let mx = norm_indices
                .iter()
                .map(|&pos| z[pos * n_obj + m])
                .filter(|v| v.is_finite())
                .fold(0.0f64, f64::max);
            intercepts[m] = if mx > 1e-12 { mx } else { 1.0 };
        }
    }
    for row in z.chunks_exact_mut(n_obj) {
        for (m, val) in row.iter_mut().enumerate() {
            *val /= intercepts[m];
        }
    }

    // Associate each pool member with closest reference point using flat buffers.
    let n_ref = ref_points.len();
    let ref_norms: Vec<f64> = ref_points
        .iter()
        .map(|r| r.iter().map(|&v| v * v).sum::<f64>().max(1e-12))
        .collect();
    let mut rho = vec![0usize; n_ref];
    let n_last = last_front.len();
    let mut last_best_ref = vec![0usize; n_last];
    let mut last_best_dist = vec![0.0f64; n_last];
    let mut ref_counts = vec![0usize; n_ref];

    for (pos, pt) in z.chunks_exact(n_obj).enumerate() {
        let mut best_r = 0usize;
        let mut best_d = f64::INFINITY;
        for (r_idx, (r_dir, &r_norm)) in ref_points.iter().zip(ref_norms.iter()).enumerate() {
            let d = perp_distance(pt, r_dir, r_norm);
            if d < best_d {
                best_d = d;
                best_r = r_idx;
            }
        }
        if pos < n_pre {
            rho[best_r] += 1;
        } else {
            let li = pos - n_pre;
            last_best_ref[li] = best_r;
            last_best_dist[li] = best_d;
            ref_counts[best_r] += 1;
        }
    }

    // Pack last_front associations into a single flat CSR array (zero inner Vec allocations).
    let mut offsets = vec![0usize; n_ref + 1];
    for r in 0..n_ref {
        offsets[r + 1] = offsets[r] + ref_counts[r];
    }
    let mut cursor = offsets[..n_ref].to_vec();
    let mut flat_cands = vec![(0usize, 0.0f64); n_last];
    for li in 0..n_last {
        let r = last_best_ref[li];
        flat_cands[cursor[r]] = (last_front[li], last_best_dist[li]);
        cursor[r] += 1;
    }

    // Niche-preserving selection from last_front reusing a single min_refs buffer.
    let mut active: Vec<bool> = (0..n_ref).map(|r| ref_counts[r] > 0).collect();
    let mut min_refs = Vec::with_capacity(n_ref);
    let mut selected = 0usize;
    while selected < need {
        let min_rho = rho
            .iter()
            .zip(active.iter())
            .filter_map(|(&c, &ok)| if ok { Some(c) } else { None })
            .min();
        let Some(mr) = min_rho else {
            break;
        };
        min_refs.clear();
        for r in 0..n_ref {
            if active[r] && rho[r] == mr {
                min_refs.push(r);
            }
        }
        let chosen_ref = min_refs[rng.usize(..min_refs.len())];
        let start = offsets[chosen_ref];
        let end = cursor[chosen_ref];
        if start >= end {
            active[chosen_ref] = false;
            continue;
        }
        let cands = &mut flat_cands[start..end];
        let pick_pos = if rho[chosen_ref] == 0 {
            cands
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0)
        } else {
            rng.usize(..cands.len())
        };
        let last_pos = cands.len() - 1;
        let (ind_idx, _) = cands[pick_pos];
        cands.swap(pick_pos, last_pos);
        cursor[chosen_ref] -= 1;
        if offsets[chosen_ref] >= cursor[chosen_ref] {
            active[chosen_ref] = false;
        }
        kept.push(ind_idx);
        kept_ranks.push(split_rank);
        rho[chosen_ref] += 1;
        selected += 1;
    }

    let crowd = crowd_from_sorted_ranks(&kept, &kept_ranks, objs_max);
    (kept, kept_ranks, crowd)
}
