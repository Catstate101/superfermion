//! Weighted detector-graph decoder for circuit-level Stim detector error
//! models.
//!
//! A graph-like detector error model maps every error mechanism to one or two
//! detectors (the second may be the boundary) plus an observable flip mask.
//! Decoding is minimum-weight perfect matching on the resulting weighted
//! detector graph, reusing the same fixed-point matcher and shortest-path
//! trees as the code-capacity native graph decoder. Once defects are matched,
//! the observable masks along each matching path are XORed to predict the
//! logical frame.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Mutex;

use rayon::prelude::*;

use crate::native::scaled_cost;
use crate::sparse_blossom::{SparseBlossomState, SparseGraph};

/// One undirected edge of the detector graph. `u` and `v` are detector indices
/// in `0..n_detectors`, except that `v` may equal `n_detectors` to denote the
/// boundary node.
#[derive(Clone, Debug)]
pub struct DetectorEdge {
    pub u: usize,
    pub v: usize,
    pub cost: i64,
    pub observables: u64,
}

/// Circuit-level decoder over a weighted graph of detectors.
pub struct DetectorGraphDecoder {
    n_detectors: usize,
    n_observables: usize,
    obs_mask: u64,
    edges: Vec<DetectorEdge>,
    /// Sparse CSR detector graph consumed by the sparse blossom matcher.
    graph: SparseGraph,
    /// Converts the matcher's doubled integer weight back into the original
    /// `edge_weights` cost units (`1 / (2 * normalising_constant)`).
    weight_scale: f64,
}

/// Statistics returned by the native DEM text parser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DemStats {
    pub error_instructions: usize,
    pub components: usize,
    pub zero_detector_components: usize,
    pub merged_groups: usize,
    pub edges: usize,
}

thread_local! {
    static TL_DETECTOR_SCRATCH: RefCell<SparseBlossomState> =
        RefCell::new(SparseBlossomState::new());
}

fn with_detector_scratch<R>(f: impl FnOnce(&mut SparseBlossomState) -> R) -> R {
    TL_DETECTOR_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => f(&mut scratch),
        Err(_) => {
            let mut scratch = SparseBlossomState::new();
            f(&mut scratch)
        }
    })
}

impl DetectorGraphDecoder {
    /// Build a detector graph from parallel edge arrays.
    ///
    /// `edge_weights` are non-negative error costs such as `ln((1 - p) / p)`.
    /// Edge endpoints must satisfy `edge_u[i] < n_detectors` and
    /// `edge_v[i] <= n_detectors` with `edge_u[i] != edge_v[i]`.
    /// `n_observables` must be at most 64 so each predicted frame fits in a
    /// single `u64` mask.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_detectors: usize,
        n_observables: usize,
        edge_u: &[usize],
        edge_v: &[usize],
        edge_weights: &[f64],
        edge_observables: &[u64],
    ) -> Option<Self> {
        let m = edge_u.len();
        if n_observables > 64
            || edge_v.len() != m
            || edge_weights.len() != m
            || edge_observables.len() != m
        {
            return None;
        }
        let boundary = n_detectors;
        let obs_mask = if n_observables >= 64 {
            u64::MAX
        } else {
            (1u64 << n_observables) - 1
        };
        let mut edges = Vec::with_capacity(m);
        let mut max_abs_weight = 0.0f64;
        let mut all_integral_weight = true;
        for i in 0..m {
            let (u, v) = (edge_u[i], edge_v[i]);
            let weight = edge_weights[i];
            if u >= boundary || v > boundary || u == v || !weight.is_finite() || weight < 0.0 {
                return None;
            }
            if n_observables < 64 && (edge_observables[i] >> n_observables) != 0 {
                return None;
            }
            if weight > max_abs_weight {
                max_abs_weight = weight;
            }
            if weight.round() != weight {
                all_integral_weight = false;
            }
            let cost = scaled_cost(weight);
            edges.push(DetectorEdge {
                u,
                v,
                cost,
                observables: edge_observables[i],
            });
        }
        // Discretise weights the same way as the reference sparse blossom
        // implementation: integral weights are kept as-is (doubled so all
        // collision times are integers), otherwise everything is rescaled to
        // the 24-bit signed weight range.
        const MAX_USER_EDGE_WEIGHT: f64 = 16_777_215.0;
        let normalising_constant = if all_integral_weight && max_abs_weight <= MAX_USER_EDGE_WEIGHT
        {
            1.0
        } else if max_abs_weight > 0.0 {
            MAX_USER_EDGE_WEIGHT / max_abs_weight
        } else {
            1.0
        };
        let mut weight_int: Vec<u32> = Vec::with_capacity(m);
        for &weight in edge_weights {
            let scaled = (weight * normalising_constant).round();
            let clamped = scaled.clamp(0.0, MAX_USER_EDGE_WEIGHT);
            weight_int.push((clamped as u32) << 1);
        }
        // Inverse of the double-and-rescale above: the matcher reports the
        // sum of the doubled discretised weights.
        let weight_scale = 1.0 / (2.0 * normalising_constant);
        // Parallel edges are not meaningful to the sparse flooder; keep the
        // minimum discretised weight per endpoint pair (earliest on ties),
        // matching the minimum-path semantics of the legacy multigraph form
        // and the reference boundary-edge selection.
        let mut keep: Vec<usize> = Vec::with_capacity(m);
        let mut seen: HashMap<(usize, usize), usize, BuildHasherDefault<GroupKeyHasher>> =
            HashMap::with_capacity_and_hasher(m, BuildHasherDefault::default());
        for i in 0..m {
            let (u, v) = (edge_u[i], edge_v[i]);
            let key = if v == boundary || u < v {
                (u, v)
            } else {
                (v, u)
            };
            if let Some(&slot) = seen.get(&key) {
                if weight_int[i] < weight_int[keep[slot]] {
                    keep[slot] = i;
                }
            } else {
                seen.insert(key, keep.len());
                keep.push(i);
            }
        }
        let mut su = Vec::with_capacity(keep.len());
        let mut sv = Vec::with_capacity(keep.len());
        let mut sw = Vec::with_capacity(keep.len());
        let mut sobs = Vec::with_capacity(keep.len());
        for &i in &keep {
            su.push(edge_u[i]);
            sv.push(edge_v[i]);
            sw.push(weight_int[i]);
            sobs.push(edge_observables[i]);
        }
        let graph = SparseGraph::build(n_detectors, &su, &sv, &sw, &sobs);
        Some(Self {
            n_detectors,
            n_observables,
            obs_mask,
            edges,
            graph,
            weight_scale,
        })
    }

    pub fn n_detectors(&self) -> usize {
        self.n_detectors
    }

    pub fn n_observables(&self) -> usize {
        self.n_observables
    }

    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }

    pub fn edges(&self) -> &[DetectorEdge] {
        &self.edges
    }

    /// Decode one detector syndrome into a predicted observable mask.
    ///
    /// Returns `None` when the syndrome has the wrong length, contains a
    /// non-binary entry, or has defects that cannot be matched to each other
    /// or to the boundary.
    pub fn decode(&self, syndrome: &[u8]) -> Option<u64> {
        if syndrome.len() != self.n_detectors {
            return None;
        }
        with_detector_scratch(|scratch| self.decode_with_scratch(syndrome, scratch))
    }

    fn decode_with_scratch(
        &self,
        syndrome: &[u8],
        scratch: &mut SparseBlossomState,
    ) -> Option<u64> {
        scratch.decode(&self.graph, syndrome, self.obs_mask)
    }

    /// Decode one detector syndrome into the predicted observable mask and the
    /// minimum-weight matching cost in the original `edge_weights` units.
    ///
    /// This matches PyMatching's `decode(..., return_weight=True)` semantics:
    /// the weight is the sum of the costs of the edges in the chosen minimum
    /// weight matching. Returns `None` under the same conditions as
    /// [`DetectorGraphDecoder::decode`].
    pub fn decode_with_weight(&self, syndrome: &[u8]) -> Option<(u64, f64)> {
        if syndrome.len() != self.n_detectors {
            return None;
        }
        with_detector_scratch(|scratch| {
            scratch
                .decode_with_weight(&self.graph, syndrome, self.obs_mask)
                .map(|(mask, weight_int)| (mask, weight_int as f64 * self.weight_scale))
        })
    }

    #[inline]
    fn write_mask_row(mask: u64, row: &mut [u8]) {
        if row.len() == 1 {
            row[0] = (mask & 1) as u8;
        } else {
            for (obs, cell) in row.iter_mut().enumerate() {
                *cell = ((mask >> obs) & 1) as u8;
            }
        }
    }

    /// Decode a list of syndromes; one `None` entry per failed shot.
    pub fn decode_batch(&self, syndromes: &[Vec<u8>]) -> Vec<Option<u64>> {
        syndromes.iter().map(|s| self.decode(s)).collect()
    }

    /// Decode a row-major flat uint8 matrix of shape `(n_shots, n_detectors)`.
    ///
    /// Large shot batches run across the Rayon thread pool; results stay in
    /// shot order. Returns `None` if `flat.len() != n_shots * n_detectors`.
    pub fn decode_flat_batch(&self, flat: &[u8], n_shots: usize) -> Option<Vec<Option<u64>>> {
        if self.n_detectors == 0 {
            if flat.is_empty() {
                return Some(vec![Some(0); n_shots]);
            }
            return None;
        }
        if n_shots.checked_mul(self.n_detectors)? != flat.len() {
            return None;
        }
        if n_shots < 32 || rayon::current_num_threads() <= 1 {
            return Some(with_detector_scratch(|scratch| {
                (0..n_shots)
                    .map(|shot| {
                        let base = shot * self.n_detectors;
                        self.decode_with_scratch(&flat[base..base + self.n_detectors], scratch)
                    })
                    .collect()
            }));
        }
        Some(
            (0..n_shots)
                .into_par_iter()
                .map(|shot| {
                    let base = shot * self.n_detectors;
                    self.decode(&flat[base..base + self.n_detectors])
                })
                .collect(),
        )
    }

    /// Decode a row-major flat batch directly into a preallocated dense
    /// `(n_shots, n_observables)` uint8 output matrix.
    ///
    /// Successful shots write one byte per observable (0 or 1); failed shot
    /// rows are left zeroed and their indices are recorded in `failed`.
    /// Returns `None` when shapes are inconsistent.
    pub fn decode_flat_batch_dense_into(
        &self,
        flat: &[u8],
        n_shots: usize,
        out: &mut [u8],
        failed: &mut Vec<usize>,
    ) -> Option<()> {
        failed.clear();
        let n_obs = self.n_observables;
        let total_out = n_shots.checked_mul(n_obs)?;
        if out.len() < total_out {
            return None;
        }
        if self.n_detectors == 0 {
            if !flat.is_empty() {
                return None;
            }
            out[..total_out].fill(0);
            return Some(());
        }
        if n_shots.checked_mul(self.n_detectors)? != flat.len() {
            return None;
        }
        out[..total_out].fill(0);
        if n_obs == 0 {
            // Nothing to write; decode only to record failed shots.
            if n_shots < 32 || rayon::current_num_threads() <= 1 {
                with_detector_scratch(|scratch| {
                    for shot in 0..n_shots {
                        let base = shot * self.n_detectors;
                        if self
                            .decode_with_scratch(&flat[base..base + self.n_detectors], scratch)
                            .is_none()
                        {
                            failed.push(shot);
                        }
                    }
                });
            } else {
                let entries: Vec<Option<u64>> = (0..n_shots)
                    .into_par_iter()
                    .map(|shot| {
                        let base = shot * self.n_detectors;
                        self.decode(&flat[base..base + self.n_detectors])
                    })
                    .collect();
                for (shot, entry) in entries.into_iter().enumerate() {
                    if entry.is_none() {
                        failed.push(shot);
                    }
                }
            }
            return Some(());
        }
        if n_shots < 32 || rayon::current_num_threads() <= 1 {
            with_detector_scratch(|scratch| {
                for shot in 0..n_shots {
                    let base = shot * self.n_detectors;
                    let row = &mut out[shot * n_obs..(shot + 1) * n_obs];
                    match self.decode_with_scratch(&flat[base..base + self.n_detectors], scratch) {
                        Some(mask) => Self::write_mask_row(mask, row),
                        None => failed.push(shot),
                    }
                }
            });
        } else {
            let failed_mutex = Mutex::new(Vec::<usize>::new());
            out[..total_out]
                .par_chunks_mut(n_obs)
                .enumerate()
                .for_each(|(shot, row)| {
                    let base = shot * self.n_detectors;
                    match self.decode(&flat[base..base + self.n_detectors]) {
                        Some(mask) => Self::write_mask_row(mask, row),
                        None => {
                            if let Ok(mut f) = failed_mutex.lock() {
                                f.push(shot);
                            }
                        }
                    }
                });
            if let Ok(mut f) = failed_mutex.into_inner() {
                f.sort_unstable();
                *failed = f;
            }
        }
        Some(())
    }

    /// Whether a syndrome is a possible input shape (length and binary).
    /// Unmatchable defects are reported by `decode` instead.
    pub fn syndrome_is_valid(&self, syndrome: &[u8]) -> bool {
        syndrome.len() == self.n_detectors && syndrome.iter().all(|&b| b <= 1)
    }

    /// Parse an (optionally unflattened) Stim DEM text representation and build
    /// the decoder in one native pass.
    ///
    /// Returns `None` for any syntax or validation case not handled here so
    /// the Python wrapper can fall back to the exact legacy validation path
    /// (preserving its exception messages and statistics).
    pub fn from_dem_text(
        n_detectors: usize,
        n_observables: usize,
        text: &str,
    ) -> Option<(Self, DemStats)> {
        if n_observables > 64 {
            return None;
        }
        let (ops, comps) = parse_dem_program(text)?;
        let mut groups: Vec<DemGroup> = Vec::new();
        let mut group_index: HashMap<(usize, usize), usize, BuildHasherDefault<GroupKeyHasher>> =
            HashMap::with_capacity_and_hasher(ops.len().min(65_536), BuildHasherDefault::default());
        let mut state = DemExecState {
            n_errors: 0,
            n_components: 0,
            zero: 0,
            budget: 100_000_000,
        };
        exec_dem_program(
            &ops,
            &comps,
            n_detectors,
            &mut groups,
            &mut group_index,
            &mut state,
        )?;
        let merged_groups = groups.len();
        // The program parser already validated endpoints, de-duplicated the
        // key order (pair endpoints are sorted and boundary edges use
        // `v == n_detectors`) and rejected zero-weight components, so the
        // groups are unique unordered edges and `Self::new`'s second dedupe
        // pass is unnecessary here.
        let mut max_abs_weight = 0.0f64;
        let mut all_integral_weight = true;
        for group in &groups {
            let weight = if group.weight < 0.0 {
                0.0
            } else {
                group.weight
            };
            if !weight.is_finite() {
                return None;
            }
            if n_observables < 64 && (group.obs >> n_observables) != 0 {
                return None;
            }
            if weight > max_abs_weight {
                max_abs_weight = weight;
            }
            if weight.round() != weight {
                all_integral_weight = false;
            }
        }
        // Same discretisation as `DetectorGraphDecoder::new`.
        const MAX_USER_EDGE_WEIGHT: f64 = 16_777_215.0;
        let normalising_constant = if all_integral_weight && max_abs_weight <= MAX_USER_EDGE_WEIGHT
        {
            1.0
        } else if max_abs_weight > 0.0 {
            MAX_USER_EDGE_WEIGHT / max_abs_weight
        } else {
            1.0
        };
        let weight_scale = 1.0 / (2.0 * normalising_constant);
        let obs_mask = if n_observables >= 64 {
            u64::MAX
        } else {
            (1u64 << n_observables) - 1
        };
        let mut edges = Vec::with_capacity(merged_groups);
        let mut edge_u = Vec::with_capacity(merged_groups);
        let mut edge_v = Vec::with_capacity(merged_groups);
        let mut weight_int = Vec::with_capacity(merged_groups);
        let mut edge_obs = Vec::with_capacity(merged_groups);
        for group in &groups {
            let weight = if group.weight < 0.0 {
                0.0
            } else {
                group.weight
            };
            let scaled = (weight * normalising_constant).round();
            let clamped = scaled.clamp(0.0, MAX_USER_EDGE_WEIGHT);
            edges.push(DetectorEdge {
                u: group.u,
                v: group.v,
                cost: scaled_cost(weight),
                observables: group.obs,
            });
            edge_u.push(group.u);
            edge_v.push(group.v);
            weight_int.push((clamped as u32) << 1);
            edge_obs.push(group.obs);
        }
        let graph = SparseGraph::build(n_detectors, &edge_u, &edge_v, &weight_int, &edge_obs);
        let decoder = Self {
            n_detectors,
            n_observables,
            obs_mask,
            edges,
            graph,
            weight_scale,
        };
        Some((
            decoder,
            DemStats {
                error_instructions: state.n_errors,
                components: state.n_components,
                zero_detector_components: state.zero,
                merged_groups,
                edges: merged_groups,
            },
        ))
    }
}

enum DemComp {
    Zero,
    Single(usize, u64),
    Pair(usize, usize, u64),
}

/// Flat DEM program op. `Error` indexes a shared component arena instead of
/// owning a `Vec` per instruction (the old tree layout allocated two vectors
/// per error line during parsing).
enum DemOp {
    /// `len == 0` encodes `p == 0` (legacy counts the instruction and skips
    /// its components), so a positive probability with no targets still has
    /// `len >= 1` (its final empty component is pushed as `DemComp::Zero`).
    Error {
        weight: f64,
        start: usize,
        len: usize,
    },
    Shift(i64),
    Repeat {
        count: usize,
        body_end: usize,
    },
}

/// Small non-cryptographic hasher for `(usize, usize)` group keys (FxHash).
#[derive(Default)]
struct GroupKeyHasher {
    hash: u64,
}

impl GroupKeyHasher {
    #[inline]
    fn add(&mut self, value: u64) {
        self.hash = (self.hash.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for GroupKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.add(byte as u64);
        }
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.add(value as u64);
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }
}

struct DemExecState {
    n_errors: usize,
    n_components: usize,
    zero: usize,
    budget: usize,
}

struct DemGroup {
    u: usize,
    v: usize,
    weight: f64,
    obs: u64,
}

fn push_dem_component(dets: &mut Vec<usize>, obs: u64, comps: &mut Vec<DemComp>) -> Option<()> {
    let comp = match dets.len() {
        0 => DemComp::Zero,
        1 => DemComp::Single(dets[0], obs),
        2 => {
            let (a, b) = if dets[0] <= dets[1] {
                (dets[0], dets[1])
            } else {
                (dets[1], dets[0])
            };
            DemComp::Pair(a, b, obs)
        }
        _ => return None,
    };
    comps.push(comp);
    dets.clear();
    Some(())
}

fn parse_dem_error_into(
    line: &str,
    comps: &mut Vec<DemComp>,
    dets: &mut Vec<usize>,
) -> Option<(f64, usize, usize)> {
    let mut rest = line.strip_prefix("error")?;
    if rest.starts_with('[') {
        let end = rest.find(']')?;
        rest = &rest[end + 1..];
    }
    let open = rest.strip_prefix('(')?;
    let close = open.find(')')?;
    let p: f64 = open[..close].trim().parse().ok()?;
    if !p.is_finite() || !(0.0..1.0).contains(&p) {
        return None;
    }
    if p == 0.0 {
        // Legacy counts the error instruction but skips target parsing.
        return Some((0.0, comps.len(), 0));
    }
    let targets = &open.as_bytes()[close + 1..];
    let start = comps.len();
    dets.clear();
    let mut obs = 0u64;
    let mut i = 0usize;
    while i < targets.len() {
        while i < targets.len() && targets[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= targets.len() {
            break;
        }
        let tok_start = i;
        while i < targets.len() && !targets[i].is_ascii_whitespace() {
            i += 1;
        }
        let tok = &targets[tok_start..i];
        if tok.len() == 1 && tok[0] == b'^' {
            push_dem_component(dets, obs, comps)?;
            obs = 0;
            continue;
        }
        if tok.len() < 2 {
            return None;
        }
        let digits = &tok[1..];
        match tok[0] {
            b'D' => {
                let mut d: usize = 0;
                for &b in digits {
                    if !b.is_ascii_digit() {
                        return None;
                    }
                    d = d.checked_mul(10)?.checked_add((b - b'0') as usize)?;
                }
                if d > i64::MAX as usize {
                    return None;
                }
                if let Some(pos) = dets.iter().position(|&x| x == d) {
                    dets.remove(pos);
                } else {
                    dets.push(d);
                }
            }
            b'L' => {
                let mut idx: usize = 0;
                for &b in digits {
                    if !b.is_ascii_digit() {
                        return None;
                    }
                    idx = idx.checked_mul(10)?.checked_add((b - b'0') as usize)?;
                }
                if idx >= 64 {
                    return None;
                }
                obs ^= 1u64 << idx;
            }
            _ => return None,
        }
    }
    push_dem_component(dets, obs, comps)?;
    let weight = ((1.0 - p) / p).ln();
    Some((weight, start, comps.len() - start))
}

fn parse_dem_shift(line: &str) -> Option<i64> {
    let mut rest = line.strip_prefix("shift_detectors")?;
    rest = rest.trim_start();
    if rest.starts_with('[') {
        let end = rest.find(']')?;
        rest = rest[end + 1..].trim_start();
    }
    if rest.starts_with('(') {
        let end = rest.find(')')?;
        rest = rest[end + 1..].trim_start();
    }
    let tok = rest.trim();
    if tok.is_empty() || tok.split_whitespace().count() != 1 {
        return None;
    }
    tok.parse::<i64>().ok()
}

fn parse_dem_program(text: &str) -> Option<(Vec<DemOp>, Vec<DemComp>)> {
    let mut ops: Vec<DemOp> = Vec::new();
    let mut comps: Vec<DemComp> = Vec::new();
    let mut repeat_stack: Vec<usize> = Vec::new();
    let mut dets: Vec<usize> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line == "}" {
            let start = repeat_stack.pop()?;
            let end = ops.len();
            match &mut ops[start] {
                DemOp::Repeat { body_end, .. } => *body_end = end,
                _ => return None,
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("repeat") {
            if !rest.starts_with(char::is_whitespace) {
                return None;
            }
            let body = rest.trim();
            let body = body.strip_suffix('{')?.trim();
            let count: usize = body.parse().ok()?;
            // The old nested-instruction stack started at length 1 and
            // refused a push at length >= 64, i.e. at most 63 open repeats.
            if repeat_stack.len() >= 63 {
                return None;
            }
            repeat_stack.push(ops.len());
            ops.push(DemOp::Repeat { count, body_end: 0 });
            continue;
        }
        if line.starts_with("shift_detectors") {
            let k = parse_dem_shift(line)?;
            ops.push(DemOp::Shift(k));
            continue;
        }
        if line == "error" || line.starts_with("error(") || line.starts_with("error[") {
            let (weight, start, len) = parse_dem_error_into(line, &mut comps, &mut dets)?;
            ops.push(DemOp::Error { weight, start, len });
            continue;
        }
        // Other DEM instructions (detector, logical_observable, ...) do not
        // affect the matching graph or statistics.
    }
    if !repeat_stack.is_empty() {
        return None;
    }
    Some((ops, comps))
}

/// Merge two independent edge weights (log-odds form), matching the reference
/// PyMatching `merge_weights` formula exactly so merged DEM edges discretise to
/// the same integer weights.
fn dem_merge_weights(a: f64, b: f64) -> f64 {
    // Note: Rust's `f64::copysign(self, sign)` takes magnitude first, unlike
    // C++'s `std::copysign(magnitude, sign)`; start from 1.0 to get the sign.
    let sgn = 1.0f64.copysign(a) * 1.0f64.copysign(b);
    let signed_min = sgn * a.abs().min(b.abs());
    signed_min + (1.0 + (-(a + b).abs()).exp()).ln() - (1.0 + (-(a - b).abs()).exp()).ln()
}

fn merge_dem_edge(
    groups: &mut Vec<DemGroup>,
    group_index: &mut HashMap<(usize, usize), usize, BuildHasherDefault<GroupKeyHasher>>,
    u: usize,
    v: usize,
    weight: f64,
    obs: u64,
) {
    let key = (u, v);
    if let Some(&slot) = group_index.get(&key) {
        groups[slot].weight = dem_merge_weights(weight, groups[slot].weight);
    } else {
        group_index.insert(key, groups.len());
        groups.push(DemGroup { u, v, weight, obs });
    }
}

struct DemFrame {
    start: usize,
    end: usize,
    iters_left: usize,
}

fn exec_dem_program(
    ops: &[DemOp],
    comps: &[DemComp],
    n_det: usize,
    groups: &mut Vec<DemGroup>,
    group_index: &mut HashMap<(usize, usize), usize, BuildHasherDefault<GroupKeyHasher>>,
    state: &mut DemExecState,
) -> Option<()> {
    let mut offset = 0i64;
    let mut frames: Vec<DemFrame> = Vec::new();
    let mut pc = 0usize;
    loop {
        let limit = frames.last().map_or(ops.len(), |frame| frame.end);
        if pc >= limit {
            let Some(frame) = frames.last_mut() else {
                return Some(());
            };
            frame.iters_left -= 1;
            if frame.iters_left == 0 {
                let end = frame.end;
                frames.pop();
                pc = end;
            } else {
                if state.budget == 0 {
                    return None;
                }
                state.budget -= 1;
                pc = frame.start;
            }
            continue;
        }
        if state.budget == 0 {
            return None;
        }
        state.budget -= 1;
        match &ops[pc] {
            DemOp::Error { weight, start, len } => {
                state.n_errors += 1;
                let weight = *weight;
                pc += 1;
                if *len == 0 {
                    continue;
                }
                for comp in &comps[*start..*start + *len] {
                    state.n_components += 1;
                    match *comp {
                        DemComp::Zero => state.zero += 1,
                        DemComp::Single(d, obs) => {
                            let shifted = (d as i64).checked_add(offset)?;
                            if shifted < 0 {
                                return None;
                            }
                            let u = shifted as usize;
                            if u >= n_det {
                                return None;
                            }
                            merge_dem_edge(groups, group_index, u, n_det, weight, obs);
                        }
                        DemComp::Pair(a, b, obs) => {
                            let sa = (a as i64).checked_add(offset)?;
                            let sb = (b as i64).checked_add(offset)?;
                            if sa < 0 || sb < 0 {
                                return None;
                            }
                            let u = sa as usize;
                            let v = sb as usize;
                            if u >= n_det || v >= n_det || u == v {
                                return None;
                            }
                            merge_dem_edge(groups, group_index, u, v, weight, obs);
                        }
                    }
                }
            }
            DemOp::Shift(k) => {
                offset = offset.checked_add(*k)?;
                pc += 1;
            }
            DemOp::Repeat { count, body_end } => {
                if *count == 0 {
                    pc = *body_end;
                } else {
                    if state.budget == 0 {
                        return None;
                    }
                    state.budget -= 1;
                    frames.push(DemFrame {
                        start: pc + 1,
                        end: *body_end,
                        iters_left: *count,
                    });
                    pc += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_boundary_edge_toggles_observable() {
        let dec = DetectorGraphDecoder::new(1, 1, &[0], &[1], &[1.0], &[1])
            .expect("valid detector graph");
        assert_eq!(dec.decode(&[0]), Some(0));
        assert_eq!(dec.decode(&[1]), Some(1));
        assert_eq!(dec.n_detectors(), 1);
        assert_eq!(dec.n_observables(), 1);
        assert_eq!(dec.n_edges(), 1);
    }

    #[test]
    fn weighted_shortest_path_prefers_cheaper_observable() {
        // Direct edge 0 -> boundary costs 1.0 (observable 1); detour through
        // detector 1 costs 0.2 + 0.2 = 0.4 (observables 0).
        let dec =
            DetectorGraphDecoder::new(2, 1, &[0, 0, 1], &[2, 1, 2], &[1.0, 0.2, 0.2], &[1, 0, 0])
                .expect("valid detector graph");
        assert_eq!(dec.decode(&[1, 0]), Some(0));

        // Flip the weights so the direct edge is cheaper and its observable wins.
        let dec =
            DetectorGraphDecoder::new(2, 1, &[0, 0, 1], &[2, 1, 2], &[0.2, 1.0, 1.0], &[1, 0, 0])
                .expect("valid detector graph");
        assert_eq!(dec.decode(&[1, 0]), Some(1));
    }

    #[test]
    fn two_defects_match_each_other_instead_of_boundary() {
        // 0 -- 1 costs 0.5 (observable 1); boundary edges cost 2.0 each.
        let dec =
            DetectorGraphDecoder::new(2, 1, &[0, 0, 1], &[1, 2, 2], &[0.5, 2.0, 2.0], &[1, 0, 0])
                .expect("valid detector graph");
        assert_eq!(dec.decode(&[1, 1]), Some(1));
        assert_eq!(dec.decode(&[1, 0]), Some(0));
        assert_eq!(dec.decode(&[0, 1]), Some(0));
        assert_eq!(dec.decode(&[0, 0]), Some(0));
    }

    #[test]
    fn path_observables_are_xored_over_edges() {
        // 0 --(obs 1)-- 1 --(obs 2)-- boundary.
        let dec = DetectorGraphDecoder::new(2, 2, &[0, 1], &[1, 2], &[1.0, 1.0], &[1, 2])
            .expect("valid detector graph");
        assert_eq!(dec.decode(&[1, 0]), Some(3));
        assert_eq!(dec.decode(&[0, 1]), Some(2));
        // Pairing 0-1 is cheaper than two boundary paths and toggles only edge 0.
        assert_eq!(dec.decode(&[1, 1]), Some(1));
    }

    #[test]
    fn blossom_scale_matching_above_exact_dp_threshold() {
        // 20-detector chain: all defects pair with their neighbor at cost 10,
        // while both boundary edges are prohibitively expensive. Only the
        // first internal edge carries observable bit 0, so the predicted frame
        // is 1. This exercises the >14-defect blossom path.
        let n = 20usize;
        let mut u = Vec::new();
        let mut v = Vec::new();
        let mut w = Vec::new();
        let mut obs = Vec::new();
        for i in 0..(n - 1) {
            u.push(i);
            v.push(i + 1);
            w.push(1.0);
            obs.push(if i == 0 { 1u64 } else { 0u64 });
        }
        // Boundary: v == n.
        u.push(0);
        v.push(n);
        w.push(100.0);
        obs.push(0);
        u.push(n - 1);
        v.push(n);
        w.push(100.0);
        obs.push(0);
        let dec = DetectorGraphDecoder::new(n, 1, &u, &v, &w, &obs).expect("valid detector graph");
        let syndrome = vec![1u8; n];
        assert_eq!(dec.decode(&syndrome), Some(1));
    }

    #[test]
    fn dem_text_merge_weight_prefers_internal_edge() {
        let text = "error(0.1) D0 D1 L0\nerror(0.1) D0 D1 L0\nerror(0.3) D0\nerror(0.3) D1\nerror(0.05) L0\n";
        let (dec, stats) = DetectorGraphDecoder::from_dem_text(2, 1, text).expect("parse dem");
        assert_eq!(
            stats,
            DemStats {
                error_instructions: 5,
                components: 5,
                zero_detector_components: 1,
                merged_groups: 3,
                edges: 3,
            }
        );
        assert_eq!(dec.decode(&[1, 1]), Some(1));
        assert_eq!(dec.decode(&[1, 0]), Some(0));
        assert_eq!(dec.decode(&[0, 1]), Some(0));
        assert_eq!(dec.decode(&[0, 0]), Some(0));
    }

    #[test]
    fn dem_text_streaming_program_handles_repeat_shift_and_duplicates() {
        let text = "error(0.0) D0 D1\nrepeat 2 {\n  error(0.2) D0\n  shift_detectors 1\n}\nerror(0.5) D0\n";
        let (dec, stats) = DetectorGraphDecoder::from_dem_text(4, 1, text).expect("parse dem");
        assert_eq!(
            stats,
            DemStats {
                error_instructions: 4,
                components: 3,
                zero_detector_components: 0,
                merged_groups: 3,
                edges: 3,
            }
        );
        assert_eq!(dec.n_edges(), 3);
        assert_eq!(dec.decode(&[1, 0, 0, 0]), Some(0));

        // D0 D0 cancels (detector toggling), leaving a boundary edge on D1.
        let dup = "error(0.1) D0 D0 D1 L0\n";
        let (dec, stats) = DetectorGraphDecoder::from_dem_text(2, 1, dup).expect("parse dem");
        assert_eq!(
            stats,
            DemStats {
                error_instructions: 1,
                components: 1,
                zero_detector_components: 0,
                merged_groups: 1,
                edges: 1,
            }
        );
        assert_eq!(dec.decode(&[0, 1]), Some(1));
        assert_eq!(dec.decode(&[1, 0]), None);
    }

    #[test]
    fn unreachable_defect_returns_none() {
        let dec = DetectorGraphDecoder::new(2, 1, &[0], &[2], &[1.0], &[1])
            .expect("valid detector graph");
        // Detector 1 is isolated.
        assert_eq!(dec.decode(&[0, 1]), None);
        assert_eq!(dec.decode(&[1, 0]), Some(1));
        assert_eq!(dec.decode(&[1, 1]), None);
    }

    #[test]
    fn rejects_invalid_constructions_and_syndromes() {
        assert!(DetectorGraphDecoder::new(1, 65, &[], &[], &[], &[]).is_none());
        assert!(DetectorGraphDecoder::new(1, 1, &[1], &[0], &[1.0], &[0]).is_none());
        assert!(DetectorGraphDecoder::new(1, 1, &[0], &[2], &[1.0], &[0]).is_none());
        assert!(DetectorGraphDecoder::new(1, 1, &[0], &[0], &[1.0], &[0]).is_none());
        assert!(DetectorGraphDecoder::new(1, 1, &[0], &[1], &[-1.0], &[0]).is_none());
        assert!(DetectorGraphDecoder::new(1, 1, &[0], &[1], &[f64::NAN], &[0]).is_none());
        assert!(DetectorGraphDecoder::new(1, 1, &[0], &[1], &[f64::INFINITY], &[0]).is_none());
        assert!(DetectorGraphDecoder::new(1, 1, &[0], &[1], &[1.0], &[2]).is_none());
        assert!(DetectorGraphDecoder::new(1, 1, &[0], &[1, 0], &[1.0], &[0]).is_none());
        assert!(DetectorGraphDecoder::new(1, 1, &[0], &[1], &[], &[0]).is_none());

        let dec = DetectorGraphDecoder::new(1, 1, &[0], &[1], &[1.0], &[1])
            .expect("valid detector graph");
        assert_eq!(dec.decode(&[1, 0]), None);
        assert_eq!(dec.decode(&[2]), None);
        assert_eq!(dec.decode(&[]), None);
        assert!(dec.syndrome_is_valid(&[1]));
        assert!(!dec.syndrome_is_valid(&[2]));
        assert!(!dec.syndrome_is_valid(&[1, 0]));
    }

    #[test]
    fn flat_batch_matches_individual_decodes() {
        let dec =
            DetectorGraphDecoder::new(2, 1, &[0, 0, 1], &[1, 2, 2], &[0.5, 2.0, 2.0], &[1, 0, 0])
                .expect("valid detector graph");
        let flat = vec![0u8, 0, 1, 0, 1, 1, 0, 1];
        let batch = dec.decode_flat_batch(&flat, 4).expect("matching shape");
        let single: Vec<Option<u64>> = (0..4)
            .map(|shot| dec.decode(&flat[2 * shot..2 * shot + 2]))
            .collect();
        assert_eq!(batch, single);
        assert_eq!(
            dec.decode_batch(&[vec![0, 0], vec![1, 1]]),
            vec![batch[0], batch[2]]
        );
        assert_eq!(batch, vec![Some(0), Some(0), Some(1), Some(0)]);
        assert!(dec.decode_flat_batch(&flat, 3).is_none());
        assert_eq!(dec.decode_flat_batch(&[], 0), Some(Vec::new()));
        // 40 shots crosses the Rayon parallel threshold.
        let many_flat = flat.repeat(10);
        let many = dec
            .decode_flat_batch(&many_flat, 40)
            .expect("matching shape");
        assert_eq!(many.len(), 40);
        for (i, value) in many.iter().enumerate() {
            assert_eq!(*value, batch[i % 4]);
        }
    }
}
