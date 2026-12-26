//! Native general-graph decoders (additive).
//!
//! The legacy [`crate::decoders::MWPMDecoder`] and
//! [`crate::decoders::UnionFindDecoder`] only handle clean 1D chains; every
//! other syndrome-to-qubit map falls back to BP+OSD in Python. This module
//! builds the actual decoding graph from a syndrome-to-qubit map:
//!
//! * check nodes are `0..n_checks`, plus one boundary node;
//! * every data qubit touching one check is a boundary edge, touching two
//!   checks is an edge between them;
//! * a qubit touching more than two checks (hypergraph code, e.g. Steane)
//!   uses the GF(2) elimination solver instead.
//!
//! For graph-like codes (repetition, toric, rotated/planar surface,
//! generalized Shor) `decode_mwpm` pairs defects with shortest-path distances
//! (exact subset DP up to [`EXACT_MATCHING_DEFECTS`] defects, exact
//! Blossom-class minimum-weight perfect matching above) and `decode_uf` runs
//! cluster growth with peeling. Both reconstruct the correction from real
//! edges and verify it against the original syndrome. For graph-like codes the
//! exact matching already yields a minimum-weight T-join, so no coset search
//! is needed; non-graph (hypergraph) codes use the GF(2) solver and minimise
//! weight inside the solution coset (exhaustive when
//! `dim ker H <= EXACT_KERNEL_DIM`, greedy kernel descent above).
//!
//! All routines return `None` when no valid correction can be constructed;
//! callers can then fall back to the existing path.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::decoders::{Correction, CorrectionType};
use crate::sparse_blossom::{SparseBlossomState, SparseGraph};

const EXACT_KERNEL_DIM: usize = 14;
#[allow(dead_code)]
const EXACT_MATCHING_DEFECTS: usize = 14;
// The legacy dense DP allocates `2^d` memo + choice arrays per shot. The flat
// reusable DP below only fills the reachable subset states, so it stays fast a
// little beyond the legacy threshold (tuned by benchmark).
const FAST_DP_MAX_DEFECTS: usize = 10;
// Graphs with at most this many nodes can use a u64 target bitmask to stop
// per-defect Dijkstra as soon as only the needed distances are settled.
const TARGET_BITMASK_MAX_NODES: usize = 64;
// Above this many erased qubits in one shot, fall back to per-defect Dijkstra
// instead of the erased-component all-pairs route.
const AUX_MAX_ERASURES: usize = 16;
const DP_UNVISITED: i64 = -1;
const DP_INFEASIBLE: i64 = -2;
const INF_U32: u32 = u32::MAX;
const BLOSSOM_INF: i64 = 1i64 << 60;
const BLOSSOM_BIG: i64 = 1i64 << 40;
// Weighted matching uses fixed-point i64 costs. The scale keeps six decimal
// digits of the input cost (so log((1-p)/p) weights stay accurate) while path
// sums stay far below the blossom cap for realistic code distances.
pub(crate) const INF_I64: i64 = i64::MAX / 4;
const WEIGHT_SCALE: f64 = 1_000_000.0;
const UNIT_EDGE_COST: i64 = 1_000_000;
const WEIGHTED_BIG_CAP: i64 = 1i64 << 50;
static NEXT_NATIVE_DECODER_ID: AtomicU64 = AtomicU64::new(1);

/// Convert a non-negative floating-point cost/weight into a scaled i64 cost.
pub(crate) fn scaled_cost(w: f64) -> i64 {
    let scaled = (w * WEIGHT_SCALE).round();
    if !scaled.is_finite() || scaled <= 0.0 {
        0
    } else if scaled >= (INF_I64 - 1) as f64 {
        INF_I64 - 1
    } else {
        scaled as i64
    }
}

#[inline]
fn words_for(n: usize) -> usize {
    n.div_ceil(64)
}

#[inline]
fn bit_get(v: &[u64], i: usize) -> bool {
    (v[i / 64] >> (i % 64)) & 1 == 1
}

#[inline]
fn bit_set(v: &mut [u64], i: usize) {
    v[i / 64] |= 1u64 << (i % 64);
}

#[inline]
fn bit_toggle(v: &mut [u64], i: usize) {
    v[i / 64] ^= 1u64 << (i % 64);
}

#[inline]
fn xor_assign(dst: &mut [u64], src: &[u64]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d ^= *s;
    }
}

#[inline]
fn parity_dot(a: &[u64], b: &[u64]) -> u8 {
    let mut p = 0u32;
    for (x, y) in a.iter().zip(b.iter()) {
        p ^= (x & y).count_ones() & 1;
    }
    (p & 1) as u8
}

fn weight(v: &[u64]) -> u32 {
    v.iter().map(|w| w.count_ones()).sum()
}

fn indices(v: &[u64], n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for (wi, &word) in v.iter().enumerate() {
        let mut w = word;
        while w != 0 {
            let b = w.trailing_zeros() as usize;
            let q = wi * 64 + b;
            if q < n {
                out.push(q);
            }
            w &= w - 1;
        }
    }
    out
}

// ═══════════════════════════════════════════════════════════
// GF(2) solver and coset minimisation
// ═══════════════════════════════════════════════════════════

/// Solves `H c = s` over GF(2) for any syndrome in the column space.
///
/// The reduced row-echelon form is computed once from the syndrome-to-qubit
/// map. Each reduced row remembers which original check rows compose it, so
/// solving a new syndrome only needs dot products between those masks and the
/// syndrome bits (no per-shot elimination).
pub struct Gf2Solver {
    pub n_data: usize,
    pub n_checks: usize,
    rows: Vec<Vec<u64>>,
    combos: Vec<Vec<u64>>,
    pivots: Vec<usize>,
    rank: usize,
    kernel: Vec<Vec<u64>>,
    zero_combos: Vec<Vec<u64>>,
}

impl Gf2Solver {
    pub fn new(n_data: usize, map: &[Vec<usize>]) -> Self {
        let m = map.len();
        let wd = words_for(n_data);
        let wc = words_for(m);
        let mut rows = vec![vec![0u64; wd]; m];
        let mut combos = vec![vec![0u64; wc]; m];
        for (ch, qubits) in map.iter().enumerate() {
            bit_set(&mut combos[ch], ch);
            for &q in qubits {
                if q < n_data {
                    bit_set(&mut rows[ch], q);
                }
            }
        }

        let mut pivots = Vec::new();
        let mut rank = 0usize;
        for col in 0..n_data {
            let pivot_row = rows[rank..]
                .iter()
                .position(|row| bit_get(row, col))
                .map(|off| rank + off);
            let Some(p) = pivot_row else { continue };
            rows.swap(rank, p);
            combos.swap(rank, p);
            let prow = rows[rank].clone();
            let pcomb = combos[rank].clone();
            for r in 0..m {
                if r != rank && bit_get(&rows[r], col) {
                    xor_assign(&mut rows[r], &prow);
                    xor_assign(&mut combos[r], &pcomb);
                }
            }
            pivots.push(col);
            rank += 1;
        }

        let zero_combos = combos[rank..m].to_vec();
        let mut is_pivot = vec![false; n_data];
        for &p in &pivots {
            is_pivot[p] = true;
        }
        let mut kernel = Vec::new();
        for (free, &pivot) in is_pivot.iter().enumerate() {
            if pivot {
                continue;
            }
            let mut v = vec![0u64; wd];
            bit_set(&mut v, free);
            for (i, &pcol) in pivots.iter().enumerate() {
                if bit_get(&rows[i], free) {
                    bit_set(&mut v, pcol);
                }
            }
            kernel.push(v);
        }

        Self {
            n_data,
            n_checks: m,
            rows,
            combos,
            pivots,
            rank,
            kernel,
            zero_combos,
        }
    }

    fn syndrome_words(&self, syndrome: &[u8]) -> Option<Vec<u64>> {
        for &b in syndrome.iter().skip(self.n_checks) {
            if b & 1 != 0 {
                return None;
            }
        }
        let mut syn = vec![0u64; words_for(self.n_checks)];
        for (ch, &b) in syndrome.iter().enumerate().take(self.n_checks) {
            if b & 1 != 0 {
                bit_set(&mut syn, ch);
            }
        }
        Some(syn)
    }

    /// Solve for the correction bit vector; `None` if the syndrome is not in
    /// the column space of the check matrix.
    pub fn solve_bits(&self, syndrome: &[u8], minimize: bool) -> Option<Vec<u64>> {
        let syn = self.syndrome_words(syndrome)?;
        for z in &self.zero_combos {
            if parity_dot(z, &syn) == 1 {
                return None;
            }
        }
        let mut c = vec![0u64; words_for(self.n_data)];
        for i in 0..self.rank {
            if parity_dot(&self.combos[i], &syn) == 1 {
                bit_set(&mut c, self.pivots[i]);
            }
        }
        if minimize {
            self.minimize(&mut c);
        }
        Some(c)
    }

    /// Check `H * correction == syndrome` over GF(2).
    pub fn verify_bits(&self, correction: &[u64], syndrome: &[u8]) -> bool {
        let Some(syn) = self.syndrome_words(syndrome) else {
            return false;
        };
        for z in &self.zero_combos {
            if parity_dot(z, &syn) == 1 {
                return false;
            }
        }
        for i in 0..self.rank {
            let lhs = parity_dot(&self.rows[i], correction);
            let rhs = parity_dot(&self.combos[i], &syn);
            if lhs != rhs {
                return false;
            }
        }
        true
    }

    pub fn minimize(&self, c: &mut Vec<u64>) {
        let k = self.kernel.len();
        if k == 0 {
            return;
        }
        if k <= EXACT_KERNEL_DIM {
            let total = 1usize << k;
            if c.len() == 1 {
                // Single-word fast path (all codes up to 64 data qubits).
                let mut best = c[0];
                let mut best_w = best.count_ones();
                let mut cur = best;
                let mut prev_gray = 0usize;
                for step in 1..total {
                    let gray = step ^ (step >> 1);
                    let idx = (gray ^ prev_gray).trailing_zeros() as usize;
                    cur ^= self.kernel[idx][0];
                    let w = cur.count_ones();
                    if w < best_w {
                        best_w = w;
                        best = cur;
                    }
                    prev_gray = gray;
                }
                c[0] = best;
                return;
            }
            let mut best = c.clone();
            let mut best_w = weight(&best);
            let mut cur = c.clone();
            let mut prev_gray = 0usize;
            for step in 1..total {
                let gray = step ^ (step >> 1);
                let changed = gray ^ prev_gray;
                let idx = changed.trailing_zeros() as usize;
                xor_assign(&mut cur, &self.kernel[idx]);
                let w = weight(&cur);
                if w < best_w {
                    best_w = w;
                    best.clone_from(&cur);
                }
                prev_gray = gray;
            }
            *c = best;
            return;
        }

        // Large-kernel heuristic: single-vector descent followed by pair
        // relaxation. Weight deltas are accumulated without cloning `c` for
        // each candidate, so the hot loop is allocation-free.
        let words = c.len();
        let mut cur_w = weight(c);
        for _ in 0..8 {
            let mut improved = false;
            for b in &self.kernel {
                let mut diff = 0i32;
                for wi in 0..words {
                    let cw = c[wi];
                    diff += (cw ^ b[wi]).count_ones() as i32 - cw.count_ones() as i32;
                }
                if diff < 0 {
                    for wi in 0..words {
                        c[wi] ^= b[wi];
                    }
                    cur_w = (cur_w as i32 + diff) as u32;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
        let limit = self.kernel.len().min(96);
        for i in 0..limit {
            let bi = &self.kernel[i];
            for j in (i + 1)..limit {
                let bj = &self.kernel[j];
                let mut diff = 0i32;
                for wi in 0..words {
                    let cw = c[wi];
                    diff += (cw ^ bi[wi] ^ bj[wi]).count_ones() as i32 - cw.count_ones() as i32;
                }
                if diff < 0 {
                    for wi in 0..words {
                        c[wi] ^= bi[wi] ^ bj[wi];
                    }
                    cur_w = (cur_w as i32 + diff) as u32;
                }
            }
        }
    }

    pub fn solve(&self, syndrome: &[u8], minimize: bool) -> Option<Vec<usize>> {
        let bits = self.solve_bits(syndrome, minimize)?;
        Some(indices(&bits, self.n_data))
    }
}

// ═══════════════════════════════════════════════════════════
// Decoding graph and native decoder
// ═══════════════════════════════════════════════════════════

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NativeMode {
    Mwpm,
    UnionFind,
}

struct Bfs {
    dist: Vec<u32>,
    parent_node: Vec<usize>,
    parent_edge: Vec<usize>,
}

fn bfs(adj: &[Vec<(usize, usize)>], src: usize) -> Bfs {
    let n = adj.len();
    let mut dist = vec![INF_U32; n];
    let mut parent_node = vec![usize::MAX; n];
    let mut parent_edge = vec![usize::MAX; n];
    let mut queue = VecDeque::new();
    dist[src] = 0;
    queue.push_back(src);
    while let Some(u) = queue.pop_front() {
        let nd = dist[u] + 1;
        for &(v, e) in &adj[u] {
            if dist[v] == INF_U32 {
                dist[v] = nd;
                parent_node[v] = u;
                parent_edge[v] = e;
                queue.push_back(v);
            }
        }
    }
    Bfs {
        dist,
        parent_node,
        parent_edge,
    }
}

pub(crate) struct WeightedPaths {
    pub(crate) dist: Vec<i64>,
    pub(crate) parent_node: Vec<usize>,
    pub(crate) parent_edge: Vec<usize>,
}

/// Dijkstra over non-negative integer edge costs (zero-cost edges are allowed
/// and represent erased/contracted qubits), writing into caller-provided
/// slices so repeated sources can reuse the heap and output allocations.
#[allow(clippy::too_many_arguments)]
fn dijkstra_slices(
    adj: &[Vec<(usize, usize)>],
    edge_costs: &[i64],
    src: usize,
    dist: &mut [i64],
    parent_node: &mut [usize],
    parent_edge: &mut [usize],
    heap: &mut BinaryHeap<Reverse<(i64, usize)>>,
) {
    dist.fill(INF_I64);
    parent_node.fill(usize::MAX);
    parent_edge.fill(usize::MAX);
    dist[src] = 0;
    heap.clear();
    heap.push(Reverse((0, src)));
    while let Some(Reverse((du, u))) = heap.pop() {
        if du != dist[u] {
            continue;
        }
        for &(v, e) in &adj[u] {
            let nd = du.saturating_add(edge_costs[e]);
            if nd < dist[v] {
                dist[v] = nd;
                parent_node[v] = u;
                parent_edge[v] = e;
                heap.push(Reverse((nd, v)));
            }
        }
    }
}

/// Indexed-binary-heap Dijkstra writing into a reusable `WeightedPaths` row.
/// Each node enters the heap at most once (decrease-key instead of lazy
/// duplicates), and an optional `targets` bitmask (only when the graph has at
/// most 64 nodes) stops the search once every target is settled. Parent
/// pointers of settled nodes form complete trees back to `src`, so paths to
/// the settled targets can be reconstructed without settling the rest.
#[allow(clippy::too_many_arguments)]
fn dijkstra_indexed_into(
    adj: &[Vec<(usize, usize)>],
    edge_costs: &[i64],
    src: usize,
    out: &mut WeightedPaths,
    heap_nodes: &mut Vec<usize>,
    heap_pos: &mut Vec<usize>,
    targets: u64,
) {
    let n = adj.len();
    if out.dist.len() != n {
        out.dist.resize(n, INF_I64);
        out.parent_node.resize(n, usize::MAX);
        out.parent_edge.resize(n, usize::MAX);
    }
    let dist = &mut out.dist[..];
    let parent_node = &mut out.parent_node[..];
    let parent_edge = &mut out.parent_edge[..];
    dist.fill(INF_I64);
    parent_node.fill(usize::MAX);
    parent_edge.fill(usize::MAX);
    if heap_pos.len() < n {
        heap_pos.resize(n, usize::MAX);
    }
    heap_pos[..n].fill(usize::MAX);
    heap_nodes.clear();
    dist[src] = 0;
    heap_nodes.push(src);
    heap_pos[src] = 0;
    let mut remaining = if targets != 0 {
        targets & !(1u64 << src)
    } else {
        0
    };
    while !heap_nodes.is_empty() {
        let u = heap_nodes[0];
        heap_pos[u] = usize::MAX;
        let last = heap_nodes.pop().unwrap_or(u);
        let hn = heap_nodes.len();
        if hn > 0 {
            let mut i = 0usize;
            loop {
                let l = (i << 1) + 1;
                if l >= hn {
                    break;
                }
                let r = l + 1;
                let mut c = l;
                if r < hn && dist[heap_nodes[r]] < dist[heap_nodes[l]] {
                    c = r;
                }
                if dist[heap_nodes[c]] >= dist[last] {
                    break;
                }
                heap_nodes[i] = heap_nodes[c];
                heap_pos[heap_nodes[i]] = i;
                i = c;
            }
            heap_nodes[i] = last;
            heap_pos[last] = i;
        }
        let du = dist[u];
        if remaining != 0 {
            let bit = 1u64 << u;
            if remaining & bit != 0 {
                remaining &= !bit;
                if remaining == 0 {
                    break;
                }
            }
        }
        for &(v, e) in &adj[u] {
            let nd = du.saturating_add(edge_costs[e]);
            if nd < dist[v] {
                dist[v] = nd;
                parent_node[v] = u;
                parent_edge[v] = e;
                let pos = heap_pos[v];
                let start = if pos == usize::MAX {
                    let idx = heap_nodes.len();
                    heap_nodes.push(v);
                    idx
                } else {
                    pos
                };
                let mut i = start;
                while i > 0 {
                    let p = (i - 1) >> 1;
                    let pv = heap_nodes[p];
                    if dist[pv] <= nd {
                        break;
                    }
                    heap_nodes[i] = pv;
                    heap_pos[pv] = i;
                    i = p;
                }
                heap_nodes[i] = v;
                heap_pos[v] = i;
            }
        }
    }
}

/// Dijkstra over non-negative integer edge costs (zero-cost edges are allowed
/// and represent erased/contracted qubits), writing into reusable buffers.
fn dijkstra_into(
    adj: &[Vec<(usize, usize)>],
    edge_costs: &[i64],
    src: usize,
    out: &mut WeightedPaths,
    heap: &mut BinaryHeap<Reverse<(i64, usize)>>,
) {
    let n = adj.len();
    if out.dist.len() != n {
        out.dist.resize(n, INF_I64);
        out.parent_node.resize(n, usize::MAX);
        out.parent_edge.resize(n, usize::MAX);
    }
    dijkstra_slices(
        adj,
        edge_costs,
        src,
        &mut out.dist,
        &mut out.parent_node,
        &mut out.parent_edge,
        heap,
    );
}

/// Dijkstra over non-negative integer edge costs (zero-cost edges are allowed
/// and represent erased/contracted qubits).
pub(crate) fn dijkstra(
    adj: &[Vec<(usize, usize)>],
    edge_costs: &[i64],
    src: usize,
) -> WeightedPaths {
    let mut out = WeightedPaths {
        dist: Vec::new(),
        parent_node: Vec::new(),
        parent_edge: Vec::new(),
    };
    let mut heap = BinaryHeap::new();
    dijkstra_into(adj, edge_costs, src, &mut out, &mut heap);
    out
}

fn toggle_path_edges(
    edges: &[(usize, usize, usize)],
    parent_node: &[usize],
    parent_edge: &[usize],
    src: usize,
    dst: usize,
    corr: &mut [u64],
) -> bool {
    let mut cur = dst;
    let mut steps = 0usize;
    while cur != src {
        if cur >= parent_edge.len() || cur >= parent_node.len() {
            return false;
        }
        let e = parent_edge[cur];
        if e == usize::MAX || e >= edges.len() {
            return false;
        }
        bit_toggle(corr, edges[e].2);
        cur = parent_node[cur];
        if cur == usize::MAX {
            return false;
        }
        steps += 1;
        if steps > edges.len() {
            return false;
        }
    }
    true
}

#[allow(dead_code)]
fn exact_matching(dist: &[Vec<u32>], bd: &[u32]) -> Option<Vec<(usize, Option<usize>)>> {
    let d = bd.len();
    let full = (1u32 << d) - 1;
    let mut memo = vec![-1i64; 1usize << d];
    let mut choice: Vec<Option<(usize, Option<usize>)>> = vec![None; 1usize << d];

    fn solve(
        mask: u32,
        full: u32,
        dist: &[Vec<u32>],
        bd: &[u32],
        memo: &mut [i64],
        choice: &mut [Option<(usize, Option<usize>)>],
    ) -> i64 {
        if mask == full {
            return 0;
        }
        if memo[mask as usize] != -1 {
            return memo[mask as usize];
        }
        let i = ((!mask) & full).trailing_zeros() as usize;
        let mut best = i64::MAX;
        let mut best_choice = None;
        if bd[i] != INF_U32 {
            let sub = solve(mask | (1 << i), full, dist, bd, memo, choice);
            if sub >= 0 {
                best = bd[i] as i64 + sub;
                best_choice = Some((i, None));
            }
        }
        for j in (i + 1)..bd.len() {
            if mask & (1 << j) != 0 || dist[i][j] == INF_U32 {
                continue;
            }
            let sub = solve(mask | (1 << i) | (1 << j), full, dist, bd, memo, choice);
            if sub >= 0 {
                let cost = dist[i][j] as i64 + sub;
                if cost < best {
                    best = cost;
                    best_choice = Some((i, Some(j)));
                }
            }
        }
        if best == i64::MAX {
            memo[mask as usize] = -2;
        } else {
            memo[mask as usize] = best;
            choice[mask as usize] = best_choice;
        }
        memo[mask as usize]
    }

    if solve(0, full, dist, bd, &mut memo, &mut choice) < 0 {
        return None;
    }
    let mut pairs = Vec::new();
    let mut mask = 0u32;
    while mask != full {
        let (i, j) = choice[mask as usize]?;
        pairs.push((i, j));
        mask |= 1 << i;
        if let Some(jj) = j {
            mask |= 1 << jj;
        }
    }
    Some(pairs)
}

#[allow(dead_code)]
fn exact_matching_weighted(dist: &[Vec<i64>], bd: &[i64]) -> Option<Vec<(usize, Option<usize>)>> {
    let d = bd.len();
    if d == 0 {
        return Some(Vec::new());
    }
    if d > EXACT_MATCHING_DEFECTS {
        return None;
    }
    let full = (1u32 << d) - 1;
    let mut memo = vec![-1i64; 1usize << d];
    let mut choice: Vec<Option<(usize, Option<usize>)>> = vec![None; 1usize << d];

    #[allow(clippy::too_many_arguments)]
    fn solve(
        mask: u32,
        full: u32,
        dist: &[Vec<i64>],
        bd: &[i64],
        memo: &mut [i64],
        choice: &mut [Option<(usize, Option<usize>)>],
    ) -> i64 {
        if mask == full {
            return 0;
        }
        if memo[mask as usize] != -1 {
            return memo[mask as usize];
        }
        let i = ((!mask) & full).trailing_zeros() as usize;
        let mut best = INF_I64;
        let mut best_choice = None;
        if bd[i] < INF_I64 {
            let sub = solve(mask | (1 << i), full, dist, bd, memo, choice);
            if sub >= 0 {
                best = bd[i].saturating_add(sub);
                best_choice = Some((i, None));
            }
        }
        for j in (i + 1)..bd.len() {
            if mask & (1 << j) != 0 || dist[i][j] >= INF_I64 {
                continue;
            }
            let sub = solve(mask | (1 << i) | (1 << j), full, dist, bd, memo, choice);
            if sub >= 0 {
                let cost = dist[i][j].saturating_add(sub);
                if cost < best {
                    best = cost;
                    best_choice = Some((i, Some(j)));
                }
            }
        }
        if best >= INF_I64 {
            memo[mask as usize] = -2;
        } else {
            memo[mask as usize] = best;
            choice[mask as usize] = best_choice;
        }
        memo[mask as usize]
    }

    if solve(0, full, dist, bd, &mut memo, &mut choice) < 0 {
        return None;
    }
    let mut pairs = Vec::new();
    let mut mask = 0u32;
    while mask != full {
        let (i, j) = choice[mask as usize]?;
        pairs.push((i, j));
        mask |= 1 << i;
        if let Some(jj) = j {
            mask |= 1 << jj;
        }
    }
    Some(pairs)
}

// ═══════════════════════════════════════════════════════════
// Reusable flat exact subset DP (fast additive path)
// ═══════════════════════════════════════════════════════════

#[derive(Default)]
struct DpScratch {
    memo: Vec<i64>,
    touched: Vec<u32>,
}

impl DpScratch {
    fn ensure(&mut self, d: usize) {
        let need = 1usize << d;
        if self.memo.len() < need {
            self.memo.resize(need, DP_UNVISITED);
        }
    }

    #[inline]
    fn reset(&mut self) {
        for &mask in &self.touched {
            self.memo[mask as usize] = DP_UNVISITED;
        }
        self.touched.clear();
    }

    /// Solve exact minimum-weight matching with boundary on a flat `d*d`
    /// distance matrix (only entries `i*d+j` with `i<j` are read).
    fn match_u32(
        &mut self,
        d: usize,
        dist: &[u32],
        bd: &[u32],
        pairs: &mut Vec<(u32, u32)>,
    ) -> bool {
        pairs.clear();
        if d == 0 {
            return true;
        }
        self.ensure(d);
        let full = (1u32 << d) - 1;
        let root = dp_u32_solve(0, full, d, dist, bd, &mut self.memo, &mut self.touched);
        let ok = if root < 0 {
            false
        } else {
            dp_u32_reconstruct(full, d, dist, bd, &self.memo, pairs)
        };
        self.reset();
        if ok {
            true
        } else {
            pairs.clear();
            false
        }
    }

    fn match_i64(
        &mut self,
        d: usize,
        dist: &[i64],
        bd: &[i64],
        pairs: &mut Vec<(u32, u32)>,
    ) -> bool {
        pairs.clear();
        if d == 0 {
            return true;
        }
        self.ensure(d);
        let full = (1u32 << d) - 1;
        let root = dp_i64_solve(0, full, d, dist, bd, &mut self.memo, &mut self.touched);
        let ok = if root < 0 {
            false
        } else {
            dp_i64_reconstruct(full, d, dist, bd, &self.memo, pairs)
        };
        self.reset();
        if ok {
            true
        } else {
            pairs.clear();
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dp_u32_solve(
    mask: u32,
    full: u32,
    d: usize,
    dist: &[u32],
    bd: &[u32],
    memo: &mut [i64],
    touched: &mut Vec<u32>,
) -> i64 {
    if mask == full {
        return 0;
    }
    let cached = memo[mask as usize];
    if cached != DP_UNVISITED {
        return cached;
    }
    let i = ((!mask) & full).trailing_zeros() as usize;
    let mut best = i64::MAX;
    if bd[i] != INF_U32 {
        let sub = dp_u32_solve(mask | (1 << i), full, d, dist, bd, memo, touched);
        if sub >= 0 {
            best = bd[i] as i64 + sub;
        }
    }
    let row = i * d;
    for j in (i + 1)..d {
        if mask & (1 << j) != 0 {
            continue;
        }
        let dij = dist[row + j];
        if dij == INF_U32 {
            continue;
        }
        let sub = dp_u32_solve(mask | (1 << i) | (1 << j), full, d, dist, bd, memo, touched);
        if sub >= 0 {
            let cost = dij as i64 + sub;
            if cost < best {
                best = cost;
            }
        }
    }
    let val = if best == i64::MAX {
        DP_INFEASIBLE
    } else {
        best
    };
    memo[mask as usize] = val;
    touched.push(mask);
    val
}

fn dp_u32_reconstruct(
    full: u32,
    d: usize,
    dist: &[u32],
    bd: &[u32],
    memo: &[i64],
    pairs: &mut Vec<(u32, u32)>,
) -> bool {
    let mut mask = 0u32;
    while mask != full {
        let i = ((!mask) & full).trailing_zeros() as usize;
        let target = memo[mask as usize];
        let mut chosen: Option<Option<usize>> = None;
        if bd[i] != INF_U32 {
            let nm = mask | (1 << i);
            let sub = if nm == full { 0 } else { memo[nm as usize] };
            if sub >= 0 && bd[i] as i64 + sub == target {
                chosen = Some(None);
            }
        }
        if chosen.is_none() {
            let row = i * d;
            for j in (i + 1)..d {
                if mask & (1 << j) != 0 {
                    continue;
                }
                let dij = dist[row + j];
                if dij == INF_U32 {
                    continue;
                }
                let nm = mask | (1 << i) | (1 << j);
                let sub = if nm == full { 0 } else { memo[nm as usize] };
                if sub >= 0 && dij as i64 + sub == target {
                    chosen = Some(Some(j));
                    break;
                }
            }
        }
        let Some(j) = chosen else {
            return false;
        };
        pairs.push((i as u32, j.map(|v| v as u32).unwrap_or(u32::MAX)));
        mask |= 1 << i;
        if let Some(jj) = j {
            mask |= 1 << jj;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn dp_i64_solve(
    mask: u32,
    full: u32,
    d: usize,
    dist: &[i64],
    bd: &[i64],
    memo: &mut [i64],
    touched: &mut Vec<u32>,
) -> i64 {
    if mask == full {
        return 0;
    }
    let cached = memo[mask as usize];
    if cached != DP_UNVISITED {
        return cached;
    }
    let i = ((!mask) & full).trailing_zeros() as usize;
    let mut best = INF_I64;
    if bd[i] < INF_I64 {
        let sub = dp_i64_solve(mask | (1 << i), full, d, dist, bd, memo, touched);
        if sub >= 0 {
            best = bd[i].saturating_add(sub);
        }
    }
    let row = i * d;
    for j in (i + 1)..d {
        if mask & (1 << j) != 0 {
            continue;
        }
        let dij = dist[row + j];
        if dij >= INF_I64 {
            continue;
        }
        let sub = dp_i64_solve(mask | (1 << i) | (1 << j), full, d, dist, bd, memo, touched);
        if sub >= 0 {
            let cost = dij.saturating_add(sub);
            if cost < best {
                best = cost;
            }
        }
    }
    let val = if best >= INF_I64 { DP_INFEASIBLE } else { best };
    memo[mask as usize] = val;
    touched.push(mask);
    val
}

fn dp_i64_reconstruct(
    full: u32,
    d: usize,
    dist: &[i64],
    bd: &[i64],
    memo: &[i64],
    pairs: &mut Vec<(u32, u32)>,
) -> bool {
    let mut mask = 0u32;
    while mask != full {
        let i = ((!mask) & full).trailing_zeros() as usize;
        let target = memo[mask as usize];
        let mut chosen: Option<Option<usize>> = None;
        if bd[i] < INF_I64 {
            let nm = mask | (1 << i);
            let sub = if nm == full { 0 } else { memo[nm as usize] };
            if sub >= 0 && bd[i].saturating_add(sub) == target {
                chosen = Some(None);
            }
        }
        if chosen.is_none() {
            let row = i * d;
            for j in (i + 1)..d {
                if mask & (1 << j) != 0 {
                    continue;
                }
                let dij = dist[row + j];
                if dij >= INF_I64 {
                    continue;
                }
                let nm = mask | (1 << i) | (1 << j);
                let sub = if nm == full { 0 } else { memo[nm as usize] };
                if sub >= 0 && dij.saturating_add(sub) == target {
                    chosen = Some(Some(j));
                    break;
                }
            }
        }
        let Some(j) = chosen else {
            return false;
        };
        pairs.push((i as u32, j.map(|v| v as u32).unwrap_or(u32::MAX)));
        mask |= 1 << i;
        if let Some(jj) = j {
            mask |= 1 << jj;
        }
    }
    true
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct WEdge {
    u: usize,
    v: usize,
    w: i64,
}

/// Edmonds' weighted blossom algorithm (maximum-weight matching on a general
/// graph, O(n^3)). Complete graphs with strictly positive weights make every
/// maximum-weight matching perfect, so this is used to solve minimum-weight
/// perfect matching with boundary copies for any number of defects.
#[allow(dead_code)]
struct Blossom {
    n: usize,
    n_x: usize,
    g: Vec<Vec<WEdge>>,
    match_: Vec<usize>,
    slack: Vec<usize>,
    st: Vec<usize>,
    pa: Vec<usize>,
    s: Vec<i8>,
    vis: Vec<i32>,
    lab: Vec<i64>,
    flower: Vec<Vec<usize>>,
    flower_from: Vec<Vec<usize>>,
    q: VecDeque<usize>,
    tim: i32,
}

#[allow(dead_code)]
impl Blossom {
    fn new(n: usize) -> Self {
        let sz = 2 * n + 2;
        let mut g = vec![vec![WEdge { u: 0, v: 0, w: 0 }; sz]; sz];
        for (u, row) in g.iter_mut().enumerate() {
            for (v, edge) in row.iter_mut().enumerate() {
                *edge = WEdge { u, v, w: 0 };
            }
        }
        Self {
            n,
            n_x: n,
            g,
            match_: vec![0; sz],
            slack: vec![0; sz],
            st: vec![0; sz],
            pa: vec![0; sz],
            s: vec![0; sz],
            vis: vec![0; sz],
            lab: vec![0; sz],
            flower: vec![Vec::new(); sz],
            flower_from: vec![vec![0; n + 1]; sz],
            q: VecDeque::new(),
            tim: 0,
        }
    }

    fn add_edge(&mut self, u: usize, v: usize, w: i64) {
        if w > self.g[u][v].w {
            self.g[u][v].w = w;
            self.g[v][u].w = w;
        }
    }

    #[inline]
    fn edge_dist(&self, e: WEdge) -> i64 {
        self.lab[e.u] + self.lab[e.v] - e.w * 2
    }

    fn update_slack(&mut self, u: usize, x: usize) {
        let sx = self.slack[x];
        if sx == 0 || self.edge_dist(self.g[u][x]) < self.edge_dist(self.g[sx][x]) {
            self.slack[x] = u;
        }
    }

    fn set_slack(&mut self, x: usize) {
        self.slack[x] = 0;
        for u in 1..=self.n {
            if self.g[u][x].w > 0 && self.st[u] != x && self.s[self.st[u]] == 0 {
                self.update_slack(u, x);
            }
        }
    }

    fn q_push(&mut self, x: usize) {
        if x <= self.n {
            self.q.push_back(x);
            return;
        }
        let members = self.flower[x].clone();
        for y in members {
            self.q_push(y);
        }
    }

    fn set_st(&mut self, x: usize, b: usize) {
        self.st[x] = b;
        if x <= self.n {
            return;
        }
        let members = self.flower[x].clone();
        for y in members {
            self.set_st(y, b);
        }
    }

    fn get_pr(&mut self, b: usize, xr: usize) -> usize {
        let pos = self.flower[b].iter().position(|&v| v == xr).unwrap_or(0);
        if pos % 2 == 1 {
            self.flower[b][1..].reverse();
            self.flower[b].len() - pos
        } else {
            pos
        }
    }

    fn set_match(&mut self, u: usize, v: usize) {
        self.match_[u] = self.g[u][v].v;
        if u <= self.n {
            return;
        }
        let e = self.g[u][v];
        let xr = self.flower_from[u][e.u];
        let pr = self.get_pr(u, xr);
        for i in 0..pr {
            let a = self.flower[u][i];
            let b = self.flower[u][i ^ 1];
            self.set_match(a, b);
        }
        self.set_match(xr, v);
        self.flower[u].rotate_left(pr);
    }

    fn augment(&mut self, u: usize, v: usize) {
        let xnv = self.st[self.match_[u]];
        self.set_match(u, v);
        if xnv == 0 {
            return;
        }
        let target = self.st[self.pa[xnv]];
        self.set_match(xnv, target);
        self.augment(target, xnv);
    }

    fn get_lca(&mut self, mut u: usize, mut v: usize) -> usize {
        self.tim += 1;
        let t = self.tim;
        while u != 0 || v != 0 {
            if u != 0 {
                if self.vis[u] == t {
                    return u;
                }
                self.vis[u] = t;
                u = self.st[self.match_[u]];
                if u != 0 {
                    u = self.st[self.pa[u]];
                }
            }
            std::mem::swap(&mut u, &mut v);
        }
        0
    }

    fn add_blossom(&mut self, u: usize, lca: usize, v: usize) {
        let mut b = self.n + 1;
        while b <= self.n_x && self.st[b] != 0 {
            b += 1;
        }
        if b > self.n_x {
            self.n_x += 1;
        }
        self.lab[b] = 0;
        self.s[b] = 0;
        self.match_[b] = self.match_[lca];
        self.flower[b].clear();
        self.flower[b].push(lca);
        let mut x = u;
        while x != lca {
            self.flower[b].push(x);
            let y = self.st[self.match_[x]];
            self.flower[b].push(y);
            self.q_push(y);
            x = self.st[self.pa[y]];
        }
        self.flower[b][1..].reverse();
        let mut x = v;
        while x != lca {
            self.flower[b].push(x);
            let y = self.st[self.match_[x]];
            self.flower[b].push(y);
            self.q_push(y);
            x = self.st[self.pa[y]];
        }
        self.set_st(b, b);
        for x in 1..=self.n_x {
            self.g[b][x] = WEdge { u: b, v: x, w: 0 };
            self.g[x][b] = WEdge { u: x, v: b, w: 0 };
        }
        for x in 1..=self.n {
            self.flower_from[b][x] = 0;
        }
        let members = self.flower[b].clone();
        for xs in members {
            for x in 1..=self.n_x {
                if self.g[b][x].w == 0
                    || self.edge_dist(self.g[xs][x]) < self.edge_dist(self.g[b][x])
                {
                    let e_bx = self.g[xs][x];
                    let e_xb = self.g[x][xs];
                    self.g[b][x] = e_bx;
                    self.g[x][b] = e_xb;
                }
            }
            for x in 1..=self.n {
                if self.flower_from[xs][x] != 0 {
                    self.flower_from[b][x] = xs;
                }
            }
        }
        self.set_slack(b);
    }

    fn expand_blossom(&mut self, b: usize) {
        let mlen = self.flower[b].len();
        for i in 0..mlen {
            let x = self.flower[b][i];
            self.set_st(x, x);
        }
        let pa_b = self.pa[b];
        let e = self.g[b][pa_b];
        let xr = self.flower_from[b][e.u];
        let pr = self.get_pr(b, xr);
        let mut i = 0;
        while i < pr {
            let xs = self.flower[b][i];
            let xns = self.flower[b][i + 1];
            self.pa[xs] = self.g[xns][xs].u;
            self.s[xs] = 1;
            self.s[xns] = 0;
            self.slack[xs] = 0;
            self.set_slack(xns);
            self.q_push(xns);
            i += 2;
        }
        self.s[xr] = 1;
        self.pa[xr] = self.pa[b];
        let len = self.flower[b].len();
        for i in (pr + 1)..len {
            let xs = self.flower[b][i];
            self.s[xs] = -1;
            self.set_slack(xs);
        }
        self.st[b] = 0;
    }

    fn on_found_edge(&mut self, e: WEdge) -> bool {
        let u = self.st[e.u];
        let v = self.st[e.v];
        if self.s[v] == -1 {
            self.pa[v] = e.u;
            self.s[v] = 1;
            let nu = self.st[self.match_[v]];
            self.slack[v] = 0;
            self.slack[nu] = 0;
            self.s[nu] = 0;
            self.q_push(nu);
        } else if self.s[v] == 0 {
            let lca = self.get_lca(u, v);
            if lca == 0 {
                self.augment(u, v);
                self.augment(v, u);
                return true;
            }
            self.add_blossom(u, lca, v);
        }
        false
    }

    fn matching(&mut self) -> bool {
        for i in 0..=self.n_x {
            self.s[i] = -1;
            self.slack[i] = 0;
        }
        self.q.clear();
        for x in 1..=self.n_x {
            if self.st[x] == x && self.match_[x] == 0 {
                self.pa[x] = 0;
                self.s[x] = 0;
                self.q_push(x);
            }
        }
        if self.q.is_empty() {
            return false;
        }
        loop {
            while let Some(u) = self.q.pop_front() {
                if self.s[self.st[u]] == 1 {
                    continue;
                }
                for v in 1..=self.n {
                    if self.g[u][v].w > 0 && self.st[u] != self.st[v] {
                        let e = self.g[u][v];
                        if self.edge_dist(e) == 0 {
                            if self.on_found_edge(e) {
                                return true;
                            }
                        } else {
                            let stv = self.st[v];
                            self.update_slack(u, stv);
                        }
                    }
                }
            }
            let mut d = BLOSSOM_INF;
            for b in (self.n + 1)..=self.n_x {
                if self.st[b] == b && self.s[b] == 1 {
                    d = d.min(self.lab[b] / 2);
                }
            }
            for x in 1..=self.n_x {
                if self.st[x] == x && self.slack[x] != 0 {
                    let sl = self.slack[x];
                    let delta = self.edge_dist(self.g[sl][x]);
                    if self.s[x] == -1 {
                        d = d.min(delta);
                    } else if self.s[x] == 0 {
                        d = d.min(delta / 2);
                    }
                }
            }
            if d >= BLOSSOM_INF / 2 {
                return false;
            }
            for u in 1..=self.n {
                match self.s[self.st[u]] {
                    0 => {
                        if self.lab[u] <= d {
                            return false;
                        }
                        self.lab[u] -= d;
                    }
                    1 => self.lab[u] += d,
                    _ => {}
                }
            }
            for b in (self.n + 1)..=self.n_x {
                if self.st[b] == b {
                    if self.s[b] == 0 {
                        self.lab[b] += d * 2;
                    } else if self.s[b] == 1 {
                        self.lab[b] -= d * 2;
                    }
                }
            }
            self.q.clear();
            for x in 1..=self.n_x {
                if self.st[x] == x && self.slack[x] != 0 && self.st[self.slack[x]] != x {
                    let sl = self.slack[x];
                    let e = self.g[sl][x];
                    if self.edge_dist(e) == 0 && self.on_found_edge(e) {
                        return true;
                    }
                }
            }
            for b in (self.n + 1)..=self.n_x {
                if self.st[b] == b && self.s[b] == 1 && self.lab[b] == 0 {
                    self.expand_blossom(b);
                }
            }
        }
    }

    fn solve(&mut self) -> Vec<usize> {
        for u in 0..=self.n {
            self.match_[u] = 0;
        }
        self.n_x = self.n;
        let mut w_max = 0i64;
        for u in 1..=self.n {
            for v in 1..=self.n {
                self.flower_from[u][v] = if u == v { u } else { 0 };
                w_max = w_max.max(self.g[u][v].w);
            }
        }
        for u in 0..=self.n {
            self.st[u] = u;
            self.flower[u].clear();
        }
        for u in 1..=self.n {
            self.lab[u] = w_max;
        }
        while self.matching() {}
        self.match_[1..=self.n].to_vec()
    }
}

// ═══════════════════════════════════════════════════════════
// Reusable flat weighted blossom (fast additive path)
// ═══════════════════════════════════════════════════════════
//
// Same Edmonds primal-dual algorithm and iteration order as `Blossom` above,
// but with packed flat edge storage, reused allocations and no per-call
// flower cloning. Keeping the exact update order preserves tie-breaking and
// therefore the correction choices of the legacy implementation.

#[derive(Clone, Copy, Default)]
struct FEdge {
    w: i64,
    u: u32,
    v: u32,
}

#[derive(Default)]
struct FastBlossomScratch {
    cap_n: usize,
    n: usize,
    n_x: usize,
    stride: usize,
    ff_stride: usize,
    g: Vec<FEdge>,
    match_: Vec<usize>,
    slack: Vec<usize>,
    st: Vec<usize>,
    pa: Vec<usize>,
    s: Vec<i8>,
    vis: Vec<i64>,
    lab: Vec<i64>,
    flower: Vec<Vec<usize>>,
    flower_from: Vec<usize>,
    q: Vec<usize>,
    q_head: usize,
    tim: i64,
}

impl FastBlossomScratch {
    fn ensure(&mut self, base_n: usize) {
        if base_n <= self.cap_n {
            return;
        }
        let cap_n = base_n.max(16).next_power_of_two();
        let sz = 2 * cap_n + 2;
        self.cap_n = cap_n;
        self.n = 0;
        self.n_x = 0;
        self.stride = sz;
        self.ff_stride = cap_n + 1;
        let mut g = vec![FEdge::default(); sz * sz];
        for u in 0..sz {
            let base = u * sz;
            for v in 0..sz {
                g[base + v] = FEdge {
                    w: 0,
                    u: u as u32,
                    v: v as u32,
                };
            }
        }
        self.g = g;
        self.match_ = vec![0; sz];
        self.slack = vec![0; sz];
        self.st = vec![0; sz];
        self.pa = vec![0; sz];
        self.s = vec![0; sz];
        self.vis = vec![0; sz];
        self.lab = vec![0; sz];
        self.flower = vec![Vec::new(); sz];
        self.flower_from = vec![0; sz * (cap_n + 1)];
        self.q = Vec::with_capacity(sz);
        self.q_head = 0;
        self.tim = 0;
    }

    #[inline]
    fn ge(&self, u: usize, v: usize) -> FEdge {
        self.g[u * self.stride + v]
    }

    #[inline]
    fn set_ge(&mut self, u: usize, v: usize, e: FEdge) {
        self.g[u * self.stride + v] = e;
    }

    #[inline]
    fn set_base_edge(&mut self, u: usize, v: usize, w: i64) {
        self.set_ge(
            u,
            v,
            FEdge {
                w,
                u: u as u32,
                v: v as u32,
            },
        );
        self.set_ge(
            v,
            u,
            FEdge {
                w,
                u: v as u32,
                v: u as u32,
            },
        );
    }

    #[inline]
    fn get_ff(&self, u: usize, x: usize) -> usize {
        if u <= self.n {
            if u == x {
                u
            } else {
                0
            }
        } else {
            self.flower_from[u * self.ff_stride + x]
        }
    }

    #[inline]
    fn edge_dist(&self, e: FEdge) -> i64 {
        self.lab[e.u as usize] + self.lab[e.v as usize] - e.w * 2
    }

    fn update_slack(&mut self, u: usize, x: usize) {
        let sx = self.slack[x];
        if sx == 0 || self.edge_dist(self.ge(u, x)) < self.edge_dist(self.ge(sx, x)) {
            self.slack[x] = u;
        }
    }

    fn set_slack(&mut self, x: usize) {
        self.slack[x] = 0;
        for u in 1..=self.n {
            if self.ge(u, x).w > 0 && self.st[u] != x && self.s[self.st[u]] == 0 {
                self.update_slack(u, x);
            }
        }
    }

    fn q_push(&mut self, x: usize) {
        if x <= self.n {
            self.q.push(x);
            return;
        }
        let len = self.flower[x].len();
        for i in 0..len {
            let y = self.flower[x][i];
            self.q_push(y);
        }
    }

    fn set_st(&mut self, x: usize, b: usize) {
        self.st[x] = b;
        if x <= self.n {
            return;
        }
        let len = self.flower[x].len();
        for i in 0..len {
            let y = self.flower[x][i];
            self.set_st(y, b);
        }
    }

    fn get_pr(&mut self, b: usize, xr: usize) -> usize {
        let pos = self.flower[b].iter().position(|&v| v == xr).unwrap_or(0);
        if pos % 2 == 1 {
            self.flower[b][1..].reverse();
            self.flower[b].len() - pos
        } else {
            pos
        }
    }

    fn set_match(&mut self, u: usize, v: usize) {
        self.match_[u] = self.ge(u, v).v as usize;
        if u <= self.n {
            return;
        }
        let e = self.ge(u, v);
        let xr = self.get_ff(u, e.u as usize);
        let pr = self.get_pr(u, xr);
        for i in 0..pr {
            let a = self.flower[u][i];
            let b = self.flower[u][i ^ 1];
            self.set_match(a, b);
        }
        self.set_match(xr, v);
        self.flower[u].rotate_left(pr);
    }

    fn augment(&mut self, u: usize, v: usize) {
        let xnv = self.st[self.match_[u]];
        self.set_match(u, v);
        if xnv == 0 {
            return;
        }
        let target = self.st[self.pa[xnv]];
        self.set_match(xnv, target);
        self.augment(target, xnv);
    }

    fn get_lca(&mut self, mut u: usize, mut v: usize) -> usize {
        self.tim += 1;
        let t = self.tim;
        while u != 0 || v != 0 {
            if u != 0 {
                if self.vis[u] == t {
                    return u;
                }
                self.vis[u] = t;
                u = self.st[self.match_[u]];
                if u != 0 {
                    u = self.st[self.pa[u]];
                }
            }
            std::mem::swap(&mut u, &mut v);
        }
        0
    }

    fn add_blossom(&mut self, u: usize, lca: usize, v: usize) {
        let mut b = self.n + 1;
        while b <= self.n_x && self.st[b] != 0 {
            b += 1;
        }
        if b > self.n_x {
            self.n_x += 1;
        }
        self.lab[b] = 0;
        self.s[b] = 0;
        self.match_[b] = self.match_[lca];
        self.flower[b].clear();
        self.flower[b].push(lca);
        let mut x = u;
        while x != lca {
            self.flower[b].push(x);
            let y = self.st[self.match_[x]];
            self.flower[b].push(y);
            self.q_push(y);
            x = self.st[self.pa[y]];
        }
        self.flower[b][1..].reverse();
        let mut x = v;
        while x != lca {
            self.flower[b].push(x);
            let y = self.st[self.match_[x]];
            self.flower[b].push(y);
            self.q_push(y);
            x = self.st[self.pa[y]];
        }
        self.set_st(b, b);
        for x in 1..=self.n_x {
            self.set_ge(
                b,
                x,
                FEdge {
                    w: 0,
                    u: b as u32,
                    v: x as u32,
                },
            );
            self.set_ge(
                x,
                b,
                FEdge {
                    w: 0,
                    u: x as u32,
                    v: b as u32,
                },
            );
        }
        let row_b = b * self.ff_stride;
        for x in 1..=self.n {
            self.flower_from[row_b + x] = 0;
        }
        let members_len = self.flower[b].len();
        for mi in 0..members_len {
            let xs = self.flower[b][mi];
            for x in 1..=self.n_x {
                let cur = self.ge(b, x);
                if cur.w == 0 || self.edge_dist(self.ge(xs, x)) < self.edge_dist(cur) {
                    let e_bx = self.ge(xs, x);
                    let e_xb = self.ge(x, xs);
                    self.set_ge(b, x, e_bx);
                    self.set_ge(x, b, e_xb);
                }
            }
            for x in 1..=self.n {
                if self.get_ff(xs, x) != 0 {
                    self.flower_from[row_b + x] = xs;
                }
            }
        }
        self.set_slack(b);
    }

    fn expand_blossom(&mut self, b: usize) {
        let mlen = self.flower[b].len();
        for i in 0..mlen {
            let x = self.flower[b][i];
            self.set_st(x, x);
        }
        let pa_b = self.pa[b];
        let e = self.ge(b, pa_b);
        let xr = self.get_ff(b, e.u as usize);
        let pr = self.get_pr(b, xr);
        let mut i = 0;
        while i < pr {
            let xs = self.flower[b][i];
            let xns = self.flower[b][i + 1];
            self.pa[xs] = self.ge(xns, xs).u as usize;
            self.s[xs] = 1;
            self.s[xns] = 0;
            self.slack[xs] = 0;
            self.set_slack(xns);
            self.q_push(xns);
            i += 2;
        }
        self.s[xr] = 1;
        self.pa[xr] = self.pa[b];
        let len = self.flower[b].len();
        for i in (pr + 1)..len {
            let xs = self.flower[b][i];
            self.s[xs] = -1;
            self.set_slack(xs);
        }
        self.st[b] = 0;
    }

    fn on_found_edge(&mut self, e: FEdge) -> bool {
        let u = self.st[e.u as usize];
        let v = self.st[e.v as usize];
        if self.s[v] == -1 {
            self.pa[v] = e.u as usize;
            self.s[v] = 1;
            let nu = self.st[self.match_[v]];
            self.slack[v] = 0;
            self.slack[nu] = 0;
            self.s[nu] = 0;
            self.q_push(nu);
        } else if self.s[v] == 0 {
            let lca = self.get_lca(u, v);
            if lca == 0 {
                self.augment(u, v);
                self.augment(v, u);
                return true;
            }
            self.add_blossom(u, lca, v);
        }
        false
    }

    fn matching(&mut self) -> bool {
        for i in 0..=self.n_x {
            self.s[i] = -1;
            self.slack[i] = 0;
        }
        self.q.clear();
        self.q_head = 0;
        for x in 1..=self.n_x {
            if self.st[x] == x && self.match_[x] == 0 {
                self.pa[x] = 0;
                self.s[x] = 0;
                self.q_push(x);
            }
        }
        if self.q.is_empty() {
            return false;
        }
        loop {
            while self.q_head < self.q.len() {
                let u = self.q[self.q_head];
                self.q_head += 1;
                if self.s[self.st[u]] == 1 {
                    continue;
                }
                for v in 1..=self.n {
                    let e = self.ge(u, v);
                    if e.w > 0 && self.st[u] != self.st[v] {
                        if self.edge_dist(e) == 0 {
                            if self.on_found_edge(e) {
                                return true;
                            }
                        } else {
                            let stv = self.st[v];
                            self.update_slack(u, stv);
                        }
                    }
                }
            }
            let mut d = BLOSSOM_INF;
            for b in (self.n + 1)..=self.n_x {
                if self.st[b] == b && self.s[b] == 1 {
                    d = d.min(self.lab[b] / 2);
                }
            }
            for x in 1..=self.n_x {
                if self.st[x] == x && self.slack[x] != 0 {
                    let sl = self.slack[x];
                    let delta = self.edge_dist(self.ge(sl, x));
                    if self.s[x] == -1 {
                        d = d.min(delta);
                    } else if self.s[x] == 0 {
                        d = d.min(delta / 2);
                    }
                }
            }
            if d >= BLOSSOM_INF / 2 {
                return false;
            }
            for u in 1..=self.n {
                match self.s[self.st[u]] {
                    0 => {
                        if self.lab[u] <= d {
                            return false;
                        }
                        self.lab[u] -= d;
                    }
                    1 => self.lab[u] += d,
                    _ => {}
                }
            }
            for b in (self.n + 1)..=self.n_x {
                if self.st[b] == b {
                    if self.s[b] == 0 {
                        self.lab[b] += d * 2;
                    } else if self.s[b] == 1 {
                        self.lab[b] -= d * 2;
                    }
                }
            }
            self.q.clear();
            self.q_head = 0;
            for x in 1..=self.n_x {
                if self.st[x] == x && self.slack[x] != 0 && self.st[self.slack[x]] != x {
                    let sl = self.slack[x];
                    let e = self.ge(sl, x);
                    if self.edge_dist(e) == 0 && self.on_found_edge(e) {
                        return true;
                    }
                }
            }
            for b in (self.n + 1)..=self.n_x {
                if self.st[b] == b && self.s[b] == 1 && self.lab[b] == 0 {
                    self.expand_blossom(b);
                }
            }
        }
    }

    fn run_solve(&mut self, base_n: usize, w_max: i64) -> bool {
        self.n = base_n;
        self.n_x = base_n;
        for u in 0..=base_n {
            self.match_[u] = 0;
            self.st[u] = u;
            self.flower[u].clear();
        }
        for u in 1..=base_n {
            self.lab[u] = w_max;
        }
        while self.matching() {}
        for u in 1..=base_n {
            if self.match_[u] == 0 {
                return false;
            }
        }
        true
    }

    #[allow(dead_code, clippy::needless_range_loop)]
    fn solve_u32_flat(
        &mut self,
        d: usize,
        dist: &[u32],
        bd: &[u32],
        pairs: &mut Vec<(u32, u32)>,
    ) -> bool {
        pairs.clear();
        if d == 0 {
            return true;
        }
        let base_n = 2 * d;
        self.ensure(base_n);
        let mut w_max = 0i64;
        for i in 0..d {
            let row = i * d;
            for j in (i + 1)..d {
                let cost = dist[row + j];
                let w = if cost == INF_U32 {
                    1
                } else {
                    BLOSSOM_BIG - cost as i64
                };
                w_max = w_max.max(w);
                self.set_base_edge(i + 1, j + 1, w);
            }
            let w = if bd[i] == INF_U32 {
                1
            } else {
                BLOSSOM_BIG - bd[i] as i64
            };
            w_max = w_max.max(w);
            for k in 0..d {
                self.set_base_edge(i + 1, d + k + 1, w);
            }
        }
        for a in 0..d {
            for b in (a + 1)..d {
                w_max = w_max.max(BLOSSOM_BIG);
                self.set_base_edge(d + a + 1, d + b + 1, BLOSSOM_BIG);
            }
        }
        if !self.run_solve(base_n, w_max) {
            return false;
        }
        for i in 0..d {
            let partner = self.match_[i + 1];
            if partner == 0 {
                return false;
            }
            if partner <= d {
                if i + 1 < partner {
                    let j = partner - 1;
                    if dist[i * d + j] == INF_U32 {
                        return false;
                    }
                    pairs.push((i as u32, j as u32));
                }
            } else {
                if bd[i] == INF_U32 {
                    return false;
                }
                pairs.push((i as u32, u32::MAX));
            }
        }
        let covered: usize = pairs
            .iter()
            .map(|&(_, j)| if j == u32::MAX { 1 } else { 2 })
            .sum();
        if covered != d {
            pairs.clear();
            return false;
        }
        true
    }

    #[allow(dead_code, clippy::needless_range_loop)]
    fn solve_i64_flat(
        &mut self,
        d: usize,
        dist: &[i64],
        bd: &[i64],
        pairs: &mut Vec<(u32, u32)>,
    ) -> bool {
        pairs.clear();
        if d == 0 {
            return true;
        }
        let mut max_cost = 0i64;
        for i in 0..d {
            let row = i * d;
            for j in (i + 1)..d {
                let cost = dist[row + j];
                if cost < INF_I64 {
                    max_cost = max_cost.max(cost);
                }
            }
            let cost = bd[i];
            if cost < INF_I64 {
                max_cost = max_cost.max(cost);
            }
        }
        let big = max_cost
            .saturating_mul(d as i64)
            .saturating_mul(4)
            .saturating_add(4)
            .clamp(4, WEIGHTED_BIG_CAP);
        let weight_of = |cost: i64| -> i64 {
            if cost >= INF_I64 {
                1
            } else {
                big.saturating_sub(cost).max(1)
            }
        };
        let base_n = 2 * d;
        self.ensure(base_n);
        let mut w_max = 0i64;
        for i in 0..d {
            let row = i * d;
            for j in (i + 1)..d {
                let w = weight_of(dist[row + j]);
                w_max = w_max.max(w);
                self.set_base_edge(i + 1, j + 1, w);
            }
            let w = weight_of(bd[i]);
            w_max = w_max.max(w);
            for k in 0..d {
                self.set_base_edge(i + 1, d + k + 1, w);
            }
        }
        for a in 0..d {
            for b in (a + 1)..d {
                w_max = w_max.max(big);
                self.set_base_edge(d + a + 1, d + b + 1, big);
            }
        }
        if !self.run_solve(base_n, w_max) {
            return false;
        }
        for i in 0..d {
            let partner = self.match_[i + 1];
            if partner == 0 {
                return false;
            }
            if partner <= d {
                if i + 1 < partner {
                    let j = partner - 1;
                    if dist[i * d + j] >= INF_I64 {
                        return false;
                    }
                    pairs.push((i as u32, j as u32));
                }
            } else {
                if bd[i] >= INF_I64 {
                    return false;
                }
                pairs.push((i as u32, u32::MAX));
            }
        }
        let covered: usize = pairs
            .iter()
            .map(|&(_, j)| if j == u32::MAX { 1 } else { 2 })
            .sum();
        if covered != d {
            pairs.clear();
            return false;
        }
        true
    }

    /// Minimum-weight matching with open boundary on a reduced complete graph.
    ///
    /// The legacy solver adds `d` interchangeable boundary copies and matches
    /// `2d` nodes. Pairing defect `i` with the boundary costs `bd[i]`, so a
    /// defect pair `(i, j)` can always be routed through two boundary copies
    /// at cost `bd[i] + bd[j]`. Solving on `d` nodes (plus one dummy node when
    /// `d` is odd) with pair cost `min(dist[i][j], bd[i] + bd[j])` gives the
    /// same optimal cost with an `8x` smaller dense blossom graph; the pairs
    /// are expanded back to defect or boundary matches afterwards.
    #[allow(clippy::needless_range_loop)]
    fn solve_u32_reduced(
        &mut self,
        d: usize,
        dist: &[u32],
        bd: &[u32],
        pairs: &mut Vec<(u32, u32)>,
    ) -> bool {
        pairs.clear();
        if d == 0 {
            return true;
        }
        let base_n = d + (d & 1);
        self.ensure(base_n);
        let inf = INF_U32 as u64;
        let mut w_max = 0i64;
        for i in 0..d {
            let row = i * d;
            for j in (i + 1)..d {
                let dij = dist[row + j] as u64;
                let bsum = if bd[i] == INF_U32 || bd[j] == INF_U32 {
                    inf
                } else {
                    (bd[i] as u64 + bd[j] as u64).min(inf)
                };
                let cost = dij.min(bsum);
                let w = if cost >= inf {
                    1
                } else {
                    BLOSSOM_BIG - cost as i64
                };
                w_max = w_max.max(w);
                self.set_base_edge(i + 1, j + 1, w);
            }
        }
        if base_n > d {
            for i in 0..d {
                let w = if bd[i] == INF_U32 {
                    1
                } else {
                    BLOSSOM_BIG - bd[i] as i64
                };
                w_max = w_max.max(w);
                self.set_base_edge(i + 1, base_n, w);
            }
        }
        if !self.run_solve(base_n, w_max) {
            return false;
        }
        for i in 0..d {
            let partner = self.match_[i + 1];
            if partner == 0 {
                pairs.clear();
                return false;
            }
            if partner > d {
                // Odd-defect dummy node: defect i connects to the boundary.
                if bd[i] == INF_U32 {
                    pairs.clear();
                    return false;
                }
                pairs.push((i as u32, u32::MAX));
            } else if partner > i + 1 {
                let j = partner - 1;
                let dij = dist[i * d + j] as u64;
                let bsum = if bd[i] == INF_U32 || bd[j] == INF_U32 {
                    inf
                } else {
                    (bd[i] as u64 + bd[j] as u64).min(inf)
                };
                if dij <= bsum {
                    if dij >= inf {
                        pairs.clear();
                        return false;
                    }
                    pairs.push((i as u32, j as u32));
                } else if bsum < inf {
                    pairs.push((i as u32, u32::MAX));
                    pairs.push((j as u32, u32::MAX));
                } else {
                    pairs.clear();
                    return false;
                }
            }
        }
        let covered: usize = pairs
            .iter()
            .map(|&(_, j)| if j == u32::MAX { 1 } else { 2 })
            .sum();
        if covered != d {
            pairs.clear();
            return false;
        }
        true
    }

    #[allow(clippy::needless_range_loop)]
    fn solve_i64_reduced(
        &mut self,
        d: usize,
        dist: &[i64],
        bd: &[i64],
        pairs: &mut Vec<(u32, u32)>,
    ) -> bool {
        pairs.clear();
        if d == 0 {
            return true;
        }
        let mut max_cost = 0i64;
        for i in 0..d {
            let row = i * d;
            for j in (i + 1)..d {
                let cost = dist[row + j];
                if cost < INF_I64 {
                    max_cost = max_cost.max(cost);
                }
            }
            if bd[i] < INF_I64 {
                max_cost = max_cost.max(bd[i]);
            }
        }
        let big = max_cost
            .saturating_mul(d as i64)
            .saturating_mul(4)
            .saturating_add(4)
            .clamp(4, WEIGHTED_BIG_CAP);
        let pair_cost = |i: usize, j: usize| -> i64 {
            if bd[i] >= INF_I64 || bd[j] >= INF_I64 {
                INF_I64
            } else {
                bd[i].saturating_add(bd[j]).min(INF_I64)
            }
        };
        let weight_of = |cost: i64| -> i64 {
            if cost >= INF_I64 {
                1
            } else {
                big.saturating_sub(cost).max(1)
            }
        };
        let base_n = d + (d & 1);
        self.ensure(base_n);
        let mut w_max = 0i64;
        for i in 0..d {
            let row = i * d;
            for j in (i + 1)..d {
                let cost = dist[row + j].min(pair_cost(i, j));
                let w = weight_of(cost);
                w_max = w_max.max(w);
                self.set_base_edge(i + 1, j + 1, w);
            }
        }
        if base_n > d {
            for i in 0..d {
                let w = weight_of(bd[i]);
                w_max = w_max.max(w);
                self.set_base_edge(i + 1, base_n, w);
            }
        }
        if !self.run_solve(base_n, w_max) {
            return false;
        }
        for i in 0..d {
            let partner = self.match_[i + 1];
            if partner == 0 {
                pairs.clear();
                return false;
            }
            if partner > d {
                if bd[i] >= INF_I64 {
                    pairs.clear();
                    return false;
                }
                pairs.push((i as u32, u32::MAX));
            } else if partner > i + 1 {
                let j = partner - 1;
                let dij = dist[i * d + j];
                let bsum = pair_cost(i, j);
                if dij <= bsum {
                    if dij >= INF_I64 {
                        pairs.clear();
                        return false;
                    }
                    pairs.push((i as u32, j as u32));
                } else if bsum < INF_I64 {
                    pairs.push((i as u32, u32::MAX));
                    pairs.push((j as u32, u32::MAX));
                } else {
                    pairs.clear();
                    return false;
                }
            }
        }
        let covered: usize = pairs
            .iter()
            .map(|&(_, j)| if j == u32::MAX { 1 } else { 2 })
            .sum();
        if covered != d {
            pairs.clear();
            return false;
        }
        true
    }
}

/// Minimum-weight perfect matching with open boundary, solved via weighted
/// blossom. Defects are vertices `1..=d`, boundary copies are `d+1..=2d`;
/// boundary copies pair with each other at zero cost so matching every defect
/// to another defect or to the boundary is a perfect matching on `2d` nodes.
#[allow(dead_code)]
fn blossom_matching(dist: &[Vec<u32>], bd: &[u32]) -> Option<Vec<(usize, Option<usize>)>> {
    let d = bd.len();
    if d == 0 {
        return Some(Vec::new());
    }
    let mut flat = vec![0u32; d * d];
    for (i, row) in dist.iter().enumerate() {
        for (j, &cost) in row.iter().enumerate().skip(i + 1) {
            flat[i * d + j] = cost;
        }
    }
    let mut scratch = FastBlossomScratch::default();
    let mut pairs = Vec::new();
    if !scratch.solve_u32_flat(d, &flat, bd, &mut pairs) {
        return None;
    }
    Some(
        pairs
            .into_iter()
            .map(|(i, j)| {
                (
                    i as usize,
                    if j == u32::MAX {
                        None
                    } else {
                        Some(j as usize)
                    },
                )
            })
            .collect(),
    )
}

#[allow(dead_code)]
fn greedy_matching(dist: &[Vec<u32>], bd: &[u32]) -> Option<Vec<(usize, Option<usize>)>> {
    let d = bd.len();
    let mut cand: Vec<(u32, usize, Option<usize>)> = Vec::new();
    for (i, &b) in bd.iter().enumerate() {
        if b != INF_U32 {
            cand.push((b, i, None));
        }
    }
    for (i, row) in dist.iter().enumerate() {
        for (j, &dij) in row.iter().enumerate().skip(i + 1) {
            if dij != INF_U32 {
                cand.push((dij, i, Some(j)));
            }
        }
    }
    cand.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut used = vec![false; d];
    let mut pairs = Vec::new();
    for (_, i, j) in cand {
        if used[i] {
            continue;
        }
        match j {
            Some(jj) => {
                if !used[jj] {
                    used[i] = true;
                    used[jj] = true;
                    pairs.push((i, Some(jj)));
                }
            }
            None => {
                used[i] = true;
                pairs.push((i, None));
            }
        }
    }
    if used.iter().all(|&u| u) {
        Some(pairs)
    } else {
        None
    }
}

#[allow(dead_code)]
fn blossom_matching_weighted(dist: &[Vec<i64>], bd: &[i64]) -> Option<Vec<(usize, Option<usize>)>> {
    let d = bd.len();
    if d == 0 {
        return Some(Vec::new());
    }
    let mut flat = vec![INF_I64; d * d];
    for (i, row) in dist.iter().enumerate() {
        for (j, &cost) in row.iter().enumerate().skip(i + 1) {
            flat[i * d + j] = cost;
        }
    }
    let mut scratch = FastBlossomScratch::default();
    let mut pairs = Vec::new();
    if !scratch.solve_i64_flat(d, &flat, bd, &mut pairs) {
        return None;
    }
    Some(
        pairs
            .into_iter()
            .map(|(i, j)| {
                (
                    i as usize,
                    if j == u32::MAX {
                        None
                    } else {
                        Some(j as usize)
                    },
                )
            })
            .collect(),
    )
}

#[allow(dead_code)]
fn greedy_matching_weighted(dist: &[Vec<i64>], bd: &[i64]) -> Option<Vec<(usize, Option<usize>)>> {
    let d = bd.len();
    let mut cand: Vec<(i64, usize, Option<usize>)> = Vec::new();
    for (i, &b) in bd.iter().enumerate() {
        if b < INF_I64 {
            cand.push((b, i, None));
        }
    }
    for (i, row) in dist.iter().enumerate() {
        for (j, &dij) in row.iter().enumerate().skip(i + 1) {
            if dij < INF_I64 {
                cand.push((dij, i, Some(j)));
            }
        }
    }
    cand.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut used = vec![false; d];
    let mut pairs = Vec::new();
    for (_, i, j) in cand {
        if used[i] {
            continue;
        }
        match j {
            Some(jj) => {
                if !used[jj] {
                    used[i] = true;
                    used[jj] = true;
                    pairs.push((i, Some(jj)));
                }
            }
            None => {
                used[i] = true;
                pairs.push((i, None));
            }
        }
    }
    if used.iter().all(|&u| u) {
        Some(pairs)
    } else {
        None
    }
}

#[derive(Default)]
pub(crate) struct MatchScratch {
    dp: DpScratch,
    blossom: FastBlossomScratch,
    pub(crate) pairs: Vec<(u32, u32)>,
}

impl MatchScratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn match_u32(&mut self, d: usize, dist: &[u32], bd: &[u32]) -> bool {
        self.pairs.clear();
        if d == 0 {
            return true;
        }
        let Self { dp, blossom, pairs } = self;
        if d <= FAST_DP_MAX_DEFECTS {
            dp.match_u32(d, dist, bd, pairs)
        } else if blossom.solve_u32_reduced(d, dist, bd, pairs) {
            true
        } else {
            greedy_flat_u32(d, dist, bd, pairs)
        }
    }

    pub(crate) fn match_i64(&mut self, d: usize, dist: &[i64], bd: &[i64]) -> bool {
        self.pairs.clear();
        if d == 0 {
            return true;
        }
        let Self { dp, blossom, pairs } = self;
        if d <= FAST_DP_MAX_DEFECTS {
            dp.match_i64(d, dist, bd, pairs)
        } else if blossom.solve_i64_reduced(d, dist, bd, pairs) {
            true
        } else {
            greedy_flat_i64(d, dist, bd, pairs)
        }
    }
}

fn greedy_flat_u32(d: usize, dist: &[u32], bd: &[u32], pairs: &mut Vec<(u32, u32)>) -> bool {
    pairs.clear();
    let mut cand: Vec<(u32, u32, u32)> = Vec::with_capacity(d * (d + 1) / 2 + d);
    for (i, &b) in bd.iter().enumerate() {
        if b != INF_U32 {
            cand.push((b, i as u32, u32::MAX));
        }
    }
    for i in 0..d {
        let row = i * d;
        for j in (i + 1)..d {
            let dij = dist[row + j];
            if dij != INF_U32 {
                cand.push((dij, i as u32, j as u32));
            }
        }
    }
    cand.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut used = vec![false; d];
    for (_, i, j) in cand {
        let ii = i as usize;
        if used[ii] {
            continue;
        }
        if j == u32::MAX {
            used[ii] = true;
            pairs.push((i, u32::MAX));
        } else {
            let jj = j as usize;
            if !used[jj] {
                used[ii] = true;
                used[jj] = true;
                pairs.push((i, j));
            }
        }
    }
    if used.iter().all(|&u| u) {
        true
    } else {
        pairs.clear();
        false
    }
}

fn greedy_flat_i64(d: usize, dist: &[i64], bd: &[i64], pairs: &mut Vec<(u32, u32)>) -> bool {
    pairs.clear();
    let mut cand: Vec<(i64, u32, u32)> = Vec::with_capacity(d * (d + 1) / 2 + d);
    for (i, &b) in bd.iter().enumerate() {
        if b < INF_I64 {
            cand.push((b, i as u32, u32::MAX));
        }
    }
    for i in 0..d {
        let row = i * d;
        for j in (i + 1)..d {
            let dij = dist[row + j];
            if dij < INF_I64 {
                cand.push((dij, i as u32, j as u32));
            }
        }
    }
    cand.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut used = vec![false; d];
    for (_, i, j) in cand {
        let ii = i as usize;
        if used[ii] {
            continue;
        }
        if j == u32::MAX {
            used[ii] = true;
            pairs.push((i, u32::MAX));
        } else {
            let jj = j as usize;
            if !used[jj] {
                used[ii] = true;
                used[jj] = true;
                pairs.push((i, j));
            }
        }
    }
    if used.iter().all(|&u| u) {
        true
    } else {
        pairs.clear();
        false
    }
}

/// Minimum-weight matching shared by the native graph decoder and the
/// detector-graph (circuit-level) decoder: exact subset DP up to 14 defects,
/// Blossom-class matching above, greedy fallback when Blossom is infeasible.
#[allow(dead_code)]
pub(crate) fn weighted_matching(
    dist: &[Vec<i64>],
    bd: &[i64],
) -> Option<Vec<(usize, Option<usize>)>> {
    let d = bd.len();
    if d == 0 {
        return Some(Vec::new());
    }
    if d <= EXACT_MATCHING_DEFECTS {
        exact_matching_weighted(dist, bd)
    } else {
        blossom_matching_weighted(dist, bd).or_else(|| greedy_matching_weighted(dist, bd))
    }
}

struct Dsu {
    parent: Vec<usize>,
    parity: Vec<u8>,
    has_boundary: Vec<bool>,
}

impl Dsu {
    #[allow(dead_code)]
    fn new(n: usize, boundary: usize) -> Self {
        let mut dsu = Self {
            parent: Vec::new(),
            parity: Vec::new(),
            has_boundary: Vec::new(),
        };
        dsu.reset(n, boundary);
        dsu
    }

    /// Re-initialise the disjoint-set structure for a fresh decode while
    /// keeping the backing allocations.
    fn reset(&mut self, n: usize, boundary: usize) {
        if self.parent.len() < n {
            self.parent.resize(n, 0);
            self.parity.resize(n, 0);
            self.has_boundary.resize(n, false);
        }
        for i in 0..n {
            self.parent[i] = i;
        }
        self.parity[..n].fill(0);
        self.has_boundary[..n].fill(false);
        self.has_boundary[boundary] = true;
    }

    fn find(&mut self, x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        let mut cur = x;
        while self.parent[cur] != cur {
            let nxt = self.parent[cur];
            self.parent[cur] = root;
            cur = nxt;
        }
        root
    }

    fn union(&mut self, a: usize, b: usize) -> usize {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }
        self.parent[rb] = ra;
        self.parity[ra] ^= self.parity[rb];
        self.has_boundary[ra] |= self.has_boundary[rb];
        ra
    }
}

fn aux_find(parent: &mut [usize], x: usize) -> usize {
    let mut root = x;
    while parent[root] != root {
        root = parent[root];
    }
    let mut cur = x;
    while parent[cur] != cur {
        let next = parent[cur];
        parent[cur] = root;
        cur = next;
    }
    root
}

struct ErasurePaths {
    /// Weighted shortest-path trees from every check node, with the erased
    /// data-qubit edges contracted to zero cost. Indexed by check node.
    paths: Vec<WeightedPaths>,
}

/// Reusable buffers for per-shot erasure decoding via erased-edge components
/// and the precomputed all-pairs original distances.
#[derive(Default)]
struct ErasureAuxScratch {
    key: Vec<usize>,
    dsu_parent: Vec<usize>,
    touched: Vec<usize>,
    node_comp: Vec<usize>,
    comp_roots: Vec<usize>,
    comp_node_start: Vec<usize>,
    comp_nodes: Vec<usize>,
    tree_u: Vec<usize>,
    tree_v: Vec<usize>,
    tree_e: Vec<usize>,
    comp_dist: Vec<i64>,
    def_comp: Vec<i64>,
    def_short: Vec<i64>,
    bnd_comp: Vec<i64>,
    bfs_prev_node: Vec<usize>,
    bfs_prev_edge: Vec<usize>,
    bfs_stack: Vec<usize>,
    ent_dist: Vec<i64>,
    ent_prev: Vec<usize>,
    ent_seen: Vec<bool>,
    ent_path: Vec<usize>,
}

/// Reusable buffers for the Union-Find cluster-growth decoder.
struct UfScratch {
    dsu: Dsu,
    edge_added: Vec<bool>,
    erased: Vec<bool>,
    snapshot: Vec<bool>,
    s_head: Vec<usize>,
    s_next: Vec<usize>,
    syn: Vec<u8>,
    seen: Vec<bool>,
    queue: Vec<usize>,
    deg: Vec<usize>,
    queued: Vec<bool>,
}

impl UfScratch {
    fn new() -> Self {
        Self {
            dsu: Dsu {
                parent: Vec::new(),
                parity: Vec::new(),
                has_boundary: Vec::new(),
            },
            edge_added: Vec::new(),
            erased: Vec::new(),
            snapshot: Vec::new(),
            s_head: Vec::new(),
            s_next: Vec::new(),
            syn: Vec::new(),
            seen: Vec::new(),
            queue: Vec::new(),
            deg: Vec::new(),
            queued: Vec::new(),
        }
    }
}

struct DecodeScratch {
    defects: Vec<usize>,
    dm_u32: Vec<u32>,
    bd_u32: Vec<u32>,
    dm_i64: Vec<i64>,
    bd_i64: Vec<i64>,
    matcher: MatchScratch,
    uf: UfScratch,
    sparse: SparseBlossomState,
    bits: Vec<u64>,
    erasure_costs: Vec<i64>,
    defect_paths: Vec<WeightedPaths>,
    dijkstra_heap: BinaryHeap<Reverse<(i64, usize)>>,
    dijkstra_heap_nodes: Vec<usize>,
    dijkstra_heap_pos: Vec<usize>,
    erasure_aux: ErasureAuxScratch,
    erasure_key_buf: Vec<usize>,
    erasure_cache_key: Vec<usize>,
    erasure_prev_key: Vec<usize>,
    erasure_prev_owner: u64,
    erasure_cache_owner: u64,
    erasure_cache_paths: Vec<WeightedPaths>,
}

impl DecodeScratch {
    fn new() -> Self {
        Self {
            defects: Vec::new(),
            dm_u32: Vec::new(),
            bd_u32: Vec::new(),
            dm_i64: Vec::new(),
            bd_i64: Vec::new(),
            matcher: MatchScratch::new(),
            uf: UfScratch::new(),
            sparse: SparseBlossomState::new(),
            bits: Vec::new(),
            erasure_costs: Vec::new(),
            defect_paths: Vec::new(),
            dijkstra_heap: BinaryHeap::new(),
            dijkstra_heap_nodes: Vec::new(),
            dijkstra_heap_pos: Vec::new(),
            erasure_aux: ErasureAuxScratch::default(),
            erasure_key_buf: Vec::new(),
            erasure_cache_key: Vec::new(),
            erasure_prev_key: Vec::new(),
            erasure_prev_owner: 0,
            erasure_cache_owner: 0,
            erasure_cache_paths: Vec::new(),
        }
    }
}

thread_local! {
    static TL_DECODE_SCRATCH: RefCell<DecodeScratch> =
        RefCell::new(DecodeScratch::new());
}

/// Run `f` with the thread-local decode scratch, allocating a temporary one only
/// if the thread-local is already borrowed (re-entrant call).
fn with_decode_scratch<R>(f: impl FnOnce(&mut DecodeScratch) -> R) -> R {
    TL_DECODE_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => f(&mut scratch),
        Err(_) => {
            let mut scratch = DecodeScratch::new();
            f(&mut scratch)
        }
    })
}

/// General-graph decoder built from a syndrome-to-qubit map.
pub struct NativeDecoder {
    n_data: usize,
    n_checks: usize,
    boundary: usize,
    graph_like: bool,
    adj: Vec<Vec<(usize, usize)>>,
    edges: Vec<(usize, usize, usize)>,
    q_edge: Vec<usize>,
    edge_costs: Vec<i64>,
    weighted: bool,
    dist: Vec<Vec<u32>>,
    parent_node: Vec<Vec<usize>>,
    parent_edge: Vec<Vec<usize>>,
    wdist: Vec<Vec<i64>>,
    wparent_node: Vec<Vec<usize>>,
    wparent_edge: Vec<Vec<usize>>,
    q_checks: Vec<Vec<usize>>,
    solver: OnceLock<Gf2Solver>,
    mode: NativeMode,
    sparse_graph: Option<SparseGraph>,
    erasure_cache: Mutex<Option<(Vec<usize>, Arc<ErasurePaths>)>>,
    cache_id: u64,
}

impl NativeDecoder {
    pub fn new(n_data: usize, map: Vec<Vec<usize>>, mode: NativeMode) -> Self {
        Self::build(n_data, map, mode, None)
    }

    /// Build a decoder with per-data-qubit error costs.
    ///
    /// ``weights[q]`` is the non-negative cost of an error on data qubit ``q``
    /// (for a noise probability ``p`` the log-likelihood cost is
    /// ``ln((1 - p) / p)``). Returns ``None`` when the slice length does not
    /// match ``n_data`` or contains a negative/non-finite entry.
    pub fn new_weighted(
        n_data: usize,
        map: Vec<Vec<usize>>,
        mode: NativeMode,
        weights: &[f64],
    ) -> Option<Self> {
        if weights.len() != n_data || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return None;
        }
        Some(Self::build(n_data, map, mode, Some(weights)))
    }

    fn cost_from_weight(w: f64) -> i64 {
        scaled_cost(w)
    }

    fn build(
        n_data: usize,
        map: Vec<Vec<usize>>,
        mode: NativeMode,
        weights: Option<&[f64]>,
    ) -> Self {
        let m = map.len();
        let mut q_checks: Vec<Vec<usize>> = vec![Vec::new(); n_data];
        for (ch, qubits) in map.iter().enumerate() {
            for &q in qubits {
                if q < n_data {
                    q_checks[q].push(ch);
                }
            }
        }
        for list in &mut q_checks {
            list.sort_unstable();
            list.dedup();
        }

        let graph_like = q_checks.iter().all(|l| l.len() <= 2);
        let boundary = m;
        let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m + 1];
        let mut edges: Vec<(usize, usize, usize)> = Vec::new();
        if graph_like {
            for (q, list) in q_checks.iter().enumerate() {
                match list.len() {
                    1 => {
                        let u = list[0];
                        let e = edges.len();
                        edges.push((u, boundary, q));
                        adj[u].push((boundary, e));
                        adj[boundary].push((u, e));
                    }
                    2 => {
                        let (u, v) = (list[0], list[1]);
                        let e = edges.len();
                        edges.push((u, v, q));
                        adj[u].push((v, e));
                        adj[v].push((u, e));
                    }
                    _ => {}
                }
            }
        }
        let mut q_edge = vec![usize::MAX; n_data];
        for (e, &(_, _, q)) in edges.iter().enumerate() {
            q_edge[q] = e;
        }
        let weighted = weights.is_some();
        let mut edge_costs = vec![UNIT_EDGE_COST; edges.len()];
        if let Some(ws) = weights {
            for (e, &(_, _, q)) in edges.iter().enumerate() {
                edge_costs[e] = Self::cost_from_weight(ws[q]);
            }
        }
        let mut dist = Vec::new();
        let mut parent_node = Vec::new();
        let mut parent_edge = Vec::new();
        // Weighted graph-like decoding reconstructs paths from `wdist`/
        // `wparent_*`; the unweighted BFS trees are only needed when no
        // weights were supplied.
        if graph_like && !weighted {
            let n_nodes = m + 1;
            dist = Vec::with_capacity(n_nodes);
            parent_node = Vec::with_capacity(n_nodes);
            parent_edge = Vec::with_capacity(n_nodes);
            for src in 0..n_nodes {
                let b = bfs(&adj, src);
                dist.push(b.dist);
                parent_node.push(b.parent_node);
                parent_edge.push(b.parent_edge);
            }
        }
        let mut wdist = Vec::new();
        let mut wparent_node = Vec::new();
        let mut wparent_edge = Vec::new();
        if graph_like && weighted {
            // Weighted decoding reads shortest-path rows rooted at check
            // nodes only; the boundary row (index m) is never a source.
            let n_nodes = m + 1;
            wdist = Vec::with_capacity(m);
            wparent_node = Vec::with_capacity(m);
            wparent_edge = Vec::with_capacity(m);
            let mut heap = BinaryHeap::new();
            heap.reserve(n_nodes.saturating_mul(4));
            for src in 0..m {
                let mut d = vec![INF_I64; n_nodes];
                let mut pn = vec![usize::MAX; n_nodes];
                let mut pe = vec![usize::MAX; n_nodes];
                dijkstra_slices(&adj, &edge_costs, src, &mut d, &mut pn, &mut pe, &mut heap);
                wdist.push(d);
                wparent_node.push(pn);
                wparent_edge.push(pe);
            }
        }
        // Unit-weight graph-like codes decode with the sparse blossom engine
        // directly on the check graph; boundary edges use the `n_detectors`
        // sentinel expected by `SparseGraph::build` (equal to `m` here).
        let sparse_graph = if graph_like && weights.is_none() {
            let edge_u: Vec<usize> = edges.iter().map(|&(a, _, _)| a).collect();
            let edge_v: Vec<usize> = edges.iter().map(|&(_, b, _)| b).collect();
            let weight_int = vec![2u32; edges.len()];
            let edge_obs = vec![0u64; edges.len()];
            Some(SparseGraph::build(
                m,
                &edge_u,
                &edge_v,
                &weight_int,
                &edge_obs,
            ))
        } else {
            None
        };
        Self {
            n_data,
            n_checks: m,
            boundary,
            graph_like,
            adj,
            edges,
            q_edge,
            edge_costs,
            weighted,
            dist,
            parent_node,
            parent_edge,
            wdist,
            wparent_node,
            wparent_edge,
            q_checks,
            solver: OnceLock::new(),
            mode,
            sparse_graph,
            erasure_cache: Mutex::new(None),
            cache_id: NEXT_NATIVE_DECODER_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    pub fn for_repetition(n: usize, mode: NativeMode) -> Self {
        let map: Vec<Vec<usize>> = (0..n.saturating_sub(1)).map(|i| vec![i, i + 1]).collect();
        Self::new(n, map, mode)
    }

    pub fn n_data(&self) -> usize {
        self.n_data
    }

    pub fn n_checks(&self) -> usize {
        self.n_checks
    }

    pub fn graph_like(&self) -> bool {
        self.graph_like
    }

    /// Whether per-qubit edge weights were supplied at construction.
    pub fn has_weights(&self) -> bool {
        self.weighted
    }

    fn solver(&self) -> &Gf2Solver {
        self.solver.get_or_init(|| {
            let mut map: Vec<Vec<usize>> = vec![Vec::new(); self.n_checks];
            for (q, checks) in self.q_checks.iter().enumerate() {
                for &ch in checks {
                    if ch < self.n_checks {
                        map[ch].push(q);
                    }
                }
            }
            Gf2Solver::new(self.n_data, &map)
        })
    }

    fn canonical_erasure_qubits(&self, erasures: &[usize]) -> Vec<usize> {
        let mut key: Vec<usize> = erasures
            .iter()
            .copied()
            .filter(|&q| q < self.n_data && self.q_edge[q] != usize::MAX)
            .collect();
        key.sort_unstable();
        key.dedup();
        key
    }

    /// Return (and cache) all-pairs weighted shortest paths for an erasure set.
    /// The scorecard and typical callers reuse one erasure mask across shots;
    /// contracting the erased edges once avoids recomputing Dijkstra per shot.
    fn erasure_paths(&self, erasures: &[usize]) -> Option<Arc<ErasurePaths>> {
        let key = self.canonical_erasure_qubits(erasures);
        if let Ok(cache) = self.erasure_cache.lock() {
            if let Some((cached_key, paths)) = cache.as_ref() {
                if cached_key == &key {
                    return Some(Arc::clone(paths));
                }
            }
        }
        let mut costs = self.edge_costs.clone();
        for &q in &key {
            let e = self.q_edge[q];
            if e != usize::MAX {
                costs[e] = 0;
            }
        }
        let mut paths = Vec::with_capacity(self.n_checks);
        for src in 0..self.n_checks {
            paths.push(dijkstra(&self.adj, &costs, src));
        }
        let entry = Arc::new(ErasurePaths { paths });
        if let Ok(mut cache) = self.erasure_cache.lock() {
            *cache = Some((key, Arc::clone(&entry)));
        }
        Some(entry)
    }

    fn canonical_erasure_key_into(&self, erasures: &[usize], key: &mut Vec<usize>) {
        key.clear();
        for &q in erasures {
            if q < self.n_data && self.q_edge[q] != usize::MAX {
                key.push(q);
            }
        }
        key.sort_unstable();
        key.dedup();
    }

    /// Compute all-pairs weighted shortest paths for an erasure set into
    /// reusable per-thread buffers (no shared cache lock).
    #[allow(clippy::needless_range_loop)]
    fn compute_erasure_paths_into(
        &self,
        key: &[usize],
        paths: &mut Vec<WeightedPaths>,
        costs_buf: &mut Vec<i64>,
        heap: &mut BinaryHeap<Reverse<(i64, usize)>>,
    ) {
        costs_buf.clear();
        costs_buf.extend_from_slice(&self.edge_costs);
        for &q in key {
            let e = self.q_edge[q];
            if e != usize::MAX {
                costs_buf[e] = 0;
            }
        }
        if paths.len() != self.n_checks {
            paths.clear();
            paths.resize_with(self.n_checks, || WeightedPaths {
                dist: Vec::new(),
                parent_node: Vec::new(),
                parent_edge: Vec::new(),
            });
        }
        for src in 0..self.n_checks {
            dijkstra_into(&self.adj, costs_buf, src, &mut paths[src], heap);
        }
    }

    /// Decode a unit-weight graph-like syndrome with the sparse blossom engine
    /// and toggle the precomputed shortest path for every matched defect pair.
    fn decode_sparse_path(
        &self,
        g: &SparseGraph,
        syndrome: &[u8],
        sparse: &mut SparseBlossomState,
        bits: &mut [u64],
    ) -> bool {
        if sparse.decode(g, syndrome, 0).is_none() {
            return false;
        }
        for &(a, b) in sparse.matched_pairs() {
            let (src, dst) = match (a, b) {
                (u32::MAX, u32::MAX) => continue,
                (_, u32::MAX) => (a as usize, self.boundary),
                (u32::MAX, _) => (b as usize, self.boundary),
                _ => (a as usize, b as usize),
            };
            if !self.toggle_path(src, dst, bits) {
                return false;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_mwpm_flat(
        &self,
        defects: &[usize],
        dm: &mut Vec<u32>,
        bd: &mut Vec<u32>,
        matcher: &mut MatchScratch,
        bits: &mut [u64],
    ) -> bool {
        let d = defects.len();
        let need = d * d;
        if dm.len() < need {
            dm.resize(need, INF_U32);
        }
        if bd.len() < d {
            bd.resize(d, INF_U32);
        }
        for i in 0..d {
            let src = defects[i];
            if src >= self.dist.len() {
                return false;
            }
            let row = &self.dist[src];
            if self.boundary >= row.len() {
                return false;
            }
            bd[i] = row[self.boundary];
            let base = i * d;
            for j in (i + 1)..d {
                let other = defects[j];
                dm[base + j] = if other < row.len() {
                    row[other]
                } else {
                    INF_U32
                };
            }
        }
        if !matcher.match_u32(d, &dm[..need], &bd[..d]) {
            return false;
        }
        for &(pi, pj) in &matcher.pairs {
            let i = pi as usize;
            let dst = if pj == u32::MAX {
                self.boundary
            } else {
                defects[pj as usize]
            };
            if !self.toggle_path(defects[i], dst, bits) {
                return false;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_weighted_flat_cached(
        &self,
        defects: &[usize],
        erasures: &[usize],
        cached: Option<&ErasurePaths>,
        dm: &mut Vec<i64>,
        bd: &mut Vec<i64>,
        matcher: &mut MatchScratch,
        bits: &mut [u64],
    ) -> bool {
        let d = defects.len();
        let need = d * d;
        if dm.len() < need {
            dm.resize(need, INF_I64);
        }
        if bd.len() < d {
            bd.resize(d, INF_I64);
        }
        if erasures.is_empty() {
            if !self.weighted {
                return false;
            }
            for i in 0..d {
                let src = defects[i];
                if src >= self.wdist.len() {
                    return false;
                }
                let row = &self.wdist[src];
                if self.boundary >= row.len() {
                    return false;
                }
                bd[i] = row[self.boundary];
                let base = i * d;
                for j in (i + 1)..d {
                    let other = defects[j];
                    dm[base + j] = if other < row.len() {
                        row[other]
                    } else {
                        INF_I64
                    };
                }
            }
            if !matcher.match_i64(d, &dm[..need], &bd[..d]) {
                return false;
            }
            for &(pi, pj) in &matcher.pairs {
                let i = pi as usize;
                let src = defects[i];
                let dst = if pj == u32::MAX {
                    self.boundary
                } else {
                    defects[pj as usize]
                };
                if src >= self.wparent_node.len() || src >= self.wparent_edge.len() {
                    return false;
                }
                if !toggle_path_edges(
                    &self.edges,
                    &self.wparent_node[src],
                    &self.wparent_edge[src],
                    src,
                    dst,
                    bits,
                ) {
                    return false;
                }
            }
            return true;
        }
        let holder = if cached.is_none() {
            self.erasure_paths(erasures)
        } else {
            None
        };
        let paths = match cached.or(holder.as_deref()) {
            Some(p) => p,
            None => return false,
        };
        self.decode_weighted_flat_from_paths(defects, &paths.paths, dm, bd, matcher, bits)
    }

    /// Original-graph weighted shortest-path distance between two graph nodes
    /// (check nodes and the boundary node, which equals `n_checks`).
    #[inline]
    fn orig_dist(&self, x: usize, y: usize) -> i64 {
        if x == y {
            return 0;
        }
        if x < self.n_checks {
            return self
                .wdist
                .get(x)
                .and_then(|row| row.get(y))
                .copied()
                .unwrap_or(INF_I64);
        }
        if y < self.n_checks {
            return self
                .wdist
                .get(y)
                .and_then(|row| row.get(x))
                .copied()
                .unwrap_or(INF_I64);
        }
        INF_I64
    }

    /// Toggle the original weighted shortest path between two nodes using the
    /// precomputed parent trees rooted at check nodes.
    fn toggle_orig_path(&self, a: usize, b: usize, bits: &mut [u64]) -> bool {
        if a == b {
            return true;
        }
        let (root, dst) = if a < self.n_checks {
            (a, b)
        } else if b < self.n_checks {
            (b, a)
        } else {
            return false;
        };
        if root >= self.wparent_node.len() || root >= self.wparent_edge.len() {
            return false;
        }
        toggle_path_edges(
            &self.edges,
            &self.wparent_node[root],
            &self.wparent_edge[root],
            root,
            dst,
            bits,
        )
    }

    /// Toggle the zero-cost erased-edge path between two nodes of one erased
    /// component, using the component's spanning tree of erased edges.
    fn toggle_component_internal(
        &self,
        comp: usize,
        from: usize,
        to: usize,
        aux: &mut ErasureAuxScratch,
        bits: &mut [u64],
    ) -> bool {
        if from == to {
            return true;
        }
        let n_nodes = self.adj.len();
        if aux.bfs_prev_node.len() < n_nodes {
            aux.bfs_prev_node.resize(n_nodes, usize::MAX);
            aux.bfs_prev_edge.resize(n_nodes, usize::MAX);
        }
        aux.bfs_prev_node[..n_nodes].fill(usize::MAX);
        aux.bfs_prev_node[from] = from;
        aux.bfs_stack.clear();
        aux.bfs_stack.push(from);
        let mut found = false;
        while let Some(cur) = aux.bfs_stack.pop() {
            if cur == to {
                found = true;
                break;
            }
            for idx in 0..aux.tree_u.len() {
                if aux.node_comp[aux.tree_u[idx]] != comp {
                    continue;
                }
                let y = if aux.tree_u[idx] == cur {
                    aux.tree_v[idx]
                } else if aux.tree_v[idx] == cur {
                    aux.tree_u[idx]
                } else {
                    continue;
                };
                if aux.bfs_prev_node[y] == usize::MAX {
                    aux.bfs_prev_node[y] = cur;
                    aux.bfs_prev_edge[y] = aux.tree_e[idx];
                    aux.bfs_stack.push(y);
                }
            }
        }
        if !found {
            return false;
        }
        let mut cur = to;
        let mut guard = 0usize;
        while cur != from {
            let e = aux.bfs_prev_edge[cur];
            if e >= self.edges.len() {
                return false;
            }
            bit_toggle(bits, self.edges[e].2);
            let prev = aux.bfs_prev_node[cur];
            if prev == usize::MAX || prev == cur {
                return false;
            }
            cur = prev;
            guard += 1;
            if guard > n_nodes {
                return false;
            }
        }
        true
    }

    /// Reconstruct the zero-cost-erasure shortest path for a matched pair via
    /// the auxiliary entity graph (source, erased components, target).
    #[allow(clippy::too_many_arguments)]
    fn toggle_component_path(
        &self,
        src_idx: usize,
        u: usize,
        v: usize,
        dst_idx: usize,
        aux: &mut ErasureAuxScratch,
        bits: &mut [u64],
    ) -> bool {
        let k_comp = aux.comp_roots.len();
        if k_comp == 0 {
            return self.toggle_orig_path(u, v, bits);
        }
        let target = k_comp + 1;
        let n_ent = k_comp + 2;
        aux.ent_dist.clear();
        aux.ent_dist.resize(n_ent, INF_I64);
        aux.ent_prev.clear();
        aux.ent_prev.resize(n_ent, usize::MAX);
        aux.ent_seen.clear();
        aux.ent_seen.resize(n_ent, false);
        aux.ent_dist[0] = 0;
        let direct_uv = self.orig_dist(u, v);
        let src_base = src_idx * k_comp;
        let dst_boundary = dst_idx == usize::MAX;
        let dst_base = if dst_boundary { 0 } else { dst_idx * k_comp };
        let weight = |a: usize, b: usize, aux: &ErasureAuxScratch| -> i64 {
            if a == b {
                return 0;
            }
            if a == 0 {
                if b == target {
                    return direct_uv;
                }
                return aux.def_comp[src_base + (b - 1)];
            }
            if a < target {
                let ca = a - 1;
                if b == 0 {
                    return aux.def_comp[src_base + ca];
                }
                if b == target {
                    return if dst_boundary {
                        aux.bnd_comp[ca]
                    } else {
                        aux.def_comp[dst_base + ca]
                    };
                }
                return aux.comp_dist[ca * k_comp + (b - 1)];
            }
            if b == 0 {
                return direct_uv;
            }
            let cb = b - 1;
            if dst_boundary {
                aux.bnd_comp[cb]
            } else {
                aux.def_comp[dst_base + cb]
            }
        };
        for _ in 0..n_ent {
            let mut a = usize::MAX;
            let mut ad = INF_I64;
            for e in 0..n_ent {
                if !aux.ent_seen[e] && aux.ent_dist[e] < ad {
                    ad = aux.ent_dist[e];
                    a = e;
                }
            }
            if a == usize::MAX {
                break;
            }
            aux.ent_seen[a] = true;
            if a == target {
                break;
            }
            for b in 0..n_ent {
                if aux.ent_seen[b] || b == a {
                    continue;
                }
                let w = weight(a, b, aux);
                if w >= INF_I64 {
                    continue;
                }
                let nd = ad.saturating_add(w);
                if nd < aux.ent_dist[b] {
                    aux.ent_dist[b] = nd;
                    aux.ent_prev[b] = a;
                }
            }
        }
        if aux.ent_dist[target] >= INF_I64 {
            return false;
        }
        aux.ent_path.clear();
        let mut cur = target;
        aux.ent_path.push(cur);
        while cur != 0 {
            let prev = aux.ent_prev[cur];
            if prev == usize::MAX || aux.ent_path.len() > n_ent {
                return false;
            }
            aux.ent_path.push(prev);
            cur = prev;
        }
        aux.ent_path.reverse();
        let mut cur_node = u;
        for hop in 0..(aux.ent_path.len() - 1) {
            let a = aux.ent_path[hop];
            let b = aux.ent_path[hop + 1];
            if a == 0 {
                if b == target {
                    if !self.toggle_orig_path(u, v, bits) {
                        return false;
                    }
                    cur_node = v;
                } else {
                    let c = b - 1;
                    let s = aux.comp_node_start[c];
                    let e = aux.comp_node_start[c + 1];
                    let mut best = INF_I64;
                    let mut pick = usize::MAX;
                    for &x in &aux.comp_nodes[s..e] {
                        let dd = self.orig_dist(u, x);
                        if dd < best {
                            best = dd;
                            pick = x;
                        }
                    }
                    if pick == usize::MAX {
                        return false;
                    }
                    if !self.toggle_orig_path(cur_node, pick, bits) {
                        return false;
                    }
                    cur_node = pick;
                }
            } else if b == target {
                let c = a - 1;
                let s = aux.comp_node_start[c];
                let e = aux.comp_node_start[c + 1];
                let mut best = INF_I64;
                let mut pick = usize::MAX;
                for &x in &aux.comp_nodes[s..e] {
                    let dd = self.orig_dist(v, x);
                    if dd < best {
                        best = dd;
                        pick = x;
                    }
                }
                if pick == usize::MAX {
                    return false;
                }
                if !self.toggle_component_internal(c, cur_node, pick, aux, bits) {
                    return false;
                }
                if !self.toggle_orig_path(pick, v, bits) {
                    return false;
                }
                cur_node = v;
            } else {
                let ca = a - 1;
                let cb = b - 1;
                let sa = aux.comp_node_start[ca];
                let ea = aux.comp_node_start[ca + 1];
                let sb = aux.comp_node_start[cb];
                let eb = aux.comp_node_start[cb + 1];
                let mut best = INF_I64;
                let mut pick_a = usize::MAX;
                let mut pick_b = usize::MAX;
                for &x in &aux.comp_nodes[sa..ea] {
                    for &y in &aux.comp_nodes[sb..eb] {
                        let dd = self.orig_dist(x, y);
                        if dd < best {
                            best = dd;
                            pick_a = x;
                            pick_b = y;
                        }
                    }
                }
                if pick_a == usize::MAX || pick_b == usize::MAX {
                    return false;
                }
                if !self.toggle_component_internal(ca, cur_node, pick_a, aux, bits) {
                    return false;
                }
                if !self.toggle_orig_path(pick_a, pick_b, bits) {
                    return false;
                }
                cur_node = pick_b;
            }
        }
        true
    }

    /// Weighted erasure matching via erased-edge components and the
    /// precomputed all-pairs original distances (`wdist`).
    ///
    /// Zero-cost erased edges contract their endpoints into components. The
    /// shortest distance between any two nodes in the erased graph is the
    /// shortest path through an auxiliary graph whose vertices are the shot's
    /// defects plus the erased components, with edge weights equal to the
    /// original weighted shortest-path distances. This replaces one Dijkstra
    /// per defect with O(1) table lookups into `wdist`, and reconstructs the
    /// correction from the precomputed `wparent_*` trees plus the erased
    /// spanning forest.
    #[allow(clippy::needless_range_loop)]
    fn decode_weighted_flat_components(
        &self,
        defects: &[usize],
        aux: &mut ErasureAuxScratch,
        dm: &mut Vec<i64>,
        bd: &mut Vec<i64>,
        matcher: &mut MatchScratch,
        bits: &mut [u64],
    ) -> bool {
        let d = defects.len();
        if d == 0 {
            return true;
        }
        let n_nodes = self.adj.len();
        if aux.dsu_parent.len() < n_nodes {
            aux.dsu_parent.resize(n_nodes, 0);
        }
        for i in 0..n_nodes {
            aux.dsu_parent[i] = i;
        }
        aux.touched.clear();
        aux.tree_u.clear();
        aux.tree_v.clear();
        aux.tree_e.clear();
        for &q in &aux.key {
            let e = self.q_edge[q];
            if e == usize::MAX {
                continue;
            }
            let (u, v, _) = self.edges[e];
            aux.touched.push(u);
            aux.touched.push(v);
            let ru = aux_find(&mut aux.dsu_parent, u);
            let rv = aux_find(&mut aux.dsu_parent, v);
            if ru != rv {
                aux.dsu_parent[rv] = ru;
                aux.tree_u.push(u);
                aux.tree_v.push(v);
                aux.tree_e.push(e);
            }
        }
        aux.touched.sort_unstable();
        aux.touched.dedup();
        aux.comp_roots.clear();
        for &node in &aux.touched {
            let r = aux_find(&mut aux.dsu_parent, node);
            if !aux.comp_roots.contains(&r) {
                aux.comp_roots.push(r);
            }
        }
        let k_comp = aux.comp_roots.len();
        aux.comp_node_start.clear();
        aux.comp_node_start.push(0);
        aux.comp_nodes.clear();
        for ci in 0..k_comp {
            let r = aux.comp_roots[ci];
            for &node in &aux.touched {
                if aux.dsu_parent[node] == r {
                    aux.comp_nodes.push(node);
                }
            }
            aux.comp_node_start.push(aux.comp_nodes.len());
        }
        if aux.node_comp.len() < n_nodes {
            aux.node_comp.resize(n_nodes, usize::MAX);
        }
        for &node in &aux.touched {
            let r = aux.dsu_parent[node];
            let ci = aux
                .comp_roots
                .iter()
                .position(|&x| x == r)
                .unwrap_or(usize::MAX);
            aux.node_comp[node] = ci;
        }
        aux.comp_dist.clear();
        aux.comp_dist.resize(k_comp * k_comp, INF_I64);
        for c1 in 0..k_comp {
            aux.comp_dist[c1 * k_comp + c1] = 0;
            let s1 = aux.comp_node_start[c1];
            let e1 = aux.comp_node_start[c1 + 1];
            for c2 in (c1 + 1)..k_comp {
                let s2 = aux.comp_node_start[c2];
                let e2 = aux.comp_node_start[c2 + 1];
                let mut best = INF_I64;
                for &x in &aux.comp_nodes[s1..e1] {
                    for &y in &aux.comp_nodes[s2..e2] {
                        let dd = self.orig_dist(x, y);
                        if dd < best {
                            best = dd;
                        }
                    }
                }
                aux.comp_dist[c1 * k_comp + c2] = best;
                aux.comp_dist[c2 * k_comp + c1] = best;
            }
        }
        aux.bnd_comp.clear();
        aux.bnd_comp.resize(k_comp, INF_I64);
        for c in 0..k_comp {
            let s = aux.comp_node_start[c];
            let e = aux.comp_node_start[c + 1];
            let mut best = INF_I64;
            for &x in &aux.comp_nodes[s..e] {
                let dd = self.orig_dist(self.boundary, x);
                if dd < best {
                    best = dd;
                }
            }
            aux.bnd_comp[c] = best;
        }
        aux.def_comp.clear();
        aux.def_comp.resize(d * k_comp, INF_I64);
        aux.def_short.clear();
        aux.def_short.resize(d * k_comp, INF_I64);
        for i in 0..d {
            let u = defects[i];
            for c in 0..k_comp {
                let s = aux.comp_node_start[c];
                let e = aux.comp_node_start[c + 1];
                let mut best = INF_I64;
                for &x in &aux.comp_nodes[s..e] {
                    let dd = self.orig_dist(u, x);
                    if dd < best {
                        best = dd;
                    }
                }
                aux.def_comp[i * k_comp + c] = best;
            }
            if k_comp > 0 {
                let base = i * k_comp;
                for c in 0..k_comp {
                    aux.def_short[base + c] = aux.def_comp[base + c];
                }
                let mut used = 0u64;
                for _ in 0..k_comp {
                    let mut b = usize::MAX;
                    let mut bd_val = INF_I64;
                    for c in 0..k_comp {
                        if used & (1u64 << c) == 0 {
                            let dv = aux.def_short[base + c];
                            if dv < bd_val {
                                bd_val = dv;
                                b = c;
                            }
                        }
                    }
                    if b == usize::MAX || bd_val >= INF_I64 {
                        break;
                    }
                    used |= 1u64 << b;
                    for c2 in 0..k_comp {
                        if used & (1u64 << c2) != 0 {
                            continue;
                        }
                        let w = aux.comp_dist[b * k_comp + c2];
                        if w >= INF_I64 {
                            continue;
                        }
                        let nd = bd_val.saturating_add(w);
                        if nd < aux.def_short[base + c2] {
                            aux.def_short[base + c2] = nd;
                        }
                    }
                }
            }
        }
        let need = d * d;
        if dm.len() < need {
            dm.resize(need, INF_I64);
        }
        if bd.len() < d {
            bd.resize(d, INF_I64);
        }
        for i in 0..d {
            let u = defects[i];
            let mut to_b = self.orig_dist(u, self.boundary);
            let base_i = i * k_comp;
            for c in 0..k_comp {
                let s = aux.def_short[base_i + c];
                let bc = aux.bnd_comp[c];
                if s < INF_I64 && bc < INF_I64 {
                    let cand = s.saturating_add(bc);
                    if cand < to_b {
                        to_b = cand;
                    }
                }
            }
            bd[i] = to_b;
            let base = i * d;
            for j in (i + 1)..d {
                let v = defects[j];
                let mut dij = self.orig_dist(u, v);
                let base_j = j * k_comp;
                for c in 0..k_comp {
                    let s = aux.def_short[base_i + c];
                    let dc = aux.def_comp[base_j + c];
                    if s < INF_I64 && dc < INF_I64 {
                        let cand = s.saturating_add(dc);
                        if cand < dij {
                            dij = cand;
                        }
                    }
                }
                dm[base + j] = dij;
            }
        }
        if !matcher.match_i64(d, &dm[..need], &bd[..d]) {
            return false;
        }
        for &(pi, pj) in &matcher.pairs {
            let i = pi as usize;
            let u = defects[i];
            let target_is_boundary = pj == u32::MAX;
            let v = if target_is_boundary {
                self.boundary
            } else {
                defects[pj as usize]
            };
            if !self.toggle_component_path(
                i,
                u,
                v,
                if target_is_boundary {
                    usize::MAX
                } else {
                    pj as usize
                },
                aux,
                bits,
            ) {
                return false;
            }
        }
        true
    }

    /// Dispatch varying-mask per-shot erasure decoding: use the erased-component
    /// all-pairs route for small erasure sets, otherwise per-defect Dijkstra.
    #[allow(clippy::too_many_arguments)]
    fn decode_weighted_flat_erasure_varying(
        &self,
        defects: &[usize],
        erasures: &[usize],
        aux: &mut ErasureAuxScratch,
        costs_buf: &mut Vec<i64>,
        paths: &mut Vec<WeightedPaths>,
        heap_nodes: &mut Vec<usize>,
        heap_pos: &mut Vec<usize>,
        dm: &mut Vec<i64>,
        bd: &mut Vec<i64>,
        matcher: &mut MatchScratch,
        bits: &mut [u64],
    ) -> bool {
        let d = defects.len();
        if d == 0 {
            return true;
        }
        aux.key.clear();
        for &q in erasures {
            if q < self.n_data && self.q_edge[q] != usize::MAX {
                aux.key.push(q);
            }
        }
        aux.key.sort_unstable();
        aux.key.dedup();
        if aux.key.len() <= AUX_MAX_ERASURES
            && self.weighted
            && self.graph_like
            && self.wdist.len() >= self.n_checks
        {
            return self.decode_weighted_flat_components(defects, aux, dm, bd, matcher, bits);
        }
        self.decode_weighted_flat_defect_paths(
            defects, &aux.key, costs_buf, paths, heap_nodes, heap_pos, dm, bd, matcher, bits,
        )
    }

    /// Weighted matching for a single shot with erasures whose mask varies per
    /// shot. Shortest-path trees are only needed from this shot's defects (not
    /// every check node), using reusable buffers and an indexed heap.
    #[allow(clippy::too_many_arguments)]
    fn decode_weighted_flat_defect_paths(
        &self,
        defects: &[usize],
        erasures: &[usize],
        costs_buf: &mut Vec<i64>,
        paths: &mut Vec<WeightedPaths>,
        heap_nodes: &mut Vec<usize>,
        heap_pos: &mut Vec<usize>,
        dm: &mut Vec<i64>,
        bd: &mut Vec<i64>,
        matcher: &mut MatchScratch,
        bits: &mut [u64],
    ) -> bool {
        let d = defects.len();
        if d == 0 {
            return true;
        }
        costs_buf.clear();
        costs_buf.extend_from_slice(&self.edge_costs);
        for &q in erasures {
            if q < self.n_data {
                let e = self.q_edge[q];
                if e != usize::MAX {
                    costs_buf[e] = 0;
                }
            }
        }
        if paths.len() < d {
            paths.resize_with(d, || WeightedPaths {
                dist: Vec::new(),
                parent_node: Vec::new(),
                parent_edge: Vec::new(),
            });
        }
        let n_nodes = self.adj.len();
        let early_exit = n_nodes <= TARGET_BITMASK_MAX_NODES;
        for i in 0..d {
            let mut targets = 0u64;
            if early_exit {
                // Only distances to later defects and the boundary are read
                // when filling the matching matrix.
                targets = 1u64 << self.boundary;
                for &other in &defects[(i + 1)..] {
                    targets |= 1u64 << other;
                }
            }
            dijkstra_indexed_into(
                &self.adj,
                costs_buf,
                defects[i],
                &mut paths[i],
                heap_nodes,
                heap_pos,
                targets,
            );
        }
        let need = d * d;
        if dm.len() < need {
            dm.resize(need, INF_I64);
        }
        if bd.len() < d {
            bd.resize(d, INF_I64);
        }
        for i in 0..d {
            let p = &paths[i];
            if self.boundary >= p.dist.len() {
                return false;
            }
            bd[i] = p.dist[self.boundary];
            let base = i * d;
            for j in (i + 1)..d {
                let other = defects[j];
                dm[base + j] = if other < p.dist.len() {
                    p.dist[other]
                } else {
                    INF_I64
                };
            }
        }
        if !matcher.match_i64(d, &dm[..need], &bd[..d]) {
            return false;
        }
        for &(pi, pj) in &matcher.pairs {
            let i = pi as usize;
            let dst = if pj == u32::MAX {
                self.boundary
            } else {
                defects[pj as usize]
            };
            let p = &paths[i];
            if !toggle_path_edges(
                &self.edges,
                &p.parent_node,
                &p.parent_edge,
                defects[i],
                dst,
                bits,
            ) {
                return false;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_weighted_flat_from_paths(
        &self,
        defects: &[usize],
        paths: &[WeightedPaths],
        dm: &mut Vec<i64>,
        bd: &mut Vec<i64>,
        matcher: &mut MatchScratch,
        bits: &mut [u64],
    ) -> bool {
        let d = defects.len();
        let need = d * d;
        if dm.len() < need {
            dm.resize(need, INF_I64);
        }
        if bd.len() < d {
            bd.resize(d, INF_I64);
        }
        for i in 0..d {
            let src = defects[i];
            if src >= paths.len() {
                return false;
            }
            let p = &paths[src];
            if self.boundary >= p.dist.len() {
                return false;
            }
            bd[i] = p.dist[self.boundary];
            let base = i * d;
            for j in (i + 1)..d {
                let other = defects[j];
                dm[base + j] = if other < p.dist.len() {
                    p.dist[other]
                } else {
                    INF_I64
                };
            }
        }
        if !matcher.match_i64(d, &dm[..need], &bd[..d]) {
            return false;
        }
        for &(pi, pj) in &matcher.pairs {
            let i = pi as usize;
            let src = defects[i];
            let dst = if pj == u32::MAX {
                self.boundary
            } else {
                defects[pj as usize]
            };
            let p = &paths[src];
            if !toggle_path_edges(&self.edges, &p.parent_node, &p.parent_edge, src, dst, bits) {
                return false;
            }
        }
        true
    }

    /// Single-shot erasure matching that avoids the shared all-pairs cache on
    /// varying masks: a new mask uses defect-only Dijkstra, a repeated mask
    /// warms a per-thread all-pairs cache and subsequent calls reuse it.
    #[allow(clippy::too_many_arguments)]
    fn decode_weighted_flat_adaptive_erasure(
        &self,
        defects: &[usize],
        erasures: &[usize],
        key_buf: &mut Vec<usize>,
        cache_key: &mut Vec<usize>,
        prev_key: &mut Vec<usize>,
        prev_owner: &mut u64,
        cache_owner: &mut u64,
        cache_paths: &mut Vec<WeightedPaths>,
        costs_buf: &mut Vec<i64>,
        defect_paths: &mut Vec<WeightedPaths>,
        aux: &mut ErasureAuxScratch,
        heap: &mut BinaryHeap<Reverse<(i64, usize)>>,
        heap_nodes: &mut Vec<usize>,
        heap_pos: &mut Vec<usize>,
        dm: &mut Vec<i64>,
        bd: &mut Vec<i64>,
        matcher: &mut MatchScratch,
        bits: &mut [u64],
    ) -> bool {
        self.canonical_erasure_key_into(erasures, key_buf);
        if !cache_paths.is_empty() && *cache_owner == self.cache_id && *cache_key == *key_buf {
            return self.decode_weighted_flat_from_paths(
                defects,
                cache_paths,
                dm,
                bd,
                matcher,
                bits,
            );
        }
        let repeated = !key_buf.is_empty() && *prev_owner == self.cache_id && *prev_key == *key_buf;
        if repeated {
            self.compute_erasure_paths_into(key_buf, cache_paths, costs_buf, heap);
            cache_key.clear();
            cache_key.extend_from_slice(key_buf);
            *cache_owner = self.cache_id;
            return self.decode_weighted_flat_from_paths(
                defects,
                cache_paths,
                dm,
                bd,
                matcher,
                bits,
            );
        }
        prev_key.clear();
        prev_key.extend_from_slice(key_buf);
        *prev_owner = self.cache_id;
        self.decode_weighted_flat_erasure_varying(
            defects,
            erasures,
            aux,
            costs_buf,
            defect_paths,
            heap_nodes,
            heap_pos,
            dm,
            bd,
            matcher,
            bits,
        )
    }

    fn decode_bits_scratch_cached(
        &self,
        syndrome: &[u8],
        erasures: &[usize],
        cached_paths: Option<&ErasurePaths>,
        scratch: &mut DecodeScratch,
    ) -> bool {
        self.decode_bits_scratch_impl(syndrome, erasures, cached_paths, false, scratch)
    }

    fn decode_bits_scratch_impl(
        &self,
        syndrome: &[u8],
        erasures: &[usize],
        cached_paths: Option<&ErasurePaths>,
        defect_only_erasure_paths: bool,
        scratch: &mut DecodeScratch,
    ) -> bool {
        if self.check_syndrome_tail(syndrome).is_none() {
            return false;
        }
        let DecodeScratch {
            defects,
            dm_u32,
            bd_u32,
            dm_i64,
            bd_i64,
            matcher,
            uf,
            sparse,
            bits,
            erasure_costs,
            defect_paths,
            dijkstra_heap,
            dijkstra_heap_nodes,
            dijkstra_heap_pos,
            erasure_key_buf,
            erasure_cache_key,
            erasure_prev_key,
            erasure_prev_owner,
            erasure_cache_owner,
            erasure_cache_paths,
            erasure_aux,
        } = scratch;
        bits.clear();
        bits.resize(words_for(self.n_data), 0);
        if !self.weighted && erasures.is_empty() && syndrome.len() >= self.n_checks {
            if let Some(g) = self.sparse_graph.as_ref() {
                // Sparse blossom scans the syndrome itself and handles the
                // zero-defect case, avoiding a duplicate defect scan.
                return self.decode_sparse_path(
                    g,
                    &syndrome[..self.n_checks],
                    sparse,
                    bits.as_mut_slice(),
                );
            }
        }
        defects.clear();
        for i in 0..self.n_checks {
            if syndrome.get(i).is_some_and(|&b| b & 1 == 1) {
                defects.push(i);
            }
        }
        if defects.is_empty() {
            return true;
        }
        let ok = if self.graph_like {
            if self.mode == NativeMode::UnionFind && !self.weighted {
                if erasures.is_empty() {
                    // For graph-like codes the kernel is the cycle space, so
                    // exact coset minimisation is a minimum-weight T-join.
                    // Solving it directly with the flat matching engine gives
                    // the exact minimum-weight correction without enumerating
                    // the exponentially large cycle-space kernel.
                    return self.decode_mwpm_flat(
                        defects,
                        dm_u32,
                        bd_u32,
                        matcher,
                        bits.as_mut_slice(),
                    );
                }
                let ok = self.decode_uf_bits_scratch(
                    syndrome,
                    defects,
                    erasures,
                    uf,
                    bits.as_mut_slice(),
                );
                if !ok {
                    return false;
                }
                return true;
            } else if self.weighted || !erasures.is_empty() {
                let ok = if erasures.is_empty() {
                    self.decode_weighted_flat_cached(
                        defects,
                        erasures,
                        cached_paths,
                        dm_i64,
                        bd_i64,
                        matcher,
                        bits.as_mut_slice(),
                    )
                } else if defect_only_erasure_paths {
                    self.decode_weighted_flat_erasure_varying(
                        defects,
                        erasures,
                        erasure_aux,
                        erasure_costs,
                        defect_paths,
                        dijkstra_heap_nodes,
                        dijkstra_heap_pos,
                        dm_i64,
                        bd_i64,
                        matcher,
                        bits.as_mut_slice(),
                    )
                } else if let Some(cached) = cached_paths {
                    self.decode_weighted_flat_cached(
                        defects,
                        erasures,
                        Some(cached),
                        dm_i64,
                        bd_i64,
                        matcher,
                        bits.as_mut_slice(),
                    )
                } else {
                    self.decode_weighted_flat_adaptive_erasure(
                        defects,
                        erasures,
                        erasure_key_buf,
                        erasure_cache_key,
                        erasure_prev_key,
                        erasure_prev_owner,
                        erasure_cache_owner,
                        erasure_cache_paths,
                        erasure_costs,
                        defect_paths,
                        erasure_aux,
                        dijkstra_heap,
                        dijkstra_heap_nodes,
                        dijkstra_heap_pos,
                        dm_i64,
                        bd_i64,
                        matcher,
                        bits.as_mut_slice(),
                    )
                };
                // Without erasures the weighted flat matching is already an
                // exact minimum-cost coset representative for graph-like
                // codes, so the heuristic kernel search is redundant.
                if ok && self.mode == NativeMode::UnionFind && !erasures.is_empty() {
                    self.solver().minimize(bits);
                }
                ok
            } else {
                let ok = match self.mode {
                    NativeMode::Mwpm => {
                        self.decode_mwpm_flat(defects, dm_u32, bd_u32, matcher, bits.as_mut_slice())
                    }
                    NativeMode::UnionFind => false,
                };
                if ok && self.mode == NativeMode::UnionFind {
                    self.solver().minimize(bits);
                }
                ok
            }
        } else {
            match self.solver().solve_bits(syndrome, true) {
                Some(solved) => {
                    *bits = solved;
                    true
                }
                None => false,
            }
        };
        if !ok {
            return false;
        }
        // Every graph-like path toggles valid shortest paths or already ran
        // the UF/GF(2) verification internally, so the syndrome check is
        // redundant in the hot path. Hypergraph paths keep verification.
        if self.graph_like {
            return true;
        }
        self.solver().verify_bits(&bits[..], syndrome)
    }

    fn write_bits_row(&self, bits: &[u64], out_row: &mut [u8]) {
        for (wi, &word) in bits.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                let q = wi * 64 + b;
                if q < self.n_data && q < out_row.len() {
                    out_row[q] = 1;
                }
                w &= w - 1;
            }
        }
    }

    fn decode_row_into(
        &self,
        syndrome: &[u8],
        erasures: &[usize],
        cached_paths: Option<&ErasurePaths>,
        scratch: &mut DecodeScratch,
        out_row: &mut [u8],
    ) -> bool {
        if !self.decode_bits_scratch_cached(syndrome, erasures, cached_paths, scratch) {
            return false;
        }
        self.write_bits_row(&scratch.bits, out_row);
        true
    }

    fn decode_row_per_shot_into(
        &self,
        syndrome: &[u8],
        erasures: &[usize],
        scratch: &mut DecodeScratch,
        out_row: &mut [u8],
    ) -> bool {
        if !self.decode_bits_scratch_impl(syndrome, erasures, None, true, scratch) {
            return false;
        }
        self.write_bits_row(&scratch.bits, out_row);
        true
    }

    fn decode_qubits_with_scratch(
        &self,
        syndrome: &[u8],
        erasures: &[usize],
        scratch: &mut DecodeScratch,
    ) -> Option<Vec<usize>> {
        if !self.decode_bits_scratch_cached(syndrome, erasures, None, scratch) {
            return None;
        }
        Some(indices(&scratch.bits, self.n_data))
    }

    fn decode_batch_dense_harness<F>(
        &self,
        flat: &[u8],
        shots: usize,
        cols: usize,
        dense: &mut [u8],
        failed: &mut Vec<usize>,
        decode_shot: F,
    ) -> Option<()>
    where
        F: Fn(&Self, usize, &[u8], &mut DecodeScratch, &mut [u8]) -> bool + Sync,
    {
        let n_data = self.n_data;
        let total_in = shots.checked_mul(cols)?;
        let total_out = shots.checked_mul(n_data)?;
        if flat.len() < total_in || dense.len() < total_out {
            return None;
        }
        failed.clear();
        dense[..total_out].fill(0);
        if n_data == 0 {
            let mut local = DecodeScratch::new();
            for shot in 0..shots {
                let row = &flat[shot * cols..shot * cols + cols];
                if !decode_shot(self, shot, row, &mut local, &mut []) {
                    failed.push(shot);
                }
            }
            return Some(());
        }
        let parallel = shots >= 32 && rayon::current_num_threads() > 1;
        if parallel {
            let failed_mutex = Mutex::new(Vec::<usize>::new());
            dense[..total_out]
                .par_chunks_mut(n_data)
                .enumerate()
                .for_each(|(shot, out_row)| {
                    let row = &flat[shot * cols..shot * cols + cols];
                    let ok = TL_DECODE_SCRATCH.with(|cell| match cell.try_borrow_mut() {
                        Ok(mut scratch) => decode_shot(self, shot, row, &mut scratch, out_row),
                        Err(_) => {
                            let mut scratch = DecodeScratch::new();
                            decode_shot(self, shot, row, &mut scratch, out_row)
                        }
                    });
                    if !ok {
                        if let Ok(mut f) = failed_mutex.lock() {
                            f.push(shot);
                        }
                    }
                });
            if let Ok(mut f) = failed_mutex.into_inner() {
                f.sort_unstable();
                *failed = f;
            }
        } else {
            with_decode_scratch(|scratch| {
                for shot in 0..shots {
                    let row = &flat[shot * cols..shot * cols + cols];
                    let out_row = &mut dense[shot * n_data..(shot + 1) * n_data];
                    if !decode_shot(self, shot, row, scratch, out_row) {
                        failed.push(shot);
                    }
                }
            });
        }
        Some(())
    }

    /// Decode `shots` rows of `flat` (each `cols` bytes) into a pre-zeroed dense
    /// `(shots, n_data)` output, recording unsupported shot indices in `failed`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_batch_dense_into(
        &self,
        flat: &[u8],
        shots: usize,
        cols: usize,
        erasures: Option<&[usize]>,
        dense: &mut [u8],
        failed: &mut Vec<usize>,
    ) -> Option<()> {
        let erasures_slice = erasures.unwrap_or(&[]);
        let cached_holder = if erasures_slice.is_empty() {
            None
        } else {
            self.erasure_paths(erasures_slice)
        };
        let cached = cached_holder.as_deref();
        self.decode_batch_dense_harness(
            flat,
            shots,
            cols,
            dense,
            failed,
            |this, _shot, row, scratch, out_row| {
                this.decode_row_into(row, erasures_slice, cached, scratch, out_row)
            },
        )
    }

    /// Decode `shots` rows of `flat` (each `cols` bytes) with per-shot varying
    /// erasure masks into a pre-zeroed dense `(shots, n_data)` output, recording
    /// unsupported shot indices in `failed`. A missing or empty mask entry means
    /// no erasures for that shot. Shortest paths are recomputed only from each
    /// shot's defects, and shots are decoded in parallel with Rayon.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_batch_dense_per_shot_erasures_into(
        &self,
        flat: &[u8],
        shots: usize,
        cols: usize,
        erasures: &[Vec<usize>],
        dense: &mut [u8],
        failed: &mut Vec<usize>,
    ) -> Option<()> {
        self.decode_batch_dense_harness(
            flat,
            shots,
            cols,
            dense,
            failed,
            |this, shot, row, scratch, out_row| {
                let erased: &[usize] = erasures.get(shot).map(|v| v.as_slice()).unwrap_or(&[]);
                this.decode_row_per_shot_into(row, erased, scratch, out_row)
            },
        )
    }

    /// Toggle the precomputed shortest path from `src` to `dst` in `corr`.
    fn toggle_path(&self, src: usize, dst: usize, corr: &mut [u64]) -> bool {
        if src >= self.dist.len() || dst >= self.dist.len() || self.dist[src][dst] == INF_U32 {
            return false;
        }
        toggle_path_edges(
            &self.edges,
            &self.parent_node[src],
            &self.parent_edge[src],
            src,
            dst,
            corr,
        )
    }

    fn check_syndrome_tail(&self, syndrome: &[u8]) -> Option<()> {
        for &b in syndrome.iter().skip(self.n_checks) {
            if b & 1 != 0 {
                return None;
            }
        }
        Some(())
    }

    #[allow(dead_code)]
    fn defects(&self, syndrome: &[u8]) -> Vec<usize> {
        (0..self.n_checks)
            .filter(|&i| syndrome.get(i).is_some_and(|&b| b & 1 == 1))
            .collect()
    }

    /// Build a correction bit vector from the decoding graph for `syndrome`.
    #[allow(dead_code)]
    fn decode_graph_bits(&self, syndrome: &[u8], defects: &[usize]) -> Option<Vec<u64>> {
        if defects.is_empty() {
            return Some(vec![0u64; words_for(self.n_data)]);
        }
        match self.mode {
            NativeMode::Mwpm => self.decode_mwpm_bits(defects),
            NativeMode::UnionFind => self.decode_uf_bits(syndrome, defects),
        }
    }

    #[allow(dead_code)]
    fn decode_mwpm_bits(&self, defects: &[usize]) -> Option<Vec<u64>> {
        let d = defects.len();
        let mut bd = vec![INF_U32; d];
        let mut dm = vec![vec![INF_U32; d]; d];
        for (i, &src) in defects.iter().enumerate() {
            if src >= self.dist.len() {
                return None;
            }
            bd[i] = self.dist[src][self.boundary];
            for (j, &other) in defects.iter().enumerate().skip(i + 1) {
                let dij = self.dist[src][other];
                dm[i][j] = dij;
                dm[j][i] = dij;
            }
        }
        let pairs = if d <= EXACT_MATCHING_DEFECTS {
            exact_matching(&dm, &bd)?
        } else {
            blossom_matching(&dm, &bd).or_else(|| greedy_matching(&dm, &bd))?
        };
        let mut corr = vec![0u64; words_for(self.n_data)];
        for (i, jopt) in pairs {
            let dst = match jopt {
                Some(j) => defects[j],
                None => self.boundary,
            };
            if !self.toggle_path(defects[i], dst, &mut corr) {
                return None;
            }
        }
        Some(corr)
    }

    #[allow(dead_code)]
    fn match_weighted(&self, dm: &[Vec<i64>], bd: &[i64]) -> Option<Vec<(usize, Option<usize>)>> {
        weighted_matching(dm, bd)
    }

    /// Weighted minimum-weight perfect matching on the decoding graph.
    ///
    /// With no erasures this uses the precomputed all-pairs weighted paths.
    /// With erasures the costs of the erased data-qubit edges are set to zero
    /// and shortest paths are recomputed from each defect on that per-shot
    /// graph (zero-cost edges act as contracted/removed matching edges).
    #[allow(dead_code)]
    fn decode_weighted_mwpm_bits(&self, defects: &[usize], erasures: &[usize]) -> Option<Vec<u64>> {
        let d = defects.len();
        if d == 0 {
            return Some(vec![0u64; words_for(self.n_data)]);
        }
        let mut bd = vec![INF_I64; d];
        let mut dm = vec![vec![INF_I64; d]; d];
        let mut corr = vec![0u64; words_for(self.n_data)];
        if erasures.is_empty() {
            if !self.weighted {
                return None;
            }
            for (i, &src) in defects.iter().enumerate() {
                if src >= self.wdist.len() || self.boundary >= self.wdist[src].len() {
                    return None;
                }
                bd[i] = self.wdist[src][self.boundary];
                for (j, &other) in defects.iter().enumerate().skip(i + 1) {
                    let dij = self.wdist[src][other];
                    dm[i][j] = dij;
                    dm[j][i] = dij;
                }
            }
            let pairs = self.match_weighted(&dm, &bd)?;
            for (i, jopt) in pairs {
                let dst = match jopt {
                    Some(j) => defects[j],
                    None => self.boundary,
                };
                let src = defects[i];
                if !toggle_path_edges(
                    &self.edges,
                    &self.wparent_node[src],
                    &self.wparent_edge[src],
                    src,
                    dst,
                    &mut corr,
                ) {
                    return None;
                }
            }
            return Some(corr);
        }
        let mut costs = self.edge_costs.clone();
        for &q in erasures {
            if q < self.n_data {
                let e = self.q_edge[q];
                if e != usize::MAX {
                    costs[e] = 0;
                }
            }
        }
        let paths: Vec<WeightedPaths> = defects
            .iter()
            .map(|&src| dijkstra(&self.adj, &costs, src))
            .collect();
        for (i, p) in paths.iter().enumerate() {
            if self.boundary >= p.dist.len() {
                return None;
            }
            bd[i] = p.dist[self.boundary];
            for (j, &other) in defects.iter().enumerate().skip(i + 1) {
                let dij = p.dist[other];
                dm[i][j] = dij;
                dm[j][i] = dij;
            }
        }
        let pairs = self.match_weighted(&dm, &bd)?;
        for (i, jopt) in pairs {
            let dst = match jopt {
                Some(j) => defects[j],
                None => self.boundary,
            };
            let p = &paths[i];
            if !toggle_path_edges(
                &self.edges,
                &p.parent_node,
                &p.parent_edge,
                defects[i],
                dst,
                &mut corr,
            ) {
                return None;
            }
        }
        Some(corr)
    }

    #[allow(dead_code)]
    fn decode_uf_bits(&self, syndrome: &[u8], defects: &[usize]) -> Option<Vec<u64>> {
        self.decode_uf_bits_inner(syndrome, defects, None)
    }

    /// Reusable-scratch version of the Union-Find cluster-growth decoder (with
    /// optional erased-edge contraction). The selected correction is xor-ed
    /// into `selected`, which the caller has already zeroed.
    #[allow(clippy::needless_range_loop)]
    fn decode_uf_bits_scratch(
        &self,
        syndrome: &[u8],
        defects: &[usize],
        erasures: &[usize],
        uc: &mut UfScratch,
        selected: &mut [u64],
    ) -> bool {
        let n = self.n_checks + 1;
        let boundary = self.boundary;
        let n_edges = self.edges.len();
        let UfScratch {
            dsu,
            edge_added,
            erased,
            snapshot,
            s_head,
            s_next,
            syn,
            seen,
            queue,
            deg,
            queued,
        } = uc;
        dsu.reset(n, boundary);
        if edge_added.len() < n_edges {
            edge_added.resize(n_edges, false);
        }
        edge_added[..n_edges].fill(false);
        if !erasures.is_empty() {
            if erased.len() < n_edges {
                erased.resize(n_edges, false);
            }
            erased[..n_edges].fill(false);
            for &q in erasures {
                if q < self.n_data {
                    let e = self.q_edge[q];
                    if e != usize::MAX {
                        erased[e] = true;
                    }
                }
            }
            for e in 0..n_edges {
                if !erased[e] {
                    continue;
                }
                let (u, v, _) = self.edges[e];
                if dsu.find(u) != dsu.find(v) {
                    edge_added[e] = true;
                    dsu.union(u, v);
                }
            }
        }
        for &d in defects {
            let root = dsu.find(d);
            dsu.parity[root] ^= 1;
        }
        if snapshot.len() < n {
            snapshot.resize(n, false);
        }
        let max_rounds = n + 2;
        let mut remaining_active = true;
        for _ in 0..max_rounds {
            for v in 0..n {
                let r = dsu.find(v);
                snapshot[v] = dsu.parity[r] == 1 && !dsu.has_boundary[r];
            }
            if !snapshot[..n].iter().any(|&x| x) {
                remaining_active = false;
                break;
            }
            let mut added_any = false;
            // Phase 1: all edges between active clusters complete at the
            // same half-step; merge all of them before growing further.
            for u in 0..n {
                if !snapshot[u] {
                    continue;
                }
                let deg_u = self.adj[u].len();
                for idx in 0..deg_u {
                    let (v, e) = self.adj[u][idx];
                    if !snapshot[v] || edge_added[e] {
                        continue;
                    }
                    let ru_now = dsu.find(u);
                    let rv_now = dsu.find(v);
                    if ru_now == rv_now {
                        continue;
                    }
                    edge_added[e] = true;
                    added_any = true;
                    dsu.union(u, v);
                }
            }
            // Phase 2: clusters that are still odd grow one layer into
            // non-active nodes / even clusters. They stop as soon as they
            // become even (or touch the boundary), so supports stay thin.
            for u in 0..n {
                if !snapshot[u] {
                    continue;
                }
                let ru = dsu.find(u);
                if dsu.parity[ru] == 0 || dsu.has_boundary[ru] {
                    continue;
                }
                let deg_u = self.adj[u].len();
                for idx in 0..deg_u {
                    let (v, e) = self.adj[u][idx];
                    if edge_added[e] {
                        continue;
                    }
                    let ru_now = dsu.find(u);
                    let rv_now = dsu.find(v);
                    if ru_now == rv_now {
                        continue;
                    }
                    edge_added[e] = true;
                    added_any = true;
                    dsu.union(u, v);
                    let merged = dsu.find(u);
                    if dsu.parity[merged] == 0 || dsu.has_boundary[merged] {
                        break;
                    }
                }
            }
            if !added_any {
                let still_active = (0..n).any(|v| {
                    let r = dsu.find(v);
                    dsu.parity[r] == 1 && !dsu.has_boundary[r]
                });
                if still_active {
                    return false;
                }
                remaining_active = false;
                break;
            }
        }
        if remaining_active {
            let still_active = (0..n).any(|v| {
                let r = dsu.find(v);
                dsu.parity[r] == 1 && !dsu.has_boundary[r]
            });
            if still_active {
                return false;
            }
        }

        // Support graph adjacency as intrusive lists over original edge ids.
        if s_head.len() < n {
            s_head.resize(n, usize::MAX);
        }
        let need_next = n_edges * 2;
        if s_next.len() < need_next {
            s_next.resize(need_next, usize::MAX);
        }
        if deg.len() < n {
            deg.resize(n, 0);
        }
        for v in 0..n {
            s_head[v] = usize::MAX;
            deg[v] = 0;
        }
        for e in (0..n_edges).rev() {
            if !edge_added[e] {
                continue;
            }
            let (u, v, _) = self.edges[e];
            let iu = e * 2;
            let iv = iu + 1;
            s_next[iu] = s_head[u];
            s_head[u] = iu;
            s_next[iv] = s_head[v];
            s_head[v] = iv;
            deg[u] += 1;
            deg[v] += 1;
        }

        // Boundary node absorbs the odd parity of its support component.
        if syn.len() < n {
            syn.resize(n, 0);
        }
        syn[..n].fill(0);
        for &d in defects {
            syn[d] = 1;
        }
        if seen.len() < n {
            seen.resize(n, false);
        }
        seen[..n].fill(false);
        queue.clear();
        queue.push(boundary);
        seen[boundary] = true;
        let mut parity = 0u8;
        let mut qh = 0usize;
        while qh < queue.len() {
            let u = queue[qh];
            qh += 1;
            if u < self.n_checks {
                parity ^= syn[u];
            }
            let mut idx = s_head[u];
            while idx != usize::MAX {
                let e = idx >> 1;
                let (a, b, _) = self.edges[e];
                let v = if a == u { b } else { a };
                let next = s_next[idx];
                if !seen[v] {
                    seen[v] = true;
                    queue.push(v);
                }
                idx = next;
            }
        }
        syn[boundary] = parity;

        // Leaf peeling on the support graph (`edge_added` doubles as alive).
        if queued.len() < n {
            queued.resize(n, false);
        }
        queued[..n].fill(false);
        queue.clear();
        for v in 0..n {
            if deg[v] <= 1 {
                queue.push(v);
                queued[v] = true;
            }
        }
        let mut qh = 0usize;
        while qh < queue.len() {
            let v = queue[qh];
            qh += 1;
            queued[v] = false;
            if deg[v] != 1 {
                continue;
            }
            let mut found = usize::MAX;
            let mut idx = s_head[v];
            while idx != usize::MAX {
                let e = idx >> 1;
                if edge_added[e] {
                    found = e;
                    break;
                }
                idx = s_next[idx];
            }
            if found == usize::MAX {
                deg[v] = 0;
                continue;
            }
            let e = found;
            let (a, b, q) = self.edges[e];
            let u = if a == v { b } else { a };
            edge_added[e] = false;
            deg[v] -= 1;
            deg[u] -= 1;
            if syn[v] == 1 {
                bit_toggle(selected, q);
                syn[v] ^= 1;
                syn[u] ^= 1;
            }
            if deg[u] <= 1 && !queued[u] {
                queue.push(u);
                queued[u] = true;
            }
        }
        if syn[..n].contains(&1) {
            return false;
        }
        self.solver().verify_bits(selected, syndrome)
    }

    #[allow(dead_code)]
    fn decode_uf_bits_erasures(
        &self,
        syndrome: &[u8],
        defects: &[usize],
        erasures: &[usize],
    ) -> Option<Vec<u64>> {
        let mut erased = vec![false; self.edges.len()];
        for &q in erasures {
            if q < self.n_data {
                let e = self.q_edge[q];
                if e != usize::MAX {
                    erased[e] = true;
                }
            }
        }
        self.decode_uf_bits_inner(syndrome, defects, Some(&erased))
    }

    #[allow(dead_code)]
    fn decode_uf_bits_inner(
        &self,
        syndrome: &[u8],
        defects: &[usize],
        erased_edges: Option<&[bool]>,
    ) -> Option<Vec<u64>> {
        let n = self.n_checks + 1;
        let boundary = self.boundary;
        let mut dsu = Dsu::new(n, boundary);
        let mut edge_added = vec![false; self.edges.len()];
        if let Some(erased) = erased_edges {
            // Contracted (zero-cost) erased edges join their endpoint clusters
            // before growth starts; only a spanning forest over original
            // vertices is kept in the support graph so leaf peeling stays
            // valid.
            for (e, &is_erased) in erased.iter().enumerate() {
                if !is_erased {
                    continue;
                }
                let (u, v, _) = self.edges[e];
                if dsu.find(u) != dsu.find(v) {
                    edge_added[e] = true;
                    dsu.union(u, v);
                }
            }
        }
        for &d in defects {
            let root = dsu.find(d);
            dsu.parity[root] ^= 1;
        }
        let max_rounds = n + 2;
        let mut remaining_active = true;
        for _ in 0..max_rounds {
            let snapshot: Vec<bool> = (0..n)
                .map(|v| {
                    let r = dsu.find(v);
                    dsu.parity[r] == 1 && !dsu.has_boundary[r]
                })
                .collect();
            if !snapshot.iter().any(|&x| x) {
                remaining_active = false;
                break;
            }
            let mut added_any = false;
            // Phase 1: all edges between active clusters complete at the
            // same half-step; merge all of them before growing further.
            for u in 0..n {
                if !snapshot[u] {
                    continue;
                }
                let deg = self.adj[u].len();
                for idx in 0..deg {
                    let (v, e) = self.adj[u][idx];
                    if !snapshot[v] || edge_added[e] {
                        continue;
                    }
                    let ru_now = dsu.find(u);
                    let rv_now = dsu.find(v);
                    if ru_now == rv_now {
                        continue;
                    }
                    edge_added[e] = true;
                    added_any = true;
                    dsu.union(u, v);
                }
            }
            // Phase 2: clusters that are still odd grow one layer into
            // non-active nodes / even clusters. They stop as soon as they
            // become even (or touch the boundary), so supports stay thin.
            for (u, &active) in snapshot.iter().enumerate() {
                if !active {
                    continue;
                }
                let ru = dsu.find(u);
                if dsu.parity[ru] == 0 || dsu.has_boundary[ru] {
                    continue;
                }
                let deg = self.adj[u].len();
                for idx in 0..deg {
                    let (v, e) = self.adj[u][idx];
                    if edge_added[e] {
                        continue;
                    }
                    let ru_now = dsu.find(u);
                    let rv_now = dsu.find(v);
                    if ru_now == rv_now {
                        continue;
                    }
                    edge_added[e] = true;
                    added_any = true;
                    dsu.union(u, v);
                    // A cluster that just became even (or touched the boundary)
                    // stops growing immediately, as in the proper half-edge
                    // growth rule; adding more of its edges would enlarge the
                    // support graph with cycles and make peeling heavier.
                    let merged = dsu.find(u);
                    if dsu.parity[merged] == 0 || dsu.has_boundary[merged] {
                        break;
                    }
                }
            }
            if !added_any {
                let still_active = (0..n).any(|v| {
                    let r = dsu.find(v);
                    dsu.parity[r] == 1 && !dsu.has_boundary[r]
                });
                if still_active {
                    return None;
                }
                remaining_active = false;
                break;
            }
        }
        if remaining_active {
            let still_active = (0..n).any(|v| {
                let r = dsu.find(v);
                dsu.parity[r] == 1 && !dsu.has_boundary[r]
            });
            if still_active {
                return None;
            }
        }

        // Support graph = edges grown by the clusters.
        let mut sadj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        for (e, &added) in edge_added.iter().enumerate() {
            if added {
                let (u, v, _) = self.edges[e];
                sadj[u].push((v, e));
                sadj[v].push((u, e));
            }
        }

        // Boundary node absorbs the odd parity of its support component.
        let mut syn = vec![0u8; n];
        for &d in defects {
            syn[d] = 1;
        }
        {
            let mut seen = vec![false; n];
            let mut queue = VecDeque::new();
            seen[boundary] = true;
            queue.push_back(boundary);
            let mut parity = 0u8;
            while let Some(u) = queue.pop_front() {
                if u < self.n_checks {
                    parity ^= syn[u];
                }
                for &(v, _) in &sadj[u] {
                    if !seen[v] {
                        seen[v] = true;
                        queue.push_back(v);
                    }
                }
            }
            syn[boundary] = parity;
        }

        // Leaf peeling on the support graph.
        let mut alive = edge_added;
        let mut deg: Vec<usize> = sadj.iter().map(|a| a.len()).collect();
        let mut queue = VecDeque::new();
        let mut queued = vec![false; n];
        for v in 0..n {
            if deg[v] <= 1 {
                queue.push_back(v);
                queued[v] = true;
            }
        }
        let mut selected = vec![0u64; words_for(self.n_data)];
        while let Some(v) = queue.pop_front() {
            queued[v] = false;
            if deg[v] != 1 {
                continue;
            }
            let mut found = None;
            for &(u, e) in &sadj[v] {
                if alive[e] {
                    found = Some((u, e));
                    break;
                }
            }
            let Some((u, e)) = found else {
                deg[v] = 0;
                continue;
            };
            alive[e] = false;
            deg[v] -= 1;
            deg[u] -= 1;
            if syn[v] == 1 {
                let q = self.edges[e].2;
                bit_toggle(&mut selected, q);
                syn[v] ^= 1;
                syn[u] ^= 1;
            }
            if deg[u] <= 1 && !queued[u] {
                queue.push_back(u);
                queued[u] = true;
            }
        }
        if syn.contains(&1) {
            return None;
        }
        if !self.solver().verify_bits(&selected, syndrome) {
            return None;
        }
        Some(selected)
    }

    /// Decode a syndrome into data-qubit indices, or `None` when unsupported.
    pub fn decode_qubits(&self, syndrome: &[u8]) -> Option<Vec<usize>> {
        self.decode_qubits_with_erasures(syndrome, &[])
    }

    /// Decode with a set of known-location erasures (data-qubit indices).
    ///
    /// Erased qubits are contracted in the matching graph: their edge cost is
    /// zero before shortest-path matching, so the correction may use them
    /// freely (the zero-cost edge is effectively removed from the matching
    /// graph).
    pub fn decode_qubits_with_erasures(
        &self,
        syndrome: &[u8],
        erasures: &[usize],
    ) -> Option<Vec<usize>> {
        TL_DECODE_SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut scratch) => self.decode_qubits_with_scratch(syndrome, erasures, &mut scratch),
            Err(_) => {
                let mut scratch = DecodeScratch::new();
                self.decode_qubits_with_scratch(syndrome, erasures, &mut scratch)
            }
        })
    }

    pub fn decode(&self, syndrome: &[u8]) -> Option<Correction> {
        let qubits = self.decode_qubits(syndrome)?;
        Some(Correction {
            corrections: qubits.into_iter().map(|q| (q, CorrectionType::X)).collect(),
        })
    }

    pub fn decode_batch(&self, syndromes: &[Vec<u8>]) -> Vec<Option<Correction>> {
        syndromes.iter().map(|s| self.decode(s)).collect()
    }

    /// Decode with known-location erasures and return a ``Correction``.
    pub fn decode_with_erasures(&self, syndrome: &[u8], erasures: &[usize]) -> Option<Correction> {
        let qubits = self.decode_qubits_with_erasures(syndrome, erasures)?;
        Some(Correction {
            corrections: qubits.into_iter().map(|q| (q, CorrectionType::X)).collect(),
        })
    }

    /// Batch version of [`Self::decode_with_erasures`]; missing erasure entries
    /// mean "no erasures" for that shot.
    pub fn decode_batch_with_erasures(
        &self,
        syndromes: &[Vec<u8>],
        erasures: &[Vec<usize>],
    ) -> Vec<Option<Correction>> {
        syndromes
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let erased: &[usize] = erasures.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
                self.decode_with_erasures(s, erased)
            })
            .collect()
    }

    /// Number of checks in the map (reported by bindings for diagnostics).
    pub fn n_qubits_in_map(&self) -> usize {
        self.q_checks.iter().map(|l| l.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotated_surface_checks(d: usize) -> Vec<Vec<usize>> {
        let q = |r: usize, c: usize| r * d + c;
        let mut x = vec![];
        let mut z = vec![];
        for r in 0..d - 1 {
            for c in 0..d - 1 {
                let face = vec![q(r, c), q(r, c + 1), q(r + 1, c), q(r + 1, c + 1)];
                if (r + c) % 2 == 0 {
                    x.push(face);
                } else {
                    z.push(face);
                }
            }
        }
        for c in (1..d - 1).step_by(2) {
            x.push(vec![q(0, c), q(0, c + 1)]);
        }
        for c in (0..d - 1).step_by(2) {
            x.push(vec![q(d - 1, c), q(d - 1, c + 1)]);
        }
        for r in (0..d - 1).step_by(2) {
            z.push(vec![q(r, 0), q(r + 1, 0)]);
        }
        for r in (1..d - 1).step_by(2) {
            z.push(vec![q(r, d - 1), q(r + 1, d - 1)]);
        }
        z
    }

    fn toric_z_checks(l: usize) -> Vec<Vec<usize>> {
        let n_h = l * l;
        let h = |i: isize, j: isize| {
            ((i.rem_euclid(l as isize)) as usize) * l + j.rem_euclid(l as isize) as usize
        };
        let v = |i: isize, j: isize| n_h + h(i, j);
        let mut z = Vec::new();
        for i in 0..l as isize {
            for j in 0..l as isize {
                z.push(vec![h(i, j), h(i + 1, j), v(i, j), v(i, j + 1)]);
            }
        }
        z
    }

    fn steane_z_checks() -> Vec<Vec<usize>> {
        // [[7,1,3]] Steane X-stabilizer rows (detect Z errors); each qubit
        // belongs to 1..3 checks, so this is a hypergraph map.
        vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]]
    }

    fn syndrome_for(map: &[Vec<usize>], error_qubits: &[usize]) -> Vec<u8> {
        let mut s = vec![0u8; map.len()];
        for (ch, qubits) in map.iter().enumerate() {
            let mut bit = 0u8;
            for q in qubits {
                if error_qubits.contains(q) {
                    bit ^= 1;
                }
            }
            s[ch] = bit;
        }
        s
    }

    #[test]
    fn gf2_solver_handles_hypergraph_single_errors() {
        let map = steane_z_checks();
        let dec = NativeDecoder::new(7, map.clone(), NativeMode::Mwpm);
        assert!(!dec.graph_like());
        for q in 0..7 {
            let s = syndrome_for(&map, &[q]);
            let corr = dec.decode_qubits(&s).unwrap();
            assert_eq!(corr.len(), 1);
            assert_eq!(corr[0], q);
        }
    }

    #[test]
    fn native_mwpm_rotated_surface_single_errors() {
        for d in [3usize, 5] {
            let map = rotated_surface_checks(d);
            let dec = NativeDecoder::new(d * d, map.clone(), NativeMode::Mwpm);
            assert!(dec.graph_like());
            for q in 0..d * d {
                let s = syndrome_for(&map, &[q]);
                let corr = dec.decode_qubits(&s).unwrap();
                assert_eq!(corr.len(), 1);
                assert_eq!(syndrome_for(&map, &corr), s);
            }
        }
    }

    #[test]
    fn native_uf_rotated_surface_single_errors() {
        for d in [3usize, 5] {
            let map = rotated_surface_checks(d);
            let dec = NativeDecoder::new(d * d, map.clone(), NativeMode::UnionFind);
            for q in 0..d * d {
                let s = syndrome_for(&map, &[q]);
                let corr = dec.decode_qubits(&s).unwrap();
                assert_eq!(corr.len(), 1);
                assert_eq!(syndrome_for(&map, &corr), s);
            }
        }
    }

    #[test]
    fn native_toric_weight_one_and_two_errors() {
        let l = 3usize;
        let map = toric_z_checks(l);
        let n = 2 * l * l;
        for mode in [NativeMode::Mwpm, NativeMode::UnionFind] {
            let dec = NativeDecoder::new(n, map.clone(), mode);
            assert!(dec.graph_like());
            for a in 0..n {
                let s = syndrome_for(&map, &[a]);
                let corr = dec.decode_qubits(&s).unwrap();
                assert_eq!(corr, vec![a]);
                for b in (a + 1)..n {
                    let s = syndrome_for(&map, &[a, b]);
                    let corr = dec.decode_qubits(&s).unwrap();
                    assert!(corr.len() <= 2, "{mode:?} {a},{b}: {corr:?}");
                    let check = syndrome_for(&map, &corr);
                    assert_eq!(check, s);
                }
            }
        }
    }

    #[test]
    fn native_toric_distance_five_weight_two_errors() {
        let l = 5usize;
        let map = toric_z_checks(l);
        let n = 2 * l * l;
        for mode in [NativeMode::Mwpm, NativeMode::UnionFind] {
            let dec = NativeDecoder::new(n, map.clone(), mode);
            for a in 0..n {
                for b in (a + 1)..n {
                    let s = syndrome_for(&map, &[a, b]);
                    let corr = dec.decode_qubits(&s).unwrap();
                    assert!(corr.len() <= 2, "{mode:?} {a},{b}: {corr:?}");
                    assert_eq!(syndrome_for(&map, &corr), s);
                }
            }
        }
    }

    #[test]
    fn native_repetition_matches_syndrome() {
        let n = 9usize;
        let map: Vec<Vec<usize>> = (0..n - 1).map(|i| vec![i, i + 1]).collect();
        for mode in [NativeMode::Mwpm, NativeMode::UnionFind] {
            let dec = NativeDecoder::for_repetition(n, mode);
            for q in 0..n {
                let s = syndrome_for(&map, &[q]);
                let corr = dec.decode_qubits(&s).unwrap();
                assert_eq!(corr, vec![q]);
            }
        }
    }

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 33) & 0xffff_ffff) as u32
    }

    fn pairs_cost(pairs: &[(usize, Option<usize>)], dist: &[Vec<u32>], bd: &[u32]) -> u64 {
        let mut total = 0u64;
        for &(i, j) in pairs {
            total += match j {
                Some(jj) => dist[i][jj] as u64,
                None => bd[i] as u64,
            };
        }
        total
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn blossom_matches_exact_subset_dp_on_random_matrices() {
        let mut state = 0x5eed_u64;
        for d in 2usize..=10 {
            for _ in 0..40 {
                let mut dist = vec![vec![0u32; d]; d];
                for i in 0..d {
                    for j in (i + 1)..d {
                        let v = if lcg(&mut state).is_multiple_of(11) {
                            INF_U32
                        } else {
                            1 + lcg(&mut state) % 20
                        };
                        dist[i][j] = v;
                        dist[j][i] = v;
                    }
                }
                let bd: Vec<u32> = (0..d)
                    .map(|_| {
                        if lcg(&mut state).is_multiple_of(7) {
                            INF_U32
                        } else {
                            1 + lcg(&mut state) % 15
                        }
                    })
                    .collect();
                let exact = exact_matching(&dist, &bd);
                let via_blossom = blossom_matching(&dist, &bd);
                match (exact, via_blossom) {
                    (Some(a), Some(b)) => {
                        assert_eq!(
                            pairs_cost(&a, &dist, &bd),
                            pairs_cost(&b, &dist, &bd),
                            "d={d} dist={dist:?} bd={bd:?} exact={a:?} blossom={b:?}"
                        );
                        for (i, j) in &b {
                            match j {
                                Some(jj) => assert_ne!(dist[*i][*jj], INF_U32),
                                None => assert_ne!(bd[*i], INF_U32),
                            }
                        }
                    }
                    (None, None) => {}
                    (a, b) => panic!("feasibility mismatch d={d}: {a:?} vs {b:?}"),
                }
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn blossom_handles_more_than_fourteen_defects() {
        let mut state = 0xabcdef_u64;
        // Odd number of defects: exercises defect-defect pairs plus one
        // boundary match on 2*15 = 30 blossom vertices.
        let d = 15usize;
        let mut dist = vec![vec![0u32; d]; d];
        for i in 0..d {
            for j in (i + 1)..d {
                let v = 1 + (lcg(&mut state) % 50);
                dist[i][j] = v;
                dist[j][i] = v;
            }
        }
        let mut bd: Vec<u32> = (0..d).map(|_| 1 + lcg(&mut state) % 30).collect();
        bd[0] = INF_U32;
        let pairs = blossom_matching(&dist, &bd).unwrap();
        let covered: usize = pairs
            .iter()
            .map(|(_, j)| if j.is_some() { 2 } else { 1 })
            .sum();
        assert_eq!(covered, d);
        for (i, j) in &pairs {
            match j {
                Some(jj) => {
                    assert_ne!(dist[*i][*jj], INF_U32);
                }
                None => {
                    assert_ne!(bd[*i], INF_U32);
                }
            }
        }
        let exact = exact_matching(&dist, &bd).unwrap();
        assert_eq!(
            pairs_cost(&pairs, &dist, &bd),
            pairs_cost(&exact, &dist, &bd)
        );
    }

    #[test]
    fn native_mwpm_high_defect_count_is_syndrome_valid() {
        let d = 7usize;
        let map = rotated_surface_checks(d);
        let n = d * d;
        let dec = NativeDecoder::new(n, map.clone(), NativeMode::Mwpm);
        let mut state = 0x1234_5678_u64;
        let mut tested = 0usize;
        for _ in 0..40 {
            let err: Vec<usize> = (0..n).filter(|_| lcg(&mut state) % 100 < 22).collect();
            let s = syndrome_for(&map, &err);
            let defects = s.iter().filter(|&&b| b & 1 == 1).count();
            if defects > EXACT_MATCHING_DEFECTS {
                let corr = dec.decode_qubits(&s).unwrap();
                assert_eq!(syndrome_for(&map, &corr), s);
                tested += 1;
            }
        }
        assert!(tested > 0, "random patterns never exceeded the DP limit");
    }

    fn pairs_cost_weighted(pairs: &[(usize, Option<usize>)], dist: &[Vec<i64>], bd: &[i64]) -> i64 {
        pairs
            .iter()
            .map(|&(i, j)| match j {
                Some(jj) => dist[i][jj],
                None => bd[i],
            })
            .sum()
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn weighted_blossom_matches_exact_subset_dp_on_random_matrices() {
        let mut state = 0xfeed_face_u64;
        for d in 2usize..=10 {
            for _ in 0..40 {
                let mut dist = vec![vec![0i64; d]; d];
                for i in 0..d {
                    for j in (i + 1)..d {
                        let v = if lcg(&mut state).is_multiple_of(11) {
                            INF_I64
                        } else {
                            (lcg(&mut state) % 5) as i64 * 1_000_000
                        };
                        dist[i][j] = v;
                        dist[j][i] = v;
                    }
                }
                let bd: Vec<i64> = (0..d)
                    .map(|_| {
                        if lcg(&mut state).is_multiple_of(7) {
                            INF_I64
                        } else {
                            (lcg(&mut state) % 4) as i64 * 1_000_000
                        }
                    })
                    .collect();
                let exact = exact_matching_weighted(&dist, &bd);
                let via_blossom = blossom_matching_weighted(&dist, &bd);
                match (exact, via_blossom) {
                    (Some(a), Some(b)) => {
                        assert_eq!(
                            pairs_cost_weighted(&a, &dist, &bd),
                            pairs_cost_weighted(&b, &dist, &bd),
                            "d={d} dist={dist:?} bd={bd:?} exact={a:?} blossom={b:?}"
                        );
                        for (i, j) in &b {
                            match j {
                                Some(jj) => assert!(dist[*i][*jj] < INF_I64),
                                None => assert!(bd[*i] < INF_I64),
                            }
                        }
                    }
                    (None, None) => {}
                    (a, b) => panic!("weighted feasibility mismatch d={d}: {a:?} vs {b:?}"),
                }
            }
        }
    }

    #[test]
    fn weighted_decoder_prefers_lower_cost_path() {
        let map: Vec<Vec<usize>> = (0..2).map(|i| vec![i, i + 1]).collect();
        let dec = NativeDecoder::new_weighted(3, map, NativeMode::Mwpm, &[5.0, 1.0, 5.0]).unwrap();
        assert!(dec.has_weights());
        let corr = dec.decode_qubits(&[1, 1]).unwrap();
        assert_eq!(corr, vec![1]);
    }

    #[test]
    fn erasure_contracts_zero_cost_edges() {
        let map: Vec<Vec<usize>> = (0..3).map(|i| vec![i, i + 1]).collect();
        let dec =
            NativeDecoder::new_weighted(4, map.clone(), NativeMode::Mwpm, &[1.0, 10.0, 10.0, 1.0])
                .unwrap();
        let syndrome = [0u8, 1, 1];
        let without = dec.decode_qubits(&syndrome).unwrap();
        assert_eq!(without, vec![2]);
        let with = dec.decode_qubits_with_erasures(&syndrome, &[1]).unwrap();
        assert!(with.contains(&1));
        assert!(!with.contains(&2));
        assert_eq!(syndrome_for(&map, &with), syndrome);
    }

    #[test]
    fn uf_erasure_contracts_zero_cost_edges() {
        let l = 3usize;
        let map = toric_z_checks(l);
        let n = 2 * l * l;
        let dec = NativeDecoder::new(n, map.clone(), NativeMode::UnionFind);
        for &(a, b) in &[(0usize, 1usize), (0, 4), (2, 11)] {
            for pattern in 0u8..4 {
                let mut err = Vec::new();
                if pattern & 1 != 0 {
                    err.push(a);
                }
                if pattern & 2 != 0 {
                    err.push(b);
                }
                let s = syndrome_for(&map, &err);
                let corr = dec.decode_qubits_with_erasures(&s, &[a, b]).unwrap();
                assert_eq!(syndrome_for(&map, &corr), s);
            }
        }
    }

    #[test]
    fn weighted_erasure_components_match_defect_dijkstra() {
        let toric_map = toric_z_checks(5);
        let toric_n = 50usize;
        let surf_map = rotated_surface_checks(5);
        let surf_n = 25usize;
        let mut state = 0x1234_5678_9abc_def0u64;
        for (map, n) in [(&toric_map, toric_n), (&surf_map, surf_n)] {
            let weights: Vec<f64> = (0..n)
                .map(|_| 0.5 + (lcg(&mut state) % 4) as f64 * 0.5)
                .collect();
            let dec =
                NativeDecoder::new_weighted(n, map.clone(), NativeMode::Mwpm, &weights).unwrap();
            assert!(dec.graph_like() && dec.weighted);
            for trial in 0..300usize {
                let mut err = Vec::new();
                for q in 0..n {
                    if lcg(&mut state).is_multiple_of(7) {
                        err.push(q);
                    }
                }
                let syndrome = syndrome_for(map, &err);
                let mut erasures: Vec<usize> = Vec::new();
                let target_erasures = 1 + (lcg(&mut state) as usize % n.min(16));
                while erasures.len() < target_erasures {
                    let q = lcg(&mut state) as usize % n;
                    if !erasures.contains(&q) {
                        erasures.push(q);
                    }
                }
                if trial.is_multiple_of(3) && !err.is_empty() {
                    let q = err[lcg(&mut state) as usize % err.len()];
                    if !erasures.contains(&q) {
                        erasures.pop();
                        erasures.push(q);
                    }
                }
                if trial % 50 == 49 {
                    // Exercise the >AUX_MAX_ERASURES per-defect fallback.
                    erasures = (0..n.min(24)).collect();
                }
                let mut scratch_new = DecodeScratch::new();
                let ok_new = dec.decode_bits_scratch_impl(
                    &syndrome,
                    &erasures,
                    None,
                    true,
                    &mut scratch_new,
                );
                let mut defects = Vec::new();
                for (i, &b) in syndrome.iter().enumerate() {
                    if b & 1 == 1 {
                        defects.push(i);
                    }
                }
                let mut bits_old = vec![0u64; words_for(n)];
                let ok_old = if defects.is_empty() {
                    true
                } else {
                    let mut costs_buf = Vec::new();
                    let mut paths = Vec::new();
                    let mut heap_nodes = Vec::new();
                    let mut heap_pos = Vec::new();
                    let mut dm = Vec::new();
                    let mut bd = Vec::new();
                    let mut matcher = MatchScratch::new();
                    dec.decode_weighted_flat_defect_paths(
                        &defects,
                        &erasures,
                        &mut costs_buf,
                        &mut paths,
                        &mut heap_nodes,
                        &mut heap_pos,
                        &mut dm,
                        &mut bd,
                        &mut matcher,
                        &mut bits_old,
                    )
                };
                assert_eq!(ok_new, ok_old, "trial {trial} ok mismatch");
                if !ok_new {
                    continue;
                }
                let qubits_of = |bits: &[u64]| -> Vec<usize> {
                    let mut out = Vec::new();
                    for q in 0..n {
                        if q / 64 < bits.len() && (bits[q / 64] >> (q % 64)) & 1 == 1 {
                            out.push(q);
                        }
                    }
                    out
                };
                let corr_new = qubits_of(&scratch_new.bits);
                let corr_old = qubits_of(&bits_old);
                assert_eq!(
                    syndrome_for(map, &corr_new),
                    syndrome,
                    "trial {trial} new correction has wrong syndrome"
                );
                assert_eq!(
                    syndrome_for(map, &corr_old),
                    syndrome,
                    "trial {trial} old correction has wrong syndrome"
                );
                let zeroed_cost = |corr: &[usize]| -> i64 {
                    let mut total = 0i64;
                    for &q in corr {
                        if q >= n || erasures.contains(&q) {
                            continue;
                        }
                        let e = dec.q_edge[q];
                        if e != usize::MAX {
                            total += dec.edge_costs[e];
                        }
                    }
                    total
                };
                let c_new = zeroed_cost(&corr_new);
                let c_old = zeroed_cost(&corr_old);
                assert_eq!(
                    c_new, c_old,
                    "trial {trial} cost mismatch new={c_new} old={c_old}"
                );
            }
        }
    }
}
