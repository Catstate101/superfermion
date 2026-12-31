//! Sparse blossom minimum-weight perfect matching.
//!
//! This is a clean Rust implementation of the Sparse Blossom algorithm
//! (Higgott & Gidney, "Sparse Blossom: correcting a million errors per core
//! second with minimum-weight matching", Quantum 9, 2025). The algorithm
//! floods graph-fill regions along edges of a sparse detector graph and grows
//! alternating trees, forming and shattering blossoms, until all defects are
//! matched (or an unmatched alternating tree proves no perfect matching
//! exists). It follows the same region/flooder/matcher structure as the
//! Apache-2.0 PyMatching reference implementation so that behavior and
//! tie-breaking stay close to PyMatching.
//!
//! Nodes, regions and alternating-tree nodes are referenced by `u32` indices
//! into reusable arenas to avoid per-shot pointer chasing and allocation.

const NONE: u32 = u32::MAX;
const EV_NO: u8 = 0;
const EV_LOOK_AT_NODE: u8 = 1;
const EV_LOOK_AT_SHRINKING_REGION: u8 = 2;

#[derive(Clone, Copy, Default)]
struct Varying(i64);

impl Varying {
    #[inline(always)]
    fn get_distance_at_time(&self, time: i64) -> i64 {
        if self.0 & 1 != 0 {
            (self.0 >> 2) + time
        } else if self.0 & 2 != 0 {
            (self.0 >> 2) - time
        } else {
            self.0 >> 2
        }
    }

    #[inline(always)]
    fn time_of_x_intercept_for_shrinking(&self) -> i64 {
        self.0 >> 2
    }

    #[inline(always)]
    fn then_growing_at_time(&self, time: i64) -> Varying {
        let d = self.get_distance_at_time(time);
        Varying(((d - time) << 2) + 1)
    }

    #[inline(always)]
    fn then_frozen_at_time(&self, time: i64) -> Varying {
        let d = self.get_distance_at_time(time);
        Varying(d << 2)
    }

    #[inline(always)]
    fn then_shrinking_at_time(&self, time: i64) -> Varying {
        let d = self.get_distance_at_time(time);
        Varying(((d + time) << 2) + 2)
    }

    #[inline(always)]
    fn growing_varying_with_zero_distance_at_time(time: i64) -> Varying {
        Varying(((-time) << 2) + 1)
    }

    #[inline(always)]
    fn is_growing(&self) -> bool {
        self.0 & 1 != 0
    }

    #[inline(always)]
    fn is_shrinking(&self) -> bool {
        self.0 & 2 != 0
    }

    #[inline(always)]
    fn y_intercept(&self) -> i64 {
        self.0 >> 2
    }

    #[inline(always)]
    fn add_offset(&self, offset: i64) -> Varying {
        Varying(self.0 + (offset << 2))
    }
}

#[derive(Clone, Copy)]
struct CompressedEdge {
    loc_from: u32,
    loc_to: u32,
    obs_mask: u64,
}

impl Default for CompressedEdge {
    fn default() -> Self {
        Self {
            loc_from: NONE,
            loc_to: NONE,
            obs_mask: 0,
        }
    }
}

impl CompressedEdge {
    #[inline(always)]
    fn reversed(&self) -> CompressedEdge {
        CompressedEdge {
            loc_from: self.loc_to,
            loc_to: self.loc_from,
            obs_mask: self.obs_mask,
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.loc_from = NONE;
        self.loc_to = NONE;
        self.obs_mask = 0;
    }
}

#[derive(Clone, Copy)]
struct RegionEdge {
    region: u32,
    edge: CompressedEdge,
}

#[derive(Clone, Copy)]
struct AltTreeEdge {
    node: u32,
    edge: CompressedEdge,
}

/// Static sparse detector graph with per-node adjacency in CSR form.
///
/// A boundary edge is encoded as neighbor `NONE` and, when present, is always
/// stored at local offset 0 of the node's adjacency list (matching the
/// reference flooder's convention).
pub struct SparseGraph {
    n_detectors: u32,
    start: Vec<u32>,
    adj_to: Vec<u32>,
    adj_weight: Vec<u32>,
    adj_obs: Vec<u64>,
}

impl SparseGraph {
    /// Build a sparse graph from unique, undirected edges. `v == n_detectors`
    /// denotes the boundary. `weight_int` values are the already-discretised,
    /// even edge weights.
    pub fn build(
        n_detectors: usize,
        edge_u: &[usize],
        edge_v: &[usize],
        weight_int: &[u32],
        edge_obs: &[u64],
    ) -> Self {
        let n = n_detectors;
        let m = edge_u.len();
        let mut is_boundary = vec![false; n];
        let mut deg = vec![0usize; n + 1];
        for i in 0..m {
            let u = edge_u[i];
            let v = edge_v[i];
            if v == n {
                is_boundary[u] = true;
            } else {
                deg[u] += 1;
                deg[v] += 1;
            }
        }
        let mut start = vec![0u32; n + 1];
        let mut total = 0usize;
        for i in 0..n {
            start[i] = total as u32;
            total += deg[i] + if is_boundary[i] { 1 } else { 0 };
        }
        start[n] = total as u32;
        let mut adj_to = vec![NONE; total];
        let mut adj_weight = vec![0u32; total];
        let mut adj_obs = vec![0u64; total];
        let mut cursor: Vec<usize> = (0..n)
            .map(|i| start[i] as usize + if is_boundary[i] { 1 } else { 0 })
            .collect();
        let mut boundary_used = vec![false; n];
        for i in 0..m {
            let u = edge_u[i];
            let v = edge_v[i];
            let w = weight_int[i];
            let o = edge_obs[i];
            if v == n {
                if !boundary_used[u] {
                    boundary_used[u] = true;
                    let p = start[u] as usize;
                    adj_to[p] = NONE;
                    adj_weight[p] = w;
                    adj_obs[p] = o;
                }
            } else {
                let pu = cursor[u];
                adj_to[pu] = v as u32;
                adj_weight[pu] = w;
                adj_obs[pu] = o;
                cursor[u] = pu + 1;
                let pv = cursor[v];
                adj_to[pv] = u as u32;
                adj_weight[pv] = w;
                adj_obs[pv] = o;
                cursor[v] = pv + 1;
            }
        }
        Self {
            n_detectors: n as u32,
            start,
            adj_to,
            adj_weight,
            adj_obs,
        }
    }

    #[inline(always)]
    pub fn n_detectors(&self) -> usize {
        self.n_detectors as usize
    }

    #[inline(always)]
    fn arc_range(&self, node: u32) -> (usize, usize) {
        (
            self.start[node as usize] as usize,
            self.start[node as usize + 1] as usize,
        )
    }

    #[inline(always)]
    fn neighbor(&self, node: u32, local: u32) -> u32 {
        unsafe {
            let base = *self.start.get_unchecked(node as usize) as usize;
            *self.adj_to.get_unchecked(base + local as usize)
        }
    }

    #[inline(always)]
    fn weight(&self, node: u32, local: u32) -> u32 {
        unsafe {
            let base = *self.start.get_unchecked(node as usize) as usize;
            *self.adj_weight.get_unchecked(base + local as usize)
        }
    }

    #[inline(always)]
    fn obs(&self, node: u32, local: u32) -> u64 {
        unsafe {
            let base = *self.start.get_unchecked(node as usize) as usize;
            *self.adj_obs.get_unchecked(base + local as usize)
        }
    }
}

#[derive(Clone, Copy)]
struct Event {
    time: i64,
    kind: u8,
    id: u32,
}

/// Monotonic radix heap with 65 bit buckets. Keys are non-decreasing i64
/// event times encoded as u64; bucket 0 is popped LIFO like the reference.
struct RadixHeap {
    buckets: Vec<Vec<Event>>,
    last: u64,
    len: usize,
}

impl RadixHeap {
    fn new() -> Self {
        let mut buckets = Vec::with_capacity(65);
        for _ in 0..65 {
            buckets.push(Vec::new());
        }
        Self {
            buckets,
            last: 0,
            len: 0,
        }
    }

    #[inline(always)]
    fn bucket_for(key: u64, last: u64) -> usize {
        if key == last {
            0
        } else {
            64 - (key ^ last).leading_zeros() as usize
        }
    }

    #[inline(always)]
    fn push(&mut self, ev: Event) {
        let key = ev.time as u64;
        debug_assert!(key >= self.last, "event scheduled in the past");
        let b = if key >= self.last {
            Self::bucket_for(key, self.last)
        } else {
            0
        };
        self.buckets[b].push(ev);
        self.len += 1;
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<Event> {
        if self.len == 0 {
            return None;
        }
        if self.buckets[0].is_empty() {
            let mut b = 1;
            while self.buckets[b].is_empty() {
                b += 1;
            }
            let mut src = std::mem::take(&mut self.buckets[b]);
            let mut min_key = u64::MAX;
            for e in src.iter() {
                let k = e.time as u64;
                if k < min_key {
                    min_key = k;
                }
            }
            self.last = min_key;
            for e in src.iter() {
                let k = e.time as u64;
                let tb = Self::bucket_for(k, self.last);
                debug_assert!(tb < b);
                self.buckets[tb].push(*e);
            }
            src.clear();
            self.buckets[b] = src;
        }
        self.len -= 1;
        self.buckets[0].pop()
    }

    fn clear(&mut self) {
        for b in &mut self.buckets {
            b.clear();
        }
        self.len = 0;
        self.last = 0;
    }

    /// Reset the monotonic baseline between shots. After a successful shot
    /// the queue has been fully drained, so all buckets are already empty.
    #[inline]
    fn reset_after_drain(&mut self) {
        if self.len == 0 {
            debug_assert!(self.buckets.iter().all(|b| b.is_empty()));
            self.last = 0;
        } else {
            self.clear();
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Tracker {
    desired_time: i64,
    queued_time: i64,
    has_desired: bool,
    has_queued: bool,
}

impl Tracker {
    #[inline(always)]
    fn clear(&mut self) {
        self.desired_time = 0;
        self.queued_time = 0;
        self.has_desired = false;
        self.has_queued = false;
    }

    #[inline(always)]
    fn set_desired_event(&mut self, ev: Event, queue: &mut RadixHeap) {
        self.has_desired = true;
        self.desired_time = ev.time;
        if !self.has_queued || self.queued_time > ev.time {
            self.queued_time = ev.time;
            self.has_queued = true;
            queue.push(ev);
        }
    }

    #[inline(always)]
    fn set_no_desired_event(&mut self) {
        self.has_desired = false;
    }

    #[inline(always)]
    fn dequeue_decision(&mut self, ev: Event, queue: &mut RadixHeap) -> bool {
        if !self.has_queued || ev.time != self.queued_time {
            return false;
        }
        self.has_queued = false;
        if !self.has_desired {
            return false;
        }
        if ev.time != self.desired_time {
            self.has_queued = true;
            self.queued_time = self.desired_time;
            queue.push(Event {
                time: self.desired_time,
                ..ev
            });
            return false;
        }
        self.has_desired = false;
        true
    }
}

#[derive(Clone, Copy)]
struct NodeState {
    region_that_arrived: u32,
    region_that_arrived_top: u32,
    wrapped_radius_cached: i64,
    reached_from_source: u32,
    observables_crossed_from_source: u64,
    radius_of_arrival: i64,
    tracker: Tracker,
    in_touched: bool,
}

impl NodeState {
    fn new() -> Self {
        Self {
            region_that_arrived: NONE,
            region_that_arrived_top: NONE,
            wrapped_radius_cached: 0,
            reached_from_source: NONE,
            observables_crossed_from_source: 0,
            radius_of_arrival: 0,
            tracker: Tracker::default(),
            in_touched: false,
        }
    }

    #[inline(always)]
    fn reset_ephemeral(&mut self) {
        self.observables_crossed_from_source = 0;
        self.reached_from_source = NONE;
        self.radius_of_arrival = 0;
        self.region_that_arrived = NONE;
        self.region_that_arrived_top = NONE;
        self.wrapped_radius_cached = 0;
        self.tracker.clear();
    }
}

struct Region {
    blossom_parent: u32,
    blossom_parent_top: u32,
    alt_tree_node: u32,
    radius: Varying,
    shrink_event_tracker: Tracker,
    match_region: u32,
    match_edge: CompressedEdge,
    blossom_children: Vec<RegionEdge>,
    shell_area: Vec<u32>,
}

impl Region {
    fn new(id: u32) -> Self {
        Self {
            blossom_parent: NONE,
            blossom_parent_top: id,
            alt_tree_node: NONE,
            radius: Varying(1),
            shrink_event_tracker: Tracker::default(),
            match_region: NONE,
            match_edge: CompressedEdge::default(),
            blossom_children: Vec::new(),
            shell_area: Vec::new(),
        }
    }

    #[inline]
    fn reset_for_alloc(&mut self, id: u32) {
        self.blossom_parent = NONE;
        self.blossom_parent_top = id;
        self.alt_tree_node = NONE;
        self.radius = Varying(1);
        self.shrink_event_tracker.clear();
        self.match_region = NONE;
        self.match_edge = CompressedEdge::default();
        self.blossom_children.clear();
        self.shell_area.clear();
    }
}

struct AltNode {
    inner_region: u32,
    outer_region: u32,
    inner_to_outer_edge: CompressedEdge,
    parent_node: u32,
    parent_edge: CompressedEdge,
    children: Vec<AltTreeEdge>,
    visited: bool,
}

impl AltNode {
    fn new() -> Self {
        Self {
            inner_region: NONE,
            outer_region: NONE,
            inner_to_outer_edge: CompressedEdge::default(),
            parent_node: NONE,
            parent_edge: CompressedEdge::default(),
            children: Vec::new(),
            visited: false,
        }
    }

    #[inline]
    fn reset_for_alloc(&mut self) {
        self.inner_region = NONE;
        self.outer_region = NONE;
        self.inner_to_outer_edge = CompressedEdge::default();
        self.parent_node = NONE;
        self.parent_edge = CompressedEdge::default();
        self.children.clear();
        self.visited = false;
    }
}

#[derive(Clone, Copy)]
enum MwpmEvent {
    None,
    HitRegion {
        region1: u32,
        region2: u32,
        edge: CompressedEdge,
    },
    HitBoundary {
        region: u32,
        edge: CompressedEdge,
    },
    BlossomShatter {
        blossom: u32,
        in_parent: u32,
        in_child: u32,
    },
}

impl MwpmEvent {
    #[inline(always)]
    fn is_none(&self) -> bool {
        matches!(self, MwpmEvent::None)
    }
}

/// Reusable per-thread state of the sparse blossom matcher.
pub struct SparseBlossomState {
    nodes: Vec<NodeState>,
    regions: Vec<Region>,
    region_free: Vec<u32>,
    alt_nodes: Vec<AltNode>,
    alt_free: Vec<u32>,
    alt_live: u32,
    queue: RadixHeap,
    cur_time: i64,
    touched: Vec<u32>,
    defects: Vec<u32>,
    /// Matched defect pairs from the most recent successful decode. Boundary
    /// pairs use `NONE` as the second endpoint.
    matched_pairs: Vec<(u32, u32)>,
    /// True on first use or after a failed shot, when arenas and nodes may
    /// still hold live state that must be fully cleared.
    needs_full_reset: bool,
}

impl SparseBlossomState {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            regions: Vec::new(),
            region_free: Vec::new(),
            alt_nodes: Vec::new(),
            alt_free: Vec::new(),
            alt_live: 0,
            queue: RadixHeap::new(),
            cur_time: 0,
            touched: Vec::new(),
            defects: Vec::new(),
            matched_pairs: Vec::new(),
            needs_full_reset: true,
        }
    }

    /// Matched detector pairs from the most recent successful [`Self::decode`]
    /// call. Boundary matches have `loc_to == u32::MAX`.
    #[inline]
    pub fn matched_pairs(&self) -> &[(u32, u32)] {
        &self.matched_pairs
    }

    #[inline]
    fn reset_state(&mut self, n_detectors: usize) {
        if self.needs_full_reset {
            for &node in self.touched.iter() {
                if (node as usize) < self.nodes.len() {
                    let n = &mut self.nodes[node as usize];
                    n.reset_ephemeral();
                    n.in_touched = false;
                }
            }
            self.touched.clear();
            self.region_free.clear();
            self.region_free.reserve(self.regions.len());
            for i in (0..self.regions.len() as u32).rev() {
                self.region_free.push(i);
            }
            self.alt_free.clear();
            self.alt_free.reserve(self.alt_nodes.len());
            for i in (0..self.alt_nodes.len() as u32).rev() {
                self.alt_free.push(i);
            }
            self.alt_live = 0;
            self.queue.clear();
            self.needs_full_reset = false;
        } else {
            // Successful extraction cleaned every occupied node and deleted
            // every region/alternating node; only the shot time origin and
            // the drained queue baseline need resetting.
            debug_assert_eq!(self.alt_free.len(), self.alt_nodes.len());
            debug_assert_eq!(self.region_free.len(), self.regions.len());
            self.queue.reset_after_drain();
        }
        self.cur_time = 0;
        if self.nodes.len() < n_detectors {
            self.nodes.resize_with(n_detectors, NodeState::new);
        }
    }

    #[inline(always)]
    fn alloc_region(&mut self) -> u32 {
        if let Some(id) = self.region_free.pop() {
            self.regions[id as usize].reset_for_alloc(id);
            id
        } else {
            let id = self.regions.len() as u32;
            self.regions.push(Region::new(id));
            id
        }
    }

    #[inline(always)]
    fn del_region(&mut self, id: u32) {
        self.region_free.push(id);
    }

    #[inline(always)]
    fn alloc_alt(&mut self) -> u32 {
        let id = if let Some(id) = self.alt_free.pop() {
            self.alt_nodes[id as usize].reset_for_alloc();
            id
        } else {
            let id = self.alt_nodes.len() as u32;
            self.alt_nodes.push(AltNode::new());
            id
        };
        self.alt_live += 1;
        id
    }

    #[inline(always)]
    fn del_alt(&mut self, id: u32) {
        self.alt_free.push(id);
        self.alt_live -= 1;
    }

    #[inline(always)]
    fn local_radius(&self, _g: &SparseGraph, node: u32) -> Varying {
        let n = unsafe { self.nodes.get_unchecked(node as usize) };
        if n.region_that_arrived_top == NONE {
            Varying(0)
        } else {
            let top = unsafe {
                self.regions
                    .get_unchecked(n.region_that_arrived_top as usize)
            };
            top.radius.add_offset(n.wrapped_radius_cached)
        }
    }

    #[inline(always)]
    fn compute_wrapped_radius(&self, node: u32) -> i64 {
        let n = unsafe { self.nodes.get_unchecked(node as usize) };
        if n.reached_from_source == NONE {
            return 0;
        }
        let top = n.region_that_arrived_top;
        let mut r = n.region_that_arrived;
        let mut total = 0i64;
        while r != top {
            debug_assert!(r != NONE);
            if r == NONE {
                break;
            }
            let region = unsafe { self.regions.get_unchecked(r as usize) };
            total += region.radius.y_intercept();
            r = region.blossom_parent;
        }
        total - n.radius_of_arrival
    }

    #[inline(always)]
    fn heir_region_on_shatter(&self, node: u32) -> u32 {
        let n = &self.nodes[node as usize];
        let top = n.region_that_arrived_top;
        let mut r = n.region_that_arrived;
        loop {
            debug_assert!(r != NONE);
            if r == NONE {
                return NONE;
            }
            let p = self.regions[r as usize].blossom_parent;
            if p == top {
                return r;
            }
            r = p;
        }
    }

    #[inline(always)]
    fn index_of_neighbor(g: &SparseGraph, u: u32, target: u32) -> u32 {
        let (s, e) = g.arc_range(u);
        let mut p = s;
        while p < e {
            if g.adj_to[p] == target {
                return (p - s) as u32;
            }
            p += 1;
        }
        debug_assert!(false, "neighbor not found");
        NONE
    }

    #[inline(always)]
    fn find_next_event_not_occupied(
        &self,
        g: &SparseGraph,
        node: u32,
        rad1: Varying,
    ) -> (u32, i64) {
        let (start_pos, end_pos) = g.arc_range(node);
        let mut p = start_pos;
        if p < end_pos && g.adj_to[p] == NONE {
            p += 1;
        }
        let mut best_time = i64::MAX;
        let mut best_neighbor = NONE;
        while p < end_pos {
            let w = g.adj_weight[p] as i64;
            let nb = g.adj_to[p];
            let rad2 = self.local_radius(g, nb);
            if rad2.is_growing() {
                let collision_time = w - rad1.y_intercept() - rad2.y_intercept();
                if collision_time < best_time {
                    best_time = collision_time;
                    best_neighbor = (p - start_pos) as u32;
                }
            }
            p += 1;
        }
        (best_neighbor, best_time)
    }

    #[inline(always)]
    fn find_next_event_occupied_by_growing(
        &self,
        g: &SparseGraph,
        node: u32,
        rad1: Varying,
    ) -> (u32, i64) {
        let (start_pos, end_pos) = g.arc_range(node);
        let mut p = start_pos;
        let mut best_time = i64::MAX;
        let mut best_neighbor = NONE;
        if p < end_pos && g.adj_to[p] == NONE {
            let collision_time = g.adj_weight[p] as i64 - rad1.y_intercept();
            if collision_time < best_time {
                best_time = collision_time;
                best_neighbor = 0;
            }
            p += 1;
        }
        let top = self.nodes[node as usize].region_that_arrived_top;
        while p < end_pos {
            let nb = g.adj_to[p];
            if self.nodes[nb as usize].region_that_arrived_top == top {
                p += 1;
                continue;
            }
            let rad2 = self.local_radius(g, nb);
            if rad2.is_shrinking() {
                p += 1;
                continue;
            }
            let mut collision_time =
                g.adj_weight[p] as i64 - rad1.y_intercept() - rad2.y_intercept();
            if rad2.is_growing() {
                collision_time >>= 1;
            }
            if collision_time < best_time {
                best_time = collision_time;
                best_neighbor = (p - start_pos) as u32;
            }
            p += 1;
        }
        (best_neighbor, best_time)
    }

    #[inline(always)]
    fn find_next_node_event(&self, g: &SparseGraph, node: u32) -> (u32, i64) {
        let rad1 = self.local_radius(g, node);
        if rad1.is_growing() {
            self.find_next_event_occupied_by_growing(g, node, rad1)
        } else {
            self.find_next_event_not_occupied(g, node, rad1)
        }
    }

    #[inline]
    fn reschedule_events_at_detector_node(&mut self, g: &SparseGraph, node: u32) {
        let (idx, t) = self.find_next_node_event(g, node);
        if idx == NONE {
            self.nodes[node as usize].tracker.set_no_desired_event();
        } else {
            let ev = Event {
                time: t,
                kind: EV_LOOK_AT_NODE,
                id: node,
            };
            let tr = &mut self.nodes[node as usize].tracker;
            let q = &mut self.queue;
            tr.set_desired_event(ev, q);
        }
    }

    fn schedule_tentative_shrink_event(&mut self, g: &SparseGraph, region: u32) {
        let t = if self.regions[region as usize].shell_area.is_empty() {
            self.regions[region as usize]
                .radius
                .time_of_x_intercept_for_shrinking()
        } else {
            let last = *self.regions[region as usize].shell_area.last().unwrap();
            self.local_radius(g, last)
                .time_of_x_intercept_for_shrinking()
        };
        let ev = Event {
            time: t,
            kind: EV_LOOK_AT_SHRINKING_REGION,
            id: region,
        };
        let tr = &mut self.regions[region as usize].shrink_event_tracker;
        let q = &mut self.queue;
        tr.set_desired_event(ev, q);
    }

    #[inline]
    fn node_becomes_occupied(&mut self, node: u32) {
        let n = &mut self.nodes[node as usize];
        if !n.in_touched {
            n.in_touched = true;
            self.touched.push(node);
        }
    }

    fn do_region_created_at_empty_detector_node(
        &mut self,
        g: &SparseGraph,
        region: u32,
        node: u32,
    ) {
        {
            let n = &mut self.nodes[node as usize];
            n.reached_from_source = node;
            n.radius_of_arrival = 0;
            n.region_that_arrived = region;
            n.region_that_arrived_top = region;
            n.wrapped_radius_cached = 0;
        }
        self.node_becomes_occupied(node);
        self.regions[region as usize].shell_area.push(node);
        self.reschedule_events_at_detector_node(g, node);
    }

    fn do_region_arriving_at_empty_detector_node(
        &mut self,
        g: &SparseGraph,
        region: u32,
        empty_node: u32,
        from_node: u32,
        from_to_empty_index: u32,
    ) {
        let obs = self.nodes[from_node as usize].observables_crossed_from_source
            ^ g.obs(from_node, from_to_empty_index);
        let src = self.nodes[from_node as usize].reached_from_source;
        let arrival = self.regions[region as usize]
            .radius
            .get_distance_at_time(self.cur_time);
        let top = self.regions[region as usize].blossom_parent_top;
        {
            let en = &mut self.nodes[empty_node as usize];
            en.observables_crossed_from_source = obs;
            en.reached_from_source = src;
            en.radius_of_arrival = arrival;
            en.region_that_arrived = region;
            en.region_that_arrived_top = top;
            en.wrapped_radius_cached = 0;
        }
        self.node_becomes_occupied(empty_node);
        let wr = self.compute_wrapped_radius(empty_node);
        self.nodes[empty_node as usize].wrapped_radius_cached = wr;
        self.regions[region as usize].shell_area.push(empty_node);
        self.reschedule_events_at_detector_node(g, empty_node);
    }

    fn do_region_shrinking(&mut self, g: &SparseGraph, region: u32) -> MwpmEvent {
        let shell_len = self.regions[region as usize].shell_area.len();
        if shell_len == 0 {
            return self.do_blossom_shattering(region);
        }
        if shell_len == 1 && self.regions[region as usize].blossom_children.is_empty() {
            return self.do_degenerate_implosion(region);
        }
        let leaving = self.regions[region as usize].shell_area.pop().unwrap();
        {
            let n = &mut self.nodes[leaving as usize];
            n.region_that_arrived = NONE;
            n.region_that_arrived_top = NONE;
            n.wrapped_radius_cached = 0;
            n.reached_from_source = NONE;
            n.radius_of_arrival = 0;
            n.observables_crossed_from_source = 0;
        }
        self.reschedule_events_at_detector_node(g, leaving);
        self.schedule_tentative_shrink_event(g, region);
        MwpmEvent::None
    }

    fn do_neighbor_interaction(
        &mut self,
        g: &SparseGraph,
        src: u32,
        src_to_dst_index: u32,
        dst: u32,
    ) -> MwpmEvent {
        let src_occ = self.nodes[src as usize].region_that_arrived != NONE;
        let dst_occ = self.nodes[dst as usize].region_that_arrived != NONE;
        if src_occ && !dst_occ {
            let region = self.nodes[src as usize].region_that_arrived_top;
            self.do_region_arriving_at_empty_detector_node(g, region, dst, src, src_to_dst_index);
            MwpmEvent::None
        } else if dst_occ && !src_occ {
            let region = self.nodes[dst as usize].region_that_arrived_top;
            let rev = Self::index_of_neighbor(g, dst, src);
            self.do_region_arriving_at_empty_detector_node(g, region, src, dst, rev);
            MwpmEvent::None
        } else {
            let r1 = self.nodes[src as usize].region_that_arrived_top;
            let r2 = self.nodes[dst as usize].region_that_arrived_top;
            let edge = CompressedEdge {
                loc_from: self.nodes[src as usize].reached_from_source,
                loc_to: self.nodes[dst as usize].reached_from_source,
                obs_mask: self.nodes[src as usize].observables_crossed_from_source
                    ^ self.nodes[dst as usize].observables_crossed_from_source
                    ^ g.obs(src, src_to_dst_index),
            };
            MwpmEvent::HitRegion {
                region1: r1,
                region2: r2,
                edge,
            }
        }
    }

    #[inline]
    fn do_region_hit_boundary_interaction(&self, g: &SparseGraph, node: u32) -> MwpmEvent {
        let n = &self.nodes[node as usize];
        MwpmEvent::HitBoundary {
            region: n.region_that_arrived_top,
            edge: CompressedEdge {
                loc_from: n.reached_from_source,
                loc_to: NONE,
                obs_mask: n.observables_crossed_from_source ^ g.obs(node, 0),
            },
        }
    }

    fn do_degenerate_implosion(&self, region: u32) -> MwpmEvent {
        let alt = self.regions[region as usize].alt_tree_node;
        let parent_node = self.alt_nodes[alt as usize].parent_node;
        let r1 = self.alt_nodes[parent_node as usize].outer_region;
        let r2 = self.alt_nodes[alt as usize].outer_region;
        let p_edge = self.alt_nodes[alt as usize].parent_edge;
        let i_edge = self.alt_nodes[alt as usize].inner_to_outer_edge;
        MwpmEvent::HitRegion {
            region1: r1,
            region2: r2,
            edge: CompressedEdge {
                loc_from: p_edge.loc_to,
                loc_to: i_edge.loc_to,
                obs_mask: p_edge.obs_mask ^ i_edge.obs_mask,
            },
        }
    }

    fn do_blossom_shattering(&self, region: u32) -> MwpmEvent {
        let alt = self.regions[region as usize].alt_tree_node;
        let p_edge = self.alt_nodes[alt as usize].parent_edge;
        let i_edge = self.alt_nodes[alt as usize].inner_to_outer_edge;
        let in_parent = self.heir_region_on_shatter(p_edge.loc_from);
        let in_child = self.heir_region_on_shatter(i_edge.loc_from);
        MwpmEvent::BlossomShatter {
            blossom: region,
            in_parent,
            in_child,
        }
    }

    #[inline]
    fn set_region_frozen(&mut self, g: &SparseGraph, region: u32) {
        let was_shrinking = self.regions[region as usize].radius.is_shrinking();
        let ct = self.cur_time;
        let radius = self.regions[region as usize].radius.then_frozen_at_time(ct);
        self.regions[region as usize].radius = radius;
        self.regions[region as usize]
            .shrink_event_tracker
            .set_no_desired_event();
        if was_shrinking {
            self.reschedule_all_nodes_in_total_area(g, region);
        }
    }

    fn set_region_growing(&mut self, g: &SparseGraph, region: u32) {
        let ct = self.cur_time;
        let radius = self.regions[region as usize]
            .radius
            .then_growing_at_time(ct);
        self.regions[region as usize].radius = radius;
        self.regions[region as usize]
            .shrink_event_tracker
            .set_no_desired_event();
        self.reschedule_all_nodes_in_total_area(g, region);
    }

    fn set_region_shrinking(&mut self, g: &SparseGraph, region: u32) {
        let ct = self.cur_time;
        let radius = self.regions[region as usize]
            .radius
            .then_shrinking_at_time(ct);
        self.regions[region as usize].radius = radius;
        self.schedule_tentative_shrink_event(g, region);
        self.clear_node_events_in_total_area(region);
    }

    fn reschedule_all_nodes_in_total_area(&mut self, g: &SparseGraph, region: u32) {
        let len = self.regions[region as usize].shell_area.len();
        for i in 0..len {
            let node = self.regions[region as usize].shell_area[len - 1 - i];
            self.reschedule_events_at_detector_node(g, node);
        }
        let nchild = self.regions[region as usize].blossom_children.len();
        for i in 0..nchild {
            let child = self.regions[region as usize].blossom_children[i].region;
            self.reschedule_all_nodes_in_total_area(g, child);
        }
    }

    fn clear_node_events_in_total_area(&mut self, region: u32) {
        let len = self.regions[region as usize].shell_area.len();
        for i in 0..len {
            let node = self.regions[region as usize].shell_area[len - 1 - i];
            self.nodes[node as usize].tracker.set_no_desired_event();
        }
        let nchild = self.regions[region as usize].blossom_children.len();
        for i in 0..nchild {
            let child = self.regions[region as usize].blossom_children[i].region;
            self.clear_node_events_in_total_area(child);
        }
    }

    fn update_wrapped_descendants(&mut self, top: u32, desc: u32, update_wrapped: bool) {
        self.regions[desc as usize].blossom_parent_top = top;
        let len = self.regions[desc as usize].shell_area.len();
        for i in 0..len {
            let node = self.regions[desc as usize].shell_area[i];
            self.nodes[node as usize].region_that_arrived_top = top;
            if update_wrapped {
                let wr = self.compute_wrapped_radius(node);
                self.nodes[node as usize].wrapped_radius_cached = wr;
            }
        }
        let nchild = self.regions[desc as usize].blossom_children.len();
        for i in 0..nchild {
            let child = self.regions[desc as usize].blossom_children[i].region;
            self.update_wrapped_descendants(top, child, update_wrapped);
        }
    }

    fn clear_blossom_parent(&mut self, region: u32) {
        self.regions[region as usize].blossom_parent = NONE;
        self.update_wrapped_descendants(region, region, true);
    }

    fn clear_blossom_parent_ignoring_wrapped_radius(&mut self, region: u32) {
        self.regions[region as usize].blossom_parent = NONE;
        self.update_wrapped_descendants(region, region, false);
    }

    fn wrap_into_blossom(&mut self, child: u32, blossom: u32) {
        self.regions[child as usize].blossom_parent = blossom;
        self.update_wrapped_descendants(blossom, child, true);
    }

    fn create_blossom(&mut self, g: &SparseGraph, contained: Vec<RegionEdge>) -> u32 {
        let blossom = self.alloc_region();
        let ct = self.cur_time;
        self.regions[blossom as usize].radius =
            Varying::growing_varying_with_zero_distance_at_time(ct);
        self.regions[blossom as usize].blossom_children = contained;
        let nchild = self.regions[blossom as usize].blossom_children.len();
        for i in 0..nchild {
            let child = self.regions[blossom as usize].blossom_children[i].region;
            let frozen = self.regions[child as usize].radius.then_frozen_at_time(ct);
            self.regions[child as usize].radius = frozen;
            self.wrap_into_blossom(child, blossom);
            self.regions[child as usize]
                .shrink_event_tracker
                .set_no_desired_event();
        }
        self.reschedule_all_nodes_in_total_area(g, blossom);
        blossom
    }

    fn do_look_at_node_event(&mut self, g: &SparseGraph, node: u32) -> MwpmEvent {
        let (next_idx, next_time) = self.find_next_node_event(g, node);
        if next_time == self.cur_time {
            let ev = Event {
                time: self.cur_time,
                kind: EV_LOOK_AT_NODE,
                id: node,
            };
            let tr = &mut self.nodes[node as usize].tracker;
            let q = &mut self.queue;
            tr.set_desired_event(ev, q);
            if next_idx == NONE {
                return MwpmEvent::None;
            }
            let neighbor = g.neighbor(node, next_idx);
            if neighbor == NONE {
                return self.do_region_hit_boundary_interaction(g, node);
            }
            return self.do_neighbor_interaction(g, node, next_idx, neighbor);
        } else if next_idx != NONE {
            let ev = Event {
                time: next_time,
                kind: EV_LOOK_AT_NODE,
                id: node,
            };
            let tr = &mut self.nodes[node as usize].tracker;
            let q = &mut self.queue;
            tr.set_desired_event(ev, q);
        }
        MwpmEvent::None
    }

    fn dequeue_valid(&mut self) -> Option<Event> {
        loop {
            let ev = self.queue.pop()?;
            self.cur_time = ev.time;
            let keep = match ev.kind {
                EV_LOOK_AT_NODE => {
                    let tr = &mut self.nodes[ev.id as usize].tracker;
                    let q = &mut self.queue;
                    tr.dequeue_decision(ev, q)
                }
                EV_LOOK_AT_SHRINKING_REGION => {
                    let tr = &mut self.regions[ev.id as usize].shrink_event_tracker;
                    let q = &mut self.queue;
                    tr.dequeue_decision(ev, q)
                }
                _ => true,
            };
            if keep {
                return Some(ev);
            }
        }
    }

    fn run_until_next_mwpm_notification(&mut self, g: &SparseGraph) -> MwpmEvent {
        loop {
            let ev = match self.dequeue_valid() {
                Some(ev) => ev,
                None => return MwpmEvent::None,
            };
            let notification = match ev.kind {
                EV_LOOK_AT_NODE => self.do_look_at_node_event(g, ev.id),
                EV_LOOK_AT_SHRINKING_REGION => self.do_region_shrinking(g, ev.id),
                _ => MwpmEvent::None,
            };
            if !notification.is_none() {
                return notification;
            }
        }
    }

    // ------------------------------------------------------------------
    // Matcher / alternating-tree handling
    // ------------------------------------------------------------------

    #[inline(always)]
    fn add_match(&mut self, a: u32, b: u32, edge: CompressedEdge) {
        self.regions[a as usize].match_region = b;
        self.regions[a as usize].match_edge = edge;
        self.regions[b as usize].match_region = a;
        self.regions[b as usize].match_edge = edge.reversed();
    }

    #[inline(always)]
    fn add_child(&mut self, parent: u32, child_node: u32, edge: CompressedEdge) {
        self.alt_nodes[parent as usize].children.push(AltTreeEdge {
            node: child_node,
            edge,
        });
        self.alt_nodes[child_node as usize].parent_node = parent;
        self.alt_nodes[child_node as usize].parent_edge = edge.reversed();
    }

    #[inline(always)]
    fn unstable_erase_child(&mut self, parent: u32, child_node: u32) {
        let children = &mut self.alt_nodes[parent as usize].children;
        if let Some(idx) = children.iter().position(|c| c.node == child_node) {
            let last = children.len() - 1;
            if last > 0 {
                children[idx] = children[last];
                children.pop();
            } else {
                children.clear();
            }
        }
    }

    fn make_child(
        &mut self,
        parent: u32,
        child_inner: u32,
        child_outer: u32,
        child_inner_to_outer_edge: CompressedEdge,
        child_compressed_edge: CompressedEdge,
    ) -> u32 {
        let child = self.alloc_alt();
        {
            let a = &mut self.alt_nodes[child as usize];
            a.inner_region = child_inner;
            a.outer_region = child_outer;
            a.inner_to_outer_edge = child_inner_to_outer_edge;
        }
        self.regions[child_inner as usize].alt_tree_node = child;
        self.regions[child_outer as usize].alt_tree_node = child;
        self.add_child(parent, child, child_compressed_edge);
        child
    }

    fn become_root(&mut self, node: u32) {
        let old_parent = self.alt_nodes[node as usize].parent_node;
        if old_parent == NONE {
            return;
        }
        self.become_root(old_parent);
        let parent_edge = self.alt_nodes[node as usize].parent_edge;
        let old_inner = self.alt_nodes[node as usize].inner_region;
        let old_ito = self.alt_nodes[node as usize].inner_to_outer_edge;
        {
            let p = &mut self.alt_nodes[old_parent as usize];
            p.inner_region = old_inner;
            p.inner_to_outer_edge = parent_edge;
        }
        self.alt_nodes[node as usize].inner_region = NONE;
        self.unstable_erase_child(old_parent, node);
        self.alt_nodes[node as usize].parent_node = NONE;
        self.alt_nodes[node as usize].parent_edge = CompressedEdge::default();
        self.add_child(node, old_parent, old_ito.reversed());
        self.alt_nodes[node as usize].inner_to_outer_edge = CompressedEdge::default();
    }

    fn most_recent_common_ancestor(&mut self, a: u32, b: u32) -> u32 {
        let mut this_current = a;
        self.alt_nodes[this_current as usize].visited = true;
        let mut other_current = b;
        self.alt_nodes[other_current as usize].visited = true;
        let common_ancestor: u32;
        loop {
            let this_parent = self.alt_nodes[this_current as usize].parent_node;
            let other_parent = self.alt_nodes[other_current as usize].parent_node;
            if this_parent != NONE || other_parent != NONE {
                if this_parent != NONE {
                    this_current = this_parent;
                    if self.alt_nodes[this_current as usize].visited {
                        common_ancestor = this_current;
                        break;
                    }
                    self.alt_nodes[this_current as usize].visited = true;
                }
                if other_parent != NONE {
                    other_current = other_parent;
                    if self.alt_nodes[other_current as usize].visited {
                        common_ancestor = other_current;
                        break;
                    }
                    self.alt_nodes[other_current as usize].visited = true;
                }
            } else {
                return NONE;
            }
        }
        self.alt_nodes[common_ancestor as usize].visited = false;
        let mut this_parent = self.alt_nodes[common_ancestor as usize].parent_node;
        while this_parent != NONE && self.alt_nodes[this_parent as usize].visited {
            self.alt_nodes[this_parent as usize].visited = false;
            this_parent = self.alt_nodes[this_parent as usize].parent_node;
        }
        common_ancestor
    }

    fn prune_upward_path_stopping_before(
        &mut self,
        node: u32,
        prune_parent: u32,
        back: bool,
    ) -> (Vec<AltTreeEdge>, Vec<RegionEdge>) {
        let mut orphan_edges: Vec<AltTreeEdge> = Vec::new();
        let mut pruned_path_region_edges: Vec<RegionEdge> = Vec::new();
        let mut current = node;
        while current != prune_parent {
            {
                let ch = &mut self.alt_nodes[current as usize].children;
                if orphan_edges.is_empty() {
                    orphan_edges = std::mem::take(ch);
                } else {
                    orphan_edges.append(ch);
                }
            }
            let parent_node = self.alt_nodes[current as usize].parent_node;
            let inner_to_outer = self.alt_nodes[current as usize].inner_to_outer_edge;
            let parent_edge = self.alt_nodes[current as usize].parent_edge;
            let outer_region = self.alt_nodes[current as usize].outer_region;
            let inner_region = self.alt_nodes[current as usize].inner_region;
            if back {
                pruned_path_region_edges.push(RegionEdge {
                    region: inner_region,
                    edge: inner_to_outer,
                });
                let parent_outer = self.alt_nodes[parent_node as usize].outer_region;
                pruned_path_region_edges.push(RegionEdge {
                    region: parent_outer,
                    edge: parent_edge.reversed(),
                });
            } else {
                pruned_path_region_edges.push(RegionEdge {
                    region: outer_region,
                    edge: inner_to_outer.reversed(),
                });
                pruned_path_region_edges.push(RegionEdge {
                    region: inner_region,
                    edge: parent_edge,
                });
            }
            self.unstable_erase_child(parent_node, current);
            self.regions[outer_region as usize].alt_tree_node = NONE;
            if inner_region != NONE {
                self.regions[inner_region as usize].alt_tree_node = NONE;
            }
            self.del_alt(current);
            current = parent_node;
        }
        (orphan_edges, pruned_path_region_edges)
    }

    fn shatter_descendants_into_matches_and_freeze(&mut self, g: &SparseGraph, node: u32) {
        let children = std::mem::take(&mut self.alt_nodes[node as usize].children);
        for ce in children.iter() {
            self.shatter_descendants_into_matches_and_freeze(g, ce.node);
        }
        let inner = self.alt_nodes[node as usize].inner_region;
        let outer = self.alt_nodes[node as usize].outer_region;
        let ito = self.alt_nodes[node as usize].inner_to_outer_edge;
        if inner != NONE {
            self.alt_nodes[node as usize].parent_node = NONE;
            self.alt_nodes[node as usize].parent_edge = CompressedEdge::default();
            self.add_match(inner, outer, ito);
            self.set_region_frozen(g, inner);
            self.set_region_frozen(g, outer);
            self.regions[inner as usize].alt_tree_node = NONE;
            self.regions[outer as usize].alt_tree_node = NONE;
        }
        if outer != NONE {
            self.regions[outer as usize].alt_tree_node = NONE;
        }
        self.del_alt(node);
    }

    fn handle_tree_hitting_boundary(&mut self, g: &SparseGraph, region: u32, edge: CompressedEdge) {
        let alt = self.regions[region as usize].alt_tree_node;
        self.become_root(alt);
        self.shatter_descendants_into_matches_and_freeze(g, alt);
        self.regions[region as usize].match_region = NONE;
        self.regions[region as usize].match_edge = edge;
        self.set_region_frozen(g, region);
    }

    fn handle_tree_hitting_boundary_match(
        &mut self,
        g: &SparseGraph,
        unmatched_region: u32,
        matched_region: u32,
        edge: CompressedEdge,
    ) {
        let alt = self.regions[unmatched_region as usize].alt_tree_node;
        self.add_match(unmatched_region, matched_region, edge);
        self.set_region_frozen(g, unmatched_region);
        self.become_root(alt);
        self.shatter_descendants_into_matches_and_freeze(g, alt);
    }

    fn handle_tree_hitting_other_tree(
        &mut self,
        g: &SparseGraph,
        r1: u32,
        r2: u32,
        edge: CompressedEdge,
        alt1: u32,
        alt2: u32,
    ) {
        self.become_root(alt1);
        self.become_root(alt2);
        self.shatter_descendants_into_matches_and_freeze(g, alt1);
        self.shatter_descendants_into_matches_and_freeze(g, alt2);
        self.add_match(r1, r2, edge);
        self.set_region_frozen(g, r1);
        self.set_region_frozen(g, r2);
    }

    fn handle_tree_hitting_match(
        &mut self,
        g: &SparseGraph,
        unmatched_region: u32,
        matched_region: u32,
        edge: CompressedEdge,
    ) {
        let alt = self.regions[unmatched_region as usize].alt_tree_node;
        let other_match = self.regions[matched_region as usize].match_region;
        let match_edge = self.regions[matched_region as usize].match_edge;
        self.make_child(alt, matched_region, other_match, match_edge, edge);
        self.regions[other_match as usize].match_region = NONE;
        self.regions[other_match as usize].match_edge.clear();
        self.regions[matched_region as usize].match_region = NONE;
        self.regions[matched_region as usize].match_edge.clear();
        self.set_region_shrinking(g, matched_region);
        self.set_region_growing(g, other_match);
    }

    fn handle_tree_hitting_self(
        &mut self,
        g: &SparseGraph,
        r1: u32,
        _r2: u32,
        edge: CompressedEdge,
        alt1: u32,
        alt2: u32,
        common_ancestor: u32,
    ) {
        let (orphan1, path1) = self.prune_upward_path_stopping_before(alt1, common_ancestor, true);
        let (orphan2, path2) = self.prune_upward_path_stopping_before(alt2, common_ancestor, false);
        let mut blossom_cycle: Vec<RegionEdge> = path2;
        blossom_cycle.reserve(path1.len() + 1);
        for i in (0..path1.len()).rev() {
            blossom_cycle.push(path1[i]);
        }
        blossom_cycle.push(RegionEdge { region: r1, edge });
        let old_outer = self.alt_nodes[common_ancestor as usize].outer_region;
        self.regions[old_outer as usize].alt_tree_node = NONE;
        let blossom = self.create_blossom(g, blossom_cycle);
        self.alt_nodes[common_ancestor as usize].outer_region = blossom;
        self.regions[blossom as usize].alt_tree_node = common_ancestor;
        for c in orphan1.into_iter() {
            self.add_child(common_ancestor, c.node, c.edge);
        }
        for c in orphan2.into_iter() {
            self.add_child(common_ancestor, c.node, c.edge);
        }
    }

    fn handle_blossom_shattering(
        &mut self,
        g: &SparseGraph,
        blossom_region: u32,
        in_parent_region: u32,
        in_child_region: u32,
    ) {
        let nchild = self.regions[blossom_region as usize].blossom_children.len();
        for i in 0..nchild {
            let child = self.regions[blossom_region as usize].blossom_children[i].region;
            self.clear_blossom_parent(child);
        }
        let blossom_cycle =
            std::mem::take(&mut self.regions[blossom_region as usize].blossom_children);
        let blossom_alt_node = self.regions[blossom_region as usize].alt_tree_node;
        let bsize = blossom_cycle.len();
        let mut parent_idx = 0usize;
        let mut child_idx = 0usize;
        for i in 0..bsize {
            if blossom_cycle[i].region == in_parent_region {
                parent_idx = i;
            }
            if blossom_cycle[i].region == in_child_region {
                child_idx = i;
            }
        }
        let gap = (child_idx + bsize - parent_idx) % bsize;
        let mut current_alt_node = self.alt_nodes[blossom_alt_node as usize].parent_node;
        self.unstable_erase_child(current_alt_node, blossom_alt_node);
        let mut child_edge = self.alt_nodes[blossom_alt_node as usize]
            .parent_edge
            .reversed();
        let evens_start: usize;
        let evens_end: usize;
        if gap % 2 == 0 {
            evens_start = child_idx + 1;
            evens_end = child_idx + bsize - gap;
            let mut i = parent_idx;
            while i < parent_idx + gap {
                let k = i % bsize;
                let k1 = (i + 1) % bsize;
                current_alt_node = self.make_child(
                    current_alt_node,
                    blossom_cycle[k].region,
                    blossom_cycle[k1].region,
                    blossom_cycle[k].edge,
                    child_edge,
                );
                child_edge = blossom_cycle[k1].edge;
                self.set_region_shrinking(g, blossom_cycle[k].region);
                self.set_region_growing(g, blossom_cycle[k1].region);
                i += 2;
            }
        } else {
            evens_start = parent_idx + 1;
            evens_end = parent_idx + gap;
            let mut i = 0usize;
            while i < bsize - gap {
                let k1 = (parent_idx + bsize - i) % bsize;
                let k2 = (parent_idx + bsize - i - 1) % bsize;
                let k3 = (parent_idx + bsize - i - 2) % bsize;
                current_alt_node = self.make_child(
                    current_alt_node,
                    blossom_cycle[k1].region,
                    blossom_cycle[k2].region,
                    blossom_cycle[k2].edge.reversed(),
                    child_edge,
                );
                child_edge = blossom_cycle[k3].edge.reversed();
                self.set_region_shrinking(g, blossom_cycle[k1].region);
                self.set_region_growing(g, blossom_cycle[k2].region);
                i += 2;
            }
        }
        let mut j = evens_start;
        while j < evens_end {
            let k1 = j % bsize;
            let k2 = (j + 1) % bsize;
            let r1 = blossom_cycle[k1].region;
            let r2 = blossom_cycle[k2].region;
            let e = blossom_cycle[k1].edge;
            self.add_match(r1, r2, e);
            self.reschedule_all_nodes_in_total_area(g, r1);
            self.reschedule_all_nodes_in_total_area(g, r2);
            j += 2;
        }
        let new_inner = blossom_cycle[child_idx].region;
        self.alt_nodes[blossom_alt_node as usize].inner_region = new_inner;
        self.set_region_shrinking(g, new_inner);
        self.regions[new_inner as usize].alt_tree_node = blossom_alt_node;
        self.add_child(current_alt_node, blossom_alt_node, child_edge);
        self.del_region(blossom_region);
    }

    fn handle_region_hit_region(
        &mut self,
        g: &SparseGraph,
        r1: u32,
        r2: u32,
        edge: CompressedEdge,
    ) {
        let alt_node_1 = self.regions[r1 as usize].alt_tree_node;
        let alt_node_2 = self.regions[r2 as usize].alt_tree_node;
        if alt_node_1 != NONE && alt_node_2 != NONE {
            let common = self.most_recent_common_ancestor(alt_node_1, alt_node_2);
            if common == NONE {
                self.handle_tree_hitting_other_tree(g, r1, r2, edge, alt_node_1, alt_node_2);
            } else {
                self.handle_tree_hitting_self(g, r1, r2, edge, alt_node_1, alt_node_2, common);
            }
        } else if alt_node_1 != NONE {
            if self.regions[r2 as usize].match_region != NONE {
                self.handle_tree_hitting_match(g, r1, r2, edge);
            } else {
                self.handle_tree_hitting_boundary_match(g, r1, r2, edge);
            }
        } else if self.regions[r1 as usize].match_region != NONE {
            self.handle_tree_hitting_match(g, r2, r1, edge.reversed());
        } else {
            self.handle_tree_hitting_boundary_match(g, r2, r1, edge.reversed());
        }
    }

    fn process_event(&mut self, g: &SparseGraph, event: MwpmEvent) {
        match event {
            MwpmEvent::None => {}
            MwpmEvent::HitRegion {
                region1,
                region2,
                edge,
            } => self.handle_region_hit_region(g, region1, region2, edge),
            MwpmEvent::HitBoundary { region, edge } => {
                self.handle_tree_hitting_boundary(g, region, edge)
            }
            MwpmEvent::BlossomShatter {
                blossom,
                in_parent,
                in_child,
            } => self.handle_blossom_shattering(g, blossom, in_parent, in_child),
        }
    }

    // ------------------------------------------------------------------
    // Extraction of matched observables
    // ------------------------------------------------------------------

    #[inline]
    fn cleanup_shell_area(&mut self, region: u32) {
        let len = self.regions[region as usize].shell_area.len();
        for i in 0..len {
            let node = self.regions[region as usize].shell_area[i];
            self.nodes[node as usize].reset_ephemeral();
        }
    }

    fn pair_and_shatter_subblossoms_and_extract_matches(
        &mut self,
        region: u32,
        obs: &mut u64,
        weight: &mut i64,
    ) -> u32 {
        let num_children = self.regions[region as usize].blossom_children.len();
        for i in 0..num_children {
            let ch = self.regions[region as usize].blossom_children[i].region;
            self.clear_blossom_parent_ignoring_wrapped_radius(ch);
        }
        let match_region = self.regions[region as usize].match_region;
        let match_edge = self.regions[region as usize].match_edge;
        let loc_from = match_edge.loc_from;
        debug_assert!(loc_from != NONE);
        let subblossom = self.nodes[loc_from as usize].region_that_arrived_top;
        {
            let sb = &mut self.regions[subblossom as usize];
            sb.match_region = match_region;
            sb.match_edge = match_edge;
        }
        if match_region != NONE {
            self.regions[match_region as usize].match_region = subblossom;
        }
        // The blossom's frozen radius is the dual variable of the matching;
        // add it once when the blossom is shattered into child matches.
        *weight += self.regions[region as usize].radius.y_intercept();
        let mut index = num_children;
        for i in 0..num_children {
            if self.regions[region as usize].blossom_children[i].region == subblossom {
                index = i;
                break;
            }
        }
        let children = std::mem::take(&mut self.regions[region as usize].blossom_children);
        let mut i = 0usize;
        while i + 1 < num_children {
            let re1 = children[(index + i + 1) % num_children];
            let re2 = children[(index + i + 2) % num_children];
            self.add_match(re1.region, re2.region, re1.edge);
            self.shatter_blossom_and_extract_matches(re1.region, obs, weight);
            i += 2;
        }
        self.del_region(region);
        subblossom
    }

    fn shatter_blossom_and_extract_matches(
        &mut self,
        mut region: u32,
        obs: &mut u64,
        weight: &mut i64,
    ) {
        self.cleanup_shell_area(region);
        let mr = self.regions[region as usize].match_region;
        if mr != NONE {
            self.cleanup_shell_area(mr);
            if self.regions[region as usize].blossom_children.is_empty()
                && self.regions[mr as usize].blossom_children.is_empty()
            {
                let edge = self.regions[region as usize].match_edge;
                *obs ^= edge.obs_mask;
                // Two frozen leaf radii sum to the full path length: each
                // side grew to half the distance before they collided.
                *weight += self.regions[region as usize].radius.y_intercept()
                    + self.regions[mr as usize].radius.y_intercept();
                self.matched_pairs.push((edge.loc_from, edge.loc_to));
                self.del_region(mr);
                self.del_region(region);
                return;
            }
        } else if self.regions[region as usize].blossom_children.is_empty() {
            let edge = self.regions[region as usize].match_edge;
            *obs ^= edge.obs_mask;
            // A leaf matched to the boundary grew the whole path by itself.
            *weight += self.regions[region as usize].radius.y_intercept();
            self.matched_pairs.push((edge.loc_from, edge.loc_to));
            self.del_region(region);
            return;
        }
        if !self.regions[region as usize].blossom_children.is_empty() {
            region = self.pair_and_shatter_subblossoms_and_extract_matches(region, obs, weight);
        }
        let mr2 = self.regions[region as usize].match_region;
        if mr2 != NONE && !self.regions[mr2 as usize].blossom_children.is_empty() {
            self.pair_and_shatter_subblossoms_and_extract_matches(mr2, obs, weight);
        }
        self.shatter_blossom_and_extract_matches(region, obs, weight);
    }

    // ------------------------------------------------------------------
    // Decode driver
    // ------------------------------------------------------------------

    /// Decode one detector syndrome. Returns `None` when the syndrome contains a
    /// non-binary value or when no perfect matching exists (an odd number of
    /// defects inside a component with no boundary).
    pub fn decode(&mut self, g: &SparseGraph, syndrome: &[u8], obs_mask: u64) -> Option<u64> {
        self.decode_with_weight(g, syndrome, obs_mask)
            .map(|(obs, _)| obs)
    }

    /// Decode one detector syndrome and also return the total discrete weight
    /// of the chosen matching.
    ///
    /// Weights are accumulated during blossom shattering exactly like the
    /// reference PyMatching implementation: a frozen region's
    /// `Varying::y_intercept()` is the radius at which it stopped growing. Two
    /// matched leaves therefore contribute half a path each (their sum is the
    /// full path length) and a leaf matched to the boundary contributes its
    /// whole radius. The weight is in the same doubled integer units as the
    /// `SparseGraph` edge weights (each edge weight was multiplied by two so
    /// collision times stay integral), so callers divide by
    /// `2 * normalising_constant` to recover the original cost units.
    pub fn decode_with_weight(
        &mut self,
        g: &SparseGraph,
        syndrome: &[u8],
        obs_mask: u64,
    ) -> Option<(u64, i64)> {
        let n = g.n_detectors();
        if syndrome.len() != n {
            return None;
        }
        self.defects.clear();
        self.matched_pairs.clear();
        for (i, &bit) in syndrome.iter().enumerate() {
            if bit > 1 {
                return None;
            }
            if bit == 1 {
                self.defects.push(i as u32);
            }
        }
        if self.defects.is_empty() {
            return Some((0, 0));
        }
        self.reset_state(n);
        for idx in 0..self.defects.len() {
            let node = self.defects[idx];
            let region = self.alloc_region();
            let alt = self.alloc_alt();
            {
                let a = &mut self.alt_nodes[alt as usize];
                a.inner_region = NONE;
                a.outer_region = region;
            }
            self.regions[region as usize].alt_tree_node = alt;
            self.do_region_created_at_empty_detector_node(g, region, node);
        }
        loop {
            let event = self.run_until_next_mwpm_notification(g);
            if event.is_none() {
                break;
            }
            self.process_event(g, event);
        }
        if self.alt_live != 0 {
            self.needs_full_reset = true;
            return None;
        }
        let mut obs = 0u64;
        let mut weight = 0i64;
        for idx in 0..self.defects.len() {
            let node = self.defects[idx];
            if self.nodes[node as usize].region_that_arrived != NONE {
                let top = self.nodes[node as usize].region_that_arrived_top;
                self.shatter_blossom_and_extract_matches(top, &mut obs, &mut weight);
            }
        }
        debug_assert_eq!(self.region_free.len(), self.regions.len());
        debug_assert_eq!(self.alt_free.len(), self.alt_nodes.len());
        Some((obs & obs_mask, weight))
    }
}
