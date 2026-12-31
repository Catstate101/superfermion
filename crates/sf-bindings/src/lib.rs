//! PyO3 bindings for Superfermion's Rust IR, Compiler, Router, Pulse, and QEC.
//!
//! Creates the `_sf_core` Python extension module:
//! - PyQuantumDAG: Python wrapper around QuantumDAG
//! - PyCompiler: Python wrapper around the compilation pipeline
//! - PyRouter: Python wrapper around SABRE routing
//! - PyCouplingMap: Hardware topology
//! - PyPulseSchedule: Pulse-level control
//! - PyQECCode: Quantum error correction codes
//!
//! Usage from Python:
//! ```python
//! from superfermion._sf_core import QuantumDAG, Compiler, Router, CouplingMap
//! ```

#![allow(clippy::redundant_closure)]
#![allow(clippy::type_complexity)]
#![allow(clippy::needless_range_loop)]

use std::sync::OnceLock;

mod cat;
mod prepared;

use numpy::{PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;
use sf_ir::gate_list::GateSequence;
use sf_ir::state::{
    DensityMatrixStateWrapper, MPSStateWrapper, QuantumStateImpl, StabilizerStateWrapper,
    StatevectorState,
};
use sf_ir::{MPSState, OpType, Parameter, QuantumDAG, SerializedCircuit};

// ═══════════════════════════════════════════════════════════
// Error mapping — Rust MethodError -> Python MethodError
// ═══════════════════════════════════════════════════════════

/// `1 << n_qubits`, or `None` when that does not fit in a `usize`.
///
/// A plain shift is not usable for validating `n_qubits` coming from Python:
/// for `n_qubits >= usize::BITS` the shift amount is masked in a release build
/// (so `1usize << 64 == 1`) and the shift panics in a debug one. Written that
/// way, `Data.len() != 1 << n_qubits` compares against 1 and accepts a
/// one-amplitude array as a 64-qubit state.
fn checked_dim(n_qubits: usize) -> Option<usize> {
    if n_qubits < usize::BITS as usize {
        1usize.checked_shl(n_qubits as u32)
    } else {
        None
    }
}

/// Map a Rust `MethodError` to the Python `MethodError` class from
/// `superfermion.utils.exceptions` (which subclasses RuntimeError), so
/// unsupported-method calls surface as the documented exception type.
/// Falls back to RuntimeError if the class cannot be imported (e.g. when
/// `_sf_core` is used standalone).
static METHOD_ERROR_TYPE: OnceLock<Py<PyAny>> = OnceLock::new();

fn method_error(py: Python<'_>, msg: String) -> PyErr {
    let cls = METHOD_ERROR_TYPE
        .get_or_init(|| {
            py.import("superfermion.utils.exceptions")
                .and_then(|m| m.getattr("MethodError"))
                .unwrap_or_else(|_| py.get_type::<pyo3::exceptions::PyRuntimeError>().into_any())
                .unbind()
        })
        .bind(py);
    match cls.call1((msg,)) {
        Ok(instance) => PyErr::from_value(instance),
        Err(e) => e,
    }
}

// ═══════════════════════════════════════════════════════════
// MPS State Bindings
// ═══════════════════════════════════════════════════════════

/// Python wrapper around the Rust MPSState.
#[pyclass(name = "MPSState")]
pub struct PyMPSState {
    pub inner: MPSState,
}

#[pymethods]
impl PyMPSState {
    /// Get the MPS tensors as a list of 2D NumPy arrays.
    /// Each tensor has shape (left_bond * 2, right_bond) = (D_L * 2, D_R).
    fn tensors(&self, py: pyo3::Python) -> pyo3::PyResult<Vec<pyo3::Py<pyo3::PyAny>>> {
        use numpy::PyArray1;
        let mut result = Vec::new();
        for tensor in &self.inner.tensors {
            let rows = tensor.nrows();
            let cols = tensor.ncols();
            // Convert nalgebra column-major to numpy array
            let mut data = Vec::with_capacity(rows * cols);
            for i in 0..rows {
                for j in 0..cols {
                    let c = tensor[(i, j)];
                    data.push(num_complex::Complex64::new(c.re, c.im));
                }
            }
            // Create 1D array and reshape to 2D
            let arr1d = PyArray1::from_vec(py, data);
            let arr2d = arr1d.reshape([rows, cols])?;
            result.push(arr2d.as_any().clone().into());
        }
        Ok(result)
    }

    /// Compute <psi|P|psi> for a Pauli string.
    fn pauli_expval(&self, pauli: Vec<u8>) -> (f64, f64) {
        let z = self.inner.pauli_expval(&pauli);
        (z.re, z.im)
    }

    /// Batched Pauli expvals against this state.
    fn pauli_expval_batch(&self, paulis: Vec<Vec<u8>>) -> Vec<(f64, f64)> {
        paulis
            .iter()
            .map(|p| {
                let z = self.inner.pauli_expval(p);
                (z.re, z.im)
            })
            .collect()
    }

    /// Densify to a full 2^n statevector (little-endian, qubit q at bit q).
    ///
    /// Uses the sparse-prefix fast path for area-law states, GEMM sweep
    /// otherwise. Same amplitudes as `State.numpy()` on the canonical
    /// handle up to floating-point reassociation (~1e-15).
    ///
    /// Not renormalised after truncation: the squared norm equals the
    /// survivor weight (< 1 whenever the bond cap discarded anything, e.g.
    /// 0.828 at bond 16 on brick12).  Divide by `sum(|psi|^2)` before
    /// comparing with a normalised reference.
    fn to_statevector<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<num_complex::Complex64>>> {
        Ok(numpy::PyArray1::from_vec(py, self.inner.to_statevector()))
    }

    /// Return the virtual-to-physical qubit permutation from lazy-SWAP routing.
    /// perm[virtual_qubit] = physical_site. Identity if no long-range gates.
    ///
    /// Informational from this build on: `to_statevector()` already undoes the
    /// map (see `WIRE_ORDER_READOUT`).
    fn perm(&self) -> Vec<usize> {
        self.inner.perm.clone()
    }

    /// Densify in **physical-site** order: bit `p` of the index is tensor
    /// site `p`, *not* qubit `p`.
    ///
    /// Equals `to_statevector()` whenever no lazy routing happened. Kept so a
    /// caller that wants to apply `perm()` itself still has the raw map (the
    /// previous `to_statevector` contract, preserved under its historical
    /// `to_statevector_sites` name).
    fn to_statevector_sites<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<num_complex::Complex64>>> {
        Ok(numpy::PyArray1::from_vec(
            py,
            self.inner.to_statevector_site_order(),
        ))
    }

    /// Class-level capability flag: `MPSState.WIRE_ORDER_READOUT is True`.
    ///
    /// `to_statevector()` returns amplitudes in wire (logical-qubit) order in
    /// this build; `perm()` is reported for diagnostics only and must not be
    /// undone a second time. Wheels built before the routed-lane readout
    /// repair lack this attribute and answer in physical-site order, so
    /// `superfermion._fixes` branches on it rather than dropping the
    /// compensating map outright.
    #[classattr]
    const WIRE_ORDER_READOUT: bool = true;

    /// Accumulated discarded weight Σε (a sum of per-step fractions) over all
    /// 2q-gate steps. 0.0 = exact evolution; > 0 means the `bond_dim` cap
    /// removed real weight.
    ///
    /// This is an accumulated *sum* of per-step fractions, not a fraction of
    /// the whole: it can exceed 1.0 (1.79 was measured at bond 16 before the
    /// prefix-selection repair) and grows with the number of truncating steps.
    /// "QR" is the historical name — the default path is SVD truncation; the
    /// QR position cut is the `SF_MPS_TRUNCATION=qr` legacy policy.
    fn discarded_weight(&self) -> f64 {
        self.inner.discarded_weight
    }

    /// Largest single-step discarded fraction observed.
    fn max_discarded_weight(&self) -> f64 {
        self.inner.max_discarded_weight
    }

    /// Number of 2q-gate steps that discarded non-negligible weight.
    ///
    /// A count of steps, not a severity signal: one catastrophic merge can
    /// leave fewer events than a benign one because it removes most of the
    /// weight at once (bond 16: 16 events, max step 0.987; bond 15: 28
    /// events, max step 0.091, before the prefix-selection repair).
    fn truncation_events(&self) -> usize {
        self.inner.truncation_events
    }

    /// Conservative lower bound on the state fidelity: 1 − Σε.
    ///
    /// The raw 1 − Σε is clamped to [0, 1], so 0.0 only means Σε ≥ 1; it is
    /// not evidence that the state is orthogonal to the reference, and it is
    /// empirical, not a certified bound.
    fn fidelity_lower_bound(&self) -> f64 {
        self.inner.fidelity_lower_bound()
    }

    fn __repr__(&self) -> String {
        format!(
            "MPSState(n_qubits={}, bond_dim={})",
            self.inner.n_qubits, self.inner.bond_dim,
        )
    }
}

// ═══════════════════════════════════════════════════════════
// State — Rust-native quantum state handle (sf.State)
// ═══════════════════════════════════════════════════════════

/// Truncation telemetry captured for method="mps" states.
#[derive(Clone, Copy)]
pub struct MpsTruncationReport {
    pub discarded_weight: f64,
    pub max_discarded_weight: f64,
    pub truncation_events: usize,
}

#[pyclass(name = "State")]
pub struct PyState {
    inner: Box<dyn QuantumStateImpl>,
    /// Set only for method="mps" handles: evolution truncation telemetry.
    mps_report: Option<MpsTruncationReport>,
    /// Memoized dense vector. States are immutable after creation, so the
    /// first `numpy()` call stores its result here and later calls return
    /// a copy instead of re-contracting (matters for MPS, where each
    /// densification costs O(n·2^n·D²)). Mutex (not RefCell): pyclass
    /// requires Sync.
    dense_cache: std::sync::Mutex<Option<Vec<num_complex::Complex64>>>,
}

#[pymethods]
impl PyState {
    /// Class-level capability flag: `State.WIRE_ORDER_READOUT is True`.
    ///
    /// `numpy()`, `to_vec()`, `probabilities()` and `sample()` all answer in
    /// wire (logical-qubit) order on every lane, including `mps` -- its
    /// routing map is applied inside the core, not by the caller. `perm()`
    /// survives to describe the routing, not to correct a readout. Wheels
    /// built before the routed-lane readout repair lack this attribute and
    /// their `mps` handles answer in physical-site order, which is why
    /// `superfermion._fixes` branches on it.
    #[classattr]
    const WIRE_ORDER_READOUT: bool = true;

    fn expectation(&self, py: Python<'_>, observable: Vec<(Vec<u8>, f64, f64)>) -> PyResult<f64> {
        let terms = Self::parse_observable(&observable);
        py.detach(|| self.inner.expectation(&terms))
            .map_err(|e| method_error(py, e.to_string()))
    }

    fn variance(&self, py: Python<'_>, observable: Vec<(Vec<u8>, f64, f64)>) -> PyResult<f64> {
        let terms = Self::parse_observable(&observable);
        self.inner
            .variance(&terms)
            .map_err(|e| method_error(py, e.to_string()))
    }

    #[pyo3(signature = (shots, seed=42))]
    fn sample(
        &self,
        py: Python<'_>,
        shots: usize,
        seed: u64,
    ) -> PyResult<std::collections::HashMap<String, usize>> {
        self.inner
            .sample(shots, seed)
            .map_err(|e| method_error(py, e.to_string()))
    }

    fn grad(
        &self,
        py: Python<'_>,
        observable: Vec<(Vec<u8>, f64, f64)>,
        dag: &PyQuantumDAG,
        param_values: std::collections::HashMap<String, f64>,
    ) -> PyResult<std::collections::HashMap<String, f64>> {
        let terms = Self::parse_observable(&observable);
        let gradients = self
            .inner
            .grad(&terms, &dag.inner, &param_values)
            .map_err(|e| method_error(py, e.to_string()))?;
        let names = dag.inner.parameter_names();
        let mut result = std::collections::HashMap::new();
        for (name, grad) in names.into_iter().zip(gradients) {
            result.insert(name, grad);
        }
        Ok(result)
    }

    fn entropy(&self, py: Python<'_>) -> PyResult<f64> {
        self.inner
            .entropy()
            .map_err(|e| method_error(py, e.to_string()))
    }

    fn purity(&self, py: Python<'_>) -> PyResult<f64> {
        self.inner
            .purity()
            .map_err(|e| method_error(py, e.to_string()))
    }

    /// Actual vector norm squared; unlike purity, this checks normalization.
    ///
    /// Statevector handles read it straight off the amplitudes.  Every other
    /// handle answers through the all-identity Pauli expectation, which is the
    /// same number contracted without densifying: an `mps` survivor returns the
    /// norm its truncation left behind (previously a `MethodError`, so callers
    /// had to densify `2^n` complex values, or divide by the wrong
    /// normalisation, just to read it).  `density_matrix` returns `tr(ρ)` and
    /// `stabilizer` returns `1` through the same term.
    fn norm_squared(&self, py: Python<'_>) -> PyResult<f64> {
        if let Some(state) = self.inner.as_any().downcast_ref::<StatevectorState>() {
            return Ok(py.detach(|| state.data.iter().map(|z| z.norm_sqr()).sum()));
        }
        let identity = sf_ir::PauliTerm {
            paulis: vec![0u8; self.inner.n_qubits()],
            coef: num_complex::Complex64::new(1.0, 0.0),
        };
        py.detach(|| self.inner.expectation(&[identity]))
            .map_err(|e| method_error(py, e.to_string()))
    }

    /// Mean of Z on every qubit, computed without a NumPy export.
    fn mean_z(&self, py: Python<'_>) -> PyResult<f64> {
        prepared::mean_z(self, py)
    }

    fn diagonal_expectation(
        &self,
        py: Python<'_>,
        observable: &prepared::PyDiagonalObservable,
    ) -> PyResult<f64> {
        prepared::diagonal(self, observable, py)
    }

    fn fidelity(&self, py: Python<'_>, other: &PyState) -> PyResult<f64> {
        self.inner
            .fidelity(other.inner.as_ref())
            .map_err(|e| method_error(py, e.to_string()))
    }

    fn qfim<'py>(
        &self,
        py: Python<'py>,
        dag: &PyQuantumDAG,
        param_values: std::collections::HashMap<String, f64>,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let matrix = self
            .inner
            .qfim(&dag.inner, &param_values)
            .map_err(|e| method_error(py, e.to_string()))?;
        let n = matrix.len();
        if n == 0 {
            return Ok(numpy::PyArray2::from_vec2(py, &[]).unwrap());
        }
        Ok(numpy::PyArray2::from_vec2(py, &matrix).unwrap())
    }

    /// Virtual-to-physical routing map: which *site* holds each wire.
    ///
    /// `perm[virtual_qubit] = physical_site`; identity whenever the router
    /// never moved a wire.  An `mps` handle (`cat(qc, mode="mps")` or
    /// `method="mps"`) keeps its tensors on fixed *sites* while the circuit's
    /// wires move, so this is the map that used to be needed to read its
    /// output.  It is **informational from this build on**: `numpy()`,
    /// `probabilities()` and `sample()` already answer in wire order (see
    /// `WIRE_ORDER_READOUT`), and applying this map to them rotates a correct
    /// statevector into a wrong one.  Kept so a caller can tell whether the
    /// router ran, and which wire sits where.  Empty circuit -> empty list.
    fn perm(&self) -> Vec<usize> {
        self.inner.perm()
    }

    fn numpy<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<num_complex::Complex64>>> {
        // Fast path: return a copy of the memoized vector.
        // (Poisoned mutex — only if a previous holder panicked — falls
        // through to recompute rather than failing.)
        if let Ok(guard) = self.dense_cache.lock() {
            if let Some(cached) = guard.as_ref() {
                return Ok(numpy::PyArray1::from_vec(py, cached.clone()));
            }
        }
        let v = self
            .inner
            .to_vec()
            .map_err(|e| method_error(py, e.to_string()))?;
        // A dense state's `to_vec` is already a copy of resident data, so the
        // memo would add a *second* full-size copy -- 2^n·16 bytes at every
        // call, e.g. 64 MiB at n=22 -- and re-reading costs the same as
        // reading the memo back. Move the vector straight into NumPy instead.
        // MPS/density-matrix/stabilizer states keep the memo (their `to_vec`
        // is a contraction, not a copy).
        if !self.inner.to_vec_is_a_copy() {
            if let Ok(mut guard) = self.dense_cache.lock() {
                *guard = Some(v.clone());
            }
        }
        Ok(numpy::PyArray1::from_vec(py, v))
    }

    fn probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let p = self
            .inner
            .probabilities()
            .map_err(|e| method_error(py, e.to_string()))?;
        Ok(numpy::PyArray1::from_vec(py, p))
    }

    /// Truncation telemetry for MPS states (None for exact methods).
    ///
    /// Returns a dict with:
    ///   discarded_weight     — Σε over all 2q-gate QR steps (0.0 = exact)
    ///   max_discarded_weight — largest single-step discard
    ///   truncation_events    — steps that discarded non-negligible weight
    ///   fidelity_lower_bound — 1 − Σε, clamped to [0, 1]; a conservative
    ///                          floor (see MPSState::fidelity_lower_bound)
    fn truncation_report<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let Some(report) = self.mps_report else {
            return Ok(None);
        };
        let d = pyo3::types::PyDict::new(py);
        d.set_item("discarded_weight", report.discarded_weight)?;
        d.set_item("max_discarded_weight", report.max_discarded_weight)?;
        d.set_item("truncation_events", report.truncation_events)?;
        d.set_item(
            "fidelity_lower_bound",
            (1.0 - report.discarded_weight).clamp(0.0, 1.0),
        )?;
        Ok(Some(d))
    }

    fn partial_trace(&self, py: Python<'_>, keep_qubits: Vec<usize>) -> PyResult<Self> {
        let new_state = self
            .inner
            .partial_trace(&keep_qubits)
            .map_err(|e| method_error(py, e.to_string()))?;
        Ok(PyState {
            inner: new_state,
            mps_report: None,
            dense_cache: std::sync::Mutex::new(None),
        })
    }

    fn mutual_info(
        &self,
        py: Python<'_>,
        wires_a: Vec<usize>,
        wires_b: Vec<usize>,
    ) -> PyResult<f64> {
        self.inner
            .mutual_info(&wires_a, &wires_b)
            .map_err(|e| method_error(py, e.to_string()))
    }

    #[staticmethod]
    fn from_numpy(
        data: numpy::PyReadonlyArray1<num_complex::Complex64>,
        n_qubits: usize,
    ) -> PyResult<Self> {
        let v: Vec<num_complex::Complex64> = data.as_slice()?.to_vec();
        if checked_dim(n_qubits) != Some(v.len()) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "array length {} doesn't match n_qubits={} (expected {} amplitudes)",
                v.len(),
                n_qubits,
                checked_dim(n_qubits)
                    .map_or_else(|| "more than usize::MAX".to_string(), |n| n.to_string())
            )));
        }
        Ok(PyState {
            inner: Box::new(StatevectorState::new(v, n_qubits, "cpu")),
            mps_report: None,
            dense_cache: std::sync::Mutex::new(None),
        })
    }

    /// Build a density-matrix state handle from an explicit rho.
    ///
    /// ``rho`` is the row-major flatten (complex128, length 2^(2n)) of the
    /// density matrix in the little-endian computational basis (qubit q at
    /// bit position q) — the layout returned by ``State.numpy()`` for
    /// ``method='density_matrix'``.  Used to build the handle for noisy
    /// density-matrix runs, where the rho is only available after the
    /// noisy simulation (``simulate_to_state`` has no noise path).
    #[staticmethod]
    fn from_dm(
        rho: numpy::PyReadonlyArray1<num_complex::Complex64>,
        n_qubits: usize,
    ) -> PyResult<Self> {
        // Borrow the input array directly: the permutation below only reads
        // it, and copying it first would keep a second 4^n buffer live.
        let flat = rho.as_slice()?;
        // 2^n and 4^n both have to be computed with a checked shift/multiply:
        // `1usize << 64` is 1 in a release build (shift amount masked) and a
        // panic in a debug one, so a bare length check would accept a
        // one-element array as a 64-qubit density matrix; and the squared
        // dimension already overflows `usize` at n_qubits = 32.
        let Some(dim) = checked_dim(n_qubits) else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "n_qubits={n_qubits} is too large: 2^{n_qubits} does not fit in a usize"
            )));
        };
        let Some(pairs) = dim.checked_mul(dim) else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "n_qubits={n_qubits} is too large: 4^{n_qubits} does not fit in a usize"
            )));
        };
        if flat.len() != pairs {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "array length {} doesn't match 2^{} * 2^{} = {}",
                flat.len(),
                n_qubits,
                n_qubits,
                pairs
            )));
        }
        // Wrappers index the density matrix in the interleaved vectorized
        // layout data[ket | (bra << n)] (see DensityMatrixStateWrapper),
        // while the input rho is row-major; permute accordingly.
        let mut data = vec![num_complex::Complex64::new(0.0, 0.0); pairs];
        for ket in 0..dim {
            for bra in 0..dim {
                data[ket | (bra << n_qubits)] = flat[ket * dim + bra];
            }
        }
        // Adopt `data` directly (`DensityMatrixState::new` would allocate
        // and zero-fill a throwaway 4^n buffer here; same fix as
        // `simulate_dm_noisy_state`).
        let dm = sf_ir::dm::DensityMatrixState::from_data(data, n_qubits);
        Ok(PyState::new(Box::new(DensityMatrixStateWrapper::new(
            dm, "cpu",
        ))))
    }

    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits()
    }

    #[getter]
    fn method(&self) -> &str {
        self.inner.method_name()
    }

    #[getter]
    fn device(&self) -> &str {
        self.inner.device_name()
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        let n = self.inner.n_qubits();
        match self.inner.method_name() {
            "density_matrix" => vec![1 << n, 1 << n],
            _ => vec![1 << n],
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "State(n_qubits={}, method='{}', device='{}')",
            self.inner.n_qubits(),
            self.inner.method_name(),
            self.inner.device_name(),
        )
    }
}

impl PyState {
    pub fn new(inner: Box<dyn QuantumStateImpl>) -> Self {
        PyState {
            inner,
            mps_report: None,
            dense_cache: std::sync::Mutex::new(None),
        }
    }

    fn parse_observable(terms: &[(Vec<u8>, f64, f64)]) -> Vec<sf_ir::PauliTerm> {
        terms
            .iter()
            .map(|(paulis, re, im)| sf_ir::PauliTerm {
                paulis: paulis.clone(),
                coef: num_complex::Complex64::new(*re, *im),
            })
            .collect()
    }
}

// ═══════════════════════════════════════════════════════════
// QuantumDAG Bindings
// ═══════════════════════════════════════════════════════════

/// Python wrapper around the Rust QuantumDAG.
#[pyclass(name = "QuantumDAG")]
pub struct PyQuantumDAG {
    pub inner: QuantumDAG,
}

/// Python-visible shape of `QuantumDAG::to_gate_records_with_conditions`.
type ConditionedGateRecord = (
    String,
    Vec<usize>,
    Vec<f64>,
    Option<(usize, u64)>,
    Vec<usize>,
);

#[pymethods]
impl PyQuantumDAG {
    #[new]
    fn new(n_qubits: usize, n_cbits: usize) -> Self {
        PyQuantumDAG {
            inner: QuantumDAG::new(n_qubits, n_cbits),
        }
    }

    /// Add a gate to the circuit.
    /// Qubit indices are passed through directly to Rust (LSB convention).
    /// The Python RustBackend handles MSB↔LSB conversion via statevector transpose.
    fn add_gate(
        &mut self,
        gate_name: &str,
        qubits: Vec<usize>,
        params: Vec<pyo3::Bound<'_, pyo3::PyAny>>,
    ) -> PyResult<()> {
        let rust_params: Vec<Parameter> = params
            .into_iter()
            .map(|p| {
                if let Ok(f) = p.extract::<f64>() {
                    Parameter::Const(f)
                } else if let Ok(s) = p.extract::<String>() {
                    Parameter::Variable { name: s, id: 0 }
                } else {
                    Parameter::Const(0.0)
                }
            })
            .collect();

        let op = Self::parse_gate(gate_name, &rust_params)?;
        self.inner.add_op(op, &qubits);
        Ok(())
    }

    /// Add a gate that only executes when classical bit `cbit` equals
    /// `value` (classical feed-forward, OpenQASM 3 `if` semantics).
    fn add_gate_cond(
        &mut self,
        gate_name: &str,
        qubits: Vec<usize>,
        params: Vec<pyo3::Bound<'_, pyo3::PyAny>>,
        cbit: usize,
        value: u64,
    ) -> PyResult<()> {
        let rust_params: Vec<Parameter> = params
            .into_iter()
            .map(|p| {
                if let Ok(f) = p.extract::<f64>() {
                    Parameter::Const(f)
                } else if let Ok(s) = p.extract::<String>() {
                    Parameter::Variable { name: s, id: 0 }
                } else {
                    Parameter::Const(0.0)
                }
            })
            .collect();

        let op = Self::parse_gate(gate_name, &rust_params)?;
        self.inner.add_op_conditioned(op, &qubits, cbit, value);
        Ok(())
    }

    /// Add an opaque unitary matrix gate directly to the DAG.
    fn add_unitary(
        &mut self,
        qubits: Vec<usize>,
        matrix: numpy::PyReadonlyArray2<num_complex::Complex64>,
    ) -> PyResult<()> {
        let shape = matrix.shape();
        let rows = shape[0];
        let cols = shape[1];
        if rows != cols || !rows.is_power_of_two() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unitary matrix must be square with power-of-2 dimension, got {}x{}",
                rows, cols
            )));
        }
        let slice = matrix.as_slice()?;
        let dm = nalgebra::DMatrix::from_row_slice(rows, cols, slice);
        self.inner.add_op(OpType::Unitary(dm), &qubits);
        Ok(())
    }

    /// Add measurement.
    /// Qubit index is passed through directly (LSB convention).
    fn add_measure(&mut self, qubit: usize, cbit: usize) -> PyResult<()> {
        self.inner.add_measure(qubit, cbit);
        Ok(())
    }

    /// Add a measurement guarded by classical bit `cond_cbit == cond_value`.
    fn add_measure_cond(
        &mut self,
        qubit: usize,
        cbit: usize,
        cond_cbit: usize,
        cond_value: u64,
    ) -> PyResult<()> {
        self.inner
            .add_measure_conditioned(qubit, cbit, cond_cbit, cond_value);
        Ok(())
    }

    /// Get the circuit depth.
    fn depth(&self) -> usize {
        self.inner.depth()
    }

    /// Get the gate count.
    fn gate_count(&self) -> usize {
        self.inner.gate_count()
    }

    /// Count operations of a specific type.
    fn count_ops(&self, op_name: &str) -> usize {
        self.inner.count_ops_of_type(op_name)
    }

    /// Get the number of qubits.
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits
    }

    /// Get the number of classical bits.
    fn n_cbits(&self) -> usize {
        self.inner.n_cbits
    }

    /// Get the number of free parameters.
    fn n_parameters(&self) -> usize {
        self.inner.n_parameters()
    }

    /// Get parameter names.
    fn parameter_names(&self) -> Vec<String> {
        self.inner.parameter_names()
    }

    /// Bind parameters to concrete values.
    fn bind(&self, values: std::collections::HashMap<String, f64>) -> Self {
        PyQuantumDAG {
            inner: self.inner.bind(&values),
        }
    }

    /// In-place update of parameters (fast path for QML).
    fn update_parameters(&mut self, values: std::collections::HashMap<String, f64>) {
        self.inner.update_parameters(&values);
    }

    /// Export to OpenQASM 3.0 string.
    fn to_qasm3(&self) -> String {
        self.inner.to_qasm3()
    }

    /// Serialize to JSON.
    fn to_json(&self) -> PyResult<String> {
        let serialized = SerializedCircuit::from_dag(&self.inner);
        serialized
            .to_json()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Export to full unitary matrix (NumPy).
    fn to_unitary<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray2<num_complex::Complex64>>> {
        let u = self.inner.to_unitary();
        let (r, c) = u.shape();
        // nalgebra matrices are column-major by default
        let flat: Vec<num_complex::Complex64> = u.as_slice().to_vec();
        let arr = numpy::PyArray1::from_vec(py, flat);
        let arr2 = arr.reshape([c, r])?.call_method0("transpose")?;
        Ok(arr2.cast_into::<numpy::PyArray2<num_complex::Complex64>>()?)
    }

    /// Run high-performance statevector simulation and return the final statevector.
    ///
    /// With `SF_F32=1` the opt-in f32 lane runs instead and a complex64
    /// array is returned (the qsim-class f32 backend); the default path is
    /// unchanged f64/complex128.
    fn simulate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if sf_ir::f32lane::lane_enabled() {
            let state = self.inner.simulate_f32();
            return Ok(numpy::PyArray1::from_vec(py, state).into_any());
        }
        let state = self.inner.simulate();
        Ok(numpy::PyArray1::from_vec(py, state).into_any())
    }

    /// Explicit f32-lane simulation (complex64 output) regardless of SF_F32.
    fn simulate_f32<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<num_complex::Complex32>>> {
        let state = self.inner.simulate_f32();
        Ok(numpy::PyArray1::from_vec(py, state))
    }

    /// Run high-performance density-matrix simulation and return the vectorized DM.
    fn simulate_dm<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<num_complex::Complex64>>> {
        let state = self.inner.simulate_dm();
        Ok(numpy::PyArray1::from_vec(py, state))
    }

    /// Compute batched Pauli expectation values for statevector.
    fn simulate_pauli_expval_batch(&self, paulis: Vec<Vec<u8>>) -> Vec<f64> {
        self.inner.simulate_pauli_expval_batch(paulis)
    }

    /// Run high-performance MPS simulation and return counts directly.
    fn sample_mps(
        &self,
        bond_dim: usize,
        shots: usize,
        seed: u64,
    ) -> std::collections::HashMap<String, usize> {
        self.inner.sample_mps(bond_dim, shots, seed)
    }

    /// MPS-evolve the circuit using QR-based 2q gate factorization (no
    /// SVD truncation), then return <psi|P|psi> via boundary contraction.
    /// Pauli is encoded one byte per site: 0=I, 1=X, 2=Y, 3=Z. Returns
    /// (real, imag).
    fn simulate_mps_pauli_expval(&self, bond_dim: usize, pauli: Vec<u8>) -> (f64, f64) {
        let z = self.inner.simulate_mps_pauli_expval(bond_dim, &pauli);
        (z.re, z.im)
    }

    /// Batched MPS Pauli expvals: evolve the MPS once (the expensive part),
    /// then contract every Pauli string in `paulis` against the same
    /// evolved state.  Far cheaper than calling
    /// `simulate_mps_pauli_expval` in a loop for multi-term Hamiltonians.
    ///
    /// Each Pauli is one byte per site (0=I, 1=X, 2=Y, 3=Z).  Returns a
    /// list of (real, imag) pairs parallel to the input.
    fn simulate_mps_pauli_expval_batch(
        &self,
        bond_dim: usize,
        paulis: Vec<Vec<u8>>,
    ) -> Vec<(f64, f64)> {
        self.inner
            .simulate_mps_pauli_expval_batch(bond_dim, &paulis)
            .into_iter()
            .map(|z| (z.re, z.im))
            .collect()
    }

    /// Batched MPS Pauli expvals **plus** the truncation telemetry from the
    /// same evolution.
    ///
    /// Returns ``(values, report)`` where ``values`` is the same list as
    /// :meth:`simulate_mps_pauli_expval_batch` and ``report`` is the dict
    /// ``State.truncation_report()`` returns after ``run(method="mps")``:
    /// ``discarded_weight``, ``max_discarded_weight``, ``truncation_events``
    /// and ``fidelity_lower_bound``. Exists so a caller can warn about
    /// truncation without paying for a second evolution.
    fn simulate_mps_pauli_expval_batch_report<'py>(
        &self,
        py: Python<'py>,
        bond_dim: usize,
        paulis: Vec<Vec<u8>>,
    ) -> PyResult<(Vec<(f64, f64)>, Bound<'py, pyo3::types::PyDict>)> {
        let (values, discarded, max_step, events) = self
            .inner
            .simulate_mps_pauli_expval_batch_report(bond_dim, &paulis);
        let d = pyo3::types::PyDict::new(py);
        d.set_item("discarded_weight", discarded)?;
        d.set_item("max_discarded_weight", max_step)?;
        d.set_item("truncation_events", events)?;
        d.set_item("fidelity_lower_bound", (1.0 - discarded).clamp(0.0, 1.0))?;
        Ok((values.into_iter().map(|z| (z.re, z.im)).collect(), d))
    }

    /// Diagnostic: MPS-evolve and report the squared norm via the same
    /// boundary contraction. For a unitary evolution this should be 1.
    ///
    /// With truncation active this is the survivor weight, not 1: the gate
    /// sweep is unitary but the bond cap is not norm-preserving (0.828 at
    /// bond 16 on brick12).  A value below 1 is expected, not an error.
    fn mps_norm_sq(&self, bond_dim: usize) -> f64 {
        let pauli = vec![0u8; self.inner.n_qubits];
        let z = self.inner.simulate_mps_pauli_expval(bond_dim, &pauli);
        z.re
    }

    /// Evolve the circuit into an MPS state and return it for reuse.
    ///
    /// `bond_dim` is this library's per-bond cap.  It is not numerically
    /// interchangeable with another framework's cap of the same name: at
    /// bond 32 SF measured F = 0.990 against 0.999 for Aer/PennyLane on the
    /// same 16-qubit circuit, so compare the curves, not a single cap.
    fn evolve_mps(&self, bond_dim: usize) -> PyMPSState {
        PyMPSState {
            inner: self.inner.evolve_mps(bond_dim),
        }
    }

    /// Simulate and return a State handle (sf.State).
    /// Method can be "statevector", "density_matrix", "mps", or "stabilizer".
    #[pyo3(signature = (method="statevector", device="cpu", bond_dim=64))]
    fn simulate_to_state(&self, method: &str, device: &str, bond_dim: usize) -> PyResult<PyState> {
        match method {
            "statevector" => {
                // Opt-in f32 lane (SF_F32=1): simulate in complex64, then scale
                // up once to the complex128 handle so the public State API
                // (numpy/sample/expectation) stays byte-for-byte unchanged.
                if device != "gpu" && sf_ir::f32lane::lane_enabled() {
                    let sv32 = self.inner.simulate_f32();
                    let sv: Vec<num_complex::Complex64> = sv32
                        .into_iter()
                        .map(|z| num_complex::Complex64::new(z.re as f64, z.im as f64))
                        .collect();
                    return Ok(PyState::new(Box::new(StatevectorState::new(
                        sv,
                        self.inner.n_qubits,
                        device,
                    ))));
                }
                let sv = if device == "gpu" {
                    self.inner
                        .simulate_on("gpu")
                        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?
                } else {
                    self.inner.simulate()
                };
                Ok(PyState::new(Box::new(StatevectorState::new(
                    sv,
                    self.inner.n_qubits,
                    device,
                ))))
            }
            "density_matrix" => {
                // `simulate_dm` returns a fully-populated 4^n buffer; adopt
                // it instead of allocating + zero-filling a throwaway one.
                let dm_vec = self.inner.simulate_dm();
                let dm = sf_ir::dm::DensityMatrixState::from_data(dm_vec, self.inner.n_qubits);
                Ok(PyState::new(Box::new(DensityMatrixStateWrapper::new(
                    dm, device,
                ))))
            }
            "mps" => {
                let mut mps = self.inner.evolve_mps(bond_dim);
                // The eager right-canonicalization sweep (O(n·D³) LQ) used to
                // run here and dominated this call (~58% at n=1000, bond 64).
                // It is unnecessary for expectation() (a gauge-invariant
                // contraction) and sampling canonicalizes lazily on first use
                // (MPSStateWrapper::sample, cached).  SF_MPS_FORCE_CANON=1
                // restores the eager sweep for A/B comparison and debugging.
                if std::env::var_os("SF_MPS_FORCE_CANON").is_some() {
                    mps.canonicalize_right();
                }
                let report = MpsTruncationReport {
                    discarded_weight: mps.discarded_weight,
                    max_discarded_weight: mps.max_discarded_weight,
                    truncation_events: mps.truncation_events,
                };
                let mut state = PyState::new(Box::new(MPSStateWrapper::new(mps, device)));
                state.mps_report = Some(report);
                Ok(state)
            }
            "stabilizer" => {
                // Typed fast path: dispatch on OpType directly (no per-gate
                // String allocation / uppercasing / qubit-vec cloning).
                let tab = sf_ir::stabilizer::StabilizerTableau::from_dag(&self.inner)
                    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;
                Ok(PyState::new(Box::new(StabilizerStateWrapper::new(
                    tab, device,
                ))))
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown method '{}'. Use 'statevector', 'density_matrix', 'mps', or 'stabilizer'.",
                method
            ))),
        }
    }

    /// Parse an OpenQASM 2.0 string into a QuantumDAG.
    /// Fast Rust-native parser — no regex, no Python overhead.
    #[staticmethod]
    fn from_qasm2(qasm_str: &str) -> PyResult<Self> {
        let dag = sf_ir::qasm::parse_qasm2(qasm_str)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;
        Ok(PyQuantumDAG { inner: dag })
    }

    /// Export all gate nodes as a list of (name, qubits, params) tuples.
    /// Qubits are in MSB-first order (matching sf.Circuit internal layout).
    /// Skips barrier nodes. Useful for fast DAG→Circuit conversion.
    fn to_gate_records(&self) -> Vec<(String, Vec<usize>, Vec<f64>)> {
        self.inner.to_gate_records()
    }

    /// Export gate nodes with their classical condition and bits (if any).
    ///
    /// Same shape as `to_gate_records`, with a trailing `(cbit, value)`
    /// tuple for gates guarded by OpenQASM 2 `if (creg == value)` and a
    /// classical-bit list for measurements (`measure q[1] -> c[0]`).
    fn to_gate_records_with_conditions(&self) -> Vec<ConditionedGateRecord> {
        self.inner.to_gate_records_with_conditions()
    }

    /// Apply Pauli twirling to 2Q gates and return twirled (name, qubits, params) list.
    /// All gate data stays in Rust — zero Python-side tuple allocation for 100K+ gates.
    fn pauli_twirl_gates(&self, seed: u64) -> Vec<(String, Vec<usize>, Vec<f64>)> {
        let records = self.inner.to_gate_records();
        sf_ir::stabilizer::pauli_twirl_gate_records(&records, seed)
    }

    /// Deserialize from JSON.
    #[staticmethod]
    fn from_json(json: &str) -> PyResult<Self> {
        let serialized = SerializedCircuit::from_json(json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(PyQuantumDAG {
            inner: serialized.to_dag(),
        })
    }

    /// Adjoint differentiation: compute d<O>/d(theta) for all parameters
    /// in a single forward + backward pass. O(M * 2^n) regardless of N.
    ///
    /// Args:
    ///   observable: list of (pauli_per_qubit: list[int], coef_real: float, coef_imag: float)
    ///   param_values: dict mapping parameter name -> float value
    ///
    /// Returns: dict mapping parameter name -> gradient value.
    fn adjoint_grad(
        &self,
        py: Python<'_>,
        observable: Vec<(Vec<u8>, f64, f64)>,
        param_values: std::collections::HashMap<String, f64>,
    ) -> PyResult<std::collections::HashMap<String, f64>> {
        let terms: Vec<sf_ir::PauliTerm> = observable
            .iter()
            .map(|(paulis, re, im)| sf_ir::PauliTerm {
                paulis: paulis.clone(),
                coef: num_complex::Complex64::new(*re, *im),
            })
            .collect();

        let result = sf_ir::adjoint_grad(&self.inner, &terms, &param_values)
            .map_err(|e| method_error(py, e.to_string()))?;
        let mut out = std::collections::HashMap::new();
        for (name, grad) in result.param_names.iter().zip(result.gradients.iter()) {
            out.insert(name.clone(), *grad);
        }
        Ok(out)
    }

    /// Simulate and sample bitstrings directly in Rust (no statevector return to Python).
    /// Returns a dict of bitstring -> count.
    fn simulate_and_sample(
        &self,
        shots: usize,
        seed: u64,
    ) -> PyResult<std::collections::HashMap<String, usize>> {
        let sv = self.inner.simulate();
        let n = self.inner.n_qubits;
        let dim = sv.len();

        let probs: Vec<f64> = sv.iter().map(|c| c.re * c.re + c.im * c.im).collect();

        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();

        // Build cumulative distribution
        let mut cumulative = vec![0.0f64; dim + 1];
        for i in 0..dim {
            cumulative[i + 1] = cumulative[i] + probs[i];
        }
        let total = cumulative[dim];

        for _ in 0..shots {
            let r: f64 = rng.gen::<f64>() * total;
            let idx = match cumulative
                .binary_search_by(|v| v.partial_cmp(&r).unwrap_or(std::cmp::Ordering::Less))
            {
                Ok(i) => i.min(dim - 1),
                Err(i) => (i - 1).min(dim - 1),
            };
            let bitstring: String = (0..n)
                .rev()
                .map(|q| if (idx >> q) & 1 == 1 { '1' } else { '0' })
                .collect();
            *counts.entry(bitstring).or_insert(0) += 1;
        }

        Ok(counts)
    }

    /// Mid-circuit (dynamic-circuit) simulation: per-shot trajectory
    /// replay with state collapse at every Measure op and classical
    /// feed-forward (conditioned ops) support. Returns a bitstring ->
    /// count dict over all qubits (same orientation as
    /// `simulate_and_sample`).
    fn simulate_dynamic(
        &self,
        shots: usize,
        seed: u64,
    ) -> std::collections::HashMap<String, usize> {
        self.inner.simulate_dynamic(shots, seed)
    }

    /// Mid-circuit (dynamic-circuit) MPS simulation: per-shot trajectory
    /// replay with measurement/reset collapse on the MPS itself and
    /// classical feed-forward (conditioned ops). Returns a bitstring ->
    /// count dict over all qubits (same orientation as
    /// `simulate_dynamic`). Fills the same role for method='mps' that
    /// `simulate_dynamic` does for method='statevector'.
    fn simulate_dynamic_mps(
        &self,
        shots: usize,
        seed: u64,
        bond_dim: usize,
    ) -> std::collections::HashMap<String, usize> {
        self.inner.simulate_dynamic_mps(bond_dim, shots, seed)
    }

    /// Simulate and apply MSB/LSB endianness transpose in Rust before returning.
    /// Returns statevector in MSB (q0=leftmost) convention directly.
    fn simulate_msb<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<num_complex::Complex64>>> {
        let sv = self.inner.simulate();
        let n = self.inner.n_qubits;
        let dim = sv.len();

        let mut msb_sv = vec![num_complex::Complex64::new(0.0, 0.0); dim];
        for i in 0..dim {
            let reversed = reverse_bits(i, n);
            msb_sv[reversed] = sv[i];
        }
        Ok(numpy::PyArray1::from_vec(py, msb_sv))
    }

    /// Simulate on a specified device: "cpu" or "gpu".
    /// Returns statevector in LSB convention (same as simulate()).
    /// Raises RuntimeError if GPU is unavailable or circuit is too large for VRAM.
    fn simulate_on<'py>(
        &self,
        py: Python<'py>,
        device: &str,
    ) -> PyResult<Bound<'py, numpy::PyArray1<num_complex::Complex64>>> {
        let sv = self
            .inner
            .simulate_on(device)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
        Ok(numpy::PyArray1::from_vec(py, sv))
    }

    /// Check if GPU simulation is available at runtime.
    #[staticmethod]
    fn gpu_available() -> bool {
        QuantumDAG::gpu_available()
    }

    /// Apply Kraus operators to the density matrix for noisy simulation.
    /// noise_ops: list of (qubit, kraus_flat) where kraus_flat is a flat list of
    /// f64 values encoding Kraus matrices. Each 2x2 Kraus matrix = 8 floats
    /// (re00, im00, re01, im01, re10, im10, re11, im11).
    /// noise_2q_ops: optional list of 2q channels; each channel is a flat
    /// list of 4x4 Kraus matrices (32 floats each), applied sequentially
    /// after every 2-qubit gate (after the fused gate + 1q-noise sweep).
    /// placement: None/"touch" (default) applies each 1q channel after every
    /// instruction touching its qubit (a 2q gate picks up both qubits' 1q
    /// channels); "gate" applies 1q channels only after 1q gates — the
    /// Qiskit-noise-model placement.  See `placement_per_touch`.
    /// noise_2q_targets: optional per-channel ordered (q0, q1) pair aligned
    /// with `noise_2q_ops`; `None` entries (or a missing/short list) fire on
    /// every 2q gate, a pair only on an instruction emitted in that exact
    /// order (Qiskit `add_quantum_error` semantics).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (noise_ops, noise_2q_ops=None, placement=None, noise_2q_targets=None, noise_1q_instructions=None, noise_2q_instructions=None, noise_2q_modes=None))]
    fn simulate_dm_noisy<'py>(
        &self,
        py: Python<'py>,
        noise_ops: Vec<(usize, Vec<f64>)>,
        noise_2q_ops: Option<Vec<Vec<f64>>>,
        placement: Option<&str>,
        noise_2q_targets: Option<Vec<Option<(usize, usize)>>>,
        noise_1q_instructions: Option<Vec<Option<Vec<String>>>>,
        noise_2q_instructions: Option<Vec<Option<Vec<String>>>>,
        noise_2q_modes: Option<Vec<u8>>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<num_complex::Complex64>>> {
        let per_touch = placement_per_touch(placement)?;
        let noise_2q_ops = noise_2q_ops.unwrap_or_default();
        let noise_2q_targets = noise_2q_targets.unwrap_or_default();
        let noise_1q_instructions = noise_1q_instructions.unwrap_or_default();
        let noise_2q_instructions = noise_2q_instructions.unwrap_or_default();
        let noise_2q_modes = noise_2q_modes.unwrap_or_default();
        for (idx, (_q, flat)) in noise_ops.iter().enumerate() {
            validate_flat_kraus_len("noise_ops", idx, flat, 8)?;
        }
        for (idx, flat) in noise_2q_ops.iter().enumerate() {
            validate_flat_kraus_len("noise_2q_ops", idx, flat, 32)?;
        }
        let data = dm_noisy_core(
            &self.inner,
            &noise_ops,
            &noise_2q_ops,
            &noise_2q_targets,
            &noise_1q_instructions,
            &noise_2q_instructions,
            &noise_2q_modes,
            per_touch,
        );
        Ok(numpy::PyArray1::from_vec(py, data))
    }

    /// Noisy density-matrix simulation returning the Rust state handle
    /// directly: the DM data is moved into the handle (zero extra copies),
    /// avoiding the numpy round-trip (vec -> numpy -> vec) that
    /// ``simulate_dm_noisy`` + ``State.from_dm`` would incur on the noisy
    /// path. Also returns the PUBLIC row-major rho (qubit-0-first, the
    /// ``metadata["density_matrix"]`` convention) built by one in-Rust
    /// gather, replacing the Python ``numpy()`` + ``_reverse_qubits_dm``
    /// round-trip.
    // Silence the uninit_vec lint for the deliberately uninitialized public
    // rho buffer inside (pass 1 writes every element before any read).
    /// Accepts the same `noise_2q_targets` ordered-pair list as
    /// `simulate_dm_noisy`.
    #[allow(clippy::uninit_vec)]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (noise_ops, noise_2q_ops=None, placement=None, noise_2q_targets=None, noise_1q_instructions=None, noise_2q_instructions=None, noise_2q_modes=None))]
    fn simulate_dm_noisy_state<'py>(
        &self,
        py: Python<'py>,
        noise_ops: Vec<(usize, Vec<f64>)>,
        noise_2q_ops: Option<Vec<Vec<f64>>>,
        placement: Option<&str>,
        noise_2q_targets: Option<Vec<Option<(usize, usize)>>>,
        noise_1q_instructions: Option<Vec<Option<Vec<String>>>>,
        noise_2q_instructions: Option<Vec<Option<Vec<String>>>>,
        noise_2q_modes: Option<Vec<u8>>,
    ) -> PyResult<(PyState, Bound<'py, numpy::PyArray1<num_complex::Complex64>>)> {
        let trace = std::env::var_os("SF_DM_TRACE").is_some();
        let per_touch = placement_per_touch(placement)?;
        let t_core = std::time::Instant::now();
        let noise_2q_ops = noise_2q_ops.unwrap_or_default();
        let noise_2q_targets = noise_2q_targets.unwrap_or_default();
        let noise_1q_instructions = noise_1q_instructions.unwrap_or_default();
        let noise_2q_instructions = noise_2q_instructions.unwrap_or_default();
        let noise_2q_modes = noise_2q_modes.unwrap_or_default();
        for (idx, (_q, flat)) in noise_ops.iter().enumerate() {
            validate_flat_kraus_len("noise_ops", idx, flat, 8)?;
        }
        for (idx, flat) in noise_2q_ops.iter().enumerate() {
            validate_flat_kraus_len("noise_2q_ops", idx, flat, 32)?;
        }
        let data = dm_noisy_core(
            &self.inner,
            &noise_ops,
            &noise_2q_ops,
            &noise_2q_targets,
            &noise_1q_instructions,
            &noise_2q_instructions,
            &noise_2q_modes,
            per_touch,
        );
        let t_core = t_core.elapsed();
        let n = self.inner.n_qubits;
        let dim = 1usize << n;
        // Public rho[k][b] = data[rev(k) + rev(b)*dim] (verified against
        // the validated scatter gather, and against an independent numpy
        // oracle at n=10). The storage layout
        // i = ket | (bra << n) means the row-major view of the vec is
        // M[bra][ket], so the public matrix equals the both-axes
        // bit-reversed M, transposed. Applied as two contiguous,
        // cache-friendly passes — blocked transpose (doubles as the copy;
        // it writes every element, so the destination needs no zero-init),
        // then the row swap r <-> rev(r) fused with the in-row column
        // bit-reversal — each written so every element is produced by
        // exactly one task and the regions are cache-line aligned, so they
        // run under Rayon. A direct per-element gather is a scattered
        // permutation (latency-bound, ~50-100 ms at n=10); these passes
        // are memcpy-speed.
        // Send+Sync wrapper for the two buffers used by the parallel perm
        // passes, with method access so the Rayon closures capture the
        // wrapper as a whole (a bare field access would capture the raw
        // pointer field, which is not Sync). Each pass is written so every
        // element is produced by exactly one task and the regions are
        // cache-line aligned.
        #[derive(Clone, Copy)]
        struct DmPermPtrs {
            src: *const num_complex::Complex64,
            dst: *mut num_complex::Complex64,
        }
        unsafe impl Send for DmPermPtrs {}
        unsafe impl Sync for DmPermPtrs {}
        impl DmPermPtrs {
            #[inline(always)]
            unsafe fn get(&self, i: usize) -> num_complex::Complex64 {
                *self.src.add(i)
            }
            #[inline(always)]
            unsafe fn set(&self, i: usize, v: num_complex::Complex64) {
                *self.dst.add(i) = v;
            }
            /// Start of destination row `r`. Method access so Rayon closures
            /// capture the whole wrapper (a bare `p.dst` field access would
            /// capture the raw pointer, which is not Sync).
            #[inline(always)]
            unsafe fn dst_row(&self, r: usize, dim: usize) -> *mut num_complex::Complex64 {
                self.dst.add(r * dim)
            }
        }
        // Uninitialized destination: pass 1 writes every element of the
        // matrix (it is the blocking copy), so the usual zero-fill would
        // be a wasted 16 MB write. Complex64 is Copy (no Drop), so a raw
        // set_len over the reserved buffer is fine as long as nothing
        // reads it before pass 1 completes — which the passes guarantee.
        let mut public: Vec<num_complex::Complex64> = Vec::with_capacity(dim * dim);
        unsafe { public.set_len(dim * dim) };
        let t_p1 = std::time::Instant::now();
        {
            const BS: usize = 32;
            let p = DmPermPtrs {
                src: data.as_ptr(),
                dst: public.as_mut_ptr(),
            };
            if dim >= BS {
                // One task per BS-row source band; band `bi` writes the
                // disjoint destination columns [i0, i0+BS) of every row.
                (0..dim / BS).into_par_iter().for_each(|bi| {
                    let i0 = bi * BS;
                    let mut j0 = 0;
                    while j0 < dim {
                        for b in 0..BS.min(dim - j0) {
                            let dst_base = (j0 + b) * dim + i0;
                            let src_base = i0 * dim + (j0 + b);
                            unsafe {
                                for a in 0..BS {
                                    p.set(dst_base + a, p.get(src_base + a * dim));
                                }
                            }
                        }
                        j0 += BS;
                    }
                });
            } else {
                for i in 0..dim {
                    for j in 0..dim {
                        public[j * dim + i] = data[i * dim + j];
                    }
                }
            }
        }
        let t_p1 = t_p1.elapsed();
        let t_p2 = std::time::Instant::now();
        {
            // Merged row swap r <-> rev(r) + in-row column bit-reversal in
            // ONE pass (previously two sweeps over `public`): each row pair
            // is handled once, by the task owning its smaller index, and
            // the column reversal is applied while both rows are still
            // cache-hot from the swap. Rows fixed by the reversal
            // (r == rev(r)) get the column reversal alone. The row fits in
            // cache, so pairwise column swaps suffice; the pair table is
            // precomputed once (no per-index reverse_bits).
            unsafe fn colrev_row(row: *mut num_complex::Complex64, pairs: &[(usize, usize)]) {
                for &(c, rc) in pairs {
                    std::ptr::swap(row.add(c), row.add(rc));
                }
            }
            let col_pairs: Vec<(usize, usize)> = (0..dim)
                .map(|c| (c, rev_n(c, n)))
                .filter(|&(c, rc)| c < rc)
                .collect();
            let row_pairs: Vec<(usize, usize)> = (0..dim)
                .map(|r| (r, rev_n(r, n)))
                .filter(|&(r, rr)| r < rr)
                .collect();
            let p = DmPermPtrs {
                src: data.as_ptr(),
                dst: public.as_mut_ptr(),
            };
            row_pairs.par_iter().for_each_init(
                || vec![num_complex::Complex64::new(0.0, 0.0); dim],
                |tmp, &(r, rr)| unsafe {
                    let row_r = p.dst_row(r, dim);
                    let row_rr = p.dst_row(rr, dim);
                    // tmp = colrev(old row rr) = new row r
                    std::ptr::copy_nonoverlapping(row_rr, tmp.as_mut_ptr(), dim);
                    colrev_row(tmp.as_mut_ptr(), &col_pairs);
                    // row r = colrev(old row r) = new row rr
                    colrev_row(row_r, &col_pairs);
                    std::ptr::copy_nonoverlapping(row_r, row_rr, dim);
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), row_r, dim);
                },
            );
            let fixed: Vec<usize> = (0..dim).filter(|&r| rev_n(r, n) == r).collect();
            fixed.par_iter().for_each(|&r| unsafe {
                colrev_row(p.dst_row(r, dim), &col_pairs);
            });
        }
        let t_p2 = t_p2.elapsed();
        if trace {
            eprintln!(
                "SF_DM_TRACE core={:.2}ms pass1(transpose)={:.2}ms pass23(rowswap+inrev)={:.2}ms",
                t_core.as_secs_f64() * 1e3,
                t_p1.as_secs_f64() * 1e3,
                t_p2.as_secs_f64() * 1e3,
            );
        }
        let arr = numpy::PyArray1::from_vec(py, public);
        // Adopt `data` directly: `DensityMatrixState::new(n)` would allocate
        // and zero-fill a fresh 4^n buffer that is then immediately
        // overwritten — a throwaway 1 GiB allocation + memset at n=13,
        // visible as the third full-size buffer in peak RSS while `data`
        // and `public` are both live.
        let dm = sf_ir::dm::DensityMatrixState::from_data(data, n);
        let state = PyState::new(Box::new(DensityMatrixStateWrapper::new(dm, "cpu")));
        Ok((state, arr))
    }

    /// Noisy density-matrix simulation returning the state handle together
    /// with a **view of its buffer**, instead of a second permuted copy.
    ///
    /// The engine buffer is permuted from the internal layout
    /// `data[ket | (bra << n)]` to the public row-major big-endian layout
    /// (`public[r][c] = rho_LE(rev(r), rev(c))`) in place: on flat indices the
    /// map is `phi(e) = rev(e & (dim-1)) * dim + rev(e >> n)`, an involution,
    /// so one pass swapping the pairs `(f, phi(f))` with `f < phi(f)`
    /// realises it with no destination buffer.  The buffer is then
    /// adopted by the state with the matching layout
    /// (`from_data_public`) and exposed to Python as a read-only 2-D numpy
    /// view whose base object is the state — so the handle and
    /// `metadata["density_matrix"]` share ONE 4^n buffer (peak DM memory
    /// halves versus `simulate_dm_noisy_state`, whose public rho is a second
    /// buffer).
    /// buffer).  Accepts the same `noise_2q_targets` ordered-pair list as
    /// `simulate_dm_noisy`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (noise_ops, noise_2q_ops=None, placement=None, noise_2q_targets=None, noise_1q_instructions=None, noise_2q_instructions=None, noise_2q_modes=None))]
    fn simulate_dm_noisy_state_view<'py>(
        &self,
        py: Python<'py>,
        noise_ops: Vec<(usize, Vec<f64>)>,
        noise_2q_ops: Option<Vec<Vec<f64>>>,
        placement: Option<&str>,
        noise_2q_targets: Option<Vec<Option<(usize, usize)>>>,
        noise_1q_instructions: Option<Vec<Option<Vec<String>>>>,
        noise_2q_instructions: Option<Vec<Option<Vec<String>>>>,
        noise_2q_modes: Option<Vec<u8>>,
    ) -> PyResult<(
        Bound<'py, PyState>,
        Bound<'py, numpy::PyArray2<num_complex::Complex64>>,
    )> {
        let trace = std::env::var_os("SF_DM_TRACE").is_some();
        let per_touch = placement_per_touch(placement)?;
        let noise_2q_ops = noise_2q_ops.unwrap_or_default();
        let noise_2q_targets = noise_2q_targets.unwrap_or_default();
        let noise_1q_instructions = noise_1q_instructions.unwrap_or_default();
        let noise_2q_instructions = noise_2q_instructions.unwrap_or_default();
        let noise_2q_modes = noise_2q_modes.unwrap_or_default();
        for (idx, (_q, flat)) in noise_ops.iter().enumerate() {
            validate_flat_kraus_len("noise_ops", idx, flat, 8)?;
        }
        for (idx, flat) in noise_2q_ops.iter().enumerate() {
            validate_flat_kraus_len("noise_2q_ops", idx, flat, 32)?;
        }
        let t_core = std::time::Instant::now();
        let mut data = dm_noisy_core(
            &self.inner,
            &noise_ops,
            &noise_2q_ops,
            &noise_2q_targets,
            &noise_1q_instructions,
            &noise_2q_instructions,
            &noise_2q_modes,
            per_touch,
        );
        let t_core = t_core.elapsed();
        let n = self.inner.n_qubits;
        let dim = 1usize << n;
        debug_assert_eq!(data.len(), dim * dim);

        let t_perm = std::time::Instant::now();
        {
            let rev: Vec<usize> = (0..dim).map(|i| rev_n(i, n)).collect();
            // Raw base address as `usize`: a bare `*mut` is not `Sync`, so the
            // Rayon closure cannot capture the pointer itself (`usize` can).
            // SAFETY: the pairs form a partition of the flat index range into
            // 2-element orbits (phi is an involution), and each orbit is
            // swapped exactly once — by the iteration owning its lower member
            // `f` — so no two threads ever write the same element.
            let base = data.as_mut_ptr() as usize;
            (0..dim).into_par_iter().for_each(|r| {
                let ptr = base as *mut num_complex::Complex64;
                let rr = rev[r];
                for c in 0..dim {
                    let f = r * dim + c;
                    let g = rev[c] * dim + rr;
                    // Both (f, g) and (g, f) are visited; each pair is
                    // swapped exactly once, on the smaller-index side.
                    if f < g {
                        unsafe { std::ptr::swap(ptr.add(f), ptr.add(g)) };
                    }
                }
            });
        }
        let t_perm = t_perm.elapsed();
        if trace {
            eprintln!(
                "SF_DM_TRACE core={:.2}ms perm_inplace={:.2}ms buffers=1",
                t_core.as_secs_f64() * 1e3,
                t_perm.as_secs_f64() * 1e3,
            );
        }

        let ptr = data.as_ptr();
        let dm = sf_ir::dm::DensityMatrixState::from_data_public(data, n);
        let state = Bound::new(
            py,
            PyState::new(Box::new(DensityMatrixStateWrapper::new(dm, "cpu"))),
        )?;
        // SAFETY: `ptr` points into the buffer owned by `state`, which is set
        // as the array's base object (numpy keeps it alive); nothing mutates
        // or reallocates that buffer (no binding evolves an existing handle —
        // the accessors reject it) and the array is made read-only below.
        let view: numpy::ndarray::ArrayView2<'_, num_complex::Complex64> =
            unsafe { numpy::ndarray::ArrayView2::from_shape_ptr((dim, dim), ptr) };
        let arr = unsafe { numpy::PyArray2::borrow_from_array(&view, state.clone().into_any()) };
        // Read-only: a writable view could desynchronise the handle's rho.
        arr.readwrite().make_nonwriteable();
        Ok((state, arr))
    }

    fn __repr__(&self) -> String {
        format!(
            "QuantumDAG(n_qubits={}, n_cbits={}, depth={}, gates={}, params={})",
            self.inner.n_qubits,
            self.inner.n_cbits,
            self.inner.depth(),
            self.inner.gate_count(),
            self.inner.n_parameters(),
        )
    }
}

impl PyQuantumDAG {
    fn parse_gate(name: &str, params: &[Parameter]) -> PyResult<OpType> {
        match name.to_lowercase().as_str() {
            "h" => Ok(OpType::H),
            "x" => Ok(OpType::X),
            "y" => Ok(OpType::Y),
            "z" => Ok(OpType::Z),
            "s" => Ok(OpType::S),
            "sdg" => Ok(OpType::Sdg),
            "t" => Ok(OpType::T),
            "tdg" => Ok(OpType::Tdg),
            "sx" => Ok(OpType::SX),
            "sxdg" => Ok(OpType::SXdg),
            "id" => Ok(OpType::Id),
            "cx" | "cnot" => Ok(OpType::CNOT),
            "cz" => Ok(OpType::CZ),
            "cy" => Ok(OpType::CY),
            "swap" => Ok(OpType::SWAP),
            "iswap" => Ok(OpType::ISWAP),
            "ecr" => Ok(OpType::ECR),
            "ccx" => Ok(OpType::CCX),
            "cswap" => Ok(OpType::CSWAP),
            "rx" => {
                let theta = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::Rx(theta))
            }
            "ry" => {
                let theta = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::Ry(theta))
            }
            "rz" => {
                let theta = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::Rz(theta))
            }
            "r1" => {
                let phi = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::R1(phi))
            }
            "p" => {
                let lam = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::P(lam))
            }
            "u" => {
                let theta = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                let phi = params.get(1).cloned().unwrap_or(Parameter::Const(0.0));
                let lam = params.get(2).cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::U(theta, phi, lam))
            }
            "cu" | "cu3" => {
                let theta = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                let phi = params.get(1).cloned().unwrap_or(Parameter::Const(0.0));
                let lam = params.get(2).cloned().unwrap_or(Parameter::Const(0.0));
                let gamma = params.get(3).cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::Cu(theta, phi, lam, gamma))
            }
            "rzz" => {
                let theta = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::Rzz(theta))
            }
            "rxx" => {
                let theta = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::Rxx(theta))
            }
            "ryy" => {
                let theta = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::Ryy(theta))
            }
            "crx" => {
                let theta = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::CRx(theta))
            }
            "crz" => {
                let theta = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::CRz(theta))
            }
            "cp" | "cr1" | "cphase" => {
                let phi = params.first().cloned().unwrap_or(Parameter::Const(0.0));
                Ok(OpType::CP(phi))
            }
            "measure" => Ok(OpType::Measure),
            "barrier" => Ok(OpType::Barrier),
            "reset" => Ok(OpType::Reset),
            other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown gate: '{}'. Available: H, X, Y, Z, S, T, SX, CX, CZ, SWAP, Rx, Ry, Rz, CP, CRx, CRz, Rzz, Rxx, Ryy, etc.",
                other
            ))),
        }
    }
}

/// Reverse the low `n` bits of `x` (qubit-order reversal of an index).
#[inline]
fn rev_n(x: usize, n: usize) -> usize {
    x.reverse_bits() >> (usize::BITS as usize - n)
}

/// Shared core of the noisy density-matrix simulation: runs the gate list
/// with the pre-parsed 1q Kraus channels, fusing each gate with its
/// touching channels into single superoperator sweeps (one memory pass
/// instead of 1 + #touching passes).  Optional 2q channels are applied
/// sequentially after every 2-qubit gate (after the fused sweep); each
/// channel may carry an ordered wire pair via `noise_2q_targets` and then
/// fires only on gates emitted with exactly those qubits in that order.
/// Returns the interleaved DM vector.
/// Parse the optional `placement` argument of the noisy-DM bindings.
///
/// `None`/`"touch"` (default) — the 1q channels registered for a qubit are
/// applied after EVERY instruction touching that qubit, so a 2q gate picks up
/// both qubits' 1q channels (the historical Superfermion placement).
/// `"gate"` — 1q channels are applied only after 1q gates, which is the
/// Qiskit noise-model placement (`depolarizing_error(lam, 1)` on 1q
/// instructions and `(lam, 2)` on 2q instructions).
fn placement_per_touch(spec: Option<&str>) -> PyResult<bool> {
    match spec.map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("touch") | Some("touching") | Some("per_touch") => Ok(true),
        Some("gate") | Some("per_gate") | Some("gate_type") => Ok(false),
        Some(other) => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unknown placement '{other}' (expected 'touch' or 'gate')"
        ))),
    }
}

/// Reject a malformed flat Kraus set before the core parser indexes it.
///
/// The wire format is one 2x2 matrix per 8 floats (four complex re/im
/// pairs) and one 4x4 matrix per 32 floats.  A length that is not a
/// positive multiple of `unit` used to reach the parser and panic on an
/// out-of-bounds index; surface it as a Python `ValueError` instead.
fn validate_flat_kraus_len(which: &str, idx: usize, flat: &[f64], unit: usize) -> PyResult<()> {
    if flat.is_empty() || !flat.len().is_multiple_of(unit) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{which}[{idx}]: a flat Kraus set must be a positive multiple of {unit} \
             floats (one 2x2 matrix = 8 floats, one 4x4 = 32); got {}",
            flat.len()
        )));
    }
    Ok(())
}

/// One parsed 2-qubit channel: ordered target pair, instruction filter,
/// spectator flag, Kraus set.
///
/// ``spectator`` distinguishes the two firing rules.  ``false`` (historical):
/// fire after a two-qubit *gate* on the target pair.  ``true`` (crosstalk):
/// fire per cycle, once per driven endpoint of the pair — see
/// ``flush_spectators``.
type Channel2q = (
    Option<(usize, usize)>,
    Option<Vec<String>>,
    bool,
    Vec<nalgebra::DMatrix<num_complex::Complex64>>,
);

/// Does a channel's gate-name filter admit this instruction?
///
/// ``None`` = no filter (always).  Matching is case-insensitive on the
/// instruction's canonical name, the same rule the Python
/// ``_normalize_instructions`` applies to user input.
fn name_matches(filter: &Option<Vec<String>>, name: Option<&str>) -> bool {
    match filter {
        None => true,
        Some(names) => name
            .map(|n| names.iter().any(|x| x.eq_ignore_ascii_case(n)))
            .unwrap_or(false),
    }
}

/// Kraus set of ``after . before`` (apply ``before``, then ``after``).
///
/// Element order matches the Python ``_compose_kraus`` (``A @ B`` for every
/// ``B`` in ``before`` and ``A`` in ``after``), so a qubit whose firing groups
/// had to be merged here produces the same set Python would have emitted had
/// the channels shared one instruction filter.
fn compose_kraus_sets(
    before: &[nalgebra::DMatrix<num_complex::Complex64>],
    after: &[nalgebra::DMatrix<num_complex::Complex64>],
) -> Vec<nalgebra::DMatrix<num_complex::Complex64>> {
    let mut out = Vec::with_capacity(before.len() * after.len());
    for b in before {
        for a in after {
            out.push(a * b);
        }
    }
    out
}

/// Core noisy density-matrix pass shared by every noisy-DM binding.
///
/// ``noise_2q_modes`` is aligned with ``noise_2q_ops``: ``0`` fires the
/// channel after matching gates (historical), ``1`` marks a spectator
/// channel fired once per driven endpoint per parallel cycle.
#[allow(clippy::too_many_arguments)]
fn dm_noisy_core(
    dag: &QuantumDAG,
    noise_ops: &[(usize, Vec<f64>)],
    noise_2q_ops: &[Vec<f64>],
    noise_2q_targets: &[Option<(usize, usize)>],
    noise_1q_instrs: &[Option<Vec<String>>],
    noise_2q_instrs: &[Option<Vec<String>>],
    noise_2q_modes: &[u8],
    per_touch: bool,
) -> Vec<num_complex::Complex64> {
    use sf_ir::dm::DensityMatrixState;
    let trace = std::env::var_os("SF_DM_TRACE").is_some();
    let (mut acc1, mut acc2) = (0.0f64, 0.0f64);
    let mut state = DensityMatrixState::new(dag.n_qubits);
    let instructions = dag.to_instructions();

    // Pre-parse each Kraus channel ONCE (it is re-applied after every
    // instruction that touches the qubit; re-parsing per instruction
    // was pure overhead on top of the DM pass itself).
    let kraus_channels: Vec<(
        usize,
        Option<Vec<String>>,
        Vec<nalgebra::DMatrix<num_complex::Complex64>>,
    )> = noise_ops
        .iter()
        .enumerate()
        .map(|(idx, (noise_qubit, kraus_flat))| {
            let matrices = kraus_flat
                .chunks(8)
                .map(|flat| {
                    let mut m = nalgebra::DMatrix::<num_complex::Complex64>::zeros(2, 2);
                    m[(0, 0)] = num_complex::Complex64::new(flat[0], flat[1]);
                    m[(0, 1)] = num_complex::Complex64::new(flat[2], flat[3]);
                    m[(1, 0)] = num_complex::Complex64::new(flat[4], flat[5]);
                    m[(1, 1)] = num_complex::Complex64::new(flat[6], flat[7]);
                    m
                })
                .collect();
            // Per-instruction filter (Qiskit add_quantum_error parity):
            // `None` fires after every instruction touching the qubit.
            let instrs = noise_1q_instrs.get(idx).cloned().flatten();
            (*noise_qubit, instrs, matrices)
        })
        .collect();

    // 2q channels: each entry is ONE channel's flat Kraus set (4x4 matrices,
    // 32 floats each, row-major re/im pairs) plus its optional ordered wire
    // pair. Applied in add-order after every 2q gate, after the fused
    // gate+1q sweep.  A `None` target fires on every 2q gate; a pair fires
    // only when the instruction's qubits match it in order (Qiskit
    // `add_quantum_error` parity — an error on (0, 1) is silent on
    // `cx(1, 0)`).
    let kraus_2q: Vec<Channel2q> = noise_2q_ops
        .iter()
        .enumerate()
        .map(|(idx, flat)| {
            let target = noise_2q_targets.get(idx).copied().flatten();
            let instrs = noise_2q_instrs.get(idx).cloned().flatten();
            let spectator = noise_2q_modes.get(idx).copied().unwrap_or(0) != 0;
            let matrices = flat
                .chunks(32)
                .map(|ch| {
                    let mut m = nalgebra::DMatrix::<num_complex::Complex64>::zeros(4, 4);
                    for r in 0..4 {
                        for c in 0..4 {
                            let base = 2 * (r * 4 + c);
                            m[(r, c)] = num_complex::Complex64::new(ch[base], ch[base + 1]);
                        }
                    }
                    m
                })
                .collect();
            (target, instrs, spectator, matrices)
        })
        .collect();

    // Spectator (crosstalk) channels fire per *cycle*, not per gate — see
    // `flush_spectators`.  When none exists the cycle bookkeeping below is
    // skipped entirely and the gate loop stays as it was.
    let any_spectator = kraus_2q.iter().any(|(_, _, spectator, _)| *spectator);

    // A run of consecutive noisy 1-qubit gates on pairwise-distinct qubits
    // shares one sweep per pair: the two fused 4×4 channel superoperators
    // are applied per joint 16-block, halving the memory traffic of two
    // sequential sweeps with identical per-element arithmetic. The pending
    // batch is flushed before any instruction that touches one of its
    // qubits (or is not a plain 1-qubit gate), so program order and
    // semantics are unchanged.
    type Sup4 = [[num_complex::Complex64; 4]; 4];
    fn flush_pending(state: &mut DensityMatrixState, pending: &mut Vec<(usize, Sup4)>) -> f64 {
        let t = std::time::Instant::now();
        match pending.len() {
            0 => {}
            1 => state.apply_1q_superop(pending[0].0, &pending[0].1),
            _ => state.apply_1q_superop_pair(
                pending[0].0,
                &pending[0].1,
                pending[1].0,
                &pending[1].1,
            ),
        }
        pending.clear();
        t.elapsed().as_secs_f64()
    }
    let mut pending: Vec<(usize, Sup4)> = Vec::with_capacity(2);

    /// Apply the spectator channels a cycle triggered.
    ///
    /// A cycle is one parallel step: a maximal run of instructions with
    /// pairwise-disjoint qubits (the standard hardware-cycle abstraction —
    /// every qubit is touched at most once per cycle).  For an edge `(a, b)`
    /// the cycle contributes one *unit* per driven endpoint: `+1` when an
    /// instruction of the cycle touches `a`, `+1` when one touches `b`.
    ///
    /// So the edge strength depends on which gates run concurrently, which is
    /// exactly what a static per-edge channel cannot express:
    ///
    /// * a neighbouring gate on `a` while `b` idles → 1 unit (spectator ZZ:
    ///   the idle partner still accumulates the residual coupling),
    /// * a gate on both `a` and `b` in the same cycle → 2 units,
    /// * two disjoint neighbours, one on each endpoint → 2 units
    ///   (simultaneous-gate inflation),
    /// * an idle edge → 0 units.
    ///
    /// The channel is applied `hits` times, and repeated application composes
    /// exactly the way the physical impairments do: the coherent part as
    /// `θ → hits·θ` and the depolarizing part as `1-(1-p)^hits`.
    fn flush_spectators(
        state: &mut DensityMatrixState,
        kraus_2q: &[Channel2q],
        cycle: &[(Option<String>, Vec<usize>)],
    ) -> f64 {
        let t = std::time::Instant::now();
        for (target, instrs, spectator, ks) in kraus_2q {
            if !*spectator {
                continue;
            }
            let (a, b) = match target {
                Some(pair) => *pair,
                // A spectator channel needs an edge to watch; an untargeted
                // one has none, so it never fires (Python rejects it).
                None => continue,
            };
            let mut hits = 0usize;
            for (name, qubits) in cycle {
                let busy_a = qubits.contains(&a);
                let busy_b = qubits.contains(&b);
                if !busy_a && !busy_b {
                    continue; // nothing happened on this edge
                }
                if !name_matches(instrs, name.as_deref()) {
                    continue;
                }
                hits += busy_a as usize + busy_b as usize;
            }
            for _ in 0..hits {
                state.apply_kraus_2q(ks, a, b);
            }
        }
        t.elapsed().as_secs_f64()
    }

    // Cycle bookkeeping for spectator crosstalk (empty and untouched for
    // every model without a spectator channel).
    let mut cycle_qubits: Vec<usize> = Vec::new();
    let mut cycle_instrs: Vec<(Option<String>, Vec<usize>)> = Vec::new();

    // Per-instruction filters are opt-in: when no channel carries one, the
    // gate loop below is byte-identical to the historical code — no gate-name
    // lookup, no merge, no extra allocation.
    let any_targeted =
        noise_1q_instrs.iter().any(|t| t.is_some()) || noise_2q_instrs.iter().any(|t| t.is_some());

    for inst in &instructions {
        let u = inst.op_type.to_matrix();
        let op_name: Option<String> = if any_targeted || any_spectator {
            Some(inst.op_type.name())
        } else {
            None
        };
        // Close the previous cycle as soon as this instruction re-uses one of
        // its qubits: that is the boundary of the parallel step.  Everything
        // queued for the old cycle (the fused 1q batch, then the spectator
        // channels) is applied first, so program order is preserved.
        if any_spectator {
            if inst.qubits.iter().any(|q| cycle_qubits.contains(q)) {
                let dt = flush_pending(&mut state, &mut pending);
                if trace {
                    acc1 += dt;
                }
                let dt = flush_spectators(&mut state, &kraus_2q, &cycle_instrs);
                if trace {
                    acc2 += dt;
                }
                cycle_qubits.clear();
                cycle_instrs.clear();
            }
            cycle_qubits.extend_from_slice(&inst.qubits);
            cycle_instrs.push((op_name.clone(), inst.qubits.to_vec()));
        }
        // A channel with no filter fires wherever its qubits are touched; a
        // filtered one only after an instruction of a listed gate type
        // (Qiskit ``add_quantum_error(error, instructions, qubits)``).
        let fires = |instrs: &Option<Vec<String>>| name_matches(instrs, op_name.as_deref());
        // Collect the Kraus channels that touch this instruction's
        // qubits — when any do, apply gate+noise in ONE fused
        // superoperator sweep (one memory pass instead of 1+N).
        //
        // Placement (`per_touch`): the default applies a qubit's 1q channels
        // after every instruction touching that qubit (so a 2q gate picks up
        // both qubits' 1q channels); `placement="gate"` applies them only
        // after 1q gates — a 2q gate then gets its 2q channels and nothing
        // else (Qiskit-noise-model parity).
        // A measurement is a 1-qubit instruction but not a gate.  Under
        // `placement="gate"` it must not fire a 1q channel: it did, so
        // `x; measure` applied the bit-flip twice (P(1)=0.68 instead of 0.80)
        // and a bare `measure` moved the state.  `placement="touch"` keeps its
        // documented "after every instruction touching the qubit" meaning, so
        // only the non-per-touch branch is narrowed here.
        let is_reset = matches!(&inst.op_type, OpType::Reset);
        let is_1q_gate = inst.qubits.len() == 1
            && !inst.op_type.is_measurement()
            && !matches!(&inst.op_type, OpType::Reset | OpType::Barrier);
        // Placement governs the *unfiltered* default only.  An explicit
        // `instructions=[...]` filter is the caller's statement of intent, so a
        // filtered channel fires wherever its name matches — otherwise
        // `instructions=["reset"]` (the default binding of `add_reset_error`)
        // could never fire under `placement="gate"`, and neither could a
        // channel filtered on `"measure"`.
        let gate_placed = per_touch || is_1q_gate;
        // Firing groups, merged per qubit.  Python emits one entry per
        // (qubit, instruction filter) because channels with different filters
        // cannot be pre-composed; several can therefore fire on the same gate.
        // `merged` is only filled when a filter exists, so unfiltered runs
        // build exactly the vector they always did.
        let mut merged: Vec<(usize, Vec<nalgebra::DMatrix<num_complex::Complex64>>)> = Vec::new();
        let touching: Vec<(usize, &[nalgebra::DMatrix<num_complex::Complex64>])> =
            if gate_placed || any_targeted {
                if !any_targeted {
                    kraus_channels
                        .iter()
                        .filter(|(noise_qubit, _, _)| inst.qubits.contains(noise_qubit))
                        .map(|(noise_qubit, _, kraus_matrices)| {
                            (*noise_qubit, kraus_matrices.as_slice())
                        })
                        .collect()
                } else {
                    for (noise_qubit, instrs, kraus_matrices) in &kraus_channels {
                        if !inst.qubits.contains(noise_qubit) {
                            continue;
                        }
                        let wanted = match instrs {
                            Some(_) => fires(instrs),
                            None => gate_placed,
                        };
                        if !wanted {
                            continue;
                        }
                        match merged.iter().position(|(q, _)| q == noise_qubit) {
                            Some(i) => {
                                let composed = compose_kraus_sets(&merged[i].1, kraus_matrices);
                                merged[i].1 = composed;
                            }
                            None => merged.push((*noise_qubit, kraus_matrices.clone())),
                        }
                    }
                    merged.iter().map(|(q, m)| (*q, m.as_slice())).collect()
                }
            } else {
                Vec::new()
            };

        // A reset is a CPTP channel, not a unitary — `to_matrix()`'s identity
        // fallback used to make it a silent no-op here.  Apply the projection
        // onto |0>, then any channel that fires on the reset.  It cannot join
        // the fused `K * U` batch below because it is not invertible.
        if is_reset {
            let dt = flush_pending(&mut state, &mut pending);
            if trace {
                acc1 += dt;
            }
            let t = std::time::Instant::now();
            let q = inst.qubits[0];
            state.apply_reset(q);
            for (noise_qubit, mats) in &touching {
                state.apply_kraus(mats, *noise_qubit);
            }
            if trace {
                acc1 += t.elapsed().as_secs_f64();
            }
            continue;
        }
        // Plain noisy 1-qubit gate → batch (a second disjoint gate joins it
        // in one sweep; a repeat/other instruction flushes first).
        if inst.qubits.len() == 1 && !touching.is_empty() && !inst.op_type.is_measurement() {
            let q = inst.qubits[0];
            if pending.iter().any(|(pq, _)| *pq == q) {
                let dt = flush_pending(&mut state, &mut pending);
                if trace {
                    acc1 += dt;
                }
            }
            let fused: Vec<nalgebra::DMatrix<num_complex::Complex64>> =
                touching[0].1.iter().map(|k| k * &u).collect();
            pending.push((q, DensityMatrixState::kraus_superop_1q(&fused)));
            if pending.len() == 2 {
                let dt = flush_pending(&mut state, &mut pending);
                if trace {
                    acc1 += dt;
                }
            }
            continue;
        }
        let dt = flush_pending(&mut state, &mut pending);
        if trace {
            acc1 += dt;
        }

        // 2q channels fused into the same sweep as the gate (+ its touching
        // 1q channels): when pair channels fire on this instruction, the
        // combined Kraus set K'' = K_pair,m · … · K_pair,1 · (K_b ⊗ K_a) · U
        // is applied in ONE memory pass instead of one pass per channel
        // after the gate+1q sweep. The sequential path below stays intact
        // for every instruction the fused route does not take.
        if !kraus_2q.is_empty() && inst.qubits.len() == 2 && !inst.op_type.is_measurement() {
            let pair = (inst.qubits[0], inst.qubits[1]);
            let fired: Vec<&[nalgebra::DMatrix<num_complex::Complex64>]> = kraus_2q
                .iter()
                .filter(|(target, instrs, spectator, _)| {
                    if *spectator {
                        return false; // fires per cycle, never on the gate itself
                    }
                    let pair_ok = match target {
                        Some(want) => *want == pair,
                        None => true,
                    };
                    pair_ok && fires(instrs)
                })
                .map(|(_, _, _, ks)| ks.as_slice())
                .collect();
            if !fired.is_empty() {
                let t = std::time::Instant::now();
                state.apply_gate_noise_fused_2q(&u, &inst.qubits, &touching, &fired);
                if trace {
                    acc2 += t.elapsed().as_secs_f64();
                }
                continue;
            }
        }

        if touching.is_empty() {
            let t = std::time::Instant::now();
            state.apply_unitary(&u, &inst.qubits);
            if trace {
                if inst.qubits.len() == 1 {
                    acc1 += t.elapsed().as_secs_f64();
                } else {
                    acc2 += t.elapsed().as_secs_f64();
                }
            }
        } else {
            let t = std::time::Instant::now();
            state.apply_gate_noise_fused(&u, &inst.qubits, &touching);
            if trace {
                if inst.qubits.len() == 1 {
                    acc1 += t.elapsed().as_secs_f64();
                } else {
                    acc2 += t.elapsed().as_secs_f64();
                }
            }
        }
        // 2q channels: applied after every 2q (non-measurement) instruction,
        // after the fused gate+1q sweep — add-order sequential composition.
        // A targeted channel only fires on its exact ordered pair.
        if !kraus_2q.is_empty() && inst.qubits.len() == 2 && !inst.op_type.is_measurement() {
            let pair = (inst.qubits[0], inst.qubits[1]);
            let t = std::time::Instant::now();
            for (target, instrs, spectator, ks) in &kraus_2q {
                if *spectator {
                    continue; // fires per cycle, never on the gate itself
                }
                if let Some(want) = target {
                    if *want != pair {
                        continue;
                    }
                }
                if !fires(instrs) {
                    continue;
                }
                state.apply_kraus_2q(ks, inst.qubits[0], inst.qubits[1]);
            }
            if trace {
                acc2 += t.elapsed().as_secs_f64();
            }
        }
    }
    let dt = flush_pending(&mut state, &mut pending);
    if trace {
        acc1 += dt;
    }
    // Last cycle of the circuit (its spectators were never followed by a
    // conflicting instruction, so no boundary flush happened for it).
    if any_spectator && !cycle_instrs.is_empty() {
        let dt = flush_spectators(&mut state, &kraus_2q, &cycle_instrs);
        if trace {
            acc2 += dt;
        }
    }
    if trace {
        eprintln!(
            "SF_DM_TRACE sweeps sum_1q={:.2}ms sum_2q={:.2}ms",
            acc1 * 1e3,
            acc2 * 1e3
        );
    }
    state.into_data()
}

// ═══════════════════════════════════════════════════════════
// Compiler Bindings
// ═══════════════════════════════════════════════════════════

/// Python wrapper around the Rust compiler.
#[pyclass(name = "Compiler")]
pub struct PyCompiler {
    backend: sf_compiler::BackendSpec,
}

#[pymethods]
impl PyCompiler {
    #[new]
    #[pyo3(signature = (name, native_gates, n_qubits, connectivity, optimization_level=None, twirl_seed=None))]
    fn new(
        name: &str,
        native_gates: Vec<String>,
        n_qubits: usize,
        connectivity: Vec<(usize, usize)>,
        optimization_level: Option<u8>,
        twirl_seed: Option<u64>,
    ) -> Self {
        PyCompiler {
            backend: sf_compiler::BackendSpec {
                name: name.to_string(),
                native_gates,
                connectivity,
                n_qubits,
                optimization_level: optimization_level.unwrap_or(1),
                twirl_seed,
            },
        }
    }

    /// Compile a circuit for the target backend.
    fn compile(&self, dag: &PyQuantumDAG) -> PyResult<PyQuantumDAG> {
        let compiler = sf_compiler::Compiler::new(self.backend.clone());
        let result = compiler
            .compile(&dag.inner)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyQuantumDAG { inner: result })
    }

    fn __repr__(&self) -> String {
        format!(
            "Compiler(backend='{}', n_qubits={}, gates={:?})",
            self.backend.name, self.backend.n_qubits, self.backend.native_gates,
        )
    }
}

// ═══════════════════════════════════════════════════════════
// Router Bindings
// ═══════════════════════════════════════════════════════════

/// Python wrapper around a hardware coupling map.
#[pyclass(name = "CouplingMap")]
pub struct PyCouplingMap {
    inner: sf_router::CouplingMap,
}

#[pymethods]
impl PyCouplingMap {
    /// Create a linear coupling map: 0—1—2—…—(n-1).
    #[staticmethod]
    fn linear(n: usize) -> Self {
        PyCouplingMap {
            inner: sf_router::CouplingMap::linear(n),
        }
    }

    /// Create a grid coupling map (rows × cols).
    #[staticmethod]
    fn grid(rows: usize, cols: usize) -> Self {
        PyCouplingMap {
            inner: sf_router::CouplingMap::grid(rows, cols),
        }
    }

    /// Create an all-to-all coupling map.
    #[staticmethod]
    fn all_to_all(n: usize) -> Self {
        PyCouplingMap {
            inner: sf_router::CouplingMap::all_to_all(n),
        }
    }

    /// Create from edge list.
    #[staticmethod]
    fn from_edges(n_qubits: usize, edges: Vec<(usize, usize)>) -> Self {
        PyCouplingMap {
            inner: sf_router::CouplingMap::from_edges(n_qubits, &edges),
        }
    }

    /// Predefined IBM Eagle topology.
    #[staticmethod]
    fn ibm_eagle() -> Self {
        PyCouplingMap {
            inner: sf_router::HardwareTopology::ibm_eagle(),
        }
    }

    /// Predefined IonQ Forte topology (all-to-all, 36 qubits).
    #[staticmethod]
    fn ionq_forte() -> Self {
        PyCouplingMap {
            inner: sf_router::HardwareTopology::ionq_forte(),
        }
    }

    fn n_qubits(&self) -> usize {
        self.inner.n_qubits()
    }

    fn n_edges(&self) -> usize {
        self.inner.n_edges()
    }

    fn is_connected(&self, a: usize, b: usize) -> bool {
        self.inner.is_connected(a, b)
    }

    fn distance(&self, a: usize, b: usize) -> usize {
        self.inner.distance(a, b)
    }

    /// Get all edges as a list of (qubit_a, qubit_b) pairs.
    fn edges(&self) -> Vec<(usize, usize)> {
        self.inner.edges()
    }

    /// Create a heavy-hex coupling map with n qubits.
    #[staticmethod]
    fn heavy_hex(n: usize) -> Self {
        PyCouplingMap {
            inner: sf_router::CouplingMap::heavy_hex(n),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "CouplingMap(n_qubits={}, n_edges={})",
            self.inner.n_qubits(),
            self.inner.n_edges(),
        )
    }
}

/// Python wrapper around the SABRE router.
#[pyclass(name = "Router")]
pub struct PyRouter {
    inner: sf_router::Router,
}

#[pymethods]
impl PyRouter {
    #[new]
    fn new(coupling: &PyCouplingMap) -> Self {
        PyRouter {
            inner: sf_router::Router::new(coupling.inner.clone()),
        }
    }

    /// Route a circuit for the hardware topology.
    fn route(&self, dag: &PyQuantumDAG) -> PyResult<PyQuantumDAG> {
        let (routed, _mapping) = self
            .inner
            .route(&dag.inner)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyQuantumDAG { inner: routed })
    }

    fn __repr__(&self) -> String {
        format!(
            "Router(topology=CouplingMap(n_qubits={}))",
            self.inner.topology.n_qubits(),
        )
    }
}

// ═══════════════════════════════════════════════════════════
// Pulse Bindings
// ═══════════════════════════════════════════════════════════

/// Python wrapper around pulse schedules.
#[pyclass(name = "PulseSchedule")]
pub struct PyPulseSchedule {
    inner: sf_pulse::PulseSchedule,
}

#[pymethods]
impl PyPulseSchedule {
    #[new]
    fn new(name: &str) -> Self {
        PyPulseSchedule {
            inner: sf_pulse::PulseSchedule::new(name),
        }
    }

    /// Play a Gaussian pulse on a drive channel.
    fn play_gaussian(&mut self, qubit: usize, duration: usize, sigma: f64, amp: f64) {
        self.inner.play(
            sf_pulse::waveforms::PulseEnvelope::gaussian(duration, sigma, amp),
            sf_pulse::ChannelId::drive(qubit),
            None,
        );
    }

    /// Play a DRAG pulse on a drive channel.
    fn play_drag(&mut self, qubit: usize, duration: usize, sigma: f64, amp: f64, beta: f64) {
        self.inner.play(
            sf_pulse::waveforms::PulseEnvelope::drag(duration, sigma, amp, beta),
            sf_pulse::ChannelId::drive(qubit),
            None,
        );
    }

    /// Play a square pulse.
    fn play_square(&mut self, qubit: usize, duration: usize, amp: f64) {
        self.inner.play(
            sf_pulse::waveforms::PulseEnvelope::square(duration, amp),
            sf_pulse::ChannelId::drive(qubit),
            None,
        );
    }

    /// Barrier all channels.
    fn barrier(&mut self) {
        self.inner.barrier();
    }

    fn duration(&self) -> usize {
        self.inner.duration()
    }

    fn n_instructions(&self) -> usize {
        self.inner.n_instructions()
    }

    fn channels(&self) -> Vec<String> {
        self.inner.channels()
    }

    fn __repr__(&self) -> String {
        format!(
            "PulseSchedule(name='{}', duration={}, instructions={})",
            self.inner.name,
            self.inner.duration(),
            self.inner.n_instructions(),
        )
    }
}

// ═══════════════════════════════════════════════════════════
// QEC Bindings
// ═══════════════════════════════════════════════════════════

/// Python wrapper around QEC codes.
#[pyclass(name = "QECCode")]
pub struct PyQECCode {
    code_type: String,
    n_data: usize,
    n_ancilla: usize,
    distance: usize,
}

#[pymethods]
impl PyQECCode {
    /// Create a repetition code.
    #[staticmethod]
    fn repetition(n: usize) -> Self {
        use sf_qec::codes::StabilizerCode;
        let code = sf_qec::RepetitionCode::new(n);
        PyQECCode {
            code_type: "repetition".to_string(),
            n_data: code.n_data(),
            n_ancilla: code.n_ancilla(),
            distance: code.distance(),
        }
    }

    /// Create a surface code.
    #[staticmethod]
    fn surface(distance: usize) -> Self {
        use sf_qec::codes::StabilizerCode;
        let code = sf_qec::SurfaceCode::new(distance);
        PyQECCode {
            code_type: "surface".to_string(),
            n_data: code.n_data(),
            n_ancilla: code.n_ancilla(),
            distance: code.distance(),
        }
    }

    /// Create a Steane [[7,1,3]] code.
    #[staticmethod]
    fn steane() -> Self {
        use sf_qec::codes::StabilizerCode;
        let code = sf_qec::SteaneCode::new();
        PyQECCode {
            code_type: "steane".to_string(),
            n_data: code.n_data(),
            n_ancilla: code.n_ancilla(),
            distance: code.distance(),
        }
    }

    fn code_type(&self) -> &str {
        &self.code_type
    }

    fn n_data(&self) -> usize {
        self.n_data
    }

    fn n_ancilla(&self) -> usize {
        self.n_ancilla
    }

    fn distance(&self) -> usize {
        self.distance
    }

    fn total_qubits(&self) -> usize {
        self.n_data + self.n_ancilla
    }

    fn __repr__(&self) -> String {
        format!(
            "QECCode(type='{}', n_data={}, n_ancilla={}, distance={})",
            self.code_type, self.n_data, self.n_ancilla, self.distance,
        )
    }
}

// ═══════════════════════════════════════════════════════════
// QEC Decoder Bindings
// ═══════════════════════════════════════════════════════════

fn correction_to_py(correction: sf_qec::decoders::Correction) -> Vec<(usize, String)> {
    correction
        .corrections
        .into_iter()
        .map(|(q, t)| {
            let type_str = match t {
                sf_qec::decoders::CorrectionType::X => "X",
                sf_qec::decoders::CorrectionType::Y => "Y",
                sf_qec::decoders::CorrectionType::Z => "Z",
            };
            (q, type_str.to_string())
        })
        .collect()
}

/// Decode a 2-D uint8 syndrome array into a dense (shots, n_data) uint8
/// correction matrix. Returns the shot indices the native decoder could not
/// handle so the Python wrapper can fall back for only those shots.
fn decode_batch_dense_from_native_impl<'py>(
    py: Python<'py>,
    native: &sf_qec::native::NativeDecoder,
    syndromes: numpy::PyReadonlyArray2<'py, u8>,
    erasures: &[usize],
) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>)> {
    let view = syndromes.as_array();
    let (shots, cols) = view.dim();
    let n_data = native.n_data();
    let mut dense = vec![0u8; shots * n_data];
    let mut failed = Vec::new();
    let owned;
    let flat: &[u8] = match view.as_slice() {
        Some(slice) => slice,
        None => {
            owned = view.iter().copied().collect::<Vec<u8>>();
            &owned
        }
    };
    let erasure_opt = if erasures.is_empty() {
        None
    } else {
        Some(erasures)
    };
    native
        .decode_batch_dense_into(flat, shots, cols, erasure_opt, &mut dense, &mut failed)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("dense batch shape mismatch"))?;
    let arr = numpy::PyArray1::from_vec(py, dense).reshape([shots, n_data])?;
    Ok((arr, failed))
}

/// Decode a 2-D uint8 syndrome array into a dense (shots, n_data) uint8
/// correction matrix. Returns the shot indices the native decoder could not
/// handle so the Python wrapper can fall back for only those shots.
fn decode_batch_dense_from_native<'py>(
    py: Python<'py>,
    native: &sf_qec::native::NativeDecoder,
    syndromes: numpy::PyReadonlyArray2<'py, u8>,
) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>)> {
    decode_batch_dense_from_native_impl(py, native, syndromes, &[])
}

/// Dense batch decoding with a fixed known-location erasure set.
fn decode_batch_dense_from_native_with_erasures<'py>(
    py: Python<'py>,
    native: &sf_qec::native::NativeDecoder,
    syndromes: numpy::PyReadonlyArray2<'py, u8>,
    erasures: Vec<usize>,
) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>)> {
    decode_batch_dense_from_native_impl(py, native, syndromes, &erasures)
}

/// Dense batch decoding with per-shot varying erasure masks. Each mask is
/// validated against `n_data` and deduplicated; returns
/// ``(corrections, failed_shots, unique_erasure_count)``.
fn decode_batch_dense_from_native_with_per_shot_erasures<'py>(
    py: Python<'py>,
    native: &sf_qec::native::NativeDecoder,
    syndromes: numpy::PyReadonlyArray2<'py, u8>,
    erasures: Vec<Vec<i64>>,
) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>, usize)> {
    let n_data = native.n_data();
    let mut masks: Vec<Vec<usize>> = Vec::with_capacity(erasures.len());
    let mut total_erasures = 0usize;
    for mask in erasures {
        let mut normalized = Vec::with_capacity(mask.len());
        for q in mask {
            if q < 0 || (q as usize) >= n_data {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "erasure index {q} out of range for n_data={n_data}"
                )));
            }
            normalized.push(q as usize);
        }
        normalized.sort_unstable();
        normalized.dedup();
        total_erasures += normalized.len();
        masks.push(normalized);
    }
    let view = syndromes.as_array();
    let (shots, cols) = view.dim();
    let mut dense = vec![0u8; shots * n_data];
    let mut failed = Vec::new();
    let owned;
    let flat: &[u8] = match view.as_slice() {
        Some(slice) => slice,
        None => {
            owned = view.iter().copied().collect::<Vec<u8>>();
            &owned
        }
    };
    native
        .decode_batch_dense_per_shot_erasures_into(
            flat,
            shots,
            cols,
            &masks,
            &mut dense,
            &mut failed,
        )
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("dense batch shape mismatch"))?;
    let arr = numpy::PyArray1::from_vec(py, dense).reshape([shots, n_data])?;
    Ok((arr, failed, total_erasures))
}

#[pyclass(name = "MWPMDecoder")]
pub struct PyMWPMDecoder {
    inner: sf_qec::decoders::MWPMDecoder,
    native: sf_qec::native::NativeDecoder,
}

#[pymethods]
impl PyMWPMDecoder {
    #[new]
    #[pyo3(signature = (n_data, syndrome_qubit_map, weights=None))]
    fn new(
        n_data: usize,
        syndrome_qubit_map: Vec<Vec<usize>>,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let native = match weights {
            Some(ws) => sf_qec::native::NativeDecoder::new_weighted(
                n_data,
                syndrome_qubit_map.clone(),
                sf_qec::native::NativeMode::Mwpm,
                &ws,
            )
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "weights must have length n_data and contain finite non-negative values",
                )
            })?,
            None => sf_qec::native::NativeDecoder::new(
                n_data,
                syndrome_qubit_map.clone(),
                sf_qec::native::NativeMode::Mwpm,
            ),
        };
        Ok(PyMWPMDecoder {
            inner: sf_qec::decoders::MWPMDecoder::new(n_data, syndrome_qubit_map),
            native,
        })
    }

    #[staticmethod]
    fn for_repetition(n: usize) -> Self {
        PyMWPMDecoder {
            inner: sf_qec::decoders::MWPMDecoder::for_repetition(n),
            native: sf_qec::native::NativeDecoder::for_repetition(
                n,
                sf_qec::native::NativeMode::Mwpm,
            ),
        }
    }

    fn decode(&self, syndrome: Vec<u8>) -> Vec<(usize, String)> {
        let correction = sf_qec::decoders::Decoder::decode(&self.inner, &syndrome);
        correction
            .corrections
            .into_iter()
            .map(|(q, t)| {
                let type_str = match t {
                    sf_qec::decoders::CorrectionType::X => "X",
                    sf_qec::decoders::CorrectionType::Y => "Y",
                    sf_qec::decoders::CorrectionType::Z => "Z",
                };
                (q, type_str.to_string())
            })
            .collect()
    }

    /// General-graph native decoder; ``None`` when the map is unsupported.
    fn decode_native(&self, syndrome: Vec<u8>) -> Option<Vec<(usize, String)>> {
        self.native.decode(&syndrome).map(correction_to_py)
    }

    /// Fast single-shot decode from a 1-D uint8 array returning qubit indices.
    fn decode_native_qubits_u8(&self, syndrome: numpy::PyReadonlyArray1<u8>) -> Option<Vec<usize>> {
        let view = syndrome.as_array();
        match view.as_slice() {
            Some(slice) => self.native.decode_qubits(slice),
            None => {
                let owned: Vec<u8> = view.iter().copied().collect();
                self.native.decode_qubits(&owned)
            }
        }
    }

    /// Fast single-shot decode with erasures from a 1-D uint8 array.
    fn decode_native_qubits_with_erasures_u8(
        &self,
        syndrome: numpy::PyReadonlyArray1<u8>,
        erasures: Vec<usize>,
    ) -> Option<Vec<usize>> {
        let view = syndrome.as_array();
        match view.as_slice() {
            Some(slice) => self.native.decode_qubits_with_erasures(slice, &erasures),
            None => {
                let owned: Vec<u8> = view.iter().copied().collect();
                self.native.decode_qubits_with_erasures(&owned, &erasures)
            }
        }
    }

    /// Batch version of ``decode_native``; one ``None`` entry per failed shot.
    fn decode_batch_native(&self, syndromes: Vec<Vec<u8>>) -> Vec<Option<Vec<(usize, String)>>> {
        syndromes
            .iter()
            .map(|s| self.native.decode(s).map(correction_to_py))
            .collect()
    }

    /// Dense batch decoding from a 2-D uint8 array; returns
    /// ``(corrections, failed_shots)`` where corrections is (shots, n_data) uint8.
    fn decode_batch_dense_native<'py>(
        &self,
        py: Python<'py>,
        syndromes: numpy::PyReadonlyArray2<'py, u8>,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>)> {
        decode_batch_dense_from_native(py, &self.native, syndromes)
    }

    /// Dense batch decoding with a fixed erasure set from a 2-D uint8 array.
    fn decode_batch_dense_native_with_erasures<'py>(
        &self,
        py: Python<'py>,
        syndromes: numpy::PyReadonlyArray2<'py, u8>,
        erasures: Vec<usize>,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>)> {
        decode_batch_dense_from_native_with_erasures(py, &self.native, syndromes, erasures)
    }

    /// Dense batch decoding with per-shot varying erasure masks from a 2-D
    /// uint8 array; returns ``(corrections, failed_shots, unique_erasure_count)``.
    fn decode_batch_dense_native_with_per_shot_erasures<'py>(
        &self,
        py: Python<'py>,
        syndromes: numpy::PyReadonlyArray2<'py, u8>,
        erasures: Vec<Vec<i64>>,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>, usize)> {
        decode_batch_dense_from_native_with_per_shot_erasures(py, &self.native, syndromes, erasures)
    }

    /// General-graph native decoder with known-location erasures.
    fn decode_native_with_erasures(
        &self,
        syndrome: Vec<u8>,
        erasures: Vec<usize>,
    ) -> Option<Vec<(usize, String)>> {
        self.native
            .decode_with_erasures(&syndrome, &erasures)
            .map(correction_to_py)
    }

    /// Batch version of ``decode_native_with_erasures``.
    fn decode_batch_native_with_erasures(
        &self,
        syndromes: Vec<Vec<u8>>,
        erasures: Vec<Vec<usize>>,
    ) -> Vec<Option<Vec<(usize, String)>>> {
        self.native
            .decode_batch_with_erasures(&syndromes, &erasures)
            .into_iter()
            .map(|c| c.map(correction_to_py))
            .collect()
    }

    /// Whether per-qubit edge weights were supplied at construction.
    fn has_weights(&self) -> bool {
        self.native.has_weights()
    }
}

#[pyclass(name = "UnionFindDecoder")]
pub struct PyUnionFindDecoder {
    inner: sf_qec::decoders::UnionFindDecoder,
    native: sf_qec::native::NativeDecoder,
}

#[pymethods]
impl PyUnionFindDecoder {
    #[new]
    #[pyo3(signature = (n_data, syndrome_qubit_map, weights=None))]
    fn new(
        n_data: usize,
        syndrome_qubit_map: Vec<Vec<usize>>,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let native = match weights {
            Some(ws) => sf_qec::native::NativeDecoder::new_weighted(
                n_data,
                syndrome_qubit_map.clone(),
                sf_qec::native::NativeMode::UnionFind,
                &ws,
            )
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "weights must have length n_data and contain finite non-negative values",
                )
            })?,
            None => sf_qec::native::NativeDecoder::new(
                n_data,
                syndrome_qubit_map.clone(),
                sf_qec::native::NativeMode::UnionFind,
            ),
        };
        Ok(PyUnionFindDecoder {
            inner: sf_qec::decoders::UnionFindDecoder::new(n_data, syndrome_qubit_map),
            native,
        })
    }

    #[staticmethod]
    fn for_repetition(n: usize) -> Self {
        PyUnionFindDecoder {
            inner: sf_qec::decoders::UnionFindDecoder::for_repetition(n),
            native: sf_qec::native::NativeDecoder::for_repetition(
                n,
                sf_qec::native::NativeMode::UnionFind,
            ),
        }
    }

    fn decode(&self, syndrome: Vec<u8>) -> Vec<(usize, String)> {
        let correction = sf_qec::decoders::Decoder::decode(&self.inner, &syndrome);
        correction
            .corrections
            .into_iter()
            .map(|(q, t)| {
                let type_str = match t {
                    sf_qec::decoders::CorrectionType::X => "X",
                    sf_qec::decoders::CorrectionType::Y => "Y",
                    sf_qec::decoders::CorrectionType::Z => "Z",
                };
                (q, type_str.to_string())
            })
            .collect()
    }

    /// General-graph native decoder; ``None`` when the map is unsupported.
    fn decode_native(&self, syndrome: Vec<u8>) -> Option<Vec<(usize, String)>> {
        self.native.decode(&syndrome).map(correction_to_py)
    }

    /// Fast single-shot decode from a 1-D uint8 array returning qubit indices.
    fn decode_native_qubits_u8(&self, syndrome: numpy::PyReadonlyArray1<u8>) -> Option<Vec<usize>> {
        let view = syndrome.as_array();
        match view.as_slice() {
            Some(slice) => self.native.decode_qubits(slice),
            None => {
                let owned: Vec<u8> = view.iter().copied().collect();
                self.native.decode_qubits(&owned)
            }
        }
    }

    /// Fast single-shot decode with erasures from a 1-D uint8 array.
    fn decode_native_qubits_with_erasures_u8(
        &self,
        syndrome: numpy::PyReadonlyArray1<u8>,
        erasures: Vec<usize>,
    ) -> Option<Vec<usize>> {
        let view = syndrome.as_array();
        match view.as_slice() {
            Some(slice) => self.native.decode_qubits_with_erasures(slice, &erasures),
            None => {
                let owned: Vec<u8> = view.iter().copied().collect();
                self.native.decode_qubits_with_erasures(&owned, &erasures)
            }
        }
    }

    /// Batch version of ``decode_native``; one ``None`` entry per failed shot.
    fn decode_batch_native(&self, syndromes: Vec<Vec<u8>>) -> Vec<Option<Vec<(usize, String)>>> {
        syndromes
            .iter()
            .map(|s| self.native.decode(s).map(correction_to_py))
            .collect()
    }

    /// Dense batch decoding from a 2-D uint8 array; returns
    /// ``(corrections, failed_shots)`` where corrections is (shots, n_data) uint8.
    fn decode_batch_dense_native<'py>(
        &self,
        py: Python<'py>,
        syndromes: numpy::PyReadonlyArray2<'py, u8>,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>)> {
        decode_batch_dense_from_native(py, &self.native, syndromes)
    }

    /// Dense batch decoding with a fixed erasure set from a 2-D uint8 array.
    fn decode_batch_dense_native_with_erasures<'py>(
        &self,
        py: Python<'py>,
        syndromes: numpy::PyReadonlyArray2<'py, u8>,
        erasures: Vec<usize>,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>)> {
        decode_batch_dense_from_native_with_erasures(py, &self.native, syndromes, erasures)
    }

    /// Dense batch decoding with per-shot varying erasure masks from a 2-D
    /// uint8 array; returns ``(corrections, failed_shots, unique_erasure_count)``.
    fn decode_batch_dense_native_with_per_shot_erasures<'py>(
        &self,
        py: Python<'py>,
        syndromes: numpy::PyReadonlyArray2<'py, u8>,
        erasures: Vec<Vec<i64>>,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>, usize)> {
        decode_batch_dense_from_native_with_per_shot_erasures(py, &self.native, syndromes, erasures)
    }

    /// General-graph native decoder with known-location erasures.
    fn decode_native_with_erasures(
        &self,
        syndrome: Vec<u8>,
        erasures: Vec<usize>,
    ) -> Option<Vec<(usize, String)>> {
        self.native
            .decode_with_erasures(&syndrome, &erasures)
            .map(correction_to_py)
    }

    /// Batch version of ``decode_native_with_erasures``.
    fn decode_batch_native_with_erasures(
        &self,
        syndromes: Vec<Vec<u8>>,
        erasures: Vec<Vec<usize>>,
    ) -> Vec<Option<Vec<(usize, String)>>> {
        self.native
            .decode_batch_with_erasures(&syndromes, &erasures)
            .into_iter()
            .map(|c| c.map(correction_to_py))
            .collect()
    }

    /// Whether per-qubit edge weights were supplied at construction.
    fn has_weights(&self) -> bool {
        self.native.has_weights()
    }
}

// ═══════════════════════════════════════════════════════════
// Detector Graph (Circuit-Level DEM) Decoder Binding
// ═══════════════════════════════════════════════════════════

#[pyclass(name = "DetectorGraphDecoder")]
pub struct PyDetectorGraphDecoder {
    inner: sf_qec::detector_graph::DetectorGraphDecoder,
}

#[pymethods]
impl PyDetectorGraphDecoder {
    #[new]
    fn new(
        n_detectors: usize,
        n_observables: usize,
        edge_u: Vec<usize>,
        edge_v: Vec<usize>,
        edge_weights: Vec<f64>,
        edge_observables: Vec<u64>,
    ) -> PyResult<Self> {
        let inner = sf_qec::detector_graph::DetectorGraphDecoder::new(
            n_detectors,
            n_observables,
            &edge_u,
            &edge_v,
            &edge_weights,
            &edge_observables,
        )
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "invalid detector graph: check array lengths, endpoints (0 <= u < n_detectors, u < v <= n_detectors), finite non-negative weights and observable masks",
            )
        })?;
        Ok(PyDetectorGraphDecoder { inner })
    }

    /// Fast native parser for an (unflattened) Stim DEM text dump.
    /// Returns ``(decoder, error_instructions, components,
    /// zero_detector_components, merged_groups, edges)`` or ``None`` when the
    /// caller should use the exact legacy Python validation path.
    #[staticmethod]
    fn from_dem_text(
        n_detectors: usize,
        n_observables: usize,
        text: &str,
    ) -> Option<(Self, usize, usize, usize, usize, usize)> {
        let (inner, stats) = sf_qec::detector_graph::DetectorGraphDecoder::from_dem_text(
            n_detectors,
            n_observables,
            text,
        )?;
        Some((
            PyDetectorGraphDecoder { inner },
            stats.error_instructions,
            stats.components,
            stats.zero_detector_components,
            stats.merged_groups,
            stats.edges,
        ))
    }

    #[getter]
    fn n_detectors(&self) -> usize {
        self.inner.n_detectors()
    }

    #[getter]
    fn n_observables(&self) -> usize {
        self.inner.n_observables()
    }

    #[getter]
    fn n_edges(&self) -> usize {
        self.inner.n_edges()
    }

    /// Decode one detector syndrome into a predicted observable bit mask.
    fn decode(&self, syndrome: Vec<u8>) -> Option<u64> {
        self.inner.decode(&syndrome)
    }

    /// Decode one detector syndrome and return ``(mask, weight)`` where
    /// ``weight`` is the minimum-weight matching cost in the original edge
    /// cost units (same semantics as PyMatching ``decode(..., return_weight=True)``).
    fn decode_with_weight(&self, syndrome: Vec<u8>) -> Option<(u64, f64)> {
        self.inner.decode_with_weight(&syndrome)
    }

    /// Decode a list of detector syndromes; one ``None`` entry per failed shot.
    fn decode_batch(&self, syndromes: Vec<Vec<u8>>) -> Vec<Option<u64>> {
        self.inner.decode_batch(&syndromes)
    }

    /// Dense batch decoding from a 2-D uint8 detector array of shape
    /// ``(shots, n_detectors)``. Returns ``(observables, failed_shots)`` where
    /// observables is a ``(shots, n_observables)`` uint8 array.
    fn decode_batch_dense_observables<'py>(
        &self,
        py: Python<'py>,
        detectors: numpy::PyReadonlyArray2<'py, u8>,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Vec<usize>)> {
        let view = detectors.as_array();
        let (shots, cols) = view.dim();
        let n_det = self.inner.n_detectors();
        let n_obs = self.inner.n_observables();
        if cols != n_det {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "detector array has {cols} columns, expected {n_det}"
            )));
        }
        let owned;
        let flat: &[u8] = match view.as_slice() {
            Some(slice) => slice,
            None => {
                owned = view.iter().copied().collect::<Vec<u8>>();
                &owned
            }
        };
        let mut out = vec![0u8; shots * n_obs];
        let mut failed = Vec::new();
        self.inner
            .decode_flat_batch_dense_into(flat, shots, &mut out, &mut failed)
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("detector array shape mismatch")
            })?;
        let arr = numpy::PyArray1::from_vec(py, out).reshape([shots, n_obs])?;
        Ok((arr, failed))
    }
}

// ═══════════════════════════════════════════════════════════
// Stabilizer Tableau Bindings
// ═══════════════════════════════════════════════════════════

/// Python wrapper around the Rust StabilizerTableau (Aaronson-Gottesman 2004).
/// Fast Clifford simulation — O(n) per gate, O(n³) sampling.
#[pyclass(name = "StabilizerTableau")]
pub struct PyStabilizerTableau {
    inner: sf_ir::stabilizer::StabilizerTableau,
}

#[pymethods]
impl PyStabilizerTableau {
    #[new]
    fn new(n: usize) -> PyResult<Self> {
        Ok(PyStabilizerTableau {
            inner: sf_ir::stabilizer::StabilizerTableau::new(n),
        })
    }

    /// Number of qubits.
    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }

    /// Apply a Clifford gate by name (H, S, SDG, X, Y, Z, CX, CNOT, CZ, CY, SWAP).
    fn apply_gate(&mut self, name: &str, qubits: Vec<usize>) -> PyResult<()> {
        self.inner
            .apply_gate(name, &qubits)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))
    }

    /// Sample `shots` bitstrings from the stabilizer state.
    #[pyo3(signature = (shots, seed=None))]
    fn sample(&self, shots: usize, seed: Option<u64>) -> std::collections::HashMap<String, usize> {
        self.inner.sample(shots, seed)
    }

    /// Export tableau data as numpy arrays: (x, z, r) where x/z are (2n, n) uint8.
    fn to_numpy<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, numpy::PyArray2<u8>>,
        Bound<'py, numpy::PyArray2<u8>>,
        Bound<'py, numpy::PyArray1<u8>>,
    )> {
        let (x_flat, z_flat, r_flat) = self.inner.to_raw();
        let n = self.inner.n;
        let x_arr = numpy::PyArray1::from_vec(py, x_flat).reshape([2 * n, n])?;
        let z_arr = numpy::PyArray1::from_vec(py, z_flat).reshape([2 * n, n])?;
        let r_arr = numpy::PyArray1::from_vec(py, r_flat);
        Ok((x_arr, z_arr, r_arr))
    }

    /// Compute <psi|P|psi> for a Pauli string encoded as (px, pz) uint8 vectors.
    fn pauli_expval(&self, px: Vec<u8>, pz: Vec<u8>) -> f64 {
        self.inner.pauli_expval(&px, &pz)
    }

    /// Build a tableau by evolving from a gate list: [(name, [qubits]), ...].
    #[staticmethod]
    fn from_gate_list(n: usize, gates: Vec<(String, Vec<usize>)>) -> PyResult<Self> {
        let inner = sf_ir::stabilizer::StabilizerTableau::from_gate_list(n, &gates)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;
        Ok(PyStabilizerTableau { inner })
    }

    fn __repr__(&self) -> String {
        format!("StabilizerTableau(n={})", self.inner.n)
    }
}

/// Apply Pauli twirling to a list of (gate_name, qubits) tuples.
/// Only wraps CX/CNOT/CZ gates in random Pauli sandwiches.
/// Returns a new gate list — does not mutate the input.
#[pyfunction]
fn pauli_twirl(gates: Vec<(String, Vec<usize>)>, seed: u64) -> Vec<(String, Vec<usize>)> {
    sf_ir::stabilizer::pauli_twirl_gate_list(&gates, seed)
}

/// Apply Pauli twirling directly to an SF Circuit, extracting gate data in Rust.
/// Avoids Python-side tuple allocation by accessing GateRecord attributes via PyO3.
/// Returns a list of (name, qubits, params) ready for Circuit construction.
#[pyfunction]
fn pauli_twirl_circuit(
    _py: pyo3::Python<'_>,
    circuit: &pyo3::Bound<'_, pyo3::PyAny>,
    seed: u64,
) -> PyResult<Vec<(String, Vec<usize>, Vec<f64>)>> {
    // Get circuit._gates (list of GateRecord)
    let gates = circuit.getattr("_gates")?;
    let gate_list: &pyo3::Bound<'_, pyo3::types::PyList> = gates.cast()?;
    let n_gates = gate_list.len();

    // Fast extraction: batch-extract all fields into Rust Vecs
    let mut records: Vec<(String, Vec<usize>, Vec<f64>)> = Vec::with_capacity(n_gates);
    for gate in gate_list.iter() {
        // Extract name (as_str or via __str__)
        let name_attr = gate.getattr("name")?;
        let name: String = if let Ok(s) = name_attr.extract::<String>() {
            s.to_uppercase()
        } else {
            name_attr.str()?.to_string().to_uppercase()
        };

        // Extract qubits list
        let qubits_attr = gate.getattr("qubits")?;
        let qubits_list: &pyo3::Bound<'_, pyo3::types::PyList> = qubits_attr.cast()?;
        let qubits: Vec<usize> = qubits_list
            .iter()
            .map(|q| q.extract::<usize>().unwrap_or(0))
            .collect();

        // Extract params (optional, may be empty list)
        let params_attr = gate.getattr("params")?;
        let params_list: &pyo3::Bound<'_, pyo3::types::PyList> = params_attr.cast()?;
        let params: Vec<f64> = params_list
            .iter()
            .map(|p| p.extract::<f64>().unwrap_or(0.0))
            .collect();

        records.push((name, qubits, params));
    }

    // Apply Pauli twirling
    Ok(sf_ir::stabilizer::pauli_twirl_gate_records(&records, seed))
}

// ═══════════════════════════════════════════════════════════
// GateSequence Bindings (lightweight flat gate list)
// ═══════════════════════════════════════════════════════════

/// Python wrapper around the Rust GateSequence — a lightweight flat array
/// gate store with zero per-gate Python heap overhead.  For memory
/// benchmarks this matters: Rust Vecs are invisible to Python tracemalloc.
#[pyclass(name = "GateSequence")]
pub struct PyGateSequence {
    pub inner: GateSequence,
}

#[pymethods]
impl PyGateSequence {
    #[new]
    fn new(n_qubits: usize, n_cbits: usize) -> Self {
        PyGateSequence {
            inner: GateSequence::new(n_qubits, n_cbits),
        }
    }

    /// Pre-allocate for expected gate count (avoids Vec reallocations).
    #[staticmethod]
    fn with_capacity(n_qubits: usize, n_cbits: usize, expected_gates: usize) -> Self {
        PyGateSequence {
            inner: GateSequence::with_capacity(n_qubits, n_cbits, expected_gates),
        }
    }

    /// Build a Quantum Volume circuit entirely in Rust — zero per-gate FFI.
    ///
    /// Python passes numpy arrays for permutations (u64) and angles (f64).
    /// A single Rust call replaces 25,000 `add_gate()` crossings for QV100.
    #[staticmethod]
    fn from_qv_circuit(
        n_qubits: usize,
        n_cbits: usize,
        depth: usize,
        perms: Vec<u64>,
        angles: Vec<f64>,
    ) -> Self {
        PyGateSequence {
            inner: GateSequence::from_qv_batch(n_qubits, n_cbits, depth, &perms, &angles),
        }
    }

    /// Add a single gate.  Gate name is case-insensitive (uppercased).
    fn add_gate(&mut self, name: &str, qubits: Vec<usize>, params: Vec<f64>) {
        self.inner.push(&name.to_uppercase(), &qubits, &params);
    }

    /// Add an opaque unitary matrix gate.
    /// The matrix is stored in Rust without decomposition and emitted as
    /// OpType::Unitary when converting to a QuantumDAG via to_dag().
    fn add_unitary(
        &mut self,
        qubits: Vec<usize>,
        matrix: numpy::PyReadonlyArray2<num_complex::Complex64>,
    ) -> PyResult<()> {
        let shape = matrix.shape();
        let rows = shape[0];
        let cols = shape[1];
        if rows != cols || !rows.is_power_of_two() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unitary matrix must be square with power-of-2 dimension, got {}x{}",
                rows, cols
            )));
        }
        let slice = matrix.as_slice()?;
        let dm = nalgebra::DMatrix::from_row_slice(rows, cols, slice);
        self.inner.add_unitary(&qubits, dm);
        Ok(())
    }

    /// Batch-extend from a list of (name, qubits, params) tuples.
    /// Each tuple: (str, list[int], list[float]).
    fn extend(&mut self, records: Vec<(String, Vec<usize>, Vec<f64>)>) {
        self.inner.extend(&records);
    }

    /// Number of gates.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Number of gates (alias).
    fn gate_count(&self) -> usize {
        self.inner.gate_count()
    }

    /// Number of qubits.
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits
    }

    /// Number of classical bits.
    fn n_cbits(&self) -> usize {
        self.inner.n_cbits
    }

    /// Export as Python-compatible list of (name, qubits, params) tuples.
    fn to_gate_records(&self) -> Vec<(String, Vec<usize>, Vec<f64>)> {
        self.inner.to_gate_records()
    }

    /// Convert to a QuantumDAG for compilation.
    fn to_dag(&self) -> PyQuantumDAG {
        PyQuantumDAG {
            inner: self.inner.to_dag(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "GateSequence(n_qubits={}, n_gates={})",
            self.inner.n_qubits,
            self.inner.len(),
        )
    }

    /// Pauli-twirl this gate sequence (all in Rust, zero Python heap).
    /// Returns a new GateSequence with Pauli sandwiches around CX/CZ gates.
    fn pauli_twirl(&self, seed: u64) -> Self {
        // Pauli names: 0=I, 1=X, 2=Z, 3=Y
        let pauli = ["I", "X", "Z", "Y"];

        // 14 valid CNOT Pauli pairs: (p1_before, p2_before, p1_after, p2_after)
        let cnot_pairs: [(usize, usize, usize, usize); 14] = [
            (0, 0, 0, 0),
            (0, 1, 0, 1),
            (0, 2, 2, 2),
            (0, 3, 2, 3),
            (1, 0, 1, 1),
            (1, 1, 1, 0),
            (1, 3, 3, 2),
            (2, 0, 2, 0),
            (2, 1, 2, 1),
            (2, 2, 0, 2),
            (2, 3, 0, 3),
            (3, 0, 3, 1),
            (3, 1, 3, 0),
            (3, 2, 1, 3),
        ];
        // 14 valid CZ Pauli pairs
        let cz_pairs: [(usize, usize, usize, usize); 14] = [
            (0, 0, 0, 0),
            (0, 1, 2, 1),
            (0, 2, 0, 2),
            (0, 3, 2, 3),
            (1, 0, 1, 2),
            (1, 1, 3, 3),
            (1, 2, 1, 0),
            (2, 0, 2, 0),
            (2, 1, 0, 1),
            (2, 2, 2, 2),
            (2, 3, 0, 3),
            (3, 0, 3, 2),
            (3, 2, 3, 0),
            (3, 3, 1, 1),
        ];

        let n = self.inner.len();
        let mut out = GateSequence::with_capacity(self.inner.n_qubits, self.inner.n_cbits, n * 3);

        // Simple xorshift64 RNG (fast, deterministic from seed)
        let mut state: u64 = seed ^ 0x5DEECE66D;
        if state == 0 {
            state = 1;
        }
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for (name, qubits, params) in self.inner.iter() {
            if qubits.len() == 2 && (name == "CX" || name == "CNOT" || name == "CZ") {
                let q0 = qubits[0];
                let q1 = qubits[1];
                let pairs = if name == "CZ" { &cz_pairs } else { &cnot_pairs };
                let idx = (next_u64() % 14) as usize;
                let (p1b, p2b, p1a, p2a) = pairs[idx];

                if p1b != 0 {
                    out.push(pauli[p1b], &[q0], &[]);
                }
                if p2b != 0 {
                    out.push(pauli[p2b], &[q1], &[]);
                }

                out.push(name, qubits, params);

                if p1a != 0 {
                    out.push(pauli[p1a], &[q0], &[]);
                }
                if p2a != 0 {
                    out.push(pauli[p2a], &[q1], &[]);
                }
            } else {
                out.push(name, qubits, params);
            }
        }

        PyGateSequence { inner: out }
    }
}

/// Reverse the bit order of an integer with n_bits bits.
/// Used for MSB↔LSB endianness conversion.
fn reverse_bits(val: usize, n_bits: usize) -> usize {
    let mut result = 0usize;
    let mut v = val;
    for _ in 0..n_bits {
        result = (result << 1) | (v & 1);
        v >>= 1;
    }
    result
}

// ═══════════════════════════════════════════════════════════
// Standalone Pauli expval on existing statevector
// ═══════════════════════════════════════════════════════════

/// Compute weighted Pauli expectation value on an existing statevector.
///
/// Takes a little-endian statevector and a list of (paulis_u8, coef_re, coef_im)
/// terms, and returns the real part of sum_k coef_k * <sv|P_k|sv>.
///
/// Pauli encoding per qubit: 0=I, 1=X, 2=Y, 3=Z.
/// The qubit ordering in each Pauli list is q0-first (paulis[q] = qubit q,
/// and qubit q lives at bit position q of the statevector index).
#[pyfunction]
fn hamiltonian_expval(
    sv: numpy::PyReadonlyArray1<num_complex::Complex64>,
    terms: Vec<(Vec<u8>, f64, f64)>,
) -> PyResult<f64> {
    // Borrow the statevector instead of copying it: at 4^n entries a copy is the
    // dominant cost of the call. A non C-contiguous view (``sv[::2]``,
    // ``sv[::-1]``) has no contiguous slice to borrow, so this has to return a
    // Python error. It must not be unwrapped -- a panic crosses the FFI boundary
    // as ``pyo3_runtime.PanicException``, which derives from ``BaseException``
    // and so escapes ``except Exception`` in caller code entirely. Every other
    // numpy entry point in this file propagates the same way.
    let sv = sv.as_slice()?;
    let dim = sv.len();
    if dim == 0 || !dim.is_power_of_two() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "statevector length {dim} is not a power of two"
        )));
    }
    let n_qubits = dim.trailing_zeros();
    // The term loop below indexes ``sv[target_idx]`` with ``target_idx`` built
    // from ``1 << bit_pos``. A term longer than the state, or a code outside
    // {0,1,2,3}, therefore indexes past the end (or shifts out of range) and
    // panics -- the exact failure the ``as_slice()?`` above is meant to avoid.
    // Validate once, up front, so bad input raises instead of aborting.
    for (paulis, _, _) in &terms {
        for (q, &pauli_op) in paulis.iter().enumerate() {
            if pauli_op > 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "invalid Pauli code {pauli_op} at position {q}; expected 0 (I), 1 (X), \
                     2 (Y) or 3 (Z)"
                )));
            }
            if pauli_op != 0 && q as u32 >= n_qubits {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Pauli term acts on qubit {q} but the statevector has only {n_qubits} qubits"
                )));
            }
        }
    }
    let mut total = num_complex::Complex64::new(0.0, 0.0);

    for (paulis, coef_re, coef_im) in &terms {
        let coef = num_complex::Complex64::new(*coef_re, *coef_im);
        let mut expval = num_complex::Complex64::new(0.0, 0.0);

        for i in 0..dim {
            let mut phase = num_complex::Complex64::new(1.0, 0.0);
            let mut target_idx = i;

            for (q, &pauli_op) in paulis.iter().enumerate() {
                let bit_pos = q;
                match pauli_op {
                    1 => {
                        // X
                        target_idx ^= 1 << bit_pos;
                    }
                    2 => {
                        // Y
                        target_idx ^= 1 << bit_pos;
                        if (i >> bit_pos) & 1 == 0 {
                            phase *= num_complex::Complex64::new(0.0, -1.0);
                        } else {
                            phase *= num_complex::Complex64::new(0.0, 1.0);
                        }
                    }
                    3 if (i >> bit_pos) & 1 == 1 => {
                        // Z
                        phase *= -1.0;
                    }
                    3 => {}
                    _ => {} // I
                }
            }
            expval += sv[i].conj() * phase * sv[target_idx];
        }
        total += coef * expval;
    }
    Ok(total.re)
}

// ═══════════════════════════════════════════════════════════
// Module Registration
// ═══════════════════════════════════════════════════════════

/// The Python module exposed to Python.
#[pymodule]
fn _sf_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // IR
    m.add_class::<PyQuantumDAG>()?;
    m.add_class::<PyGateSequence>()?;
    m.add_class::<PyMPSState>()?;
    m.add_class::<PyState>()?;
    m.add_class::<prepared::PyPreparedCircuit>()?;
    m.add_class::<prepared::PyDiagonalObservable>()?;
    m.add_class::<cat::PyCatCircuit>()?;

    // Stabilizer (Clifford simulation + Pauli twirl)
    m.add_class::<PyStabilizerTableau>()?;
    m.add_function(wrap_pyfunction!(pauli_twirl, m)?)?;
    m.add_function(wrap_pyfunction!(pauli_twirl_circuit, m)?)?;
    // Compiler
    m.add_class::<PyCompiler>()?;

    // Router
    m.add_class::<PyCouplingMap>()?;
    m.add_class::<PyRouter>()?;

    // Pulse
    m.add_class::<PyPulseSchedule>()?;

    // QEC
    m.add_class::<PyQECCode>()?;
    m.add_class::<PyMWPMDecoder>()?;
    m.add_class::<PyUnionFindDecoder>()?;
    m.add_class::<PyDetectorGraphDecoder>()?;

    // GPU availability check and diagnostics
    m.add_function(wrap_pyfunction!(gpu_available, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_diagnose, m)?)?;

    // Standalone compute on existing statevectors
    m.add_function(wrap_pyfunction!(hamiltonian_expval, m)?)?;

    // Process memory introspection (memory-efficiency instrumentation)
    m.add_function(wrap_pyfunction!(rss_bytes, m)?)?;

    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

/// Module-level GPU availability check.
#[pyfunction]
fn gpu_available() -> bool {
    QuantumDAG::gpu_available()
}

/// Diagnostic: returns why GPU init failed (or "ok").
#[pyfunction]
fn gpu_diagnose() -> String {
    #[cfg(feature = "gpu")]
    {
        sf_ir::gpu_diagnose()
    }
    #[cfg(not(feature = "gpu"))]
    {
        "GPU feature not compiled".to_string()
    }
}

/// Resident set size of the current process in bytes (0 if unavailable).
#[pyfunction]
fn rss_bytes() -> usize {
    sf_ir::sysmem::rss_bytes()
}
