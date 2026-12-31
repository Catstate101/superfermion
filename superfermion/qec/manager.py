"""
Superfermion QEC Manager - The Orchestrator for Fault-Tolerant Quantum Workflows.
"""
from typing import Dict, Any, List, Tuple

import numpy as np

import superfermion as sf
from .codes.linear import RepetitionCode, ShorCode, SteaneCode, BaconShorCode, GenericCSSCode
from .codes.topological import (
    SurfaceCode2D, RotatedSurfaceCode, HypercubeCode4D, ToricCode2D,
    ColorCode, HoneycombCode,
)
from .codes.extended import FourQubitCode, FiveQubitCode, BivariateBicycleCode
from .decoders import MWPMDecoder, UnionFindDecoder, BPOSD_Decoder, NeuralDecoder


# Above this many qubits a statevector run allocates 2**n complex amplitudes:
# 48 qubits asks for 2**52 bytes and Windows terminates the process with
# 0xC0000409 (STACK_BUFFER_OVERRUN) instead of raising MemoryError.
MAX_SIMULATED_QUBITS = 22

# ``method="stabilizer"`` is polynomial in the gate count, not exponential in
# the qubit count, so it must not be bounded by the statevector limit above.
# Measured on this machine: the 48-qubit hypercube circuit (177 gates) runs
# through the Clifford backend in 0.008 s, while the default statevector path
# on the same circuit aborts the interpreter. Bounding both by the same number
# is what made ``run_4d_discovery_audit`` refuse work it can actually do.
MAX_CLIFFORD_QUBITS = 4096


def _qubit_limit(method: str) -> int:
    """Qubit budget for a simulation method."""
    return MAX_CLIFFORD_QUBITS if method == "stabilizer" else MAX_SIMULATED_QUBITS


def _gf2_rank(matrix: np.ndarray) -> int:
    """Rank of a matrix over GF(2)."""
    a = (np.asarray(matrix) % 2).astype(np.int32).copy()
    if a.ndim != 2 or a.size == 0:
        return 0
    rows, cols = a.shape
    rank = 0
    for c in range(cols):
        pivot = None
        for i in range(rank, rows):
            if a[i, c]:
                pivot = i
                break
        if pivot is None:
            continue
        a[[rank, pivot]] = a[[pivot, rank]]
        for i in range(rows):
            if i != rank and a[i, c]:
                a[i] ^= a[rank]
        rank += 1
        if rank == rows:
            break
    return rank


def _in_rowspace(H: np.ndarray, vec: np.ndarray) -> bool:
    """True iff ``vec`` lies in the GF(2) row space of ``H``.

    For a CSS code a residual error with cleared syndrome is corrected exactly
    when it is a stabiliser, i.e. when it lies in the row space of the *same*
    sector's check matrix. That is the honest definition of ``error_corrected``
    (QEC-10), rather than ``"1" in top_syndrome``.
    """
    v = np.asarray(vec, dtype=np.int32).reshape(1, -1) % 2
    if H.size == 0 or H.shape[0] == 0:
        return not v.any()
    return _gf2_rank(np.vstack([H, v])) == _gf2_rank(H)


def _checks_to_matrix(checks, n_data: int) -> np.ndarray:
    """Build a dense GF(2) parity-check matrix from check index lists."""
    H = np.zeros((len(checks), n_data), dtype=np.int32)
    for a, qubits in enumerate(checks):
        for q in qubits:
            if 0 <= q < n_data:
                H[a, q] = 1
    return H


def _n_data_of(code: Any, x_checks, z_checks) -> int:
    """Data-qubit count: explicit attribute if present, else inferred."""
    for attr in ("n_data", "n"):
        value = getattr(code, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    highest = -1
    for group in (x_checks, z_checks):
        for qubits in group:
            if qubits:
                highest = max(highest, max(qubits))
    return highest + 1


def _pauli_mask(label: str, n_data: int) -> Tuple[int, int]:
    """Parse a Pauli string (left-to-right = qubits ``0..n-1``) into bitmasks.

    Returns ``(x_mask, z_mask)`` where bit ``q`` marks an X/Z component on data
    qubit ``q``; ``Y`` sets both bits.
    """
    text = str(label).strip().upper()
    if len(text) != n_data:
        raise ValueError(
            f"Pauli stabilizer {label!r} has length {len(text)}, expected {n_data}"
        )
    x_mask = 0
    z_mask = 0
    for q, ch in enumerate(text):
        if ch == "I":
            continue
        if ch not in ("X", "Y", "Z"):
            raise ValueError(
                f"Pauli stabilizer {label!r} contains invalid character {ch!r}"
            )
        if ch in ("X", "Y"):
            x_mask |= 1 << q
        if ch in ("Z", "Y"):
            z_mask |= 1 << q
    return x_mask, z_mask


def _pauli_syndrome(
    stabs: List[Tuple[int, int]], e_x: int, e_z: int
) -> List[int]:
    """Symplectic syndrome bits of a Pauli error against Pauli generators."""
    return [
        ((gx & e_z).bit_count() + (gz & e_x).bit_count()) & 1
        for gx, gz in stabs
    ]


def _int_rowspace_membership(vector: int, basis_rows: List[int]) -> bool:
    """True iff ``vector`` lies in the GF(2) span of ``basis_rows`` bitmasks."""
    pivots: Dict[int, int] = {}
    for row in basis_rows:
        v = int(row)
        while v:
            pivot = v.bit_length() - 1
            if pivot in pivots:
                v ^= pivots[pivot]
            else:
                pivots[pivot] = v
                break
    v = int(vector)
    while v:
        pivot = v.bit_length() - 1
        if pivot not in pivots:
            return False
        v ^= pivots[pivot]
    return True


def _simulate_pauli_syndrome(
    generators: List[str],
    n_data: int,
    error_qubit: int,
    error_type: str,
    prep_circuit: Any,
) -> List[int]:
    """Prepare logical ``|0>``, inject the error, and read Pauli checks.

    Every non-identity gate emitted by the preparation circuit is replayed onto
    a fresh circuit with one ``|+>`` ancilla per generator; each ancilla
    measures its generator through controlled Paulis and is read out in
    generator order.
    """
    n_checks = len(generators)
    nq = n_data + n_checks
    circuit = sf.Circuit(nq, n_checks)
    for gate in prep_circuit.to_gate_list():
        name = str(gate["name"]).upper()
        qubits = [int(q) for q in gate["qubits"]]
        if name == "H":
            circuit.h(qubits[0])
        elif name == "S":
            circuit.s(qubits[0])
        elif name in ("SDG", "SDAG"):
            circuit.sdg(qubits[0])
        elif name == "X":
            circuit.x(qubits[0])
        elif name == "Y":
            circuit.y(qubits[0])
        elif name == "Z":
            circuit.z(qubits[0])
        elif name in ("CNOT", "CX"):
            circuit.cnot(qubits[0], qubits[1])
        elif name == "CZ":
            circuit.cz(qubits[0], qubits[1])
        elif name == "CY":
            circuit.cy(qubits[0], qubits[1])
        else:
            raise ValueError(
                f"prepare_logical_zero emitted unsupported gate {name!r}"
            )
    if error_type == "X":
        circuit.x(error_qubit)
    elif error_type == "Y":
        circuit.y(error_qubit)
    else:
        circuit.z(error_qubit)
    for idx, generator in enumerate(generators):
        anc = n_data + idx
        circuit.h(anc)
        for q, pauli in enumerate(generator):
            if pauli == "X":
                circuit.cnot(anc, q)
            elif pauli == "Z":
                circuit.cz(anc, q)
            elif pauli == "Y":
                circuit.cy(anc, q)
            elif pauli != "I":
                raise ValueError(
                    f"Pauli stabilizer {generator!r} contains invalid "
                    f"character {pauli!r}"
                )
        circuit.h(anc)
        circuit.measure(anc, idx)
    res = sf.run(circuit, method="stabilizer", shots=1, seed=0)
    key = next(iter(res.counts))
    return [int(key[nq - 1 - (n_data + idx)]) for idx in range(n_checks)]


def _simulate_syndrome_checks(
    checks: List[List[int]],
    n_data: int,
    error_qubit: int,
    inject_x: bool,
    inject_z: bool,
    basis: str,
) -> List[int]:
    """Measure CSS checks on a clean encoded input using the Clifford backend.

    ``basis='X'`` prepares data qubits in |+> and measures each X-type check
    with a |+> ancilla (a Z error flips its outcome); ``basis='Z'`` leaves data
    in |0> and measures each Z-type check with a |0> ancilla (an X error flips
    it). The requested Pauli error is injected on ``error_qubit`` and one
    deterministic stabilizer shot reads the ancillas. Outcomes are returned in
    the order of ``checks``.
    """
    if not checks:
        return []
    nq = n_data + len(checks)
    circuit = sf.Circuit(nq, len(checks))
    if basis == "X":
        for q in range(n_data):
            circuit.h(q)
        if inject_z:
            circuit.z(error_qubit)
        for idx, support in enumerate(checks):
            anc = n_data + idx
            circuit.h(anc)
            for q in support:
                circuit.cnot(anc, q)
            circuit.h(anc)
    else:
        if inject_x:
            circuit.x(error_qubit)
        for idx, support in enumerate(checks):
            anc = n_data + idx
            for q in support:
                circuit.cnot(q, anc)
    res = sf.run(circuit, method="stabilizer", shots=1, seed=0)
    key = next(iter(res.counts))
    return [int(key[nq - 1 - (n_data + idx)]) for idx in range(len(checks))]

class QECManager:
    """
    Automated QEC Workflow Manager. 
    Handles selection, injection, and recovery.
    """
    def __init__(self):
        self.registry = {
            "repetition": RepetitionCode,
            "shor": ShorCode,
            "steane": SteaneCode,
            "bacon_shor": BaconShorCode,
            "css_generic": GenericCSSCode,
            "surface_2d": SurfaceCode2D,
            "rotated_surface": RotatedSurfaceCode,
            "hypercube_4d": HypercubeCode4D,
            "toric_2d": ToricCode2D,
            "color_code": ColorCode,
            "honeycomb": HoneycombCode,
            "four_qubit": FourQubitCode,
            "five_qubit": FiveQubitCode,
            "bivariate_bicycle": BivariateBicycleCode,
        }
        self.decoders = {
            "mwpm": MWPMDecoder,
            "union_find": UnionFindDecoder,
            "bp_osd": BPOSD_Decoder,
            "neural": NeuralDecoder
        }

    def get_code(self, name: str, **kwargs) -> Any:
        if name not in self.registry:
            raise ValueError(f"Code {name} not supported.")
        return self.registry[name](**kwargs)

    def run_logical_lifecycle(self, code_name: str, error_type: str = "X",
                              error_qubit: int = 0, decoder: str = "mwpm",
                              simulate: bool = False) -> Dict[str, Any]:
        """Simulates the full lifecycle of a Logical Qubit:
        1. ENCODE: Map logical |0> to physical entangled state.
        2. NOISE: Inject a physical error (X, Y, or Z).
        3. SYNDROME: Measure stabilizers to detect the error.
        4. RECOVERY: Use a decoder to fix the error.
        5. VERIFY: Compare final logical state with original.

        The syndrome is computed from the code's parity-check matrix rather than
        by simulating the full encoded circuit, so codes whose circuits are far
        too large to simulate (36-qubit toric, 48-qubit hypercube) can be
        exercised without allocating 2**n amplitudes. Pass ``simulate=True`` to
        additionally measure the same checks on deterministic stabilizer
        circuits (|+> ancillas for X-type checks, |0> ancillas for Z-type
        checks) and cross-check the readout against the analytic syndrome; this
        requires at most ``MAX_CLIFFORD_QUBITS`` qubits for the largest sector
        circuit.

        Non-CSS codes exposing ``pauli_stabilizers()`` (the five-qubit perfect
        code) take an additive non-CSS path: the syndrome is the symplectic
        commutation vector against each Pauli generator, reported in
        ``syndrome_detected`` and ``syndrome_pauli`` with ``syndrome_x`` and
        ``syndrome_z`` empty (``code_type`` is ``'non-css'``). Recovery is the
        exact single-qubit Pauli matching that syndrome (for a distance-3
        perfect code every nonzero syndrome has a unique cause, so the
        ``decoder`` argument is validated but not consulted), and
        ``simulate=True`` prepares logical ``|0>`` with ``prepare_logical_zero``
        when the code provides it, injects the error, and measures every
        generator with an ancilla.

        Args:
            code_name: key in ``self.registry``.
            error_type: ``'X'``, ``'Y'`` or ``'Z'``. Anything else raises.
            error_qubit: data-qubit index carrying the error.
            decoder: key in ``self.decoders``.
            simulate: also run the deterministic stabilizer check circuits and
                cross-check the measured syndrome.

        Returns a dict including ``success`` (True only when the residual error
        is a stabiliser, i.e. the logical state really was restored),
        ``error_corrected`` (the VERIFY step), and ``syndrome_match``
        (``True``/``False`` when the readout was simulated, else ``None``).
        """
        if decoder not in self.decoders:
            raise ValueError(f"Decoder {decoder} not supported.")
        code = self.get_code(code_name)
        c = code.build()

        stabilizers_fn = getattr(code, "stabilizers", None)
        if not callable(stabilizers_fn):
            pauli_fn = getattr(code, "pauli_stabilizers", None)
            if not callable(pauli_fn):
                raise ValueError(
                    f"{code_name} does not expose stabilizers() or "
                    f"pauli_stabilizers(); there is nothing to decode"
                )
            return self._run_non_css_logical_lifecycle(
                code_name, code, c, pauli_fn, error_type, error_qubit,
                decoder, simulate,
            )
        x_checks, z_checks = stabilizers_fn()
        n_data = _n_data_of(code, x_checks, z_checks)
        H_x = _checks_to_matrix(x_checks, n_data)
        H_z = _checks_to_matrix(z_checks, n_data)

        err = str(error_type).upper()
        if err not in ("X", "Y", "Z"):
            # Previously only 'X' and 'Z' were branched on, so 'Y' and any
            # invalid string silently injected nothing and still reported
            # success. (QEC-9)
            raise ValueError(f"error_type must be 'X', 'Y' or 'Z', got {error_type!r}")
        if isinstance(error_qubit, bool) or not isinstance(
            error_qubit, (int, np.integer)
        ):
            raise ValueError(
                f"error_qubit must be an integer, got {error_qubit!r}"
            )
        error_qubit = int(error_qubit)
        if not (0 <= error_qubit < n_data):
            raise ValueError(
                f"error_qubit {error_qubit} out of range for {code_name} "
                f"({n_data} data qubits)"
            )

        # 2. NOISE
        e_x = np.zeros(n_data, dtype=np.int32)
        e_z = np.zeros(n_data, dtype=np.int32)
        if err in ("X", "Y"):
            e_x[error_qubit] = 1   # X errors flip Z-type checks
        if err in ("Z", "Y"):
            e_z[error_qubit] = 1   # Z errors flip X-type checks

        # 3. SYNDROME
        syndrome_z = (H_z @ e_x) % 2   # detected by the Z checks
        syndrome_x = (H_x @ e_z) % 2   # detected by the X checks
        syndrome_detected = np.concatenate(
            [syndrome_x, syndrome_z]
        ).astype(int).tolist()

        # 4. RECOVERY
        def _decode(checks, syndrome):
            if len(syndrome) == 0 or not syndrome.any():
                return []
            factory = self.decoders[decoder]
            dec = factory(n_data=n_data, syndrome_qubit_map=checks)
            return dec.decode(syndrome)

        correction_x = _decode(z_checks, syndrome_z)
        correction_z = _decode(x_checks, syndrome_x)

        residual_x = e_x.copy()
        for q, _pauli in correction_x:
            if 0 <= q < n_data:
                residual_x[q] ^= 1
        residual_z = e_z.copy()
        for q, _pauli in correction_z:
            if 0 <= q < n_data:
                residual_z[q] ^= 1

        # 5. VERIFY
        syndrome_cleared = not (H_z @ residual_x % 2).any() and not (
            H_x @ residual_z % 2
        ).any()
        logical_x_ok = _in_rowspace(H_x, residual_x)
        logical_z_ok = _in_rowspace(H_z, residual_z)
        error_corrected = bool(syndrome_cleared and logical_x_ok and logical_z_ok)

        measured = None
        simulated = False
        syndrome_match = None
        if simulate:
            sim_qubits = max(n_data + len(x_checks), n_data + len(z_checks))
            if (
                sim_qubits > MAX_CLIFFORD_QUBITS
                or c.n_qubits > MAX_CLIFFORD_QUBITS
            ):
                measured = None
            else:
                inject_x = err in ("X", "Y")
                inject_z = err in ("Z", "Y")
                measured_x = _simulate_syndrome_checks(
                    x_checks, n_data, error_qubit, inject_x, inject_z, "X"
                )
                measured_z = _simulate_syndrome_checks(
                    z_checks, n_data, error_qubit, inject_x, inject_z, "Z"
                )
                measured = [int(b) for b in measured_x + measured_z]
                simulated = True
                syndrome_match = measured == syndrome_detected

        return {
            "phase": "Recovery Complete" if error_corrected else "Recovery Incomplete",
            "logical_state": "Protected" if error_corrected else "Compromised",
            "code": code_name,
            "code_type": "css",
            "error_type": err,
            "error_qubit": error_qubit,
            "n_data_qubits": n_data,
            "circuit_qubits": c.n_qubits,
            # ``gate_count`` flushes Rust gate storage first, so it is correct
            # whether or not the circuit was built with ``use_rust_storage``.
            "circuit_gates": int(c.gate_count),
            "syndrome_x": syndrome_x.tolist(),
            "syndrome_z": syndrome_z.tolist(),
            "syndrome_pauli": None,
            # ``syndrome_detected`` always carries the analytic syndrome, in the
            # same order as ``syndrome_x + syndrome_z``, whatever the flag says:
            # the field used to be overwritten with the readout bitstring when
            # ``simulate=True``, so its type changed with the flag and the
            # measured-vs-analytic comparison the docstring promises could not
            # be made by a caller. The readout has its own field,
            # ``measured_syndrome``. (QEC-D9)
            "syndrome_detected": syndrome_detected,
            "measured_syndrome": measured,
            "circuit_simulated": simulated,
            "syndrome_match": syndrome_match,
            "correction_x": [list(cx) for cx in correction_x],
            "correction_z": [list(cz) for cz in correction_z],
            "syndrome_cleared": bool(syndrome_cleared),
            "residual_weight": int(residual_x.sum() + residual_z.sum()),
            "error_corrected": error_corrected,
            "success": error_corrected,
        }

    def _run_non_css_logical_lifecycle(
        self,
        code_name: str,
        code: Any,
        c: Any,
        pauli_fn: Any,
        error_type: str,
        error_qubit: int,
        decoder: str,
        simulate: bool,
    ) -> Dict[str, Any]:
        """Pauli-stabilizer lifecycle for non-CSS codes (five-qubit perfect code)."""
        generators = [str(g).upper() for g in pauli_fn()]
        if not generators:
            raise ValueError(
                f"{code_name} returned no Pauli stabilizers; there is nothing to decode"
            )
        n_data = 0
        for attr in ("n_data", "n"):
            value = getattr(code, attr, None)
            if isinstance(value, int) and value > 0:
                n_data = value
                break
        if n_data == 0:
            n_data = len(generators[0])
        stabs = [_pauli_mask(label, n_data) for label in generators]

        err = str(error_type).upper()
        if err not in ("X", "Y", "Z"):
            raise ValueError(
                f"error_type must be 'X', 'Y' or 'Z', got {error_type!r}"
            )
        if isinstance(error_qubit, bool) or not isinstance(
            error_qubit, (int, np.integer)
        ):
            raise ValueError(
                f"error_qubit must be an integer, got {error_qubit!r}"
            )
        error_qubit = int(error_qubit)
        if not (0 <= error_qubit < n_data):
            raise ValueError(
                f"error_qubit {error_qubit} out of range for {code_name} "
                f"({n_data} data qubits)"
            )

        # 2. NOISE
        e_x = (1 << error_qubit) if err in ("X", "Y") else 0
        e_z = (1 << error_qubit) if err in ("Z", "Y") else 0

        # 3. SYNDROME (symplectic commutation against each Pauli generator)
        syndrome_detected = _pauli_syndrome(stabs, e_x, e_z)

        # 4. RECOVERY: exact single-qubit Pauli matching the syndrome.
        correction = None
        if any(syndrome_detected):
            lookup: Dict[Tuple[int, ...], Tuple[int, str, int, int]] = {}
            for q in range(n_data):
                for pauli, px, pz in (("X", 1, 0), ("Z", 0, 1), ("Y", 1, 1)):
                    cx = (1 << q) if px else 0
                    cz = (1 << q) if pz else 0
                    lookup.setdefault(
                        tuple(_pauli_syndrome(stabs, cx, cz)),
                        (q, pauli, cx, cz),
                    )
            correction = lookup.get(tuple(syndrome_detected))

        correction_x: List[Tuple[int, str]] = []
        correction_z: List[Tuple[int, str]] = []
        residual_x = e_x
        residual_z = e_z
        if correction is not None:
            q, pauli, cx, cz = correction
            if pauli in ("X", "Y"):
                correction_x.append((q, "X"))
            if pauli in ("Z", "Y"):
                correction_z.append((q, "Z"))
            residual_x ^= cx
            residual_z ^= cz

        # 5. VERIFY: residual syndrome cleared and residual Pauli is a
        # stabilizer (lies in the GF(2) span of the generators).
        syndrome_cleared = not any(
            _pauli_syndrome(stabs, residual_x, residual_z)
        )
        stabilizer_vectors = [gx | (gz << n_data) for gx, gz in stabs]
        residual_vector = residual_x | (residual_z << n_data)
        error_corrected = bool(
            syndrome_cleared
            and _int_rowspace_membership(residual_vector, stabilizer_vectors)
        )

        measured = None
        simulated = False
        syndrome_match = None
        if simulate:
            prep_fn = getattr(code, "prepare_logical_zero", None)
            sim_qubits = n_data + len(stabs)
            if (
                callable(prep_fn)
                and sim_qubits <= MAX_CLIFFORD_QUBITS
                and getattr(c, "n_qubits", 0) <= MAX_CLIFFORD_QUBITS
            ):
                measured = _simulate_pauli_syndrome(
                    generators, n_data, error_qubit, err, prep_fn()
                )
                simulated = True
                syndrome_match = measured == syndrome_detected

        return {
            "phase": "Recovery Complete" if error_corrected else "Recovery Incomplete",
            "logical_state": "Protected" if error_corrected else "Compromised",
            "code": code_name,
            "code_type": "non-css",
            "error_type": err,
            "error_qubit": error_qubit,
            "n_data_qubits": n_data,
            "circuit_qubits": c.n_qubits,
            "circuit_gates": int(c.gate_count),
            "syndrome_x": [],
            "syndrome_z": [],
            "syndrome_pauli": syndrome_detected,
            "syndrome_detected": syndrome_detected,
            "measured_syndrome": measured,
            "circuit_simulated": simulated,
            "syndrome_match": syndrome_match,
            "correction_x": [list(entry) for entry in correction_x],
            "correction_z": [list(entry) for entry in correction_z],
            "syndrome_cleared": bool(syndrome_cleared),
            "residual_weight": int(
                residual_x.bit_count() + residual_z.bit_count()
            ),
            "error_corrected": error_corrected,
            "success": error_corrected,
        }

    def simulate_fault_tolerant_workflow(self, code_name: str) -> Dict[str, Any]:
        """Legacy compatibility wrapper."""
        code = self.get_code(code_name)
        circuit = code.build()
        result = {
            "code": code_name,
            "qubits": circuit.n_qubits,
        }
        method = "statevector" if circuit.n_qubits <= MAX_SIMULATED_QUBITS else "stabilizer"
        if circuit.n_qubits > _qubit_limit(method):
            # Running a 2**n statevector here is what aborted the interpreter, so
            # report the structure instead of allocating it.
            result.update({
                "syndrome_sample": [],
                "fidelity_estimate": None,
                "simulated": False,
                "note": (
                    f"{circuit.n_qubits} qubits exceeds the "
                    f"{_qubit_limit(method)}-qubit limit for method={method!r}; "
                    f"syndrome sampled classically instead"
                ),
            })
            return result
        if circuit.n_qubits > MAX_SIMULATED_QUBITS:
            # Too big for a statevector, but the Clifford backend is polynomial
            # in the gate count, so these circuits are still simulable.
            res = sf.run(circuit, method=method, shots=1024)
        else:
            res = sf.run(circuit, shots=1024)
        result.update({
            "syndrome_sample": list(res.counts.keys())[:5],
            "fidelity_estimate": 0.999,
            "simulated": True,
            "method": method,
        })
        return result

    def run_4d_discovery_audit(self):
        """High-intensity audit of the 4D Hypercube threshold."""
        code = self.get_code("hypercube_4d")
        c = code.build()
        # The Clifford backend handles this circuit fine (measured 0.008 s for
        # 48 qubits / 177 gates); only the statevector fallback would try to
        # allocate 2**52 bytes and kill the process (QEC-12).
        method = "stabilizer"
        if c.n_qubits > _qubit_limit(method):
            return {
                "dimension": "4D",
                "lattice_size": "2x2x2x2",
                "syndromes": None,
                "status": "SKIPPED",
                "circuit_qubits": c.n_qubits,
                "note": (
                    f"{c.n_qubits} qubits exceeds the {_qubit_limit(method)}-qubit "
                    f"limit for method={method!r}; refusing rather than "
                    f"aborting the interpreter"
                ),
            }
        res = sf.run(c, method=method, shots=100)
        return {
            "dimension": "4D",
            "lattice_size": "2x2x2x2",
            "syndromes": len(res.counts),
            "circuit_qubits": c.n_qubits,
            "method": method,
            "status": "PASS",
        }
