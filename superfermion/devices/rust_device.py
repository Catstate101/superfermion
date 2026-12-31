"""
RustDevice — the primary local simulation device.

Wraps sf-ir's Rust statevector simulation (CPU via Rayon+AVX or GPU via CUDA).
Handles gate decomposition, fusion, caching, and sampling.

This replaces the old LocalDevice + factory.py + multiple backend classes.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np

from superfermion._classical_order import apply_to_result as _apply_classical_order
from superfermion._fixes import (
    PermutedMPSState,
    mps_routing_permutation,
)
from superfermion._limits import (
    guard_state_allocation,
    limit_from_kwargs,
    validate_bond_dim,
)
from superfermion.circuit import Circuit
from superfermion.devices import DeviceCapabilities
from superfermion.results import LazyDict, RunResult

# Above this qubit count the exact |c|² probability table costs more to
# build than typical runs save by reading it — defer it until first use.
_EAGER_PROBS_MAX_QUBITS = 12

# Past this register size the shots=0 densification (2^n complex amplitudes)
# cannot be materialized; the MPS path returns the tensor-network handle and a
# warning instead of raising before the caller can touch ``result.state``.
_MPS_DENSIFY_MAX_QUBITS = 26

# The stabilizer tableau cannot enumerate the full probability table.  At
# shots=0 the Python wrapper falls back to an exact statevector read; above
# this register size that fallback is larger than the table is useful.
_STAB_PROBS_MAX_QUBITS = 20

# MPS runs warn when the discarded-weight fraction exceeds this threshold
# (override with SF_MPS_WARN_WEIGHT); SF_MPS_STRICT=1 turns it into an error.
_MPS_WARN_WEIGHT_DEFAULT = 1e-10


def _check_mps_truncation(state: Any, bond_dim: int) -> None:
    """Surface MPS bond-dimension truncation instead of failing silently.

    The Rust core reports the discarded-weight fraction Σε for every step in
    which the QR bond cap removed real weight.  Warn when it exceeds
    ``SF_MPS_WARN_WEIGHT`` (default 1e-10), or raise when ``SF_MPS_STRICT=1``
    — results from a truncated MPS are approximate.
    """
    get_report = getattr(state, "truncation_report", None)
    if get_report is None:
        return
    try:
        info = get_report()
    except Exception:
        return
    if not info:
        return
    discarded = float(info.get("discarded_weight", 0.0))
    threshold = float(os.environ.get("SF_MPS_WARN_WEIGHT", _MPS_WARN_WEIGHT_DEFAULT))
    if discarded <= threshold:
        return
    msg = (
        f"MPS simulation truncated {discarded:.3e} of the state weight at "
        f"bond_dim={bond_dim} ({info.get('truncation_events', 0)} events, max "
        f"single-step {float(info.get('max_discarded_weight', 0.0)):.3e}); "
        f"results are approximate (fidelity lower bound "
        f"{float(info.get('fidelity_lower_bound', 1.0)):.6f}). "
        "Increase bond_dim for a more accurate state."
    )
    if os.environ.get("SF_MPS_STRICT") == "1":
        raise RuntimeError(msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _noise_has_gate_terms(noise_model: Any) -> bool:
    """True when a NoiseModel carries gate/channel terms (not readout-only)."""
    if noise_model is None:
        return False
    return bool(
        getattr(noise_model, "single_qubit_channels", None)
        or getattr(noise_model, "two_qubit_channels", None)
        or getattr(noise_model, "_1q_kraus", None)
        or getattr(noise_model, "_2q_kraus", None)
        or getattr(noise_model, "has_targeted_2q", False)
    )


def _readout_probability(noise_model: Any) -> float:
    if noise_model is None:
        return 0.0
    return float(
        getattr(noise_model, "readout_error", 0.0)
        or getattr(noise_model, "_readout_p", 0.0)
        or 0.0
    )


def _readout_only(noise_model: Any) -> bool:
    return _readout_probability(noise_model) > 0 and not _noise_has_gate_terms(
        noise_model
    )


def _apply_readout_to_counts(
    counts: dict[str, int], noise_model: Any, seed: Any
) -> dict[str, int]:
    """Apply a readout-only model to sampled counts on pure-state paths."""
    if not counts or not _readout_only(noise_model):
        return counts
    try:
        seed_int = int(seed)
    except (TypeError, ValueError):
        seed_int = 42
    rng = np.random.default_rng((seed_int ^ 0x5EED) & 0xFFFFFFFF)
    fast = getattr(noise_model, "apply_to_counts_fast", None)
    if fast is not None:
        return fast(counts, rng=rng)
    return noise_model.apply_to_counts(counts, rng=rng)


#: Seed used when the caller does not pass ``seed=`` at all.  Kept at 42 so
#: every pre-existing call returns exactly the counts it returned before.
_DEFAULT_SEED = 42


def _resolve_seed(kwargs: dict[str, Any]) -> tuple:
    """``(seed, drawn)`` for this run — draws from OS entropy on ``seed=None``.

    STAB-1: the seed defaulted to the literal 42 on *every* path, so repeated
    unseeded ``sf.run(..., shots=n)`` calls returned bit-identical counts -- for
    ``statevector``, ``mps`` and ``stabilizer`` alike -- which makes any error
    bar built from repeated unseeded runs meaningless.  Passing ``seed=None``
    used to raise ``TypeError``; it now draws a fresh 32-bit seed and records
    it in ``result.metadata['seed']``, so the run stays replayable.

    Omitting ``seed`` keeps the historical 42, so nothing that works today
    changes; ``drawn`` is True only for the ``seed=None`` case.
    """
    if "seed" not in kwargs:
        return _DEFAULT_SEED, False
    seed = kwargs["seed"]
    if seed is None:
        return int.from_bytes(os.urandom(4), "little"), True
    try:
        return int(seed), False
    except (TypeError, ValueError):
        return _DEFAULT_SEED, False


def _mps_perm_for_sampling(dag: Any, circuit: Circuit, bond_dim: int, state: Any = None):
    """Return the lazy-SWAP site map (None when routing is identity).

    Prefers the evolved handle's own ``perm()``: the router that ran is the
    only authority on where it parked each wire, and the Python replay below
    is a second implementation of the same rule that can drift from it.
    Falls back to replaying the gate records (``mps_routing_permutation``,
    mirroring the Rust ``apply_gate_lazy_routed``) for handles that do not
    expose ``perm()``, so the labels can still be corrected without a second
    MPS evolution.  Either answer is cached on the circuit and invalidated
    whenever the gate list changes.

    Unbound parameters make ``dag.to_gate_records()`` raise a PyO3
    ``PanicException``, which derives from ``BaseException`` and therefore
    slips through ``except Exception`` -- the fallback guard is broad on
    purpose.  Skipping the remap is harmless on a core that already reports
    wire order (``WIRE_ORDER_READOUT``).
    """
    n_qubits = int(circuit.n_qubits)
    cache_key = ("sf_mps_perm", int(bond_dim))
    cache_get = getattr(circuit, "_engine_cache_get", None)
    cache_put = getattr(circuit, "_engine_cache_put", None)

    perm = None
    if state is not None:
        handle_perm = getattr(state, "perm", None)
        if handle_perm is not None:
            try:
                perm = [int(p) for p in handle_perm()]
            except BaseException:  # noqa: BLE001 - PanicException is not Exception
                perm = None
    if perm is None:
        perm = cache_get(cache_key) if cache_get is not None else None
    if perm is None:
        try:
            records = dag.to_gate_records()
        except BaseException:  # noqa: BLE001 - PanicException is not Exception
            return None
        perm = mps_routing_permutation(records, n_qubits)
        if cache_put is not None:
            cache_put(cache_key, perm)
    perm = list(perm)
    if perm == list(range(n_qubits)):
        return None
    return perm


def _lsb_to_msb(sv: np.ndarray, n_qubits: int) -> np.ndarray:
    """Reorder statevector from LSB to MSB bit ordering via reshape+transpose."""
    if n_qubits <= 1:
        return sv
    tensor = sv.reshape([2] * n_qubits)
    tensor = tensor.transpose(list(range(n_qubits - 1, -1, -1)))
    return tensor.reshape(-1)


def _dm_binding_call(
    method_name: str,
    dag: Any,
    noise_ops: Any,
    noise_ops_2q: Any,
    placement: Any,
    noise_2q_targets: Any = None,
    noise_1q_instrs: Any = None,
    noise_2q_instrs: Any = None,
    noise_2q_modes: Any = None,
) -> Any:
    """Call a noisy-DM binding method tolerating older call signatures.

    Tries the full signature
    ``(noise_ops, noise_2q_ops, placement, noise_2q_targets, noise_1q_instructions,
    noise_2q_instructions, noise_2q_modes)`` first (only when the model actually
    carries instruction filters, 2q targets or spectator channels), then
    degrades to ``(noise_ops, noise_2q_ops, placement, noise_2q_targets)``,
    ``(noise_ops, noise_2q_ops, placement)``, ``(noise_ops, noise_2q_ops)`` and
    ``(noise_ops)`` with a documented RuntimeWarning instead of silently
    changing semantics. ``AttributeError`` (method absent on older wheels)
    propagates so callers can fall back.
    """
    fn = getattr(dag, method_name)
    if noise_2q_modes is not None:
        try:
            return fn(
                noise_ops,
                noise_ops_2q,
                placement,
                noise_2q_targets,
                noise_1q_instrs,
                noise_2q_instrs,
                noise_2q_modes,
            )
        except TypeError:
            warnings.warn(
                "This superfermion build does not support cycle-aware "
                "(spectator) crosstalk; the spectator channels are applied "
                "after every two-qubit gate on their edge instead.",
                RuntimeWarning,
                stacklevel=4,
            )
    if noise_1q_instrs is not None or noise_2q_instrs is not None:
        try:
            return fn(
                noise_ops,
                noise_ops_2q,
                placement,
                noise_2q_targets,
                noise_1q_instrs,
                noise_2q_instrs,
            )
        except TypeError:
            warnings.warn(
                "This superfermion build does not support per-instruction "
                "noise filters; the filtered channels are applied after every "
                "instruction touching their qubits instead.",
                RuntimeWarning,
                stacklevel=4,
            )
    if noise_2q_targets is not None:
        try:
            return fn(noise_ops, noise_ops_2q, placement, noise_2q_targets)
        except TypeError:
            warnings.warn(
                "This superfermion build does not support per-pair "
                "two-qubit noise targets; the targeted 2q channels are "
                "applied after every two-qubit gate instead.",
                RuntimeWarning,
                stacklevel=4,
            )
    try:
        return fn(noise_ops, noise_ops_2q, placement)
    except TypeError:
        pass
    if placement not in (None, "touch"):
        warnings.warn(
            "This superfermion build does not support the noise placement "
            f"parameter on {method_name}; falling back to per-touch placement "
            "(channels after every gate touching the qubit).",
            RuntimeWarning,
            stacklevel=4,
        )
    try:
        return fn(noise_ops, noise_ops_2q)
    except TypeError:
        pass
    if noise_ops_2q:
        warnings.warn(
            "This superfermion build does not support two-qubit noise "
            "channels on the native density-matrix path; they are ignored "
            "for this run (rebuild the extension to apply them).",
            RuntimeWarning,
            stacklevel=4,
        )
    return fn(noise_ops)


def _call_dm_noisy_state(
    dag: Any,
    noise_ops: Any,
    noise_ops_2q: Any,
    placement: Any = None,
    noise_2q_targets: Any = None,
    noise_1q_instrs: Any = None,
    noise_2q_instrs: Any = None,
    noise_2q_modes: Any = None,
) -> Any:
    """Native noisy-DM call: ``(state_handle, flat public rho)``.

    The handle and the flat row-major rho are two separate 4^n buffers —
    prefer :func:`_call_dm_noisy_state_view` when the build supports it.
    """
    return _dm_binding_call(
        "simulate_dm_noisy_state",
        dag,
        noise_ops,
        noise_ops_2q,
        placement,
        noise_2q_targets,
        noise_1q_instrs,
        noise_2q_instrs,
        noise_2q_modes,
    )


def _call_dm_noisy_state_view(
    dag: Any,
    noise_ops: Any,
    noise_ops_2q: Any,
    placement: Any = None,
    noise_2q_targets: Any = None,
    noise_1q_instrs: Any = None,
    noise_2q_instrs: Any = None,
    noise_2q_modes: Any = None,
) -> Any:
    """Single-buffer noisy-DM call: ``(state_handle, read-only 2-D rho view)``.

    The engine buffer is permuted to the public row-major layout in place
    and is shared by the handle and the returned array, so only ONE 4^n
    buffer is live (``simulate_dm_noisy_state`` keeps two — the DM
    peak-memory multiplier).  The array is read-only: writing it would
    desynchronise the handle's density matrix.  ``AttributeError`` (binding
    absent on older wheels) propagates for the caller's fallback ladder.
    """
    return _dm_binding_call(
        "simulate_dm_noisy_state_view",
        dag,
        noise_ops,
        noise_ops_2q,
        placement,
        noise_2q_targets,
        noise_1q_instrs,
        noise_2q_instrs,
        noise_2q_modes,
    )


def _call_dm_noisy_vec(dag: Any, noise_ops: Any, noise_ops_2q: Any) -> Any:
    """Legacy vec-returning fallback, 2q-aware in the same way.

    Predates the placement parameter (per-touch placement is implied); it is
    only reached when both state bindings are absent, i.e. on wheels old
    enough that no placement-aware binding exists either.
    """
    if noise_ops_2q:
        try:
            return dag.simulate_dm_noisy(noise_ops, noise_ops_2q)
        except TypeError:
            warnings.warn(
                "This superfermion build does not support two-qubit noise "
                "channels on the native density-matrix path; they are ignored "
                "for this run (rebuild the extension to apply them).",
                RuntimeWarning,
                stacklevel=3,
            )
    return dag.simulate_dm_noisy(noise_ops)


def _dm_clean_state_and_rho(dag: Any, n: int) -> Any:
    """Clean density matrix via ONE native evolution call.

    The historical clean path ran ``simulate_dm()`` *and*
    ``simulate_to_state("density_matrix")`` (whose binding arm calls
    ``simulate_dm()`` again), then rebuilt the public rho in numpy via
    ``conj()`` + ``_reverse_qubits_dm`` — two full evolutions plus two
    full-size numpy passes. The noisy binding returns the same final state
    and the public rho (permuted in Rust) from a single evolution; with
    empty Kraus lists it is the exact clean path.

    Preference order: the single-buffer view binding (handle and rho share
    one 4^n buffer), then the two-buffer state binding, then the legacy
    double-evolution path on older wheels.

    Returns ``(state_handle, rho_2d)`` so callers get the same objects the
    previous code produced.
    """
    try:
        state, rho_view = _call_dm_noisy_state_view(dag, [], [])
        return state, np.asarray(rho_view, dtype=np.complex128)
    except AttributeError:
        pass
    try:
        state, rho_flat = _call_dm_noisy_state(dag, [], [])
    except AttributeError:
        from superfermion.backends.density_matrix import _reverse_qubits_dm

        rho_vec = dag.simulate_dm()
        rho = _reverse_qubits_dm(rho_vec.reshape(2**n, 2**n).conj(), n)
        state = dag.simulate_to_state("density_matrix")
        return state, rho
    return state, np.asarray(rho_flat, dtype=np.complex128).reshape(2**n, 2**n)


def _dm_noisy_state_and_rho(
    dag: Any,
    noise_ops: Any,
    noise_ops_2q: Any,
    n: int,
    placement: Any = None,
    noise_2q_targets: Any = None,
    noise_1q_instrs: Any = None,
    noise_2q_instrs: Any = None,
    noise_2q_modes: Any = None,
) -> Any:
    """``(state_handle, rho_2d)`` for the noisy DM path.

    Same fallback ladder as :func:`_dm_clean_state_and_rho`: single-buffer
    view binding, then the two-buffer state binding, then the legacy vec +
    pure-Python proxy path.
    """
    try:
        state, rho_view = _call_dm_noisy_state_view(
            dag, noise_ops, noise_ops_2q, placement, noise_2q_targets,
            noise_1q_instrs, noise_2q_instrs, noise_2q_modes,
        )
        return state, np.asarray(rho_view, dtype=np.complex128)
    except AttributeError:
        pass
    try:
        state, rho_flat = _call_dm_noisy_state(
            dag, noise_ops, noise_ops_2q, placement, noise_2q_targets,
            noise_1q_instrs, noise_2q_instrs, noise_2q_modes,
        )
        return state, np.asarray(rho_flat, dtype=np.complex128).reshape(2**n, 2**n)
    except AttributeError:
        from superfermion.backends.density_matrix import _reverse_qubits_dm

        if noise_2q_targets is not None:
            warnings.warn(
                "This superfermion build does not support per-pair "
                "two-qubit noise targets on the legacy density-matrix "
                "path; the targeted 2q channels are applied after every "
                "two-qubit gate instead.",
                RuntimeWarning,
                stacklevel=3,
            )
        rho_vec = _call_dm_noisy_vec(dag, noise_ops, noise_ops_2q)
        rho_le = rho_vec.reshape(2**n, 2**n).conj()
        rho = _reverse_qubits_dm(rho_le, n)
        # State handle backed by the noisy rho — no duplicate noiseless
        # simulate_to_state("density_matrix") call.
        from superfermion.devices.noisy_dm_state import NoisyDensityMatrixState

        return NoisyDensityMatrixState(rho_le, n), rho


def _is_dynamic_circuit(circuit: Circuit) -> bool:
    """True when a circuit needs mid-circuit (dynamic) semantics.

    Triggers on: any classically conditioned gate (``c_if``), or a
    ``MEASURE`` whose qubit is touched again later (gate, reset, or second
    measurement) — i.e. a measure that is not terminal. Purely
    terminal-measure circuits keep the fast exact path.

    ``RESET`` does **not** trigger it: a reset is a deterministic CPTP map,
    so the density-matrix engine realises it exactly (``apply_reset``).  It
    still needs the trajectory engine on every other method, because those
    carry a pure state that a reset would have to project — see the
    ``_has_reset`` guard at the dispatch site.
    """
    circuit._ensure_gates()
    gates = circuit._gates
    for i, g in enumerate(gates):
        name = g.name.upper()
        if g.condition is not None:
            return True
        if name == "MEASURE":
            q = g.qubits[0]
            for later in gates[i + 1:]:
                if q in later.qubits:
                    return True
    return False


def _has_reset(circuit: Circuit) -> bool:
    """True when the circuit contains a ``RESET`` instruction."""
    circuit._ensure_gates()
    return any(g.name.upper() == "RESET" for g in circuit._gates)


def _python_stabilizer_supported(circuit: Circuit) -> bool:
    """True when every gate is a Clifford the Python tableau can replay.

    Used by ``_run_stabilizer`` to fall back to
    ``devices._stabilizer_traj`` when the Rust static tableau rejects a
    Clifford gate it does not implement yet (``SXDG``, ``ECR``, ``ISWAP``,
    parameterised Clifford rotations, and single-qubit Clifford ``UNITARY``
    records).  Classification passes the gate parameters and matrix, so a
    non-Clifford rotation such as ``RX(0.5)`` is still rejected.
    """
    from superfermion.devices._stabilizer_traj import stabilizer_gate_supported

    circuit._ensure_gates()
    for g in circuit._gates:
        name = g.name.upper()
        if name in ("MEASURE", "RESET"):
            continue
        if not stabilizer_gate_supported(
            name,
            g.qubits,
            getattr(g, "params", ()),
            getattr(g, "matrix", None),
        ):
            return False
    return True


class RustDevice:
    """High-performance local simulator backed entirely by Rust.

    Args:
        hardware: ``"cpu"`` or ``"gpu"``. Controls where the statevector
            computation happens. CPU uses multi-threaded Rayon + AVX/NEON.
            GPU uses CUDA via cudarc; the kernels are JIT-compiled for the
            device's own compute capability (verified on sm_61, so older
            parts work too — the binding is not gated on sm_75).
        method: Simulation method. ``"statevector"`` (default), ``"mps"``,
            ``"stabilizer"``, or ``"density_matrix"``. Only statevector
            supports GPU.
    """

    _VALID_METHODS = ("statevector", "mps", "stabilizer", "density_matrix")

    def __init__(
        self,
        hardware: str = "cpu",
        method: str = "statevector",
    ) -> None:
        if hardware not in ("cpu", "gpu"):
            raise ValueError(f"hardware must be 'cpu' or 'gpu', got '{hardware}'")
        if method not in self._VALID_METHODS:
            raise ValueError(
                f"method must be one of {self._VALID_METHODS}, got '{method}'"
            )
        if hardware == "gpu" and method != "statevector":
            raise ValueError(
                f"GPU currently only has CUDA kernels for method='statevector', "
                f"got '{method}'. Use device='cpu' for MPS/stabilizer/density_matrix."
            )
        if hardware == "gpu":
            from superfermion._sf_core import gpu_available
            if not gpu_available():
                from superfermion._sf_core import gpu_diagnose
                raise RuntimeError(
                    f"GPU not available. Diagnostic: {gpu_diagnose()}\n"
                    f"  Use device='cpu' for local simulation."
                )
        self._hardware = hardware
        self._method = method

    def execute(self, circuit: Circuit, shots: int = 1000, **kwargs: Any) -> RunResult:
        """Execute a circuit on this device."""
        # MEM-1: an exact state that cannot fit in physical RAM makes the Rust
        # allocator abort the interpreter (exit 0xC0000409, no Python
        # exception), so it is refused here while it is still catchable.
        # ``max_state_gib=`` overrides the ceiling per run; methods whose cost
        # is not 2^n (mps, stabilizer) are never held to it.
        guard_state_allocation(
            circuit.n_qubits,
            self._method,
            limit_bytes=limit_from_kwargs(kwargs),
            what=f"sf.run(device='{self._hardware}')",
        )
        # Gate/readout noise is only applied on the density-matrix path;
        # warn instead of silently returning noiseless results elsewhere.
        noise_model = kwargs.get("noise_model", None)
        if (
            noise_model is not None
            and getattr(noise_model, "has_noise", False)
            and self._method != "density_matrix"
            and _noise_has_gate_terms(noise_model)
        ):
            warnings.warn(
                f"gate noise in noise_model is ignored by method='{self._method}': "
                "channels are only applied on the density-matrix path. Readout "
                "error is applied after sampling on every method. Use "
                "method='density_matrix' for gate-noise simulations.",
                RuntimeWarning,
                stacklevel=2,
            )
        # STAB-1: resolve the seed once so every path below (statevector,
        # mps, stabilizer, density-matrix, dynamic) sees the same integer.
        # ``seed=None`` means "draw a fresh one"; omitting it keeps 42.
        seed, seed_was_drawn = _resolve_seed(kwargs)
        kwargs["seed"] = seed
        # Mid-circuit (dynamic) circuits: a non-terminal measurement or a
        # feed-forward changes the state during the circuit, so they need
        # per-shot trajectory replay instead of a single unitary evolution +
        # terminal sampling.  A bare RESET only needs that replay on the
        # pure-state methods: on the density-matrix path it is an exact
        # channel, which is what lets `add_reset_error` bind to it.
        if _is_dynamic_circuit(circuit) or (
            self._method != "density_matrix" and _has_reset(circuit)
        ):
            result = self._run_dynamic(circuit, shots, **kwargs)
        elif self._method == "stabilizer":
            result = self._run_stabilizer(circuit, shots, **kwargs)
        elif self._method == "mps":
            result = self._run_mps(circuit, shots, **kwargs)
        elif self._method == "density_matrix":
            result = self._run_density_matrix(circuit, shots, **kwargs)
        else:
            result = self._run_statevector(circuit, shots, **kwargs)
        # RES-1: ``measure(q, cbit=c)`` says the classical register is the
        # output, but sampling is qubit-keyed.  Relabel only when the cbit
        # targets are a permutation of the qubits, so the string width -- and
        # therefore every other character -- is unchanged.
        result = _apply_classical_order(circuit, result)
        if seed_was_drawn:
            # Record a drawn seed so the run can be replayed exactly; an
            # explicit ``seed=`` needs no record because the caller has it.
            try:
                result.metadata["seed"] = seed
            except Exception:  # pragma: no cover - exotic result/metadata
                pass
        return result

    def capabilities(self) -> DeviceCapabilities:
        return DeviceCapabilities(
            max_qubits=32 if self._hardware == "cpu" else 30,
            native_gates=["all"],
            skip_fusion=(self._method in ("stabilizer", "mps")),
            supports_statevector=(self._method == "statevector"),
            is_simulator=True,
        )

    def _run_dynamic(self, circuit: Circuit, shots: int, **kwargs: Any) -> RunResult:
        """Mid-circuit (dynamic-circuit) simulation via per-shot trajectories.

        Each shot replays the circuit in the Rust trajectory engine: every
        Measure op samples + collapses its qubit and stores the outcome in
        the classical register; conditioned gates (``c_if``) execute only
        when their register test passes; Reset ops collapse the qubit back
        to |0>. Final bitstrings are sampled over all qubits.

        Requires ``shots > 0`` and ``method='statevector'`` (or ``'mps'``,
        where the per-shot replay collapses the MPS itself and ``bond_dim``
        sets the max bond, or ``'stabilizer'``, which replays the per-shot
        Clifford tableau in pure Python) on CPU — the collapsed mixture
        cannot be represented as a pure state, matching PennyLane's one-shot
        semantics for finite shots.
        """
        if self._hardware != "cpu":
            raise RuntimeError(
                "Mid-circuit measurement circuits (measure + feed-forward / "
                "reset) currently require device='cpu' — the per-shot "
                "trajectory engine is CPU-only.\n"
                "  Fix: sf.run(circuit, device='cpu', shots=...)"
            )
        if self._method not in ("statevector", "mps", "stabilizer"):
            raise RuntimeError(
                "Mid-circuit measurement circuits (measure + feed-forward / "
                "reset) require method='statevector', method='mps', or "
                "method='stabilizer'.\n"
                f"  Got method={self._method!r}. "
                "Fix: sf.run(circuit, method='statevector', shots=...) or "
                "sf.run(circuit, method='mps', shots=..., bond_dim=...) or "
                "sf.run(circuit, method='stabilizer', shots=...)"
            )
        if shots <= 0:
            raise RuntimeError(
                "Mid-circuit measurement circuits (measure + feed-forward / "
                "reset) require finite shots: the collapsed per-shot "
                "mixture cannot be represented by a single pure state.\n"
                "  Fix: sf.run(circuit, shots>0) "
                "(PennyLane parity: finite-shots one-shot mode)"
            )
        seed = kwargs.get("seed", 42)
        if self._method == "stabilizer":
            if circuit.n_qubits > 4096:
                raise ValueError(
                    "method='stabilizer' supports at most 4096 qubits "
                    f"(got {circuit.n_qubits}): the tableau cap.\n"
                    "  Use method='mps' or method='statevector' for larger "
                    "circuits."
                )
            from superfermion.devices._stabilizer_traj import (
                simulate_dynamic_stabilizer,
            )

            counts = simulate_dynamic_stabilizer(circuit, shots, seed)
            counts = _apply_readout_to_counts(
                counts, kwargs.get("noise_model", None), seed
            )
            probabilities = {k: v / shots for k, v in counts.items()}
            return RunResult(
                counts=counts,
                probabilities=probabilities,
                state=None,
                statevector=None,
                shots=shots,
                circuit=circuit,
                metadata={
                    "backend": "python-stabilizer",
                    "n_qubits": circuit.n_qubits,
                    "method": "stabilizer",
                    "sample_path": "python-stabilizer-trajectories",
                    "dynamic": True,
                },
            )
        dag = self._prepare_dag(circuit)
        bond_dim = None
        if self._method == "mps":
            bond_dim = validate_bond_dim(kwargs.get("bond_dim", 64))
            counts = dag.simulate_dynamic_mps(shots, seed, bond_dim)
        else:
            counts = dag.simulate_dynamic(shots, seed)
        counts = _apply_readout_to_counts(
            counts, kwargs.get("noise_model", None), seed
        )
        probabilities = {k: v / shots for k, v in counts.items()}
        return RunResult(
            counts=counts,
            probabilities=probabilities,
            state=None,
            statevector=None,
            shots=shots,
            circuit=circuit,
            metadata={
                "backend": "rust-cpu",
                "n_qubits": circuit.n_qubits,
                "method": self._method,
                "sample_path": "rust-dynamic-trajectories",
                "dynamic": True,
                **({"bond_dim": bond_dim} if bond_dim is not None else {}),
            },
        )

    def _run_statevector(self, circuit: Circuit, shots: int, **kwargs: Any) -> RunResult:
        """Statevector simulation on CPU or GPU."""
        n_qubits = circuit.n_qubits
        seed = kwargs.get("seed", 42)
        return_statevector = kwargs.get("return_statevector", True)

        # Fast path: shots>0, CPU, no statevector needed — sample entirely in Rust
        if shots > 0 and self._hardware == "cpu" and not return_statevector:
            dag = self._prepare_dag(circuit)
            counts = dag.simulate_and_sample(shots, seed)
            counts = _apply_readout_to_counts(
                counts, kwargs.get("noise_model", None), seed
            )
            return RunResult(
                counts=counts,
                probabilities={k: v / shots for k, v in counts.items()},
                state=None,
                statevector=None,
                shots=shots,
                circuit=circuit,
                metadata={
                    "backend": "rust-cpu",
                    "n_qubits": n_qubits,
                    "method": "statevector",
                    "sample_path": "rust-native",
                },
            )

        dag = self._prepare_dag(circuit)
        state = dag.simulate_to_state("statevector", self._hardware)

        # Preserve the legacy default, but permit a state-only result without
        # cloning its full complex buffer into NumPy.
        final_state = (
            np.asarray(state.numpy(), dtype=np.complex128)
            if return_statevector else None
        )

        if shots > 0:
            counts = state.sample(shots, seed)
            counts = _apply_readout_to_counts(
                counts, kwargs.get("noise_model", None), seed
            )
        else:
            counts = {}

        def _exact_probabilities() -> dict[str, float]:
            probs = (
                np.abs(final_state) ** 2
                if final_state is not None else np.asarray(state.probabilities())
            )
            return {
                format(i, f"0{n_qubits}b"): float(p)
                for i, p in enumerate(probs)
                if p > 1e-15
            }

        probabilities: dict[str, float] = (
            _exact_probabilities()
            if return_statevector and n_qubits <= _EAGER_PROBS_MAX_QUBITS
            else LazyDict(_exact_probabilities)
        )

        return RunResult(
            counts=counts,
            probabilities=probabilities,
            state=state,
            statevector=final_state,
            shots=shots,
            circuit=circuit,
            metadata={
                "backend": f"rust-{self._hardware}",
                "n_qubits": n_qubits,
                "method": "statevector",
            },
        )

    def _run_mps(self, circuit: Circuit, shots: int, **kwargs: Any) -> RunResult:
        """MPS simulation (CPU only, tensor network for large circuits).

        Added kwargs (all optional, defaults preserve legacy behavior):
            bond_dim: max MPS bond dimension (default 64).
            densify: when True (default) and shots==0, materialize the full
                2^n statevector + probabilities dict (legacy path; O(2^n)).
                Pass densify=False to skip that work and receive only the
                MPS state handle — then sample via shots>0 runs or call
                ``result.state.numpy()`` once. Recommended for n > 20.
                Past n=26 the default (``None``) keeps the handle and warns
                instead of raising, so ``result.state`` stays usable; an
                explicit ``densify=True`` still raises ``MemoryError``.
        """
        bond_dim = validate_bond_dim(kwargs.get("bond_dim", 64))
        seed = kwargs.get("seed", 42)
        # ``densify`` is tri-state:
        #   None (default) - legacy behaviour while the table fits
        #                    (n <= _MPS_DENSIFY_MAX_QUBITS); past that the
        #                    tensor-network handle is returned with a
        #                    RuntimeWarning instead of raising before the
        #                    caller can use ``result.state``.
        #   True           - densify, or raise: an explicit request is honoured.
        #   False          - never densify (unchanged).
        densify_opt = kwargs.get("densify", None)
        densify = (
            circuit.n_qubits <= _MPS_DENSIFY_MAX_QUBITS
            if densify_opt is None
            else bool(densify_opt)
        )
        dag = circuit.to_ir()

        state = dag.simulate_to_state("mps", "cpu", bond_dim)
        _check_mps_truncation(state, bond_dim)

        # D10: lazy-SWAP routing used to leave qubits at their new physical
        # sites, so State.sample / State.numpy reported site order and this
        # handle remapped them.  Cores that advertise WIRE_ORDER_READOUT do
        # that remap inside the kernel, and PermutedMPSState then passes the
        # readouts through unchanged (it branches on the flag).  Kept so an
        # older _sf_core still gets qubit order, and so perm() stays readable.
        mps_perm = _mps_perm_for_sampling(dag, circuit, bond_dim, state)
        if mps_perm is not None:
            state = PermutedMPSState(state, mps_perm)

        if shots > 0:
            counts = state.sample(shots, seed)
            counts = _apply_readout_to_counts(
                counts, kwargs.get("noise_model", None), seed
            )
        else:
            counts = {}

        sv = None
        if shots == 0 and densify:
            if circuit.n_qubits > _MPS_DENSIFY_MAX_QUBITS:
                raise MemoryError(
                    "MPS simulation with shots=0 densifies the state into a full "
                    f"2^{circuit.n_qubits}-amplitude statevector "
                    f"(≈ {2 ** circuit.n_qubits * 16 / 2**30:.1f} GiB). "
                    "Use shots>0 to sample directly from the tensor network instead."
                )
            try:
                # Fast path: densify the uncanonicalized MPS evolution
                # (sparse-prefix for area-law states, GEMM sweep otherwise)
                # instead of re-contracting the canonical handle. Same
                # amplitudes up to floating-point reassociation (~1e-15).
                # ``MPSState.to_statevector`` reports qubit order on cores
                # with the WIRE_ORDER_READOUT flag (and is wrapped by
                # superfermion._fixes to do the same on older ones), so no
                # perm is applied here.
                sv = np.asarray(dag.evolve_mps(bond_dim).to_statevector())
            except Exception:
                try:
                    # ``PermutedMPSState.numpy`` unpermutes only for pre-flag
                    # cores; a flag-aware permuted handle and a bare State
                    # handle (identity routing) are already in qubit order.
                    sv = state.numpy()
                except Exception:
                    pass
            if sv is not None:
                # The MPS handle returns the raw survivor vector: after
                # truncation its norm² is Π(1−ε) < 1.  Present the physical
                # state (sample() normalizes before measuring); the raw
                # truncation truth stays in the RuntimeWarning above and in
                # ``state.truncation_report()``.
                nrm = float(np.sqrt(np.real(np.vdot(sv, sv))))
                if nrm > 0.0:
                    sv = sv / nrm

        if shots > 0:
            probabilities = {k: v / shots for k, v in counts.items()}
        elif sv is not None:
            # Eager small dict, lazy large dict (same pattern as the
            # statevector path): building 2^n formatted strings eagerly
            # dominates runtime past ~12 qubits. LazyDict is a dict
            # subclass, so access semantics are unchanged.
            nq = circuit.n_qubits

            def _exact_mps_probabilities() -> dict[str, float]:
                probs = np.abs(sv) ** 2
                return {
                    format(i, f"0{nq}b"): float(p)
                    for i, p in enumerate(probs)
                    if p > 1e-15
                }

            probabilities = (
                _exact_mps_probabilities()
                if nq <= _EAGER_PROBS_MAX_QUBITS
                else LazyDict(_exact_mps_probabilities)
            )
        else:
            probabilities = {}
            if shots == 0 and densify_opt is None:
                warnings.warn(
                    "method='mps' with shots=0 at n=%d did not densify the "
                    "state (the 2^n amplitudes would need %.1f GiB); returning "
                    "the tensor-network handle only. Read counts with shots>0, "
                    "or pass densify=True to force the densification "
                    "(MemoryError) / densify=False to silence this."
                    % (
                        circuit.n_qubits,
                        2 ** circuit.n_qubits * 16 / 2**30,
                    ),
                    RuntimeWarning,
                    stacklevel=3,
                )

        return RunResult(
            counts=counts,
            probabilities=probabilities,
            state=state,
            statevector=sv,
            shots=shots,
            circuit=circuit,
            metadata={
                "backend": "rust-cpu",
                "method": "mps",
                "bond_dim": bond_dim,
                "densified": sv is not None,
                **({"mps_perm": mps_perm} if mps_perm is not None else {}),
            },
        )

    def _run_density_matrix(self, circuit: Circuit, shots: int, **kwargs: Any) -> RunResult:
        """Density matrix simulation — Rust core for both noiseless and noisy paths."""
        from superfermion.backends.density_matrix import (
            _apply_readout_noise,
            _dm_keys,
            _dm_to_probs,
            _sample_dm,
        )
        noise_model = kwargs.get("noise_model", None)
        seed = kwargs.get("seed", 42)
        n = circuit.n_qubits
        rng = np.random.default_rng(seed)

        dag = circuit.to_ir()

        if noise_model is not None and noise_model.has_noise:
            noise_ops = noise_model.to_rust_kraus_ops(n)
            noise_ops_2q = (
                noise_model.to_rust_kraus_ops_2q()
                if hasattr(noise_model, "to_rust_kraus_ops_2q")
                else []
            )
            # Per-pair 2q targets (Qiskit add_quantum_error parity) are only
            # sent when a channel actually carries one, so builds without the
            # extra binding argument keep working unchanged.
            noise_2q_targets = None
            if getattr(noise_model, "has_targeted_2q", False):
                noise_2q_targets = noise_model.to_rust_kraus_ops_2q_targets()
            # Per-instruction filters (Qiskit add_quantum_error parity) ride
            # the same optional-argument ladder: they are only sent when a
            # channel actually carries one, so unfiltered runs keep the
            # historical call and its exact code path.
            noise_1q_instrs = None
            if getattr(noise_model, "has_targeted_1q", False):
                noise_1q_instrs = noise_model.to_rust_kraus_ops_1q_instructions(n)
            noise_2q_instrs = None
            if getattr(noise_model, "has_targeted_2q_instructions", False):
                noise_2q_instrs = noise_model.to_rust_kraus_ops_2q_instructions()
            # Cycle-aware (spectator) crosstalk: only sent when a channel is
            # actually spectator-placed, so ordinary models keep the
            # historical call and skip the core's cycle bookkeeping.
            noise_2q_modes = None
            if hasattr(noise_model, "to_rust_kraus_2q_modes"):
                noise_2q_modes = noise_model.to_rust_kraus_2q_modes()
            if noise_ops or noise_ops_2q:
                # Native handle: the noisy DM data stays in Rust and is moved
                # into the State handle (zero-copy), avoiding the numpy
                # round-trip (simulate_dm_noisy -> from_dm). Prefers the
                # single-buffer view binding (handle and public rho share one
                # 4^n buffer — halves DM peak memory); older wheels fall back
                # to the two-buffer state binding, then the vec + Python
                # proxy. 2q channels, their per-pair targets and the opt-in
                # gate placement ride along on builds that support them
                # (helpers warn + degrade instead of silently changing
                # semantics otherwise).
                state, rho = _dm_noisy_state_and_rho(
                    dag,
                    noise_ops,
                    noise_ops_2q,
                    n,
                    getattr(noise_model, "placement", "touch"),
                    noise_2q_targets,
                    noise_1q_instrs,
                    noise_2q_instrs,
                    noise_2q_modes,
                )
                noisy_state_ready = True
            else:
                # Readout-only noise: the quantum state is unchanged, so the
                # Rust handle is kept (unchanged-path contract). Single
                # evolution + in-Rust rho gather — see _dm_clean_state_and_rho.
                state, rho = _dm_clean_state_and_rho(dag, n)
                noisy_state_ready = False
        else:
            # Clean run: one native evolution (the historical path evolved
            # twice — simulate_dm() plus simulate_to_state("density_matrix")
            # — and rebuilt rho in numpy). See _dm_clean_state_and_rho.
            state, rho = _dm_clean_state_and_rho(dag, n)
            noisy_state_ready = False

        probs = _dm_to_probs(rho)
        # Hermitian rho: Tr(rho²) = Σ|rho_ij|² — Frobenius norm squared,
        # O(d²) instead of the O(d³) rho @ rho matmul. np.vdot conjugates
        # its first argument, so one BLAS pass replaces abs+square+sum.
        purity = float(np.vdot(rho, rho).real)
        # rho is the public big-endian rho; keys follow the shared
        # little-endian convention (qubit q = bit q), like every other
        # method — see _dm_keys.
        keys = _dm_keys(n)
        probabilities = {
            keys[i]: float(p)
            for i, p in enumerate(probs) if p > 1e-12
        }

        counts: dict[str, int] = {}
        if shots > 0:
            counts = _sample_dm(rho, shots, rng)
            if noise_model is not None and noise_model._readout_p > 0:
                counts = _apply_readout_noise(counts, noise_model._readout_p, rng)

        return RunResult(
            counts=counts,
            probabilities=probabilities,
            state=state,
            statevector=None,
            shots=shots,
            circuit=circuit,
            metadata={
                "backend": "rust-cpu",
                "method": "density_matrix",
                "purity": purity,
                "density_matrix": rho,
                "n_qubits": n,
                "probabilities": probabilities,
                # Private marker: tells _execute_with_noisy_state that the
                # state handle is already backed by the noisy rho, so its
                # rebuild (from_dm round-trip) is skipped. Popped by the
                # wrapper and never user-visible.
                **({"_sf_noisy_state_ready": True} if noisy_state_ready else {}),
            },
        )

    def _run_stabilizer(self, circuit: Circuit, shots: int, **kwargs: Any) -> RunResult:
        """Stabilizer simulation for Clifford circuits."""
        seed = kwargs.get("seed", 42)
        # Tableau cap lives in crates/sf-ir/src/stabilizer.rs (word-packed
        # dynamic rows; raised 1024 -> 4096). Keep this guard in sync and
        # raise ValueError instead of the uncatchable PanicException.
        if circuit.n_qubits > 4096:
            raise ValueError(
                "method='stabilizer' supports at most 4096 qubits "
                f"(got {circuit.n_qubits}): the Rust tableau cap.\n"
                "  Use method='mps' or method='statevector' for larger "
                "circuits."
            )

        # Compiled-state cache: the tableau depends only on the gate list, so
        # repeated sf.run() calls reuse it (the circuit invalidates caches
        # automatically when it gains gates).  ``getattr`` guards keep this
        # working for circuit objects from older pickles.
        cache_key = ("sf_stabilizer_state", None)
        cache_get = getattr(circuit, "_engine_cache_get", None)
        state = cache_get(cache_key) if cache_get is not None else None
        use_python_tableau = False
        if state is None:
            dag = circuit.to_ir()
            try:
                state = dag.simulate_to_state("stabilizer")
            except (ValueError, RuntimeError) as e:
                # The Rust static tableau rejects a few Clifford gates
                # (SXDG, ECR) with the same ValueError shape as the
                # statevector's unsupported-gate errors.  Replay those
                # circuits on the pure-Python Clifford tableau instead of
                # misreporting them as non-Clifford.
                if _python_stabilizer_supported(circuit):
                    use_python_tableau = True
                    state = None
                else:
                    raise RuntimeError(
                        "Circuit contains non-Clifford gates — cannot use method='stabilizer'.\n"
                        "  Use method='statevector' or method='mps' instead."
                    ) from e
            except BaseException as e:  # noqa: BLE001 - PanicException escapes Exception
                if type(e).__name__ == "PanicException":
                    raise ValueError(
                        f"method='stabilizer' failed in the Rust tableau: {e}.\n"
                        "  The tableau supports at most 4096 qubits; use "
                        "method='mps' or 'statevector' for larger circuits."
                    ) from e
                raise
            if not use_python_tableau:
                cache_put = getattr(circuit, "_engine_cache_put", None)
                if cache_put is not None:
                    cache_put(cache_key, state)

        if shots > 0:
            if use_python_tableau:
                from superfermion.devices._stabilizer_traj import (
                    simulate_dynamic_stabilizer,
                )

                counts = simulate_dynamic_stabilizer(circuit, shots, seed)
            else:
                counts = state.sample(shots, seed)
            # The Rust tableau sampler emits the shared little-endian keys
            # directly (qubit q = bit q of int(key, 2)), matching
            # statevector / MPS / density-matrix reads; no re-keying needed.
            counts = _apply_readout_to_counts(
                counts, kwargs.get("noise_model", None), seed
            )
            # Probabilities are a derived view of counts — defer the dict
            # (as the statevector / MPS paths do) until first read.
            probabilities: Any = LazyDict(
                lambda: {k: v / shots for k, v in counts.items()}
            )
            probability_path = "sampled-counts"
        else:
            counts = {}
            probabilities = {}
            # D4: the stabilizer tableau cannot enumerate |c|², and the old
            # empty dict was indistinguishable from "no outcomes".  Read the
            # exact table from a statevector pass (Clifford circuits are
            # cheap there up to the cap) and keep the tableau as the handle.
            if circuit.n_qubits > _STAB_PROBS_MAX_QUBITS:
                raise ValueError(
                    "method='stabilizer' with shots=0 needs the full "
                    f"probability table, which is a 2^n vector; capped at "
                    f"{_STAB_PROBS_MAX_QUBITS} qubits "
                    f"(got {circuit.n_qubits}). Use shots>0 to sample "
                    "without building the table, or method='mps'."
                )
            nq = circuit.n_qubits
            fallback_state = circuit.to_ir().simulate_to_state(
                "statevector", "cpu"
            )
            if state is None:
                state = fallback_state
            amplitudes = np.asarray(fallback_state.numpy(), dtype=np.complex128)

            def _stab_probabilities() -> dict[str, float]:
                probs = np.abs(amplitudes) ** 2
                return {
                    format(i, f"0{nq}b"): float(p)
                    for i, p in enumerate(probs)
                    if p > 1e-15
                }

            probabilities = (
                _stab_probabilities()
                if nq <= _EAGER_PROBS_MAX_QUBITS
                else LazyDict(_stab_probabilities)
            )
            probability_path = "statevector-fallback"

        return RunResult(
            counts=counts,
            probabilities=probabilities,
            state=state,
            statevector=None,
            shots=shots,
            circuit=circuit,
            metadata={
                "backend": (
                    "python-stabilizer" if use_python_tableau else "rust-cpu"
                ),
                "method": "stabilizer",
                "n_qubits": circuit.n_qubits,
                "probability_path": probability_path,
                **(
                    {"sample_path": "python-stabilizer-tableau"}
                    if use_python_tableau
                    else {}
                ),
            },
        )

    def _prepare_dag(self, circuit: Circuit):
        """Decompose unsupported gates and build the Rust IR DAG."""
        _rust_decomp_gates = (
            "CRY", "CH", "U1", "U2", "U3",
        )
        needs_decomp = any(
            g.name.upper() in _rust_decomp_gates
            for g in circuit._gates
        )

        if needs_decomp:
            from superfermion.backends.turbo import decompose_for_rust, fuse_all_gates
            decomposed = Circuit(circuit.n_qubits, n_cbits=circuit.n_cbits)
            decomposed._gates = decompose_for_rust(circuit._gates)
            if getattr(circuit, "_has_large_unitary", False):
                decomposed._has_large_unitary = True
            fused = fuse_all_gates(decomposed)
            if getattr(circuit, "_has_large_unitary", False):
                fused._has_large_unitary = True
            return fused.to_ir()
        else:
            return circuit.to_ir()

    def __repr__(self) -> str:
        return f"RustDevice(hardware='{self._hardware}', method='{self._method}')"


# ─────────────────────────────────────────────────────────────────────────
# Additive fix: noisy density-matrix state handle.
#
# `_run_density_matrix` builds `RunResult.state` via
# `dag.simulate_to_state("density_matrix")`, which has no noise path, so
# the state handle (and therefore `RunResult.expectation()`/`variance()`,
# `state.purity()`, ...) silently reflected the *noiseless* state whenever
# a gate-noise model was applied.  The noisy rho is already computed
# correctly and stored in `result.metadata["density_matrix"]`; when gate
# noise is present, swap the handle for one backed by that noisy rho.
# Preferred: the native `State.from_dm` binding (rebuilt wheels only).
# Fallback: `NoisyDensityMatrixState`, a pure-Python drop-in handle.
# No code above is modified.
# ─────────────────────────────────────────────────────────────────────────
def _execute_with_noisy_state(execute):
    """Wrap ``RustDevice.execute`` so noisy density-matrix runs return a
    state handle backed by the noisy rho (see module-level note)."""

    def wrapper(self, circuit: Circuit, shots: int = 1000, **kwargs: Any) -> RunResult:
        result = execute(self, circuit, shots, **kwargs)
        noise_model = kwargs.get("noise_model", None)
        has_gate_noise = bool(
            noise_model is not None
            and (getattr(noise_model, "_1q_kraus", None) or getattr(noise_model, "_2q_kraus", None))
        )
        if (
            has_gate_noise
            and self._method == "density_matrix"
            and result.state is not None
            and "density_matrix" in result.metadata
            and not result.metadata.pop("_sf_noisy_state_ready", False)
        ):
            n_qubits = result.metadata.get("n_qubits", circuit.n_qubits)
            from superfermion.devices.noisy_dm_state import (
                NoisyDensityMatrixState,
                _to_little_endian,
            )
            rho_le = _to_little_endian(
                np.asarray(result.metadata["density_matrix"]), n_qubits
            )
            try:
                # Native handle (Design B): `State.from_dm` exists only on
                # wheels rebuilt with the additive Rust binding; older
                # wheels fall back to the pure-Python proxy below.
                from superfermion._sf_core import State as _RustState
                result.state = _RustState.from_dm(
                    np.ascontiguousarray(rho_le.ravel(), dtype=np.complex128),
                    n_qubits,
                )
            except (ImportError, AttributeError):
                result.state = NoisyDensityMatrixState(rho_le, n_qubits, device="cpu")
        return result

    return wrapper


RustDevice.execute = _execute_with_noisy_state(RustDevice.execute)
