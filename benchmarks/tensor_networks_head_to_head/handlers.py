"""Per-engine benchmark handlers (Python engines) for the head-to-head suite.

Each handler prepares engine state outside the timed region, then exposes
``sample() -> (dt_s, metrics)`` which executes exactly the pre-registered timed
scope for its workload row. Correctness checks are evaluated centrally by the
worker/orchestrator/report using manifest checks (never inside handlers).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
if str(BENCH_DIR.parents[2]) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR.parents[2]))

import common as C
import prepare_inputs as P

__all__ = ["NotOffered", "create_handler", "engine_info"]


class NotOffered(Exception):
    """Raised when an engine intentionally does not offer a workload."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _sf():
    import superfermion as sf

    return sf


def _tn():
    import superfermion.tensor_networks as tn

    return tn


def load_gates(inputs_dir: Path, key: str) -> List[Dict[str, Any]]:
    data = C.load_json(Path(inputs_dir) / "gates" / f"{key}.json")
    return data["gates"]


def load_ref(inputs_dir: Path, rel: str) -> np.ndarray:
    return np.fromfile(Path(inputs_dir) / rel, dtype="<c16").astype(np.complex128)


def load_grid(inputs_dir: Path, key: str, Lx: int, Ly: int) -> List[List[np.ndarray]]:
    z = np.load(Path(inputs_dir) / "grids" / f"{key}.npz")
    return [
        [np.asarray(z[f"a_{x}_{y}"], dtype=np.complex128) for y in range(Ly)]
        for x in range(Lx)
    ]


def needed_metrics(row: Dict[str, Any]) -> set:
    out = {str(c["metric"]) for c in row.get("checks", [])}
    at = row.get("accuracy_target")
    if at:
        out.add(str(at["metric"]))
    return out


def engine_info(engine: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {"engine": engine, "framework": None, "version": None}
    try:
        if engine in ("sf_core", "sf_additive"):
            sf = _sf()
            info["framework"] = "superfermion"
            info["version"] = getattr(sf, "__version__", None)
            info["module_path"] = str(Path(sf.__file__).resolve())
        elif engine == "aer":
            import qiskit

            import qiskit_aer

            info["framework"] = "qiskit_aer"
            info["version"] = str(qiskit_aer.__version__)
            info["qiskit_version"] = str(qiskit.__version__)
        elif engine in ("quimb", "quimb_generic"):
            import quimb

            info["framework"] = "quimb"
            info["version"] = str(quimb.__version__)
        elif engine == "tenpy":
            import tenpy

            info["framework"] = "tenpy"
            info["version"] = str(tenpy.__version__)
        elif engine == "tensornetwork":
            import tensornetwork

            info["framework"] = "tensornetwork"
            info["version"] = str(tensornetwork.__version__)
        elif engine == "pennylane":
            import pennylane as qml

            info["framework"] = "pennylane"
            info["version"] = str(qml.__version__)
        elif engine == "cirq":
            import cirq

            info["framework"] = "cirq"
            info["version"] = str(cirq.__version__)
        elif engine == "sf_generic":
            sf = _sf()
            info["framework"] = "superfermion"
            info["version"] = getattr(sf, "__version__", None)
            info["module_path"] = str(Path(sf.__file__).resolve())
        else:
            info["framework"] = engine
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _qtn_pauli_mats() -> Dict[str, np.ndarray]:
    return {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }


def qtn_pauli_sum_mpo(qtn, terms: Dict[str, float]):
    """Direct-sum Pauli-term MPO builder for quimb (pre-registered generic lane)."""
    mats = _qtn_pauli_mats()
    total = None
    for lab, coeff in terms.items():
        ops = [mats[ch].copy() for ch in lab]
        if complex(coeff) != 1.0 + 0j:
            ops[0] = complex(coeff) * ops[0]
        term = qtn.MPO_product_operator(ops)
        total = term if total is None else total + term
    return total


def _tenpy_layers(site, gates: List[Dict[str, Any]]) -> List[List[Tuple[int, Any]]]:
    """Group gate list into brick layers with prepared np_conserved operators."""
    import tenpy.linalg.np_conserved as npc

    layers: List[List[Tuple[int, Any]]] = []
    cur: List[Tuple[int, Any]] = []
    cur_has_2q = False
    for g in gates:
        U = C.gate_matrix(g["name"], g.get("params", []))
        q = [int(x) for x in g["qubits"]]
        if len(q) == 1:
            if cur_has_2q:
                layers.append(cur)
                cur = []
                cur_has_2q = False
            op = npc.Array.from_ndarray(
                np.ascontiguousarray(U), [site.leg, site.leg.conj()], labels=["p", "p*"]
            )
            cur.append((q[0], op))
        elif len(q) == 2:
            if q[0] > q[1]:
                raise ValueError("tenpy handler expects ascending two-qubit gate order")
            Uq = C.quimb_gate(U, 2).reshape(2, 2, 2, 2)
            op = npc.Array.from_ndarray(
                np.ascontiguousarray(Uq),
                [site.leg, site.leg, site.leg.conj(), site.leg.conj()],
                labels=["p0", "p1", "p0*", "p1*"],
            )
            cur.append((q[0], op))
            cur_has_2q = True
        else:
            raise ValueError("tenpy handler supports 1- and 2-qubit gates only")
    if cur:
        layers.append(cur)
    return layers


def _aer_add_gate(qc, name: str, q: List[int], params: List[float]) -> None:
    name = name.lower()
    if name == "h":
        qc.h(q[0])
    elif name == "x":
        qc.x(q[0])
    elif name == "z":
        qc.z(q[0])
    elif name == "ry":
        qc.ry(float(params[0]), q[0])
    elif name == "rzz":
        qc.rzz(float(params[0]), q[0], q[1])
    elif name in ("cp", "cphase"):
        qc.cp(float(params[0]), q[0], q[1])
    elif name == "cz":
        qc.cz(q[0], q[1])
    elif name in ("cx", "cnot"):
        qc.cx(q[0], q[1])
    elif name == "swap":
        qc.swap(q[0], q[1])
    else:
        raise ValueError(f"unsupported aer gate {name!r}")


def _state_metrics(v: Any, ref_probs: np.ndarray) -> Tuple[float, float]:
    vec = np.asarray(v, dtype=np.complex128).reshape(-1)
    ns = float(np.real(np.vdot(vec, vec)))
    a = np.abs(vec) ** 2
    s = float(a.sum())
    p = a / s if s > 0 else a
    tvd = float(0.5 * np.sum(np.abs(p - ref_probs)))
    return ns, tvd


class BaseHandler:
    engine = ""

    def __init__(self, engine: str, row: Dict[str, Any], inputs_dir: Any) -> None:
        self.engine = str(engine)
        self.row = row
        self.params = dict(row.get("params", {}))
        self.inputs_dir = Path(inputs_dir)
        self.needed = needed_metrics(row)

    def prepare(self) -> None:
        return None

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# MPS: circuit expectations (all native MPS engines)
# ---------------------------------------------------------------------------

class MpsExpectationHandler(BaseHandler):
    def __init__(self, engine, row, inputs_dir):
        super().__init__(engine, row, inputs_dir)
        p = self.params
        self.n = int(p["n"])
        self.bond = int(p["bond"])
        self.gates = load_gates(self.inputs_dir, p["gates_key"])
        self.need_zz = "zz" in self.needed
        self.need_z0 = "z0" in self.needed

    def prepare(self) -> None:
        n, bond, gates = self.n, self.bond, self.gates
        if self.engine == "sf_core":
            sf = _sf()
            self._sf = sf
            c = P.sf_circuit_from_gates(sf, n, gates)
            self._ir = c.to_ir()
            self._obs_zz = [([3] + [0] * (n - 2) + [3], 1.0, 0.0)]
            self._obs_z0 = [([3] + [0] * (n - 1), 1.0, 0.0)]
        elif self.engine == "sf_additive":
            self._ops = [
                (C.gate_matrix(g["name"], g.get("params", [])), [int(q) for q in g["qubits"]])
                for g in gates
            ]
        elif self.engine == "aer":
            import qiskit_aer  # noqa: F401
            from qiskit import QuantumCircuit
            from qiskit.quantum_info import Pauli
            from qiskit_aer import AerSimulator

            qc = QuantumCircuit(n)
            for g in gates:
                _aer_add_gate(qc, g["name"], [int(x) for x in g["qubits"]], g.get("params", []))
            if self.need_zz:
                qc.save_expectation_value(
                    Pauli("Z" + "I" * (n - 2) + "Z"), list(range(n)), label="zz"
                )
            if self.need_z0:
                qc.save_expectation_value(
                    Pauli("I" * (n - 1) + "Z"), list(range(n)), label="z0"
                )
            self._qc = qc
            self._sim = AerSimulator(
                method="matrix_product_state",
                matrix_product_state_max_bond_dimension=bond,
            )
        elif self.engine == "quimb":
            import quimb as qu
            import quimb.tensor as qtn

            self._qtn = qtn
            self._pauli_zz = qu.pauli("Z") & qu.pauli("Z")
            self._pauli_z = qu.pauli("Z")
            self._ops = [
                (
                    C.quimb_gate(
                        C.gate_matrix(g["name"], g.get("params", [])), len(g["qubits"])
                    ),
                    [int(q) for q in g["qubits"]],
                )
                for g in gates
            ]
        elif self.engine == "tenpy":
            from tenpy.networks.mps import MPS as TMPS
            from tenpy.networks.site import SpinHalfSite

            self._TMPS = TMPS
            self._site = SpinHalfSite(conserve=None)
            self._sites = [self._site] * n
            self._layers = _tenpy_layers(self._site, gates)
        else:
            raise ValueError(f"unsupported mps expectation engine {self.engine!r}")

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        n, bond = self.n, self.bond
        metrics: Dict[str, Any] = {}
        if self.engine == "sf_core":
            t0 = time.perf_counter()
            st = self._ir.simulate_to_state("mps", "cpu", bond)
            if self.need_zz:
                metrics["zz"] = C.real_scalar(st.expectation(self._obs_zz))
            if self.need_z0:
                metrics["z0"] = C.real_scalar(st.expectation(self._obs_z0))
            dt = time.perf_counter() - t0
        elif self.engine == "sf_additive":
            MPS = _tn().MPS
            t0 = time.perf_counter()
            psi = MPS.zero_state(n)
            for U, q in self._ops:
                psi.apply_gate(U, q, max_bond=bond, cutoff=0.0)
            if self.need_zz:
                metrics["zz"] = C.real_scalar(psi.expectation("Z" + "I" * (n - 2) + "Z"))
            if self.need_z0:
                metrics["z0"] = C.real_scalar(psi.expectation("Z" + "I" * (n - 1)))
            dt = time.perf_counter() - t0
        elif self.engine == "aer":
            t0 = time.perf_counter()
            res = self._sim.run(self._qc, shots=1, seed_simulator=5).result()
            data = res.data(0)
            if self.need_zz:
                metrics["zz"] = C.real_scalar(data["zz"])
            if self.need_z0:
                metrics["z0"] = C.real_scalar(data["z0"])
            dt = time.perf_counter() - t0
        elif self.engine == "quimb":
            qtn = self._qtn
            t0 = time.perf_counter()
            psi = qtn.MPS_computational_state("0" * n)
            info = {}
            for Uq, q in self._ops:
                psi.gate_(
                    Uq,
                    where=q,
                    contract="swap+split",
                    max_bond=bond,
                    cutoff=0.0,
                    info=info,
                )
            if self.need_zz:
                metrics["zz"] = C.real_scalar(
                    psi.local_expectation_exact(
                        self._pauli_zz, where=[0, n - 1], optimize="auto"
                    )
                )
            if self.need_z0:
                metrics["z0"] = C.real_scalar(
                    psi.local_expectation_exact(self._pauli_z, where=[0], optimize="auto")
                )
            dt = time.perf_counter() - t0
        elif self.engine == "tenpy":
            t0 = time.perf_counter()
            p = self._TMPS.from_product_state(self._sites, ["up"] * n, bc="finite")
            for layer in self._layers:
                for qi, op in layer:
                    p.apply_local_op(qi, op, unitary=True, renormalize=False)
                p.compress_svd({"chi_max": bond, "svd_min": 1e-14})
            if self.need_zz:
                metrics["zz"] = 4.0 * C.real_scalar(
                    p.expectation_value_term([("Sz", 0), ("Sz", n - 1)])
                )
            if self.need_z0:
                metrics["z0"] = 2.0 * C.real_scalar(p.expectation_value_term([("Sz", 0)]))
            dt = time.perf_counter() - t0
        else:
            raise ValueError(self.engine)
        return float(dt), metrics


# ---------------------------------------------------------------------------
# MPS: bond-dimension sweep with dense TVD vs exact statevector (n=16)
# ---------------------------------------------------------------------------

class MpsBondTvdHandler(BaseHandler):
    def __init__(self, engine, row, inputs_dir):
        super().__init__(engine, row, inputs_dir)
        p = self.params
        self.n = int(p["n"])
        self.chi = int(p["chi"])
        self.gates = load_gates(self.inputs_dir, p["gates_key"])
        self.ref_file = p["ref_file"]
        self.ref_probs = None

    def prepare(self) -> None:
        n, chi, gates = self.n, self.chi, self.gates
        ref = load_ref(self.inputs_dir, self.ref_file)
        self.ref_probs = C.probabilities(ref, normalize_in=True)
        if self.engine == "sf_core":
            sf = _sf()
            c = P.sf_circuit_from_gates(sf, n, gates)
            self._ir = c.to_ir()
        elif self.engine == "sf_additive":
            self._ops = [
                (C.gate_matrix(g["name"], g.get("params", [])), [int(q) for q in g["qubits"]])
                for g in gates
            ]
        elif self.engine == "aer":
            import qiskit_aer  # noqa: F401
            from qiskit import QuantumCircuit
            from qiskit_aer import AerSimulator

            qc = QuantumCircuit(n)
            for g in gates:
                _aer_add_gate(qc, g["name"], [int(x) for x in g["qubits"]], g.get("params", []))
            qc.save_statevector(label="sv")
            self._qc = qc
            self._sim = AerSimulator(
                method="matrix_product_state",
                matrix_product_state_max_bond_dimension=chi,
            )
        elif self.engine == "quimb":
            import quimb.tensor as qtn

            self._qtn = qtn
            self._ops = [
                (
                    C.quimb_gate(
                        C.gate_matrix(g["name"], g.get("params", [])), len(g["qubits"])
                    ),
                    [int(q) for q in g["qubits"]],
                )
                for g in gates
            ]
            self._rev = C.rev_idx(n)
        elif self.engine == "tenpy":
            from tenpy.networks.mps import MPS as TMPS
            from tenpy.networks.site import SpinHalfSite

            self._TMPS = TMPS
            self._site = SpinHalfSite(conserve=None)
            self._sites = [self._site] * n
            self._layers = _tenpy_layers(self._site, gates)
            self._rev_axes = tuple(range(n - 1, -1, -1))
        else:
            raise ValueError(f"unsupported tvd engine {self.engine!r}")

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        n, chi = self.n, self.chi
        if self.engine == "sf_core":
            t0 = time.perf_counter()
            st = self._ir.simulate_to_state("mps", "cpu", chi)
            v = np.asarray(st.numpy(), dtype=np.complex128).reshape(-1)
            ns, tvd = _state_metrics(v, self.ref_probs)
            dt = time.perf_counter() - t0
        elif self.engine == "sf_additive":
            MPS = _tn().MPS
            t0 = time.perf_counter()
            psi = MPS.zero_state(n)
            for U, q in self._ops:
                psi.apply_gate(U, q, max_bond=chi, cutoff=0.0)
            v = np.asarray(psi.to_statevector(), dtype=np.complex128).reshape(-1)
            ns, tvd = _state_metrics(v, self.ref_probs)
            dt = time.perf_counter() - t0
        elif self.engine == "aer":
            t0 = time.perf_counter()
            res = self._sim.run(self._qc, shots=1, seed_simulator=5).result()
            v = np.asarray(res.data(0)["sv"], dtype=np.complex128).reshape(-1)
            ns, tvd = _state_metrics(v, self.ref_probs)
            dt = time.perf_counter() - t0
        elif self.engine == "quimb":
            qtn = self._qtn
            t0 = time.perf_counter()
            psi = qtn.MPS_computational_state("0" * n)
            info = {}
            for Uq, q in self._ops:
                psi.gate_(
                    Uq,
                    where=q,
                    contract="swap+split",
                    max_bond=chi,
                    cutoff=0.0,
                    info=info,
                )
            dense = np.asarray(psi.to_dense(), dtype=np.complex128).reshape(-1)
            v = dense[self._rev]
            ns, tvd = _state_metrics(v, self.ref_probs)
            dt = time.perf_counter() - t0
        elif self.engine == "tenpy":
            t0 = time.perf_counter()
            p = self._TMPS.from_product_state(self._sites, ["up"] * n, bc="finite")
            for layer in self._layers:
                for qi, op in layer:
                    p.apply_local_op(qi, op, unitary=True, renormalize=False)
                p.compress_svd({"chi_max": chi, "svd_min": 1e-14})
            arr = p.get_theta(0, n).to_ndarray()[0, ..., 0]
            v = np.asarray(arr, dtype=np.complex128).transpose(self._rev_axes).reshape(-1)
            ns, tvd = _state_metrics(v, self.ref_probs)
            dt = time.perf_counter() - t0
        else:
            raise ValueError(self.engine)
        metrics: Dict[str, Any] = {}
        if "norm_sq" in self.needed:
            metrics["norm_sq"] = float(ns)
        if "tvd" in self.needed:
            metrics["tvd"] = float(tvd)
        return float(dt), metrics


# ---------------------------------------------------------------------------
# MPO: build / expectation / apply (specialized + generic builders)
# ---------------------------------------------------------------------------

class MpoHandler(BaseHandler):
    def __init__(self, engine, row, inputs_dir):
        super().__init__(engine, row, inputs_dir)
        p = self.params
        self.n = int(p["n"])
        self.builder = str(p["builder"])
        self.terms_kind = str(p.get("terms_kind", "heisenberg"))
        self.coupling = float(p.get("coupling", 0.25))
        self.zz = float(p.get("zz", 1.0))
        self.x = float(p.get("x", 0.5))
        self.max_bond = int(p.get("max_bond", 32))
        self.cutoff = float(p.get("cutoff", 1e-14))
        self.op = str(row["op"])

    def _terms(self) -> Dict[str, float]:
        if self.terms_kind == "heisenberg":
            return C.heisenberg_terms(self.n, self.coupling)
        if self.terms_kind == "tfim":
            return C.tfim_terms(self.n, self.zz, self.x)
        raise ValueError(self.terms_kind)

    def prepare(self) -> None:
        n = self.n
        if self.engine == "sf_additive":
            tn = _tn()
            self._MPO = tn.MPO
            self._MPS = tn.MPS
            if self.op != "mpo_build":
                self._H = self._build_sf()
            if self.op in ("mpo_expect", "mpo_apply"):
                self._psi0 = self._MPS.product_state(["0"] * n)
        elif self.engine == "quimb":
            import quimb.tensor as qtn

            self._qtn = qtn
            self._terms_dict = self._terms() if self.builder == "pauli_terms" else None
            if self.op != "mpo_build":
                self._H = self._build_quimb()
            if self.op in ("mpo_expect", "mpo_apply"):
                self._psi0 = qtn.MPS_computational_state("0" * n)
        elif self.engine == "tenpy":
            from tenpy.models.spins import SpinModel
            from tenpy.networks.mps import MPS as TMPS
            from tenpy.networks.site import SpinHalfSite

            self._SpinModel = SpinModel
            self._TMPS = TMPS
            self._site = SpinHalfSite(conserve=None)
            self._sites = [self._site] * n
            self._model_cfg = {
                "L": n, "S": 0.5, "Jx": 1.0, "Jy": 1.0, "Jz": 1.0, "hz": 0,
                "conserve": None, "bc_MPS": "finite", "bc_x": "open",
            }
            if self.op == "mpo_build":
                self._pm0 = TMPS.from_product_state(self._sites, ["up"] * n, bc="finite")
            else:
                self._H = self._build_tenpy()
                self._pm0 = TMPS.from_product_state(self._sites, ["up"] * n, bc="finite")
        else:
            raise ValueError(f"unsupported mpo engine {self.engine!r}")

    def _build_sf(self):
        if self.builder == "heisenberg":
            return self._MPO.heisenberg(self.n, coupling=self.coupling)
        if self.builder == "pauli_terms":
            return self._MPO.from_pauli_terms(self._terms(), self.n)
        raise ValueError(self.builder)

    def _build_quimb(self):
        qtn = self._qtn
        if self.builder == "heisenberg":
            return qtn.MPO_ham_heis(self.n, j=1.0, S=0.5, cyclic=False)
        if self.builder == "pauli_terms":
            return qtn_pauli_sum_mpo(qtn, self._terms_dict)
        raise ValueError(self.builder)

    def _build_tenpy(self):
        return self._SpinModel(self._model_cfg).H_MPO

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        metrics: Dict[str, Any] = {}
        if self.engine == "sf_additive":
            if self.op == "mpo_build":
                t0 = time.perf_counter()
                H = self._build_sf()
                dt = time.perf_counter() - t0
                val = H.expectation(self._MPS.product_state(["0"] * self.n))
                metrics["expectation"] = C.real_scalar(val)
            elif self.op == "mpo_expect":
                t0 = time.perf_counter()
                val = self._H.expectation(self._psi0)
                dt = time.perf_counter() - t0
                metrics["expectation"] = C.real_scalar(val)
            elif self.op == "mpo_apply":
                t0 = time.perf_counter()
                psi = self._MPS.product_state(["0"] * self.n)
                out = self._H.apply(psi, max_bond=self.max_bond, cutoff=self.cutoff)
                dt = time.perf_counter() - t0
                metrics["overlap"] = C.real_scalar(self._psi0.overlap(out))
            else:
                raise ValueError(self.op)
        elif self.engine == "quimb":
            qtn = self._qtn
            if self.op == "mpo_build":
                t0 = time.perf_counter()
                H = self._build_quimb()
                dt = time.perf_counter() - t0
                psi0 = qtn.MPS_computational_state("0" * self.n)
                metrics["expectation"] = C.real_scalar(qtn.expec_TN_1D(psi0, H, psi0))
            elif self.op == "mpo_expect":
                t0 = time.perf_counter()
                val = qtn.expec_TN_1D(self._psi0, self._H, self._psi0)
                dt = time.perf_counter() - t0
                metrics["expectation"] = C.real_scalar(val)
            elif self.op == "mpo_apply":
                t0 = time.perf_counter()
                psi = qtn.MPS_computational_state("0" * self.n)
                ap = self._H.apply(psi, compress=False)
                res = ap.compress(
                    max_bond=self.max_bond, cutoff=self.cutoff, form="flat"
                )
                if res is not None:
                    ap = res
                dt = time.perf_counter() - t0
                metrics["overlap"] = C.real_scalar(self._psi0.overlap(ap))
            else:
                raise ValueError(self.op)
        elif self.engine == "tenpy":
            if self.op == "mpo_build":
                t0 = time.perf_counter()
                H = self._SpinModel(self._model_cfg).H_MPO
                dt = time.perf_counter() - t0
                metrics["expectation"] = C.real_scalar(H.expectation_value(self._pm0))
            elif self.op == "mpo_expect":
                t0 = time.perf_counter()
                val = self._H.expectation_value(self._pm0)
                dt = time.perf_counter() - t0
                metrics["expectation"] = C.real_scalar(val)
            elif self.op == "mpo_apply":
                t0 = time.perf_counter()
                pc = self._TMPS.from_product_state(self._sites, ["up"] * self.n, bc="finite")
                self._H.apply(
                    pc,
                    {
                        "compression_method": "SVD",
                        "trunc_params": {
                            "chi_max": self.max_bond,
                            "svd_min": self.cutoff,
                        },
                    },
                )
                dt = time.perf_counter() - t0
                metrics["overlap"] = C.real_scalar(pc.overlap(self._pm0))
            else:
                raise ValueError(self.op)
        else:
            raise ValueError(self.engine)
        return float(dt), metrics


# ---------------------------------------------------------------------------
# TTN: native Superfermion tree tensor network lanes
# ---------------------------------------------------------------------------

class TtnHandler(BaseHandler):
    def __init__(self, engine, row, inputs_dir):
        super().__init__(engine, row, inputs_dir)
        p = self.params
        self.n = int(p["n"])
        self.bond = int(p.get("bond", 16))
        self.gates_key = p.get("gates_key")
        self.ref_file = p.get("ref_file")
        self.op = str(row["op"])

    def prepare(self) -> None:
        if self.engine != "sf_additive":
            raise ValueError(f"unsupported ttn engine {self.engine!r}")
        tn = _tn()
        self._TTN = tn.TTN
        self._gates = load_gates(self.inputs_dir, self.gates_key)
        self._ops = [
            (C.gate_matrix(g["name"], g.get("params", [])), [int(q) for q in g["qubits"]])
            for g in self._gates
        ]
        self._obs_z0 = "Z" + "I" * (self.n - 1)
        if self.op == "ttn_from_dense":
            self._vec = C.gate_list_dense(self.n, self._gates)
        elif self.op == "ttn_contract":
            self._ref = load_ref(self.inputs_dir, self.ref_file)
        if self.op in ("ttn_contract", "ttn_expect"):
            vec = C.gate_list_dense(self.n, self._gates)
            self._ttn = self._TTN.from_statevector(
                vec, self.n, max_bond=self.bond, cutoff=1e-14
            )

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        TTN = self._TTN
        n = self.n
        metrics: Dict[str, Any] = {}
        if self.op == "ttn_gate":
            t0 = time.perf_counter()
            ttn = TTN.zero_state(n)
            for U, q in self._ops:
                ttn.apply_gate(U, q, max_bond=self.bond, cutoff=0.0)
            dt = time.perf_counter() - t0
            metrics["z0"] = C.real_scalar(ttn.expectation(self._obs_z0))
        elif self.op == "ttn_from_dense":
            t0 = time.perf_counter()
            ttn = TTN.from_statevector(
                self._vec, n, max_bond=self.bond, cutoff=0.0
            )
            dt = time.perf_counter() - t0
            metrics["z0"] = C.real_scalar(ttn.expectation(self._obs_z0))
        elif self.op == "ttn_contract":
            t0 = time.perf_counter()
            v = np.asarray(self._ttn.to_statevector(), dtype=np.complex128).reshape(-1)
            dt = time.perf_counter() - t0
            if "fidelity" in self.needed:
                metrics["fidelity"] = C.normalized_fidelity(self._ref, v)
            if "rel_norm_error" in self.needed:
                metrics["rel_norm_error"] = C.relative_norm_error(self._ref, v)
        elif self.op == "ttn_expect":
            t0 = time.perf_counter()
            val = self._ttn.expectation(self._obs_z0)
            dt = time.perf_counter() - t0
            metrics["z0"] = C.real_scalar(val)
        else:
            raise ValueError(self.op)
        return float(dt), metrics


# ---------------------------------------------------------------------------
# Generic labeled tensor-network contraction (framework builders included)
# ---------------------------------------------------------------------------

class GenericContractHandler(BaseHandler):
    def __init__(self, engine, row, inputs_dir):
        super().__init__(engine, row, inputs_dir)
        self.key = str(self.params["network"])
        self.tensors: List[Tuple[Any, np.ndarray, List[str]]] = []
        self.out_inds: List[str] = []
        self.ref = None

    def prepare(self) -> None:
        if self.engine not in ("sf_generic", "quimb_generic", "tensornetwork"):
            raise ValueError(f"unsupported generic engine {self.engine!r}")
        gen_dir = self.inputs_dir / "generic"
        meta = C.load_json(gen_dir / f"{self.key}.json")
        npz = np.load(gen_dir / f"{self.key}.npz")
        n_tensors = int(meta["num_tensors"])
        labels = meta["labels"]
        self.tensors = [
            (str(i), np.asarray(npz[f"a{i}"], dtype=np.complex128), list(labels[i]))
            for i in range(n_tensors)
        ]
        self.out_inds = list(meta["output_inds"])
        self.ref = load_ref(self.inputs_dir, meta["ref_file"])

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        t0 = time.perf_counter()
        out = P.contract_generic(self.engine, self.tensors, self.out_inds)
        v = np.asarray(out, dtype=np.complex128).reshape(-1)
        dt = time.perf_counter() - t0
        metrics: Dict[str, Any] = {}
        if "fidelity" in self.needed:
            metrics["fidelity"] = C.normalized_fidelity(self.ref, v)
        if "rel_norm_error" in self.needed:
            metrics["rel_norm_error"] = C.relative_norm_error(self.ref, v)
        return float(dt), metrics


# ---------------------------------------------------------------------------
# PEPS 2D: identical random grids (native norm / normalized expectation)
# ---------------------------------------------------------------------------

class PepsGridHandler(BaseHandler):
    def __init__(self, engine, row, inputs_dir):
        super().__init__(engine, row, inputs_dir)
        p = self.params
        self.Lx = int(p["Lx"])
        self.Ly = int(p["Ly"])
        self.grid_key = str(p["grid_key"])
        self.site = int(p.get("site", 0))
        self.op = str(row["op"])
        self._grid_sf = None
        self._grid_quimb = None

    def prepare(self) -> None:
        grid = load_grid(self.inputs_dir, self.grid_key, self.Lx, self.Ly)
        self._grid_sf = grid
        if self.engine == "quimb":
            self._grid_quimb = [
                [np.transpose(grid[x][y], (2, 1, 0, 3, 4)) for y in range(self.Ly)]
                for x in range(self.Lx)
            ]
        elif self.engine == "sf_additive":
            pass
        else:
            raise ValueError(f"unsupported peps grid engine {self.engine!r}")
        self._obs = "".join(
            "Z" if q == self.site else "I" for q in range(self.Lx * self.Ly)
        )

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        metrics: Dict[str, Any] = {}
        if self.engine == "sf_additive":
            tn = _tn()
            obj = tn.PEPS.from_grid(self._grid_sf)
            t0 = time.perf_counter()
            if self.op == "peps_grid_norm":
                val = obj.norm()
            elif self.op == "peps_grid_expect":
                val = obj.expectation(self._obs)
            else:
                raise ValueError(self.op)
            dt = time.perf_counter() - t0
            key = "norm" if self.op == "peps_grid_norm" else "z"
            metrics[key] = C.real_scalar(val)
        elif self.engine == "quimb":
            import quimb as qu
            import quimb.tensor as qtn

            obj = qtn.PEPS(self._grid_quimb)
            t0 = time.perf_counter()
            if self.op == "peps_grid_norm":
                val = obj.norm()
                key = "norm"
            elif self.op == "peps_grid_expect":
                val = obj.local_expectation(
                    qu.pauli("Z"),
                    where=[(self.site // self.Ly, self.site % self.Ly)],
                    max_bond=16,
                    optimize="auto",
                )
                key = "z"
            else:
                raise ValueError(self.op)
            dt = time.perf_counter() - t0
            metrics[key] = C.real_scalar(val)
        else:
            raise ValueError(self.engine)
        return float(dt), metrics


# ---------------------------------------------------------------------------
# PEPS 2D: grid circuit with bond cap + statevector extraction
# ---------------------------------------------------------------------------

class PepsCircuitHandler(BaseHandler):
    def __init__(self, engine, row, inputs_dir):
        super().__init__(engine, row, inputs_dir)
        p = self.params
        self.Lx = int(p["Lx"])
        self.Ly = int(p["Ly"])
        self.n = self.Lx * self.Ly
        self.max_bond = int(p["max_bond"])
        self.cutoff = float(p.get("cutoff", 1e-16))
        self.gates = load_gates(self.inputs_dir, p["gates_key"])
        self.ref_file = str(p["ref_file"])
        self._ref = None

    def prepare(self) -> None:
        n = self.n
        Lx, Ly = self.Lx, self.Ly
        if self.engine not in ("sf_additive", "quimb"):
            raise ValueError(f"unsupported peps circuit engine {self.engine!r}")
        self._ref = load_ref(self.inputs_dir, self.ref_file)
        self._ops_sf = [
            (C.gate_matrix(g["name"], g.get("params", [])), [int(q) for q in g["qubits"]])
            for g in self.gates
        ]
        if self.engine == "quimb":
            import quimb.tensor as qtn

            self._qtn = qtn
            self._ops_quimb = []
            for g in self.gates:
                U = C.gate_matrix(g["name"], g.get("params", []))
                qs = [int(q) for q in g["qubits"]]
                k = len(qs)
                Uq = U if k == 1 else C.quimb_gate(U, 2)
                coords = [(qq // Ly, qq % Ly) for qq in qs]
                self._ops_quimb.append((k, Uq, coords))
            self._qgrid = [
                [np.array([1.0 + 0j, 0.0 + 0j]) for _ in range(Ly)] for _ in range(Lx)
            ]
            self._rev = C.rev_idx(n)

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        Lx, Ly, n = self.Lx, self.Ly, self.n
        if self.engine == "sf_additive":
            tn = _tn()
            t0 = time.perf_counter()
            p = tn.PEPS.zero_state(Lx, Ly)
            for U, q in self._ops_sf:
                p.apply_gate(U, q, max_bond=self.max_bond, cutoff=self.cutoff)
            v = np.asarray(p.to_statevector(), dtype=np.complex128).reshape(-1)
            dt = time.perf_counter() - t0
        elif self.engine == "quimb":
            qtn = self._qtn
            p = qtn.PEPS.product_state(self._qgrid)
            t0 = time.perf_counter()
            for k, Uq, coords in self._ops_quimb:
                if k == 1:
                    p = p.gate(Uq, where=coords, contract=True, inplace=False)
                else:
                    p = p.gate(
                        Uq,
                        where=coords,
                        contract="reduce-split",
                        max_bond=self.max_bond,
                        cutoff=self.cutoff,
                        inplace=False,
                    )
            dense = np.asarray(p.to_dense(), dtype=np.complex128).reshape(-1)
            v = dense[self._rev]
            dt = time.perf_counter() - t0
        else:
            raise ValueError(self.engine)
        metrics: Dict[str, Any] = {}
        if "norm_sq" in self.needed:
            metrics["norm_sq"] = float(np.real(np.vdot(v, v)))
        if "fidelity" in self.needed:
            metrics["fidelity"] = C.normalized_fidelity(self._ref, v)
        if "tvd" in self.needed:
            metrics["tvd"] = C.tvd_amp(self._ref, v)
        return float(dt), metrics


# ---------------------------------------------------------------------------
# PEPS 3D: solo Superfermion native lanes
# ---------------------------------------------------------------------------

class Peps3dHandler(BaseHandler):
    def __init__(self, engine, row, inputs_dir):
        super().__init__(engine, row, inputs_dir)
        self.op = str(row["op"])
        self.site = int(self.params.get("site", 0))
        self.ref_file = self.params.get("ref_file")
        self._ref = None

    def prepare(self) -> None:
        if self.engine != "sf_additive":
            raise ValueError(f"unsupported peps3d engine {self.engine!r}")
        if self.op == "peps3d_dense":
            self._ref = load_ref(self.inputs_dir, self.ref_file)
        self._obs = "".join("Z" if q == self.site else "I" for q in range(8))

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        tn = _tn()
        metrics: Dict[str, Any] = {}
        obj = tn.PEPS3D.random_peps(2, 2, 2, 2, seed=7)
        t0 = time.perf_counter()
        if self.op == "peps3d_norm":
            val = obj.norm()
            dt = time.perf_counter() - t0
            metrics["norm"] = C.real_scalar(val)
        elif self.op == "peps3d_dense":
            v = np.asarray(obj.to_statevector(), dtype=np.complex128).reshape(-1)
            dt = time.perf_counter() - t0
            if "fidelity" in self.needed:
                metrics["fidelity"] = C.normalized_fidelity(self._ref, v)
            if "rel_norm_error" in self.needed:
                metrics["rel_norm_error"] = C.relative_norm_error(self._ref, v)
        elif self.op == "peps3d_expect":
            val = obj.expectation(self._obs)
            dt = time.perf_counter() - t0
            metrics["z0"] = C.real_scalar(val)
        else:
            raise ValueError(self.op)
        return float(dt), metrics


# ---------------------------------------------------------------------------
# MERA: native random constructor and queries (not instance-matched)
# ---------------------------------------------------------------------------

class MeraHandler(BaseHandler):
    def __init__(self, engine, row, inputs_dir):
        super().__init__(engine, row, inputs_dir)
        p = self.params
        self.n = int(p["n"])
        self.bond = int(p.get("bond", 2))
        self.seed = int(p.get("seed", 5))
        self.op = str(row["op"])
        self._z0_dense = None

    def prepare(self) -> None:
        if self.engine not in ("sf_additive", "quimb"):
            raise ValueError(f"unsupported mera engine {self.engine!r}")
        if self.engine == "quimb":
            import quimb as qu
            import quimb.tensor as qtn

            self._qu = qu
            self._qtn = qtn
            self._rev = C.rev_idx(self.n)
        if self.op == "mera_expect":
            obj = self._new_mera()
            if self.engine == "sf_additive":
                v = np.asarray(obj.to_statevector(), dtype=np.complex128).reshape(-1)
            else:
                d = np.asarray(obj.to_dense(), dtype=np.complex128).reshape(-1)
                v = d[self._rev]
            self._z0_dense = C.z_from_little_probs(C.probabilities(v), 0)

    def _new_mera(self):
        if self.engine == "sf_additive":
            return _tn().MERA.random(self.n, self.bond, seed=self.seed)
        self._qu.seed_rand(self.seed)
        return self._qtn.MERA.rand(self.n, max_bond=self.bond, phys_dim=2)

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        n = self.n
        metrics: Dict[str, Any] = {}
        if self.op == "mera_build":
            t0 = time.perf_counter()
            obj = self._new_mera()
            dt = time.perf_counter() - t0
            if self.engine == "sf_additive":
                ns = C.real_scalar(obj.norm_squared())
            else:
                ns = float(C.real_scalar(obj.norm())) ** 2
            metrics["norm_sq"] = float(ns)
        elif self.op == "mera_norm":
            obj = self._new_mera()
            t0 = time.perf_counter()
            val = obj.norm()
            dt = time.perf_counter() - t0
            metrics["norm"] = C.real_scalar(val)
        elif self.op == "mera_expect":
            obj = self._new_mera()
            t0 = time.perf_counter()
            if self.engine == "sf_additive":
                val = obj.expectation("Z" + "I" * (n - 1))
            else:
                val = obj.local_expectation(
                    self._qu.pauli("Z"), where=[0], max_bond=16, optimize="auto"
                )
            dt = time.perf_counter() - t0
            metrics["z0_dense_absdiff"] = abs(C.real_scalar(val) - float(self._z0_dense))
        elif self.op == "mera_dense":
            obj = self._new_mera()
            t0 = time.perf_counter()
            if self.engine == "sf_additive":
                v = np.asarray(obj.to_statevector(), dtype=np.complex128).reshape(-1)
            else:
                v = np.asarray(obj.to_dense(), dtype=np.complex128).reshape(-1)
            dt = time.perf_counter() - t0
            metrics["norm_sq"] = float(np.real(np.vdot(v, v)))
        else:
            raise ValueError(self.op)
        return float(dt), metrics


# ---------------------------------------------------------------------------
# Mid-circuit measurement (MCM): shared circuit builders (identical logic per engine)
# ---------------------------------------------------------------------------

def check_bits_lsb(counts: Dict[str, int], positions: List[int]) -> bool:
    """True when every count key has bit i == 1 for all i in positions."""
    for kk in counts:
        v = int(kk, 2)
        for i in positions:
            if ((v >> i) & 1) != 1:
                return False
    return True


def sf_teleport(sf, m: int):
    n = 3 * m
    c = sf.Circuit(n, 3 * m)
    for k in range(m):
        a, b, t_ = 3 * k, 3 * k + 1, 3 * k + 2
        c = c.x(a)
        c = c.h(b)
        c = c.cx(b, t_)
        c = c.cx(a, b)
        c = c.h(a)
        c = c.measure(a, 3 * k)
        c = c.measure(b, 3 * k + 1)
        c = c.c_if(3 * k, 1).z(t_)
        c = c.c_if(3 * k + 1, 1).x(t_)
        c = c.measure(t_, 3 * k + 2)
    return c


def sf_mbqc(sf, N: int):
    c = sf.Circuit(N, N)
    c = c.x(0)
    for k in range(1, N):
        c = c.h(k)
    for k in range(N - 1):
        c = c.cz(k, k + 1)
    for k in range(N - 1):
        c = c.h(k)
        c = c.measure(k, k)
        if (k % 2 == 0) if (N - 1) % 2 == 0 else (k % 2 == 1):
            c = c.c_if(k, 1).z(N - 1)
        else:
            c = c.c_if(k, 1).x(N - 1)
    c = c.measure(N - 1, N - 1)
    return c


def sf_repcode(sf, err):
    c = sf.Circuit(12, 12)
    d0, d1, d2 = 0, 1, 2
    a0, a1 = 3, 4
    u0, u1, v0, v1, t1, t2, t3 = 5, 6, 7, 8, 9, 10, 11
    c = c.x(d0)
    c = c.x(d1)
    c = c.x(d2)
    if err is not None:
        c = c.x(err)
    c = c.cx(d0, a0)
    c = c.cx(d1, a0)
    c = c.cx(d1, a1)
    c = c.cx(d2, a1)
    c = c.measure(a0, 0)
    c = c.measure(a1, 1)
    c = c.c_if(0, 1).x(u0)
    c = c.c_if(1, 1).x(u1)
    c = c.c_if(0, 1).x(v0)
    c = c.x(v0)
    c = c.c_if(1, 1).x(v1)
    c = c.x(v1)
    c = c.ccx(u0, v1, t1)
    c = c.ccx(v0, u1, t2)
    c = c.ccx(u0, u1, t3)
    c = c.measure(t1, 2)
    c = c.measure(t2, 3)
    c = c.measure(t3, 4)
    c = c.c_if(2, 1).x(d0)
    c = c.c_if(3, 1).x(d2)
    c = c.c_if(4, 1).x(d1)
    c = c.measure(d0, 5)
    c = c.measure(d1, 6)
    c = c.measure(d2, 7)
    return c


def aer_mcm_qc(m: int):
    from qiskit import ClassicalRegister, QuantumCircuit

    n = 3 * m
    creg = ClassicalRegister(n)
    qc = QuantumCircuit(n)
    qc.add_register(creg)
    for k in range(m):
        a, b, t_ = 3 * k, 3 * k + 1, 3 * k + 2
        qc.x(a)
        qc.h(b)
        qc.cx(b, t_)
        qc.cx(a, b)
        qc.h(a)
        qc.measure(a, 3 * k)
        qc.measure(b, 3 * k + 1)
        with qc.if_test((creg[3 * k], 1)):
            qc.z(t_)
        with qc.if_test((creg[3 * k + 1], 1)):
            qc.x(t_)
        qc.measure(t_, 3 * k + 2)
    return qc


def aer_mbqc_qc(N: int):
    from qiskit import ClassicalRegister, QuantumCircuit

    creg = ClassicalRegister(N)
    qc = QuantumCircuit(N)
    qc.add_register(creg)
    qc.x(0)
    for k in range(1, N):
        qc.h(k)
    for k in range(N - 1):
        qc.cz(k, k + 1)
    for k in range(N - 1):
        qc.h(k)
        qc.measure(k, k)
        if (k % 2 == 0) if (N - 1) % 2 == 0 else (k % 2 == 1):
            with qc.if_test((creg[k], 1)):
                qc.z(N - 1)
        else:
            with qc.if_test((creg[k], 1)):
                qc.x(N - 1)
    qc.measure(N - 1, N - 1)
    return qc


def aer_repcode_qc(err):
    from qiskit import ClassicalRegister, QuantumCircuit

    creg = ClassicalRegister(12)
    qc = QuantumCircuit(12)
    qc.add_register(creg)
    d0, d1, d2 = 0, 1, 2
    a0, a1 = 3, 4
    u0, u1, v0, v1, t1, t2, t3 = 5, 6, 7, 8, 9, 10, 11
    qc.x(d0)
    qc.x(d1)
    qc.x(d2)
    if err is not None:
        qc.x(err)
    qc.cx(d0, a0)
    qc.cx(d1, a0)
    qc.cx(d1, a1)
    qc.cx(d2, a1)
    qc.measure(a0, 0)
    qc.measure(a1, 1)
    with qc.if_test((creg[0], 1)):
        qc.x(u0)
    with qc.if_test((creg[1], 1)):
        qc.x(u1)
    with qc.if_test((creg[0], 1)):
        qc.x(v0)
    qc.x(v0)
    with qc.if_test((creg[1], 1)):
        qc.x(v1)
    qc.x(v1)
    qc.ccx(u0, v1, t1)
    qc.ccx(v0, u1, t2)
    qc.ccx(u0, u1, t3)
    qc.measure(t1, 2)
    qc.measure(t2, 3)
    qc.measure(t3, 4)
    with qc.if_test((creg[2], 1)):
        qc.x(d0)
    with qc.if_test((creg[3], 1)):
        qc.x(d2)
    with qc.if_test((creg[4], 1)):
        qc.x(d1)
    qc.measure(d0, 5)
    qc.measure(d1, 6)
    qc.measure(d2, 7)
    return qc


def pl_teleport_qnode(qml, m: int, shots: int):
    n = 3 * m
    dev = qml.device("default.qubit", wires=n, shots=shots)

    @qml.qnode(dev)
    def circ():
        for k in range(m):
            a, b, t_ = 3 * k, 3 * k + 1, 3 * k + 2
            qml.PauliX(a)
            qml.Hadamard(b)
            qml.CNOT([b, t_])
            qml.CNOT([a, b])
            qml.Hadamard(a)
            ma = qml.measure(a)
            mb = qml.measure(b)
            qml.cond(mb, qml.PauliX)(t_)
            qml.cond(ma, qml.PauliZ)(t_)
        return qml.sample(wires=list(range(n)))

    return circ


def pl_mbqc_qnode(qml, N: int, shots: int):
    dev = qml.device("default.qubit", wires=N, shots=shots)

    @qml.qnode(dev)
    def circ():
        qml.PauliX(0)
        for k in range(1, N):
            qml.Hadamard(k)
        for k in range(N - 1):
            qml.CZ(wires=[k, k + 1])
        meas = []
        for k in range(N - 1):
            qml.Hadamard(k)
            meas.append(qml.measure(k))
        for k in range(N - 1):
            if (k % 2 == 0) if (N - 1) % 2 == 0 else (k % 2 == 1):
                qml.cond(meas[k], qml.PauliZ)(N - 1)
            else:
                qml.cond(meas[k], qml.PauliX)(N - 1)
        return qml.sample(wires=list(range(N)))

    return circ


def pl_repcode_qnode(qml, err, shots: int):
    dev = qml.device("default.qubit", wires=12, shots=shots)

    @qml.qnode(dev)
    def circ():
        d0, d1, d2 = 0, 1, 2
        a0, a1 = 3, 4
        u0, u1, v0, v1, t1, t2, t3 = 5, 6, 7, 8, 9, 10, 11
        qml.PauliX(d0)
        qml.PauliX(d1)
        qml.PauliX(d2)
        if err is not None:
            qml.PauliX(err)
        qml.CNOT([d0, a0])
        qml.CNOT([d1, a0])
        qml.CNOT([d1, a1])
        qml.CNOT([d2, a1])
        ma = qml.measure(a0)
        mb = qml.measure(a1)
        qml.cond(ma, qml.PauliX)(u0)
        qml.cond(mb, qml.PauliX)(u1)
        qml.cond(ma, qml.PauliX)(v0)
        qml.PauliX(v0)
        qml.cond(mb, qml.PauliX)(v1)
        qml.PauliX(v1)
        qml.Toffoli([u0, v1, t1])
        qml.Toffoli([v0, u1, t2])
        qml.Toffoli([u0, u1, t3])
        mt1 = qml.measure(t1)
        mt2 = qml.measure(t2)
        mt3 = qml.measure(t3)
        qml.cond(mt1, qml.PauliX)(d0)
        qml.cond(mt2, qml.PauliX)(d2)
        qml.cond(mt3, qml.PauliX)(d1)
        return qml.sample(wires=[d0, d1, d2])

    return circ


def cirq_teleport_circuit(N_or_m: int, is_mbqc: bool, N_mbqc=None):
    import cirq

    if is_mbqc:
        N = N_mbqc
        q = cirq.LineQubit.range(N)
        ops = [cirq.X(q[0])]
        ops += [cirq.H(q[k]) for k in range(1, N)]
        ops += [cirq.CZ(q[k], q[k + 1]) for k in range(N - 1)]
        for k in range(N - 1):
            ops.append(cirq.H(q[k]))
            ops.append(cirq.measure(q[k], key=f"m{k}"))
            if (k % 2 == 0) if (N - 1) % 2 == 0 else (k % 2 == 1):
                ops.append(cirq.Z(q[N - 1]).with_classical_controls(f"m{k}"))
            else:
                ops.append(cirq.X(q[N - 1]).with_classical_controls(f"m{k}"))
        ops.append(cirq.measure(q[N - 1], key="out"))
        return q, cirq.Circuit(ops)
    m = N_or_m
    n = 3 * m
    q = cirq.LineQubit.range(n)
    ops = []
    for k in range(m):
        a, b, t_ = q[3 * k], q[3 * k + 1], q[3 * k + 2]
        ops += [cirq.X(a), cirq.H(b), cirq.CNOT(b, t_), cirq.CNOT(a, b), cirq.H(a)]
        ops.append(cirq.measure(a, key=f"a{k}"))
        ops.append(cirq.measure(b, key=f"b{k}"))
        ops.append(cirq.X(t_).with_classical_controls(f"b{k}"))
        ops.append(cirq.Z(t_).with_classical_controls(f"a{k}"))
    ops.append(cirq.measure(*q, key="out"))
    return q, cirq.Circuit(ops)


def cirq_repcode_circuit(err):
    import cirq

    q = cirq.LineQubit.range(12)
    d0, d1, d2 = q[0], q[1], q[2]
    a0, a1 = q[3], q[4]
    u0, u1, v0, v1, t1, t2, t3 = q[5], q[6], q[7], q[8], q[9], q[10], q[11]
    ops = [cirq.X(d0), cirq.X(d1), cirq.X(d2)]
    if err is not None:
        ops.append(cirq.X(q[err]))
    ops += [cirq.CNOT(d0, a0), cirq.CNOT(d1, a0), cirq.CNOT(d1, a1), cirq.CNOT(d2, a1)]
    ops.append(cirq.measure(a0, key="sa"))
    ops.append(cirq.measure(a1, key="sb"))
    ops.append(cirq.X(u0).with_classical_controls("sa"))
    ops.append(cirq.X(u1).with_classical_controls("sb"))
    ops.append(cirq.X(v0).with_classical_controls("sa"))
    ops.append(cirq.X(v0))
    ops.append(cirq.X(v1).with_classical_controls("sb"))
    ops.append(cirq.X(v1))
    ops.append(cirq.CCX(u0, v1, t1))
    ops.append(cirq.CCX(v0, u1, t2))
    ops.append(cirq.CCX(u0, u1, t3))
    ops.append(cirq.measure(t1, key="st1"))
    ops.append(cirq.measure(t2, key="st2"))
    ops.append(cirq.measure(t3, key="st3"))
    ops.append(cirq.X(d0).with_classical_controls("st1"))
    ops.append(cirq.X(d2).with_classical_controls("st2"))
    ops.append(cirq.X(d1).with_classical_controls("st3"))
    ops.append(cirq.measure(d0, key="d0"))
    ops.append(cirq.measure(d1, key="d1"))
    ops.append(cirq.measure(d2, key="d2"))
    return cirq.Circuit(ops)


class McmHandler(BaseHandler):
    def __init__(self, engine, row, inputs_dir):
        super().__init__(engine, row, inputs_dir)
        p = self.params
        self.case = str(p["case"])
        self.shots = int(p.get("shots", 50))
        self.seed = int(p.get("seed", 5))
        self.bond = int(p.get("bond", 64))
        self.n = int(p.get("n", 0))
        self.m = int(p["m"]) if "m" in p else None

    def prepare(self) -> None:
        if self.engine == "sf_core":
            self._sf = _sf()
        elif self.engine == "aer":
            import qiskit_aer  # noqa: F401
            from qiskit_aer import AerSimulator

            if self.case == "teleport_mps":
                self._sim = AerSimulator(
                    method="matrix_product_state",
                    matrix_product_state_max_bond_dimension=self.bond,
                )
            else:
                self._sim = AerSimulator(method="statevector")
        elif self.engine == "pennylane":
            import pennylane as qml

            self._qml = qml
        elif self.engine == "cirq":
            import cirq

            self._sim = cirq.Simulator(seed=self.seed)
        else:
            raise ValueError(f"unsupported mcm engine {self.engine!r}")

    def sample(self) -> Tuple[float, Dict[str, Any]]:
        case, shots, seed = self.case, self.shots, self.seed
        ok = False
        if self.engine == "sf_core":
            sf = self._sf
            if case in ("teleport", "teleport_mps"):
                m = self.m
                t0 = time.perf_counter()
                c = sf_teleport(sf, m)
                if case == "teleport":
                    r = sf.run(c, shots=shots, seed=seed)
                else:
                    r = sf.run(
                        c, device="cpu", method="mps", bond_dim=self.bond,
                        shots=shots, seed=seed,
                    )
                counts = r.counts
                dt = time.perf_counter() - t0
                ok = check_bits_lsb(counts, [3 * k + 2 for k in range(m)])
            elif case == "mbqc":
                N = self.n
                t0 = time.perf_counter()
                c = sf_mbqc(sf, N)
                r = sf.run(c, shots=shots, seed=seed)
                counts = r.counts
                dt = time.perf_counter() - t0
                ok = check_bits_lsb(counts, [N - 1])
            elif case == "repcode":
                t0 = time.perf_counter()
                pats = {}
                for err in (None, 0, 1, 2):
                    c = sf_repcode(sf, err)
                    r = sf.run(c, shots=shots, seed=seed)
                    pats[str(err)] = check_bits_lsb(r.counts, [0, 1, 2])
                dt = time.perf_counter() - t0
                ok = all(pats.values())
            else:
                raise ValueError(case)
        elif self.engine == "aer":
            sim = self._sim
            if case in ("teleport", "teleport_mps"):
                m = self.m
                t0 = time.perf_counter()
                qc = aer_mcm_qc(m)
                r = sim.run(qc, shots=shots, seed_simulator=seed).result()
                counts = r.get_counts()
                dt = time.perf_counter() - t0
                ok = check_bits_lsb(counts, [3 * k + 2 for k in range(m)])
            elif case == "mbqc":
                N = self.n
                t0 = time.perf_counter()
                qc = aer_mbqc_qc(N)
                r = sim.run(qc, shots=shots, seed_simulator=seed).result()
                counts = r.get_counts()
                dt = time.perf_counter() - t0
                ok = check_bits_lsb(counts, [N - 1])
            elif case == "repcode":
                t0 = time.perf_counter()
                pats = {}
                for err in (None, 0, 1, 2):
                    qc = aer_repcode_qc(err)
                    r = sim.run(qc, shots=shots, seed_simulator=seed).result()
                    pats[str(err)] = check_bits_lsb(r.get_counts(), [5, 6, 7])
                dt = time.perf_counter() - t0
                ok = all(pats.values())
            else:
                raise ValueError(case)
        elif self.engine == "pennylane":
            qml = self._qml
            if case == "teleport":
                m = self.m
                t0 = time.perf_counter()
                circ = pl_teleport_qnode(qml, m, shots)
                s = np.asarray(circ())
                dt = time.perf_counter() - t0
                ok = bool(np.all(s[:, [3 * k + 2 for k in range(m)]] == 1))
            elif case == "mbqc":
                N = self.n
                t0 = time.perf_counter()
                circ = pl_mbqc_qnode(qml, N, shots)
                s = np.asarray(circ())
                dt = time.perf_counter() - t0
                ok = bool(np.all(s[:, N - 1] == 1))
            elif case == "repcode":
                t0 = time.perf_counter()
                pats = {}
                for err in (None, 0, 1, 2):
                    circ = pl_repcode_qnode(qml, err, shots)
                    s = np.asarray(circ())
                    pats[str(err)] = bool(np.all(s == 1))
                dt = time.perf_counter() - t0
                ok = all(pats.values())
            else:
                raise ValueError(case)
        elif self.engine == "cirq":
            sim = self._sim
            if case == "teleport":
                m = self.m
                t0 = time.perf_counter()
                q, cm = cirq_teleport_circuit(m, False)
                rr = sim.run(cm, repetitions=shots)
                out = np.asarray(rr.measurements["out"])
                dt = time.perf_counter() - t0
                ok = bool(np.all(out[:, [3 * k + 2 for k in range(m)]] == 1))
            elif case == "mbqc":
                N = self.n
                t0 = time.perf_counter()
                q, cm = cirq_teleport_circuit(0, True, N_mbqc=N)
                rr = sim.run(cm, repetitions=shots)
                out = np.asarray(rr.measurements["out"])
                dt = time.perf_counter() - t0
                ok = bool(np.all(out[:, 0] == 1))
            elif case == "repcode":
                t0 = time.perf_counter()
                pats = {}
                for err in (None, 0, 1, 2):
                    cm = cirq_repcode_circuit(err)
                    rr = sim.run(cm, repetitions=shots)
                    pats[str(err)] = all(
                        bool(np.all(np.asarray(rr.measurements[k]) == 1))
                        for k in ("d0", "d1", "d2")
                    )
                dt = time.perf_counter() - t0
                ok = all(pats.values())
            else:
                raise ValueError(case)
        else:
            raise ValueError(self.engine)
        return float(dt), {"all_correct": bool(ok)}


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def create_handler(engine: str, row: Dict[str, Any], inputs_dir: Any) -> BaseHandler:
    engine = str(engine)
    if engine in ("itensor", "itensor_ttn"):
        raise ValueError(f"{engine} is handled by worker_julia.jl")
    op = str(row["op"])
    if op in ("mps_circuit_expectation", "mps_bond_expectation"):
        return MpsExpectationHandler(engine, row, inputs_dir)
    if op == "mps_bond_tvd":
        return MpsBondTvdHandler(engine, row, inputs_dir)
    if op in ("mpo_build", "mpo_expect", "mpo_apply"):
        return MpoHandler(engine, row, inputs_dir)
    if op in ("ttn_gate", "ttn_from_dense", "ttn_contract", "ttn_expect"):
        return TtnHandler(engine, row, inputs_dir)
    if op == "generic_contract":
        return GenericContractHandler(engine, row, inputs_dir)
    if op in ("peps_grid_norm", "peps_grid_expect"):
        return PepsGridHandler(engine, row, inputs_dir)
    if op == "peps_circuit":
        return PepsCircuitHandler(engine, row, inputs_dir)
    if op in ("peps3d_norm", "peps3d_dense", "peps3d_expect"):
        return Peps3dHandler(engine, row, inputs_dir)
    if op in ("mera_build", "mera_norm", "mera_expect", "mera_dense"):
        return MeraHandler(engine, row, inputs_dir)
    if op == "mcm":
        return McmHandler(engine, row, inputs_dir)
    raise ValueError(f"unknown op {op!r}")


