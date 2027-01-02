"""Tests for :mod:`superfermion.warpq_gpu`.

Two layers:

* CPU-always tests - public API, bytecode/Pauli encoding, argument validation
  and the pinned digests of the embedded CUDA sources.  These never touch the
  GPU and must pass on any machine with NumPy.
* CUDA-gated tests - compile the extension once (session fixture) and compare
  every engine against independent NumPy float64/complex128 dense references.
  They are skipped when torch/CUDA/nvcc is unavailable.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from superfermion import warpq_gpu as wg
from superfermion.warpq_gpu import _cuda_source

try:  # torch is optional for importing the package, but GPU tests need it
    import torch
except ImportError:  # pragma: no cover - exercised only without torch
    torch = None

GPU_AVAILABLE = wg.is_available()
requires_gpu = pytest.mark.skipif(
    not GPU_AVAILABLE,
    reason="WarpQ CUDA extension requires PyTorch with a CUDA device and nvcc",
)


# ---------------------------------------------------------------------------
# Public package integration: `from superfermion import warpq`
# ---------------------------------------------------------------------------


def test_top_level_warpq_alias_is_lazy():
    import subprocess
    import sys

    import superfermion as sf

    assert "warpq" in sf.__all__
    assert "warpq_gpu" not in sf.__all__
    # The alias resolves to the same module object.
    from superfermion import warpq

    assert warpq is wg
    assert sf.warpq is wg
    # Unknown attributes still raise AttributeError.
    with pytest.raises(AttributeError):
        sf.definitely_not_a_module  # noqa: B018
    # Importing `superfermion` and resolving `warpq` must not import torch.
    code = (
        "import sys, superfermion as sf\n"
        "from superfermion import warpq\n"
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'\n"
        "assert warpq.__name__ == 'superfermion.warpq_gpu'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# Independent NumPy dense references (float64 / complex128)
# ---------------------------------------------------------------------------

_SQRT1_2 = 1.0 / math.sqrt(2.0)


def _apply_1q_state(psi, u, q, n):
    v = psi.reshape(1 << (n - q - 1), 2, 1 << q)
    a0 = v[:, 0, :].copy()
    a1 = v[:, 1, :].copy()
    v[:, 0, :] = u[0, 0] * a0 + u[0, 1] * a1
    v[:, 1, :] = u[1, 0] * a0 + u[1, 1] * a1
    return psi


def _mat_h():
    return np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) * _SQRT1_2


def _mat_x():
    return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)


def _mat_y():
    return np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)


def _mat_z():
    return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _mat_rx(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def _mat_ry(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _mat_rz(theta):
    return np.diag(
        [
            complex(math.cos(theta / 2), -math.sin(theta / 2)),
            complex(math.cos(theta / 2), math.sin(theta / 2)),
        ]
    )


def reference_cz_ansatz_state(theta_ry, theta_rz, *, ring):
    """Dense state vector of the RY/RZ + CZ ansatz (ring or open chain)."""
    ry = np.asarray(theta_ry, dtype=np.float64)
    rz = np.asarray(theta_rz, dtype=np.float64)
    layers, n = ry.shape
    dim = 1 << n
    psi = np.zeros(dim, dtype=np.complex128)
    psi[0] = 1.0
    idx = np.arange(dim, dtype=np.int64)
    bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int64)
    for layer in range(layers):
        for q in range(n):
            _apply_1q_state(psi, _mat_ry(float(ry[layer, q])), q, n)
            _apply_1q_state(psi, _mat_rz(float(rz[layer, q])), q, n)
        parity = np.zeros(dim, dtype=np.int64)
        for q in range(n if ring else n - 1):
            parity ^= bits[:, q] & bits[:, (q + 1) % n]
        psi = psi * np.where(parity == 1, -1.0, 1.0)
    return psi


def reference_cz_ansatz_expectation(theta_ry, theta_rz, *, ring):
    ry = np.asarray(theta_ry, dtype=np.float64)
    n = ry.shape[1]
    psi = reference_cz_ansatz_state(theta_ry, theta_rz, ring=ring)
    idx = np.arange(1 << n, dtype=np.int64)
    bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int64)
    zsum = n - 2 * bits.sum(axis=1)
    return float(np.dot(np.abs(psi) ** 2, zsum))


def reference_gate_statevector(gates, params, n):
    """Apply a gate list (execute_generic encoding) to |0...0> densely."""
    dim = 1 << n
    psi = np.zeros(dim, dtype=np.complex128)
    psi[0] = 1.0
    idx = np.arange(dim, dtype=np.int64)
    for op, q0, q1, pidx in gates:
        name = op.lower() if isinstance(op, str) else wg.OpCode(op).name.lower()
        angle = float(params[pidx]) if (pidx is not None and pidx >= 0) else 0.0
        if name == "h":
            _apply_1q_state(psi, _mat_h(), q0, n)
        elif name == "x":
            _apply_1q_state(psi, _mat_x(), q0, n)
        elif name == "y":
            _apply_1q_state(psi, _mat_y(), q0, n)
        elif name == "z":
            _apply_1q_state(psi, _mat_z(), q0, n)
        elif name == "rx":
            _apply_1q_state(psi, _mat_rx(angle), q0, n)
        elif name == "ry":
            _apply_1q_state(psi, _mat_ry(angle), q0, n)
        elif name == "rz":
            _apply_1q_state(psi, _mat_rz(angle), q0, n)
        elif name == "cx":
            sel = np.where(((idx >> q0) & 1) & (((idx >> q1) & 1) == 0))[0]
            partner = sel | (1 << q1)
            tmp = psi[sel].copy()
            psi[sel] = psi[partner]
            psi[partner] = tmp
        elif name == "cz":
            sel = (((idx >> q0) & 1) == 1) & (((idx >> q1) & 1) == 1)
            psi[sel] *= -1.0
        elif name == "rzz":
            same = ((idx >> q0) & 1) == ((idx >> q1) & 1)
            e_minus = complex(math.cos(angle / 2), -math.sin(angle / 2))
            e_plus = complex(math.cos(angle / 2), math.sin(angle / 2))
            psi *= np.where(same, e_minus, e_plus)
        else:  # pragma: no cover - guarded by the test inputs
            raise AssertionError(f"unsupported gate {name}")
    return psi


def reference_pauli_expectation(psi, terms):
    """<psi| sum_label coeff * prod(Pauli) |psi> by direct Pauli application."""
    total = 0.0
    matrices = {"X": _mat_x(), "Y": _mat_y(), "Z": _mat_z()}
    n = int(round(math.log2(psi.size)))
    for label, coeff in terms.items():
        phi = psi.copy()
        for token in label.split():
            _apply_1q_state(phi, matrices[token[0]], int(token[1:]), n)
        total += float(coeff) * float(np.vdot(psi, phi).real)
    return total


def reference_noisy_dm_expectation(theta_ry, p_bf):
    """Dense noisy DM: per layer RY then bit-flip channel per qubit, open CZ."""
    ry = np.asarray(theta_ry, dtype=np.float64)
    layers, n = ry.shape
    dim = 1 << n
    rho = np.zeros((dim, dim), dtype=np.complex128)
    rho[0, 0] = 1.0
    idx = np.arange(dim, dtype=np.int64)
    bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int64)
    x = _mat_x()

    def apply_rho(rho_in, u, q):
        rho_w = np.array(rho_in, copy=True)
        r = rho_w.reshape(1 << (n - q - 1), 2, 1 << q, dim)
        a0 = r[:, 0, :, :].copy()
        a1 = r[:, 1, :, :].copy()
        r[:, 0, :, :] = u[0, 0] * a0 + u[0, 1] * a1
        r[:, 1, :, :] = u[1, 0] * a0 + u[1, 1] * a1
        c = rho_w.reshape(dim, 1 << (n - q - 1), 2, 1 << q)
        b0 = c[:, :, 0, :].copy()
        b1 = c[:, :, 1, :].copy()
        uc = u.conj()
        c[:, :, 0, :] = uc[0, 0] * b0 + uc[0, 1] * b1
        c[:, :, 1, :] = uc[1, 0] * b0 + uc[1, 1] * b1
        return rho_w

    for layer in range(layers):
        for q in range(n):
            rho = apply_rho(rho, _mat_ry(float(ry[layer, q])), q)
            rho = (1.0 - p_bf) * rho + p_bf * apply_rho(rho, x, q)
        parity = np.zeros(dim, dtype=np.int64)
        for q in range(n - 1):
            parity ^= bits[:, q] & bits[:, q + 1]
        d = np.where(parity == 1, -1.0, 1.0)
        rho = d[:, None] * rho * d[None, :]
    diag = np.diag(rho).real
    zsum = n - 2 * bits.sum(axis=1)
    return float(np.dot(diag, zsum))


@pytest.fixture(scope="session")
def warpq_ext():
    if not GPU_AVAILABLE:
        pytest.skip("WarpQ CUDA extension requires torch with a CUDA device and nvcc")
    return wg.load_extension()


# ---------------------------------------------------------------------------
# CPU-always tests
# ---------------------------------------------------------------------------


def test_public_api_exports():
    names = [
        "is_available",
        "load_extension",
        "status",
        "OpCode",
        "encode_ops",
        "encode_pauli_sum",
        "cz_ring_forward",
        "cz_ring_adjoint",
        "execute_generic",
        "cz_ring_chunk",
        "z_sum_chunk",
        "UnifiedChunkStore",
        "run_unified_dense",
        "streamed_sf_statevector",
        "streamed_noisy_dm",
    ]
    for name in names:
        assert hasattr(wg, name), name
    assert [int(op) for op in wg.OpCode] == list(range(10))
    assert wg.OpCode.RZZ == 9
    assert wg.OpCode["H"] is wg.OpCode.H


def test_embedded_cuda_source_digests_are_pinned():
    assert len(_cuda_source.CUDA_SRC) == 39862
    assert len(_cuda_source.CPP_DECL) == 551
    assert (
        hashlib.sha256(_cuda_source.CUDA_SRC.encode("utf-8")).hexdigest()
        == "5bc98b7e371f9f4feeb0fb6968afc723c8ee845fe0aa5afdf38fc54eb7ebcbcc"
    )
    assert (
        hashlib.sha256(_cuda_source.CPP_DECL.encode("utf-8")).hexdigest()
        == "4a51fde38d5cc5db3a6f04e72472cc3d2dfad6dba9854b4f9f2e5fe2b02b9ced"
    )
    assert _cuda_source.CUDA_SRC.startswith("\n#include <torch/types.h>")
    assert _cuda_source.CUDA_SRC.endswith("\n}\n")
    assert _cuda_source.LOAD_INLINE_NAME == "warpq_master_v2_ext"
    assert _cuda_source.LOAD_INLINE_FUNCTIONS == (
        "warpq_v6_forward",
        "warpq_cuda_adjoint",
        "warpq_execute_generic",
        "warpq_cz_ring_chunk",
        "warpq_z_sum_chunk",
    )
    for fn_name in _cuda_source.LOAD_INLINE_FUNCTIONS:
        assert fn_name in _cuda_source.CUDA_SRC
        assert fn_name in _cuda_source.CPP_DECL


def test_status_and_is_available_types():
    info = wg.status()
    for key in (
        "torch_installed",
        "torch_version",
        "cuda_available",
        "cuda_version",
        "device_name",
        "cuda_home",
        "extension_loaded",
        "available",
        "extension_name",
    ):
        assert key in info, key
    assert info["extension_name"] == "warpq_master_v2_ext"
    assert isinstance(info["available"], bool)
    assert isinstance(info["extension_loaded"], bool)
    assert isinstance(wg.is_available(), bool)


def test_encode_ops_matches_master_layout():
    gates = [
        ("h", 0, None, None),
        (wg.OpCode.CX, 0, 1, -1),
        ("ry", 2, -1, 0),
        ("RZZ", 0, 3, 5),
    ]
    ops = wg.encode_ops(gates)
    assert ops.dtype == np.int32
    assert ops.shape == (4, 4)
    assert ops.tolist() == [
        [0, 0, -1, -1],
        [7, 0, 1, -1],
        [5, 2, -1, 0],
        [9, 0, 3, 5],
    ]
    empty = wg.encode_ops([])
    assert empty.dtype == np.int32
    assert empty.shape == (0, 4)


def test_encode_ops_validation_errors():
    with pytest.raises(ValueError):
        wg.encode_ops([("cnot", 0, 1, None)])
    with pytest.raises(ValueError):
        wg.encode_ops([("rx", 0, None, None)])
    with pytest.raises(ValueError):
        wg.encode_ops([("rx", 0, None, -1)])
    with pytest.raises(ValueError):
        wg.encode_ops([("h", 0, None, 3)])
    with pytest.raises(ValueError):
        wg.encode_ops([("cx", 0, None, None)])
    with pytest.raises(ValueError):
        wg.encode_ops([("cx", 1, 1, None)])
    with pytest.raises(ValueError):
        wg.encode_ops([("h", -1, None, None)])
    with pytest.raises(ValueError):
        wg.encode_ops([("h", 0, 1, None)])
    with pytest.raises(ValueError):
        wg.encode_ops([(99, 0, -1, -1)])
    with pytest.raises(TypeError):
        wg.encode_ops([(True, 0, None, None)])
    with pytest.raises(ValueError):
        wg.encode_ops([("h", 0)])
    with pytest.raises(TypeError):
        wg.encode_ops(["h"])


def test_encode_pauli_sum_masks():
    terms = {"Z0 Z1": 1.5, "X2": -0.25, "Y0": 0.5, "": 0.125}
    coeffs, xm, zm, yc = wg.encode_pauli_sum(terms)
    assert coeffs.dtype == np.float32
    assert xm.dtype == np.int32 and zm.dtype == np.int32 and yc.dtype == np.int32
    np.testing.assert_allclose(coeffs, [1.5, -0.25, 0.5, 0.125])
    assert xm.tolist() == [0, 1 << 2, 1, 0]
    assert zm.tolist() == [(1 << 0) | (1 << 1), 0, 1, 0]
    assert yc.tolist() == [0, 0, 1, 0]

    # iterable of pairs preserves order and accepts compact labels
    coeffs2, xm2, zm2, yc2 = wg.encode_pauli_sum([("Z0Z1", 2.0), ("I", -1.0), ("", 0.5)])
    np.testing.assert_allclose(coeffs2, [2.0, -1.0, 0.5])
    assert xm2.tolist() == [0, 0, 0]
    assert zm2.tolist() == [(1 << 0) | (1 << 1), 0, 0]
    assert yc2.tolist() == [0, 0, 0]

    # complex coefficient with zero imaginary part is accepted
    coeffs3, _, _, _ = wg.encode_pauli_sum({"Z0": 1.5 + 0j})
    np.testing.assert_allclose(coeffs3, [1.5])

    empty = wg.encode_pauli_sum([])
    for arr in empty:
        assert arr.shape == (0,)


def test_encode_pauli_sum_validation_errors():
    with pytest.raises(ValueError):
        wg.encode_pauli_sum({"X0 Z0": 1.0})  # duplicate qubit in one term
    with pytest.raises(ValueError):
        wg.encode_pauli_sum({"Q0": 1.0})
    with pytest.raises(ValueError):
        wg.encode_pauli_sum({"Z": 1.0})  # missing index
    with pytest.raises(ValueError):
        wg.encode_pauli_sum({"I0": 1.0})  # identity with index
    with pytest.raises(ValueError):
        wg.encode_pauli_sum({"Z30": 1.0})  # beyond int32 mask range
    with pytest.raises(ValueError):
        wg.encode_pauli_sum({"Z4": 1.0}, n_qubits=4)
    with pytest.raises(ValueError):
        wg.encode_pauli_sum({"Z0": 1.0 + 2.0j})
    with pytest.raises(TypeError):
        wg.encode_pauli_sum({"Z0": True})
    with pytest.raises(TypeError):
        wg.encode_pauli_sum({0: 1.0})
    coeffs_ok, xm_ok, zm_ok, yc_ok = wg.encode_pauli_sum({"Z4": 1.0}, n_qubits=5)
    assert coeffs_ok.tolist() == [1.0]
    assert xm_ok.tolist() == [0]
    assert zm_ok.tolist() == [1 << 4]
    assert yc_ok.tolist() == [0]


def test_engine_argument_validation():
    with pytest.raises(ValueError):
        wg.cz_ring_forward(np.zeros((1, 4)), np.zeros((1, 4)))
    with pytest.raises(ValueError):
        wg.cz_ring_forward(np.zeros((1, 29)), np.zeros((1, 29)))
    with pytest.raises(ValueError):
        wg.cz_ring_forward(np.zeros((2, 8)), np.zeros((3, 8)))
    with pytest.raises(ValueError):
        wg.cz_ring_forward(np.zeros((8,)), np.zeros((8,)))
    with pytest.raises(ValueError):
        wg.cz_ring_forward(np.zeros((0, 1, 8)), np.zeros((0, 1, 8)))
    with pytest.raises(ValueError):
        wg.cz_ring_forward(np.zeros((1, 0, 8)), np.zeros((1, 0, 8)))
    with pytest.raises(ValueError):
        wg.cz_ring_adjoint(np.zeros((1, 12)), np.zeros((1, 12)))

    with pytest.raises(ValueError):
        wg.execute_generic([], np.zeros((1, 1)), {"Z0": 1.0}, n_qubits=0)
    with pytest.raises(ValueError):
        wg.execute_generic([], np.zeros((1, 1)), {"Z0": 1.0}, n_qubits=31)
    with pytest.raises(ValueError):
        wg.execute_generic([("h", 3, None, None)], np.zeros((1, 1)), {"Z0": 1.0}, n_qubits=3)
    with pytest.raises(ValueError):
        wg.execute_generic([("ry", 0, None, 2)], np.zeros((1, 2)), {"Z0": 1.0}, n_qubits=4)
    with pytest.raises(ValueError):
        wg.execute_generic(
            np.zeros((2, 3), dtype=np.int32), np.zeros((1, 1)), {"Z0": 1.0}, n_qubits=4
        )
    with pytest.raises(ValueError):
        wg.execute_generic([], np.zeros((1, 1, 1)), {"Z0": 1.0}, n_qubits=4)
    with pytest.raises(ValueError):
        wg.execute_generic([], np.zeros((0,)), {"Z0": 1.0}, n_qubits=4)
    with pytest.raises(TypeError):
        wg.execute_generic([], np.zeros((1, 1), dtype=np.complex64), {"Z0": 1.0}, n_qubits=4)


def test_chunk_argument_validation():
    with pytest.raises(ValueError):
        wg.cz_ring_chunk(np.zeros(4), -1, 3)
    with pytest.raises(ValueError):
        wg.cz_ring_chunk(np.zeros(4), 0, 0)
    with pytest.raises(ValueError):
        wg.cz_ring_chunk(np.zeros(4), 0, 63)
    with pytest.raises(TypeError):
        wg.cz_ring_chunk(np.zeros(4), 0, 3)
    with pytest.raises(ValueError):
        wg.z_sum_chunk(np.zeros(4), 0, 0)


def test_unified_chunk_store_validation():
    with pytest.raises(ValueError):
        wg.UnifiedChunkStore(2, 16, 1, 2, None)
    with pytest.raises(ValueError):
        wg.UnifiedChunkStore(4, 16, 1, 1, None)  # disk chunks need swap_dir
    with pytest.raises(ValueError):
        wg.UnifiedChunkStore(0, 16, 0, 0)
    with pytest.raises(ValueError):
        wg.UnifiedChunkStore(2, 0, 1, 1)
    with pytest.raises(ValueError):
        wg.UnifiedChunkStore(2, 16, -1, 0)


def test_memory_argument_validation():
    ry = np.zeros((2, 10))
    rz = np.zeros((2, 10))
    with pytest.raises(ValueError):
        wg.run_unified_dense(ry, rz, n_chunks=3)
    with pytest.raises(ValueError):
        wg.run_unified_dense(np.zeros((2, 2)), np.zeros((2, 2)), n_chunks=8)
    with pytest.raises(ValueError):
        wg.run_unified_dense(ry, rz, n_chunks=8, vram_chunks=5, ram_chunks=4)
    with pytest.raises(ValueError):
        wg.run_unified_dense(ry, rz, n_chunks=8, vram_chunks=-1, ram_chunks=0)
    with pytest.raises(ValueError):
        wg.run_unified_dense(np.zeros((2, 8)), np.zeros((3, 8)))
    with pytest.raises(ValueError):
        wg.run_unified_dense(np.zeros((2, 8, 4)), np.zeros((2, 8, 4)))
    with pytest.raises(ValueError):
        wg.run_unified_dense(np.zeros((8,)), np.zeros((8,)))
    with pytest.raises(ValueError):
        wg.run_unified_dense(np.zeros((0, 8)), np.zeros((0, 8)))

    with pytest.raises(ValueError):
        wg.streamed_sf_statevector(np.zeros((2, 7)), np.zeros((2, 7)))
    with pytest.raises(ValueError):
        wg.streamed_sf_statevector(np.zeros((2, 0)), np.zeros((2, 0)))
    with pytest.raises(ValueError):
        wg.streamed_noisy_dm(np.zeros((2, 8)), p_bf=-0.01)
    with pytest.raises(ValueError):
        wg.streamed_noisy_dm(np.zeros((2, 8)), p_bf=1.5)
    with pytest.raises(ValueError):
        wg.streamed_noisy_dm(np.zeros((2, 7)), p_bf=0.1)
    with pytest.raises(TypeError):
        wg.streamed_noisy_dm(np.zeros((2, 8)), p_bf=True)


@pytest.mark.skipif(GPU_AVAILABLE, reason="only runs on machines without usable CUDA")
def test_gpu_calls_without_cuda_raise_clear_error():
    with pytest.raises(RuntimeError, match="CUDA"):
        wg.cz_ring_forward(np.zeros((2, 8)), np.zeros((2, 8)))
    with pytest.raises(RuntimeError, match="CUDA"):
        wg.cz_ring_adjoint(np.zeros((2, 6)), np.zeros((2, 6)))
    with pytest.raises(RuntimeError, match="CUDA"):
        wg.execute_generic([], np.zeros((1, 1)), {"Z0": 1.0}, n_qubits=4)
    with pytest.raises(RuntimeError, match="CUDA"):
        wg.run_unified_dense(np.zeros((2, 8)), np.zeros((2, 8)))
    with pytest.raises(RuntimeError, match="CUDA"):
        wg.streamed_sf_statevector(np.zeros((1, 4)), np.zeros((1, 4)))
    with pytest.raises(RuntimeError, match="CUDA"):
        wg.streamed_noisy_dm(np.zeros((1, 4)), p_bf=0.1)


# ---------------------------------------------------------------------------
# CUDA-gated tests (compile once, then validate against dense references)
# ---------------------------------------------------------------------------


@requires_gpu
@pytest.mark.parametrize("n,layers", [(6, 1), (8, 3), (10, 2), (12, 1), (14, 2)])
def test_cz_ring_forward_matches_dense_reference(warpq_ext, n, layers):
    rng = np.random.default_rng(1000 + n)
    ry = rng.normal(size=(layers, n)).astype(np.float32)
    rz = rng.normal(size=(layers, n)).astype(np.float32)
    out = wg.cz_ring_forward(ry, rz)  # 2-D [L, N] input -> 0-d scalar
    assert tuple(out.shape) == ()
    assert out.dtype == torch.float32
    assert out.device.type == "cuda"
    ref = reference_cz_ansatz_expectation(ry, rz, ring=True)
    assert abs(float(out) - ref) < 5e-4
    out_b = wg.cz_ring_forward(ry[None], rz[None])  # 3-D [1, L, N] -> [1]
    assert tuple(out_b.shape) == (1,)
    assert abs(float(out_b[0]) - ref) < 5e-4


@requires_gpu
def test_cz_ring_forward_batch(warpq_ext):
    rng = np.random.default_rng(77)
    n, layers, batch = 8, 2, 4
    ry = rng.normal(size=(batch, layers, n)).astype(np.float32)
    rz = rng.normal(size=(batch, layers, n)).astype(np.float32)
    out = wg.cz_ring_forward(ry, rz)
    assert tuple(out.shape) == (batch,)
    got = out.cpu().numpy()
    for i in range(batch):
        ref = reference_cz_ansatz_expectation(ry[i], rz[i], ring=True)
        assert abs(float(got[i]) - ref) < 5e-4
    rep = (
        wg.cz_ring_forward(np.repeat(ry[:1], 3, axis=0), np.repeat(rz[:1], 3, axis=0)).cpu().numpy()
    )
    assert np.allclose(rep, rep[0], atol=1e-6)


@requires_gpu
def test_cz_ring_adjoint_matches_forward_and_finite_differences(warpq_ext):
    rng = np.random.default_rng(7)
    n, layers, batch = 6, 2, 2
    ry = torch.tensor(rng.normal(size=(batch, layers, n)), dtype=torch.float32, device="cuda")
    rz = torch.tensor(rng.normal(size=(batch, layers, n)), dtype=torch.float32, device="cuda")
    value, g_ry, g_rz = wg.cz_ring_adjoint(ry, rz)
    assert tuple(value.shape) == (batch,)
    assert tuple(g_ry.shape) == (batch, layers, n)
    assert tuple(g_rz.shape) == (batch, layers, n)
    assert value.dtype == torch.float32 and g_ry.dtype == torch.float32
    fwd = wg.cz_ring_forward(ry, rz)
    assert np.allclose(value.cpu().numpy(), fwd.cpu().numpy(), atol=1e-3)

    eps = 2e-3
    for kind, grad in (("ry", g_ry), ("rz", g_rz)):
        for li, qi in ((0, 0), (1, 3), (1, 5)):
            ry_p, ry_m = ry.clone(), ry.clone()
            rz_p, rz_m = rz.clone(), rz.clone()
            if kind == "ry":
                ry_p[0, li, qi] += eps
                ry_m[0, li, qi] -= eps
            else:
                rz_p[0, li, qi] += eps
                rz_m[0, li, qi] -= eps
            fd = (
                float(wg.cz_ring_forward(ry_p, rz_p)[0]) - float(wg.cz_ring_forward(ry_m, rz_m)[0])
            ) / (2 * eps)
            assert abs(fd - float(grad[0, li, qi])) < 2e-2

    # 2-D input: scalar value, 2-D gradients
    value2, gry2, grz2 = wg.cz_ring_adjoint(ry[0], rz[0])
    assert tuple(value2.shape) == ()
    assert tuple(gry2.shape) == (layers, n)
    assert tuple(grz2.shape) == (layers, n)
    assert abs(float(value2) - float(value[0])) < 1e-5


def _ring_ansatz_gate_list(n, layers):
    gates = []
    pidx = 0
    for _layer in range(layers):
        for q in range(n):
            gates.append(("ry", q, None, pidx))
            pidx += 1
            gates.append(("rz", q, None, pidx))
            pidx += 1
        for q in range(n):
            gates.append(("cz", q, (q + 1) % n, None))
    return gates, pidx


def _ring_ansatz_params(ry, rz):
    batch, layers, n = ry.shape
    params = np.zeros((batch, 2 * layers * n), dtype=np.float32)
    for layer in range(layers):
        for q in range(n):
            base = 2 * (layer * n + q)
            params[:, base] = ry[:, layer, q]
            params[:, base + 1] = rz[:, layer, q]
    return params


@requires_gpu
def test_execute_generic_reproduces_ring_forward(warpq_ext):
    rng = np.random.default_rng(11)
    n, layers, batch = 8, 2, 3
    ry = rng.normal(size=(batch, layers, n)).astype(np.float32)
    rz = rng.normal(size=(batch, layers, n)).astype(np.float32)
    gates, n_params = _ring_ansatz_gate_list(n, layers)
    params = _ring_ansatz_params(ry, rz)
    assert params.shape == (batch, n_params)
    terms = {f"Z{q}": 1.0 for q in range(n)}
    out = wg.execute_generic(gates, params, terms, n_qubits=n)
    assert tuple(out.shape) == (batch,)
    ref = wg.cz_ring_forward(ry, rz)
    assert np.allclose(out.cpu().numpy(), ref.cpu().numpy(), atol=5e-4)
    # single circuit via 1-D params gives a 0-d result
    out1 = wg.execute_generic(gates, params[0], terms, n_qubits=n)
    assert tuple(out1.shape) == ()
    assert abs(float(out1) - float(out[0])) < 5e-4


@requires_gpu
def test_execute_generic_gates_and_pauli_vs_dense(warpq_ext):
    rng = np.random.default_rng(23)
    n = 6
    gates = [("h", q, None, None) for q in range(n)]
    gates += [
        ("rx", 0, None, 0),
        ("ry", 1, None, 1),
        ("rz", 2, None, 2),
        ("rzz", 3, 4, 3),
        ("cx", 4, 5, None),
        ("cz", 0, 5, None),
        ("x", 2, None, None),
        ("y", 1, None, None),
        ("z", 3, None, None),
        ("cx", 2, 1, None),
    ]
    params = rng.normal(size=4).astype(np.float32)
    terms = {
        "Z0": 0.5,
        "X1 Y2": 0.25,
        "Z3 Z4 X5": -0.75,
        "Y0 Y1 Y2 Y3": 1.25,
        "": 0.1,
        "X0": -0.3,
    }
    out = wg.execute_generic(gates, params, terms, n_qubits=n)
    assert tuple(out.shape) == ()
    psi = reference_gate_statevector(gates, params, n)
    ref = reference_pauli_expectation(psi, terms)
    assert abs(float(out) - ref) < 5e-4
    encoded = wg.encode_pauli_sum(terms, n_qubits=n)
    out_enc = wg.execute_generic(gates, params, encoded, n_qubits=n)
    assert abs(float(out_enc) - float(out)) < 1e-6


@requires_gpu
def test_execute_generic_tier3_path_matches_ring_forward(warpq_ext):
    rng = np.random.default_rng(31)
    n, layers = 13, 1
    ry = rng.normal(size=(1, layers, n)).astype(np.float32)
    rz = rng.normal(size=(1, layers, n)).astype(np.float32)
    gates, _ = _ring_ansatz_gate_list(n, layers)
    params = _ring_ansatz_params(ry, rz)
    terms = {f"Z{q}": 1.0 for q in range(n)}
    out = wg.execute_generic(gates, params, terms, n_qubits=n)
    assert tuple(out.shape) == (1,)
    ref = wg.cz_ring_forward(ry, rz)
    assert abs(float(out[0]) - float(ref[0])) < 5e-4


@requires_gpu
def test_chunk_kernels_match_numpy(warpq_ext):
    rng = np.random.default_rng(41)
    n = 9
    dim = 1 << n
    vec = (rng.normal(size=dim) + 1j * rng.normal(size=dim)).astype(np.complex64)
    idx = np.arange(dim, dtype=np.int64)
    rot = (idx >> 1) | ((idx & 1) << (n - 1))
    pop = idx & rot
    parity = np.zeros(dim, dtype=np.int64)
    for bit in range(n):
        parity ^= (pop >> bit) & 1
    sign = np.where(parity == 1, -1.0, 1.0).astype(np.float32)
    zsum = np.array([n - 2 * bin(int(i)).count("1") for i in idx], dtype=np.float64)
    probs = (np.abs(vec) ** 2).astype(np.float64)

    full = torch.tensor(vec, dtype=torch.complex64, device="cuda")
    assert abs(wg.z_sum_chunk(full, 0, n) - float(probs @ zsum)) < 1e-4
    wg.cz_ring_chunk(full, 0, n)
    np.testing.assert_allclose(full.cpu().numpy(), vec * sign, atol=1e-6)

    # Non-zero base offset: the second half of a 10-qubit state.
    n_big = 10
    dim_big = 1 << n_big
    vec_big = (rng.normal(size=dim_big) + 1j * rng.normal(size=dim_big)).astype(np.complex64)
    idx_big = np.arange(dim_big, dtype=np.int64)
    rot_big = (idx_big >> 1) | ((idx_big & 1) << (n_big - 1))
    pop_big = idx_big & rot_big
    par_big = np.zeros(dim_big, dtype=np.int64)
    for bit in range(n_big):
        par_big ^= (pop_big >> bit) & 1
    sign_big = np.where(par_big == 1, -1.0, 1.0).astype(np.float32)
    zsum_big = np.array([n_big - 2 * bin(int(i)).count("1") for i in idx_big], dtype=np.float64)
    base = dim_big // 2
    chunk = torch.tensor(vec_big[base:], dtype=torch.complex64, device="cuda")
    wg.cz_ring_chunk(chunk, base, n_big)
    np.testing.assert_allclose(chunk.cpu().numpy(), vec_big[base:] * sign_big[base:], atol=1e-6)
    probs_chunk = (np.abs(vec_big[base:]) ** 2).astype(np.float64)
    expected_z = float(probs_chunk @ zsum_big[base:])
    assert abs(wg.z_sum_chunk(chunk, base, n_big) - expected_z) < 1e-4


@requires_gpu
def test_run_unified_dense_matches_reference_and_disk(warpq_ext, tmp_path):
    rng = np.random.default_rng(53)
    n, layers = 10, 2
    ry = rng.normal(size=(layers, n)).astype(np.float32)
    rz = rng.normal(size=(layers, n)).astype(np.float32)
    value, tiers = wg.run_unified_dense(
        ry, rz, n_chunks=4, vram_chunks=1, ram_chunks=1, swap_dir=tmp_path
    )
    assert isinstance(value, float)
    assert tiers == {"VRAM": 1, "RAM": 1, "DISK": 2}
    ref = reference_cz_ansatz_expectation(ry, rz, ring=True)
    assert abs(value - ref) < 5e-4
    fwd = float(wg.cz_ring_forward(ry, rz))
    assert abs(value - fwd) < 1e-3

    cdim = 1 << (n - 2)
    state = reference_cz_ansatz_state(ry, rz, ring=True)
    for cid in (2, 3):
        path = tmp_path / f"c_{cid}.bin"
        assert path.exists()
        assert path.stat().st_size == cdim * 8
        on_disk = np.fromfile(path, dtype=np.complex64)
        assert on_disk.shape == (cdim,)
        expected = state[cid * cdim : (cid + 1) * cdim].astype(np.complex64)
        np.testing.assert_allclose(on_disk, expected, atol=1e-4)
    assert not (tmp_path / "c_0.bin").exists()
    assert not (tmp_path / "c_1.bin").exists()

    # All-VRAM run, no swap_dir, 3-D [1, L, N] input.
    value_v, tiers_v = wg.run_unified_dense(
        ry[None], rz[None], n_chunks=2, vram_chunks=2, ram_chunks=0
    )
    assert tiers_v == {"VRAM": 2, "RAM": 0, "DISK": 0}
    assert abs(value_v - ref) < 5e-4

    # Temp-directory disk mode (swap_dir=None) cleans up after itself.
    value_t, tiers_t = wg.run_unified_dense(ry, rz, n_chunks=4, vram_chunks=2, ram_chunks=0)
    assert tiers_t == {"VRAM": 2, "RAM": 0, "DISK": 2}
    assert abs(value_t - ref) < 5e-4


@requires_gpu
@pytest.mark.parametrize("n,layers", [(6, 1), (8, 2), (10, 2)])
def test_streamed_sf_statevector_matches_open_chain_reference(warpq_ext, n, layers):
    rng = np.random.default_rng(100 + n)
    ry = rng.normal(size=(layers, n)).astype(np.float32)
    rz = rng.normal(size=(layers, n)).astype(np.float32)
    value = wg.streamed_sf_statevector(ry, rz)
    assert isinstance(value, float)
    ref_open = reference_cz_ansatz_expectation(ry, rz, ring=False)
    assert abs(value - ref_open) < 1e-4
    value3d = wg.streamed_sf_statevector(ry[None], rz[None])
    assert abs(value3d - value) < 1e-6


@requires_gpu
def test_streamed_sf_statevector_uses_open_chain_model(warpq_ext):
    rng = np.random.default_rng(404)
    n, layers = 8, 2
    ry = rng.normal(size=(layers, n)).astype(np.float32)
    rz = rng.normal(size=(layers, n)).astype(np.float32)
    value = wg.streamed_sf_statevector(ry, rz)
    ring_ref = reference_cz_ansatz_expectation(ry, rz, ring=True)
    open_ref = reference_cz_ansatz_expectation(ry, rz, ring=False)
    assert abs(open_ref - ring_ref) > 1e-3
    assert abs(value - open_ref) < 1e-4


@requires_gpu
@pytest.mark.parametrize("n,layers,p_bf", [(4, 1, 0.05), (6, 2, 0.05), (6, 2, 0.2)])
def test_streamed_noisy_dm_matches_dense(warpq_ext, n, layers, p_bf):
    rng = np.random.default_rng(200 + n * 10 + layers)
    ry = rng.normal(size=(layers, n)).astype(np.float32)
    value = wg.streamed_noisy_dm(ry, p_bf=p_bf)
    assert isinstance(value, float)
    ref = reference_noisy_dm_expectation(ry, p_bf)
    assert abs(value - ref) < 1e-4


@requires_gpu
def test_streamed_noisy_dm_noiseless_matches_open_chain(warpq_ext):
    rng = np.random.default_rng(303)
    n, layers = 6, 2
    ry = rng.normal(size=(layers, n)).astype(np.float32)
    value = wg.streamed_noisy_dm(ry, p_bf=0.0)
    ref = reference_cz_ansatz_expectation(ry, np.zeros_like(ry), ring=False)
    assert abs(value - ref) < 1e-4


@requires_gpu
def test_load_extension_is_cached_and_status_reports_it(warpq_ext):
    assert wg.load_extension() is warpq_ext
    info = wg.status()
    assert info["extension_loaded"] is True
    assert info["available"] is True
