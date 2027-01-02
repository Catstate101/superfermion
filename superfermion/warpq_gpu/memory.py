"""Three-tier memory engine and streamed state-vector / noisy-DM engines.

This module ports the memory-distribution algorithms validated in the
original-scale WarpQ audit (run 2, Tesla T4):

* :class:`UnifiedChunkStore` + :func:`run_unified_dense` (master Exp 4):
  exact dense ring-CZ ansatz state vector split into chunks placed across GPU
  VRAM, host RAM and disk-backed ``numpy.memmap`` files.  Verified on a
  14.56 GiB T4 up to 31 qubits (16 GiB state, 10 disk chunks, 1333.86 s) with
  exact disk byte counts in every configuration.
* :func:`streamed_sf_statevector` (v11 Milestone 2): exact ``<sum_i Z_i>`` for
  the **open-chain** CZ ansatz with ``2**L`` branches offloaded to host RAM;
  verified up to 52 qubits (``L = 2``) on a 14.56 GiB T4.
* :func:`streamed_noisy_dm` (v11 Milestone 3): exact noisy density-matrix
  expectation with ``4**L`` branches (per-layer RY, local bit-flip channel and
  open-chain CZ); verified up to 26 qubits (``L = 2``, ``p_bf = 0.05``) on T4.

Honest scope and caveats
------------------------
* VRAM/RAM/DISK chunk counts are *placement budgets*, not peak-memory caps:
  fetch/save temporaries live outside the store.  The measured 31-qubit T4
  run peaked at a GPU delta of 9,744 MB against a nominal 6 GiB VRAM tier and
  a host delta of 9,119 MB against a nominal 5 GiB RAM tier.
* :func:`run_unified_dense` runs the CZ-ring ansatz (closing edge included),
  the same ansatz as :func:`superfermion.warpq_gpu.cz_ring_forward`.
  The two streamed engines below run the **open-chain** ansatz (no closing
  ``CZ(N-1, 0)`` edge) - this is the model that was verified in the audit.
* :func:`streamed_sf_statevector` needs ``2 * 2**L * 2**(N/2) * 8`` bytes of
  host RAM (1.00x of that formula measured at N=48/50/52, L=2) and reached
  ~8.5x the sub-register size in GPU peak memory on T4 (1,088 / 2,176 /
  4,352 MB at N=48/50/52, L=2).
* :func:`streamed_noisy_dm` keeps one ``2**N`` complex64 density matrix live
  at a time; measured T4 GPU working set was ~5x the printed ``4**(N/2) * 8``
  byte figure.
* All arithmetic is single precision (``complex64``).
"""

from __future__ import annotations

import gc
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ._runtime import import_torch, require_int, require_real, resolve_device
from .extension import load_extension

__all__ = [
    "UnifiedChunkStore",
    "run_unified_dense",
    "streamed_sf_statevector",
    "streamed_noisy_dm",
]

_MAX_QUBITS_MEMORY = 62


def _to_cpu_float64(value: object, name: str) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        try:
            value = value.detach().cpu().numpy()
        except (TypeError, RuntimeError) as exc:
            raise TypeError(f"{name} must be a real floating-point tensor: {exc}") from exc
    arr = np.asarray(value)
    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise TypeError(f"{name} must be a real numeric array, got dtype {arr.dtype}")
    return arr.astype(np.float64, copy=False)


def _as_single_matrix(value: object, name: str) -> np.ndarray:
    arr = _to_cpu_float64(value, name)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(
                f"expected a single circuit ([L, N] or [1, L, N]), got batch size {arr.shape[0]}"
            )
        arr = arr[0]
    elif arr.ndim != 2:
        raise ValueError(f"expected theta shape [L, N] or [1, L, N], got {arr.shape}")
    layers, n_qubits = arr.shape
    if layers < 1:
        raise ValueError(f"{name}: layer count must be >= 1, got L={layers}")
    if n_qubits < 1:
        raise ValueError(f"{name}: qubit count must be >= 1, got N={n_qubits}")
    return np.ascontiguousarray(arr)


def _as_layer_matrices(theta_ry: object, theta_rz: object) -> tuple[np.ndarray, np.ndarray]:
    ry = _as_single_matrix(theta_ry, "theta_ry")
    rz = _as_single_matrix(theta_rz, "theta_rz")
    if ry.shape != rz.shape:
        raise ValueError(
            f"theta_ry and theta_rz must have the same shape, got {ry.shape} and {rz.shape}"
        )
    return ry, rz


class UnifiedChunkStore:
    """Chunked ``complex64`` state store with VRAM / host-RAM / disk tiers.

    Chunk ``cid`` holds the logical amplitudes
    ``[cid * chunk_dim, (cid + 1) * chunk_dim)``.  Chunk 0 is initialized to
    ``|0...0>`` (amplitude 1 at local index 0); all other chunks start at zero.

    Placement is fixed at construction:

    * ``0 <= cid < vram_chunks`` -> CUDA VRAM tensor on ``device``
    * ``vram_chunks <= cid < vram_chunks + ram_chunks`` -> host RAM tensor
    * remaining chunks -> ``swap_dir/c_{cid}.bin`` ``numpy.memmap`` files
      (``complex64``, ``chunk_dim`` elements each)

    ``fetch`` returns a CUDA tensor (the stored tensor itself for VRAM chunks,
    a copy for RAM/DISK); call :meth:`save` after modifying RAM/DISK chunks.
    ``cleanup`` releases tensors and empties the CUDA cache; disk files are
    left in place.
    """

    def __init__(
        self,
        n_chunks: int,
        chunk_dim: int,
        vram_chunks: int,
        ram_chunks: int,
        swap_dir: Any = None,
        *,
        device: Any = None,
    ) -> None:
        n_chunks = require_int(n_chunks, "n_chunks")
        chunk_dim = require_int(chunk_dim, "chunk_dim")
        vram_chunks = require_int(vram_chunks, "vram_chunks")
        ram_chunks = require_int(ram_chunks, "ram_chunks")
        if n_chunks < 1:
            raise ValueError(f"n_chunks must be >= 1, got {n_chunks}")
        if chunk_dim < 1:
            raise ValueError(f"chunk_dim must be >= 1, got {chunk_dim}")
        if vram_chunks < 0 or ram_chunks < 0:
            raise ValueError(
                f"tier chunk counts must be >= 0, got VRAM={vram_chunks}, RAM={ram_chunks}"
            )
        if vram_chunks + ram_chunks > n_chunks:
            raise ValueError(
                f"VRAM ({vram_chunks}) + RAM ({ram_chunks}) chunks exceed n_chunks={n_chunks}"
            )
        disk_chunks = n_chunks - vram_chunks - ram_chunks
        if disk_chunks > 0 and swap_dir is None:
            raise ValueError("swap_dir is required when any chunk is placed on disk")

        torch = import_torch()
        dev = resolve_device(device)
        self._torch = torch
        self.n_chunks = n_chunks
        self.chunk_dim = chunk_dim
        self.vram_chunks = vram_chunks
        self.ram_chunks = ram_chunks
        self.device = dev
        self.swap_dir = Path(swap_dir) if swap_dir is not None else None
        self.tiers: list[str] = []
        self._store: list[Any] = []
        if disk_chunks > 0 and self.swap_dir is not None:
            self.swap_dir.mkdir(parents=True, exist_ok=True)

        with torch.cuda.device(dev):
            for cid in range(n_chunks):
                if cid < vram_chunks:
                    tensor = torch.zeros(chunk_dim, dtype=torch.complex64, device=dev)
                    if cid == 0:
                        tensor[0] = 1.0 + 0.0j
                    self.tiers.append("VRAM")
                    self._store.append(tensor)
                elif cid < vram_chunks + ram_chunks:
                    tensor = torch.zeros(chunk_dim, dtype=torch.complex64, device="cpu")
                    if cid == 0:
                        tensor[0] = 1.0 + 0.0j
                    self.tiers.append("RAM")
                    self._store.append(tensor)
                else:
                    assert self.swap_dir is not None
                    path = self.swap_dir / f"c_{cid}.bin"
                    mm = np.memmap(path, dtype=np.complex64, mode="w+", shape=(chunk_dim,))
                    mm[:] = 0
                    if cid == 0:
                        mm[0] = 1.0 + 0.0j
                    mm.flush()
                    self.tiers.append("DISK")
                    self._store.append(mm)

    def _check_cid(self, cid: object) -> int:
        cid_int = require_int(cid, "cid")
        if not 0 <= cid_int < self.n_chunks:
            raise ValueError(f"cid must be in [0, {self.n_chunks}), got {cid_int}")
        return cid_int

    def fetch(self, cid: int) -> Any:
        """Return chunk ``cid`` as a CUDA ``complex64`` tensor."""
        cid = self._check_cid(cid)
        tier = self.tiers[cid]
        if tier == "VRAM":
            return self._store[cid]
        if tier == "RAM":
            return self._store[cid].to(self.device)
        return self._torch.from_numpy(np.array(self._store[cid], copy=True)).to(self.device)

    def save(self, cid: int, chunk: Any) -> None:
        """Write a CUDA ``complex64`` chunk back to its tier."""
        cid = self._check_cid(cid)
        torch = self._torch
        if not isinstance(chunk, torch.Tensor) or chunk.dtype != torch.complex64:
            raise TypeError("chunk must be a complex64 torch.Tensor")
        if chunk.numel() != self.chunk_dim:
            raise ValueError(f"chunk must have {self.chunk_dim} elements, got {chunk.numel()}")
        tier = self.tiers[cid]
        if tier == "VRAM" and chunk.device != self.device:
            raise ValueError(f"VRAM chunk must live on {self.device}, got {chunk.device}")
        if not chunk.is_contiguous():
            chunk = chunk.contiguous()
        if tier == "VRAM":
            self._store[cid] = chunk
        elif tier == "RAM":
            self._store[cid].copy_(chunk.detach().cpu())
        else:
            self._store[cid][:] = chunk.detach().cpu().numpy()
            self._store[cid].flush()

    def cleanup(self) -> None:
        """Release all tier storage and empty the CUDA cache (disk files stay)."""
        self._store.clear()
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def _run_unified_dense_core(
    torch: Any,
    ext: Any,
    dev: Any,
    ry_np: np.ndarray,
    rz_np: np.ndarray,
    n_chunks: int,
    vram_chunks: int,
    ram_chunks: int,
    swap_path: Path | None,
) -> tuple[float, dict[str, int]]:
    layers, n_qubits = ry_np.shape
    chunk_bits = n_chunks.bit_length() - 1
    low_n = n_qubits - chunk_bits
    chunk_dim = 1 << low_n
    store = UnifiedChunkStore(n_chunks, chunk_dim, vram_chunks, ram_chunks, swap_path, device=dev)

    for layer in range(layers):
        for cid in range(n_chunks):
            g = store.fetch(cid)
            for q in range(low_n):
                c = math.cos(0.5 * float(ry_np[layer, q]))
                s = math.sin(0.5 * float(ry_np[layer, q]))
                pn = complex(
                    math.cos(0.5 * float(rz_np[layer, q])),
                    -math.sin(0.5 * float(rz_np[layer, q])),
                )
                pp = complex(
                    math.cos(0.5 * float(rz_np[layer, q])),
                    math.sin(0.5 * float(rz_np[layer, q])),
                )
                v = g.view(1 << (low_n - q - 1), 2, 1 << q)
                a0 = v[:, 0, :].clone()
                a1 = v[:, 1, :]
                v[:, 0, :] = (c * a0 - s * a1) * pn
                v[:, 1, :] = (s * a0 + c * a1) * pp
                del a0
            store.save(cid, g)
        torch.cuda.empty_cache()

        for k in range(chunk_bits):
            q, stride = low_n + k, 1 << k
            c = math.cos(0.5 * float(ry_np[layer, q]))
            s = math.sin(0.5 * float(ry_np[layer, q]))
            pn = complex(
                math.cos(0.5 * float(rz_np[layer, q])),
                -math.sin(0.5 * float(rz_np[layer, q])),
            )
            pp = complex(
                math.cos(0.5 * float(rz_np[layer, q])),
                math.sin(0.5 * float(rz_np[layer, q])),
            )
            for cid in range(n_chunks):
                if (cid & stride) == 0:
                    cid1 = cid | stride
                    g0, g1 = store.fetch(cid), store.fetch(cid1)
                    a0 = g0.clone()
                    g0.copy_((c * a0 - s * g1) * pn)
                    g1.copy_((s * a0 + c * g1) * pp)
                    del a0
                    store.save(cid, g0)
                    store.save(cid1, g1)
            torch.cuda.empty_cache()

        with torch.cuda.device(dev):
            for cid in range(n_chunks):
                g = store.fetch(cid)
                ext.warpq_cz_ring_chunk(g, cid * chunk_dim, int(n_qubits))
                store.save(cid, g)
        torch.cuda.empty_cache()

    total_exp = 0.0
    with torch.cuda.device(dev):
        for cid in range(n_chunks):
            g = store.fetch(cid)
            total_exp += float(ext.warpq_z_sum_chunk(g, cid * chunk_dim, int(n_qubits)))
            del g
    tiers = {
        "VRAM": store.tiers.count("VRAM"),
        "RAM": store.tiers.count("RAM"),
        "DISK": store.tiers.count("DISK"),
    }
    store.cleanup()
    return float(total_exp), tiers


def run_unified_dense(
    theta_ry: Any,
    theta_rz: Any,
    n_chunks: int = 8,
    vram_chunks: int = 3,
    ram_chunks: int = 3,
    *,
    swap_dir: Any = None,
    device: Any = None,
) -> tuple[float, dict[str, int]]:
    """Run the exact dense ring-CZ ansatz across VRAM, RAM and disk tiers.

    The state vector (``2**N`` ``complex64`` amplitudes) is split into
    ``n_chunks`` equal chunks; ``vram_chunks`` live in CUDA VRAM, the next
    ``ram_chunks`` in host RAM and the remaining
    ``n_chunks - vram_chunks - ram_chunks`` in ``swap_dir/c_{cid}.bin``
    ``numpy.memmap`` files.  Each layer applies RY/RZ on all qubits and the
    CZ-ring sign (same ansatz as
    :func:`superfermion.warpq_gpu.cz_ring_forward`).

    Parameters
    ----------
    theta_ry, theta_rz
        Real tensors/arrays of shape ``[L, N]`` or ``[1, L, N]`` (single
        circuit, ``N <= 62``).
    n_chunks, vram_chunks, ram_chunks
        ``n_chunks`` must be a power of two with ``log2(n_chunks) <= N``;
        tier counts must be non-negative and sum to at most ``n_chunks``.
        The run-2 T4 configurations were ``(8, 3, 3)`` for N=20/24 and
        ``(32, 12, 10)`` for N=31.
    swap_dir
        Directory for disk chunks.  If ``None`` and disk chunks are used, a
        temporary directory is created and removed after the call.  If given,
        memmap files stay in that directory after the call.
    device
        Optional CUDA device; defaults to the current one.

    Returns
    -------
    (expectation, tiers)
        ``expectation`` is the Python float ``<sum_i Z_i>``; ``tiers`` is
        ``{"VRAM": ..., "RAM": ..., "DISK": ...}`` chunk counts.

    Notes
    -----
    Tier counts are placement budgets, not hard memory caps: the measured
    31-qubit T4 run used a GPU delta of 9,744 MB (nominal VRAM tier 6 GiB) and
    a host delta of 9,119 MB (nominal RAM tier 5 GiB).  Single precision.
    """
    ry_np, rz_np = _as_layer_matrices(theta_ry, theta_rz)
    _, n_qubits = ry_np.shape
    n_chunks = require_int(n_chunks, "n_chunks")
    vram_chunks = require_int(vram_chunks, "vram_chunks")
    ram_chunks = require_int(ram_chunks, "ram_chunks")
    if n_chunks < 1 or (n_chunks & (n_chunks - 1)) != 0:
        raise ValueError(f"n_chunks must be a power of two >= 1, got {n_chunks}")
    chunk_bits = n_chunks.bit_length() - 1
    if chunk_bits > n_qubits:
        raise ValueError(
            f"n_chunks={n_chunks} needs {chunk_bits} chunk bits but only "
            f"{n_qubits} qubits are available"
        )
    if n_qubits > _MAX_QUBITS_MEMORY:
        raise ValueError(f"run_unified_dense supports N <= {_MAX_QUBITS_MEMORY}, got N={n_qubits}")
    if vram_chunks < 0 or ram_chunks < 0:
        raise ValueError(
            f"tier chunk counts must be >= 0, got VRAM={vram_chunks}, RAM={ram_chunks}"
        )
    if vram_chunks + ram_chunks > n_chunks:
        raise ValueError(
            f"VRAM ({vram_chunks}) + RAM ({ram_chunks}) chunks exceed n_chunks={n_chunks}"
        )

    dev = resolve_device(device)
    torch = import_torch()
    ext = load_extension()
    use_disk = vram_chunks + ram_chunks < n_chunks
    if swap_dir is None and use_disk:
        with tempfile.TemporaryDirectory(prefix="warpq_swap_") as tmp:
            return _run_unified_dense_core(
                torch,
                ext,
                dev,
                ry_np,
                rz_np,
                n_chunks,
                vram_chunks,
                ram_chunks,
                Path(tmp),
            )
    swap_path = None if swap_dir is None else Path(swap_dir)
    return _run_unified_dense_core(
        torch, ext, dev, ry_np, rz_np, n_chunks, vram_chunks, ram_chunks, swap_path
    )


def _sub_layer_single(psi: Any, ry_l: Any, rz_l: Any, cz_open: Any) -> Any:
    m = int(math.log2(psi.numel()))
    for q in range(m):
        v = psi.view(1 << (m - q - 1), 2, 1 << q)
        c, s = math.cos(0.5 * float(ry_l[q])), math.sin(0.5 * float(ry_l[q]))
        pn = complex(math.cos(0.5 * float(rz_l[q])), -math.sin(0.5 * float(rz_l[q])))
        pp = complex(math.cos(0.5 * float(rz_l[q])), math.sin(0.5 * float(rz_l[q])))
        a0 = v[:, 0, :].clone()
        a1 = v[:, 1, :]
        v[:, 0, :] = (c * a0 - s * a1) * pn
        v[:, 1, :] = (s * a0 + c * a1) * pp
        del a0
    psi.mul_(cz_open)
    return psi


def streamed_sf_statevector(theta_ry: Any, theta_rz: Any, *, device: Any = None) -> float:
    """Exact ``<sum_i Z_i>`` of the open-chain RY/RZ/CZ ansatz, streamed.

    Model (v11 Milestone 2, verified up to 52 qubits on a 14.56 GiB T4):
    ``L`` layers; each layer applies ``RY(theta_ry[l, q])`` then
    ``RZ(theta_rz[l, q])`` to every qubit and then ``CZ`` on the open-chain
    edges ``(q, q + 1)`` for ``q = 0..N-2``.  There is **no** closing
    ``CZ(N - 1, 0)`` edge (unlike :func:`run_unified_dense`).

    ``N`` must be even; the qubits split into ``A = [0, N/2)`` and
    ``B = [N/2, N)``.  The ``2**L`` boundary branches are evolved one at a
    time on the GPU and stored in host RAM
    (``2 * 2**L * 2**(N/2) * 8`` bytes); the expectation is assembled from
    streamed Gram matrices.  Measured T4 GPU peak was ~8.5x the sub-register
    size (sub-register = ``2**(N/2)`` complex64 amplitudes).

    Parameters
    ----------
    theta_ry, theta_rz
        Real tensors/arrays of shape ``[L, N]`` or ``[1, L, N]``, ``N`` even,
        ``2 <= N <= 62``.
    device
        Optional CUDA device; defaults to the current one.

    Returns
    -------
    float
        Expectation value ``<sum_i Z_i>`` (single precision arithmetic).
    """
    ry_np, rz_np = _as_layer_matrices(theta_ry, theta_rz)
    layers, n_qubits = ry_np.shape
    if n_qubits % 2 != 0:
        raise ValueError(
            f"streamed_sf_statevector requires an even number of qubits, got N={n_qubits}"
        )
    if n_qubits < 2:
        raise ValueError(f"streamed_sf_statevector requires N >= 2, got N={n_qubits}")
    if n_qubits > _MAX_QUBITS_MEMORY:
        raise ValueError(
            f"streamed_sf_statevector supports N <= {_MAX_QUBITS_MEMORY}, got N={n_qubits}"
        )

    dev = resolve_device(device)
    torch = import_torch()
    ry = torch.as_tensor(np.ascontiguousarray(ry_np, dtype=np.float32)).to(dev)
    rz = torch.as_tensor(np.ascontiguousarray(rz_np, dtype=np.float32)).to(dev)

    m, dim = n_qubits // 2, 1 << (n_qubits // 2)
    n_branches = 1 << layers

    # Build open-chain CZ & Z-weight on the GPU in 2^m sub-blocks.
    idx = torch.arange(dim, device=dev, dtype=torch.int64)
    par = torch.zeros(dim, device=dev, dtype=torch.int64)
    for q in range(m - 1):
        par ^= ((idx >> q) & 1) & ((idx >> (q + 1)) & 1)
    cz_open = torch.where(par == 1, -1.0, 1.0).to(torch.float32)
    z_m = torch.full((dim,), float(m), device=dev, dtype=torch.float32)
    for q in range(m):
        z_m -= 2.0 * ((idx >> q) & 1).float()
    a_bit = (idx >> (m - 1)) & 1
    b_z = 1.0 - 2.0 * (idx & 1).float()
    del idx, par

    # Evolve each branch s in 0..2^L-1 independently and offload to CPU RAM.
    a_cpu: list[Any] = []
    b_cpu: list[Any] = []
    for s in range(n_branches):
        p_a = torch.zeros(dim, dtype=torch.complex64, device=dev)
        p_a[0] = 1.0
        p_b = torch.zeros(dim, dtype=torch.complex64, device=dev)
        p_b[0] = 1.0
        for layer in range(layers):
            bit_s = (s >> layer) & 1
            p_a = _sub_layer_single(p_a, ry[layer, :m], rz[layer, :m], cz_open)
            p_b = _sub_layer_single(p_b, ry[layer, m:], rz[layer, m:], cz_open)
            if bit_s == 0:
                p_a[a_bit == 1] = 0.0
            else:
                p_a[a_bit == 0] = 0.0
                p_b.mul_(b_z)
        a_cpu.append(p_a.cpu())
        b_cpu.append(p_b.cpu())
        del p_a, p_b
        torch.cuda.empty_cache()

    # Exact 2^L x 2^L Gram matrices, streaming two branches to the GPU at a time.
    g_a = torch.zeros((n_branches, n_branches), dtype=torch.complex64)
    g_b = torch.zeros((n_branches, n_branches), dtype=torch.complex64)
    m_a = torch.zeros((n_branches, n_branches), dtype=torch.complex64)
    m_b = torch.zeros((n_branches, n_branches), dtype=torch.complex64)
    for i in range(n_branches):
        ai = a_cpu[i].to(dev)
        bi = b_cpu[i].to(dev)
        ai_z = ai.conj() * z_m
        bi_z = bi.conj() * z_m
        for j in range(i, n_branches):
            aj = ai if i == j else a_cpu[j].to(dev)
            bj = bi if i == j else b_cpu[j].to(dev)
            ga = torch.dot(ai.conj(), aj).cpu()
            gb = torch.dot(bi.conj(), bj).cpu()
            ma = torch.dot(ai_z, aj).cpu()
            mb = torch.dot(bi_z, bj).cpu()
            g_a[i, j] = ga
            g_a[j, i] = ga.conj()
            g_b[i, j] = gb
            g_b[j, i] = gb.conj()
            m_a[i, j] = ma
            m_a[j, i] = ma.conj()
            m_b[i, j] = mb
            m_b[j, i] = mb.conj()
            if i != j:
                del aj, bj
        del ai, bi, ai_z, bi_z
        torch.cuda.empty_cache()

    val = float((m_a * g_b + g_a * m_b).real.sum().item())
    del a_cpu, b_cpu, cz_open, z_m, a_bit, b_z
    gc.collect()
    torch.cuda.empty_cache()
    return val


def _apply_1q_rho_gpu(rho: Any, u: Any, q: int, n: int) -> Any:
    torch = import_torch()
    dim = 1 << n
    low, high = 1 << q, 1 << (n - q - 1)
    r = rho.view(high, 2, low, dim)
    rho = torch.stack(
        (u[0, 0] * r[:, 0] + u[0, 1] * r[:, 1], u[1, 0] * r[:, 0] + u[1, 1] * r[:, 1]),
        dim=1,
    ).reshape(dim, dim)
    c = rho.view(dim, high, 2, low)
    uc = u.conj()
    return torch.stack(
        (
            uc[0, 0] * c[:, :, 0] + uc[0, 1] * c[:, :, 1],
            uc[1, 0] * c[:, :, 0] + uc[1, 1] * c[:, :, 1],
        ),
        dim=2,
    ).reshape(dim, dim)


def streamed_noisy_dm(theta_ry: Any, p_bf: float = 0.05, *, device: Any = None) -> float:
    """Exact noisy density-matrix expectation, streamed with ``4**L`` branches.

    Model (v11 Milestone 3, verified up to 26 qubits on a 14.56 GiB T4): the
    circuit starts in ``|0...0><0...0|``; each layer applies ``RY(theta_ry[l,q])``
    to every qubit (no RZ), then an independent bit-flip channel with
    probability ``p_bf`` on every qubit (``rho -> (1-p) rho + p X rho X``),
    then ``CZ`` on the open-chain edges ``(q, q + 1)`` for ``q = 0..N-2``.
    Returns ``<sum_i Z_i>``.  ``N`` must be even; one ``2**N`` complex64
    density matrix per half-register is live at a time (measured T4 GPU
    working set ~5x the printed ``4**(N/2) * 8`` bytes figure).

    Parameters
    ----------
    theta_ry
        Real tensor/array of shape ``[L, N]`` or ``[1, L, N]``, ``N`` even,
        ``2 <= N <= 62``.
    p_bf
        Bit-flip probability per qubit per layer, ``0 <= p_bf <= 1``.
    device
        Optional CUDA device; defaults to the current one.

    Returns
    -------
    float
        Noisy expectation value ``<sum_i Z_i>`` (single precision arithmetic).
    """
    p_bf = require_real(p_bf, "p_bf")
    if not 0.0 <= p_bf <= 1.0:
        raise ValueError(f"p_bf must be in [0, 1], got {p_bf}")
    ry_np = _as_single_matrix(theta_ry, "theta_ry")
    layers, n_qubits = ry_np.shape
    if n_qubits % 2 != 0:
        raise ValueError(f"streamed_noisy_dm requires an even number of qubits, got N={n_qubits}")
    if n_qubits < 2:
        raise ValueError(f"streamed_noisy_dm requires N >= 2, got N={n_qubits}")
    if n_qubits > _MAX_QUBITS_MEMORY:
        raise ValueError(f"streamed_noisy_dm supports N <= {_MAX_QUBITS_MEMORY}, got N={n_qubits}")

    dev = resolve_device(device)
    torch = import_torch()
    ry = torch.as_tensor(np.ascontiguousarray(ry_np, dtype=np.float32)).to(dev)
    x_gpu = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex64, device=dev)

    m, dim = n_qubits // 2, 1 << (n_qubits // 2)
    idx = torch.arange(dim, device=dev, dtype=torch.int64)
    par = torch.zeros(dim, device=dev, dtype=torch.int64)
    for q in range(m - 1):
        par ^= ((idx >> q) & 1) & ((idx >> (q + 1)) & 1)
    cz_open = torch.where(par == 1, -1.0, 1.0).to(torch.float32)
    z_m = torch.full((dim,), float(m), device=dev, dtype=torch.float32)
    for q in range(m):
        z_m -= 2.0 * ((idx >> q) & 1).float()
    p0_a = (((idx >> (m - 1)) & 1) == 0).to(torch.float32)
    p_a = [p0_a, 1.0 - p0_a]
    z_b = [torch.ones(dim, device=dev, dtype=torch.float32), 1.0 - 2.0 * (idx & 1).float()]

    total = 0.0
    n_branches = 4**layers
    for s in range(n_branches):
        # 1. Evolve ONE rho_A on the GPU, compute (trA, trHA), free it.
        r_a = torch.zeros((dim, dim), dtype=torch.complex64, device=dev)
        r_a[0, 0] = 1.0
        for layer in range(layers):
            code = (s >> (2 * layer)) & 3
            al, bl = code >> 1, code & 1
            for q in range(m):
                c, sn = math.cos(0.5 * float(ry[layer, q])), math.sin(0.5 * float(ry[layer, q]))
                u = torch.tensor([[c, -sn], [sn, c]], dtype=torch.complex64, device=dev)
                r_a = _apply_1q_rho_gpu(r_a, u, q, m)
                r_a = (1.0 - p_bf) * r_a + p_bf * _apply_1q_rho_gpu(r_a, x_gpu, q, m)
            r_a.mul_(cz_open.unsqueeze(1)).mul_(cz_open.unsqueeze(0))
            r_a.mul_(p_a[al].unsqueeze(1)).mul_(p_a[bl].unsqueeze(0))
        tr_a = torch.trace(r_a).item()
        tr_ha = (torch.diagonal(r_a) * z_m).sum().item()
        del r_a
        torch.cuda.empty_cache()

        # 2. Evolve ONE rho_B on the GPU, compute (trB, trHB), free it.
        r_b = torch.zeros((dim, dim), dtype=torch.complex64, device=dev)
        r_b[0, 0] = 1.0
        for layer in range(layers):
            code = (s >> (2 * layer)) & 3
            al, bl = code >> 1, code & 1
            for q in range(m):
                c, sn = (
                    math.cos(0.5 * float(ry[layer, m + q])),
                    math.sin(0.5 * float(ry[layer, m + q])),
                )
                u = torch.tensor([[c, -sn], [sn, c]], dtype=torch.complex64, device=dev)
                r_b = _apply_1q_rho_gpu(r_b, u, q, m)
                r_b = (1.0 - p_bf) * r_b + p_bf * _apply_1q_rho_gpu(r_b, x_gpu, q, m)
            r_b.mul_(cz_open.unsqueeze(1)).mul_(cz_open.unsqueeze(0))
            r_b.mul_(z_b[al].unsqueeze(1)).mul_(z_b[bl].unsqueeze(0))
        tr_b = torch.trace(r_b).item()
        tr_hb = (torch.diagonal(r_b) * z_m).sum().item()
        del r_b
        torch.cuda.empty_cache()

        total += (tr_ha * tr_b + tr_a * tr_hb).real
    return float(total)
