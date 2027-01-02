"""WarpQ GPU engines and memory-distribution engines as an optional subpackage.

This subpackage packages the WarpQ engines that won the verified original-scale
run-2 benchmark on a Tesla T4 (against CUDA-Q state-vector fp64/fp32,
CUDA-Q tensor networks, PennyLane ``lightning.gpu``/``lightning.tensor`` and
Qiskit Aer GPU), together with the memory-distribution engines that were
validated to be genuine in the same audit.  Run 3 re-verified the whole package
through the installed SF library (``from superfermion import warpq``) on a
Colab T4: every value reproduced run 2 bit-exactly or within fp32 tolerance.

GPU compute engine (``warpq_master_v2_ext``, compiled lazily with
``torch.utils.cpp_extension.load_inline`` from verbatim audited sources):

* :func:`cz_ring_forward` - dense fp32 ``<sum_i Z_i>`` for the ring-CZ
  ansatz, batched ``[B, L, N]``, ``5 <= N <= 28``.  Fastest engine at every
  tested width in run 2: 6.4-7.0x faster than CUDA-Q state-vector fp64 at
  n=20-28, 2.04-2.38x faster than CUDA-Q fp32 at n=20-28, 15-85x faster than
  PennyLane ``lightning.gpu`` and 16-58x faster than Qiskit Aer GPU.
* :func:`cz_ring_adjoint` - fused adjoint gradients ``(value, d/dry, d/drz)``
  for ``5 <= N <= 11`` (152.5 ms vs 10,496.5 ms param-shift VQE in run 2,
  206.5 ms vs 9,435.6 ms in run 3; note the adjoint-vs-param-shift comparison
  caveat).
* :func:`execute_generic` - arbitrary gate bytecode
  (``H X Y Z RX RY RZ CX CZ RZZ``) plus arbitrary Pauli-sum expectation,
  ``N <= 30`` (SRAM kernel for ``N <= 12``, persistent-workspace HBM kernel
  with low-11-qubit tile fusion above).

Memory-distribution engines:

* :class:`UnifiedChunkStore` / :func:`run_unified_dense` - exact dense
  ring-CZ state vector tiered across GPU VRAM, host RAM and disk memmaps.
  Verified on a 14.56 GiB T4 up to 31 qubits (16 GiB state, 10 disk chunks,
  1333.86 s in run 2 / 1142.75 s in run 3) with exact disk byte counts in every
  configuration.
* :func:`streamed_sf_statevector` - exact open-chain CZ ansatz expectation
  with ``2**L`` host-RAM branches; verified at 48/50/52 qubits (``L = 2``) on
  T4 with host peak exactly ``2 * 2**L * 2**(N/2) * 8`` bytes (run 2:
  1,023.8 / 2,047.7 / 4,095.7 MB; run 3: 1,023.7 / 2,047.8 / 4,095.7 MB).
* :func:`streamed_noisy_dm` - exact noisy density matrix (RY + per-qubit
  bit-flip channel + open-chain CZ) with ``4**L`` branches; verified at
  24/26 qubits (``L = 2``, ``p_bf = 0.05``) on T4.

Honest scope and limitations
----------------------------
* **CUDA-only, single precision.**  Nothing runs on CPU; the extension needs
  a CUDA build of PyTorch (>= 2.0), the CUDA toolkit (``nvcc``) and ``ninja``.
  First compilation takes about a minute on a T4 and is cached afterwards.
  Importing this subpackage requires only NumPy.
* **Accuracy.**  fp32 state-vector parity versus float64 was ~4e-6..8e-5 up
  to n=24 and drifts to 8.36e-4 (n=26) and 7.70e-4 (n=28).  Do not use it as
  a float64 reference.
* **Two different ansatz edge conventions.**  :func:`cz_ring_forward`,
  :func:`cz_ring_adjoint` and :func:`run_unified_dense` use the CZ **ring**
  (closing edge ``(N-1, 0)``); :func:`streamed_sf_statevector` and
  :func:`streamed_noisy_dm` use the CZ **open chain** (no closing edge), the
  exact model verified in the audit.
* **Memory tiers are placement budgets, not caps.**  The measured 31-qubit
  T4 run peaked at a GPU delta of 9,744 MB (run 3: 9,728 MB) against a nominal
  6 GiB VRAM tier and a host delta of 9,119 MB (run 3: 9,129 MB) against a
  nominal 5 GiB RAM tier.
* **Persistent GPU workspaces.**  ``cz_ring_forward`` (``N > 12``) and
  ``execute_generic`` (``N > 12``) keep static GPU buffers for the lifetime of
  the process; streamed engines allocated ~8.5x the sub-register on GPU for
  M2 and held one ``2**N``-element complex64 density matrix at a time for M3.
* **Not included.**  The v7 M2 out-of-core engine is refuted (measured peak
  >= 3.5x the full dense state; the "7x less memory" claim failed) and is not
  ported.  Broken or non-winning experimental cells (e.g. the Exp 5 K-way
  sub-register formula that silently truncates when ``N % K != 0``) are also
  excluded.  The NumPy photonics port is a separate subpackage
  (``superfermion.photonics``) and is unrelated to this one.

Quick start
-----------
::

    import torch
    from superfermion import warpq as wg   # alias of superfermion.warpq_gpu

    if wg.is_available():
        ry = torch.randn(4, 2, 10)   # [B, L, N]
        rz = torch.randn(4, 2, 10)
        values = wg.cz_ring_forward(ry, rz)              # [4] fp32 <sum Z>
        value, g_ry, g_rz = wg.cz_ring_adjoint(ry[:1], rz[:1])

        exp, tiers = wg.run_unified_dense(ry[0], rz[0], n_chunks=8, vram_chunks=3, ram_chunks=3)

        gates = [("h", q, None, None) for q in range(6)]
        gates += [("cx", q, q + 1, None) for q in range(5)]
        terms = {f"Z{q}": 1.0 for q in range(6)}
        out = wg.execute_generic(gates, torch.zeros(1, 1), terms, n_qubits=6)
"""

from __future__ import annotations

from .engine import (
    OpCode,
    cz_ring_adjoint,
    cz_ring_chunk,
    cz_ring_forward,
    encode_ops,
    encode_pauli_sum,
    execute_generic,
    z_sum_chunk,
)
from .extension import is_available, load_extension, status
from .memory import (
    UnifiedChunkStore,
    run_unified_dense,
    streamed_noisy_dm,
    streamed_sf_statevector,
)

__all__ = [
    "OpCode",
    "UnifiedChunkStore",
    "cz_ring_adjoint",
    "cz_ring_chunk",
    "cz_ring_forward",
    "encode_ops",
    "encode_pauli_sum",
    "execute_generic",
    "is_available",
    "load_extension",
    "run_unified_dense",
    "status",
    "streamed_noisy_dm",
    "streamed_sf_statevector",
    "z_sum_chunk",
]
