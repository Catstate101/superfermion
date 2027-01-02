# ruff: noqa: E501 -- CUDA_SRC/CPP_DECL are verbatim, digest-pinned CUDA/C++ source;
# their long lines cannot be wrapped without changing the pinned digests.
"""Verbatim CUDA/C++ source of the WarpQ master extension (``warpq_master_v2_ext``).

These are the exact source strings that were compiled and benchmarked in the
verified original-scale WarpQ audit (run 2, Tesla T4).  ``CUDA_SRC`` and
``CPP_DECL`` are byte-for-byte copies of the reviewed WarpQ master source; do
not edit them.  :mod:`superfermion.warpq_gpu.extension` compiles them verbatim
with ``torch.utils.cpp_extension.load_inline``
(``extra_cuda_cflags=["-O3", "--use_fast_math"]``).

Pinned digests (sha256 of the Python string values):

* ``CUDA_SRC`` - 5bc98b7e371f9f4feeb0fb6968afc723c8ee845fe0aa5afdf38fc54eb7ebcbcc (39,862 bytes)
* ``CPP_DECL`` - 4a51fde38d5cc5db3a6f04e72472cc3d2dfad6dba9854b4f9f2e5fe2b02b9ced (551 bytes)

The string values start and end with a newline, exactly as in the original
master cell.
"""

from __future__ import annotations

LOAD_INLINE_NAME = "warpq_master_v2_ext"

LOAD_INLINE_FUNCTIONS = (
    "warpq_v6_forward",
    "warpq_cuda_adjoint",
    "warpq_execute_generic",
    "warpq_cz_ring_chunk",
    "warpq_z_sum_chunk",
)

CUDA_SRC = r"""
#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <vector>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* reduce_buf) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) reduce_buf[wid] = val;
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        total = (lane < num_warps) ? reduce_buf[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) reduce_buf[0] = total;
    }
    __syncthreads();
    return reduce_buf[0];
}

// 64-bit safe CZ-ring parity (supports up to 63 qubits without overflow)
__device__ __forceinline__ float cz_ring_sign64(unsigned long long idx, int N) {
    unsigned long long rot = (idx >> 1) | ((idx & 1ULL) << (N - 1));
    return (__popcll(idx & rot) & 1) ? -1.0f : 1.0f;
}

// ============================================================================
// TIER 1 & 2: Full SRAM-Resident Kernel (N in [5, 12], up to 32 KB SRAM)
// ============================================================================
__global__ void warpq_sram_forward_kernel(
    const float* __restrict__ theta_ry,
    const float* __restrict__ theta_rz,
    float* __restrict__ out_exp,
    int L,
    int N
) {
    extern __shared__ float2 smem[];
    __shared__ float reduce_buf[32];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int dim = 1 << N;
    const int base_param = b * L * N;

    for (int idx = tid; idx < dim; idx += blockDim.x) {
        smem[idx] = (idx == 0) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    for (int l = 0; l < L; ++l) {
        int warp_q_end = (N < 5) ? N : 5;
        for (int q = 0; q < warp_q_end; ++q) {
            float ry = theta_ry[base_param + l * N + q];
            float rz = theta_rz[base_param + l * N + q];
            float c, s, cp, sp;
            __sincosf(0.5f * ry, &s, &c);
            __sincosf(0.5f * rz, &sp, &cp);
            int mask = 1 << q;
            int is_one = (lane >> q) & 1;
            float sign = is_one ? 1.0f : -1.0f;

            for (int idx = tid; idx < dim; idx += blockDim.x) {
                float2 amp = smem[idx];
                float2 partner;
                partner.x = __shfl_xor_sync(0xffffffff, amp.x, mask);
                partner.y = __shfl_xor_sync(0xffffffff, amp.y, mask);
                float r_re = is_one ? (s * partner.x + c * amp.x) : (c * amp.x - s * partner.x);
                float r_im = is_one ? (s * partner.y + c * amp.y) : (c * amp.y - s * partner.y);
                smem[idx] = make_float2(r_re * cp - sign * r_im * sp, r_im * cp + sign * r_re * sp);
            }
        }
        if (N > 5) __syncthreads();

        for (int q = 5; q < N; ++q) {
            float ry = theta_ry[base_param + l * N + q];
            float rz = theta_rz[base_param + l * N + q];
            float c, s, cp, sp;
            __sincosf(0.5f * ry, &s, &c);
            __sincosf(0.5f * rz, &sp, &cp);
            int stride = 1 << q;
            for (int idx = tid; idx < dim; idx += blockDim.x) {
                if ((idx & stride) == 0) {
                    int idx1 = idx | stride;
                    float2 a0 = smem[idx], a1 = smem[idx1];
                    float r0_re = c * a0.x - s * a1.x, r0_im = c * a0.y - s * a1.y;
                    float r1_re = s * a0.x + c * a1.x, r1_im = s * a0.y + c * a1.y;
                    smem[idx]  = make_float2(r0_re * cp + r0_im * sp, r0_im * cp - r0_re * sp);
                    smem[idx1] = make_float2(r1_re * cp - r1_im * sp, r1_im * cp + r1_re * sp);
                }
            }
            __syncthreads();
        }

        for (int idx = tid; idx < dim; idx += blockDim.x) {
            float sgn = cz_ring_sign64((unsigned long long)idx, N);
            smem[idx].x *= sgn;
            smem[idx].y *= sgn;
        }
        __syncthreads();
    }

    float local_sum = 0.0f;
    for (int idx = tid; idx < dim; idx += blockDim.x) {
        float2 amp = smem[idx];
        local_sum += (amp.x * amp.x + amp.y * amp.y) * (float)(N - 2 * __popc(idx));
    }
    float total = block_reduce_sum(local_sum, reduce_buf);
    if (tid == 0) out_exp[b] = total;
}

// ============================================================================
// TIER 3A (UPGRADED): 12-Qubit Low Tile (4096 amps = 32 KB SRAM, 24 gates in 1 HBM pass!)
// ============================================================================
__global__ void warpq_tile_low12_kernel(
    float2* __restrict__ state_buf,
    const float* __restrict__ theta_ry,
    const float* __restrict__ theta_rz,
    int l, int L, int N,
    int init_zero_state
) {
    __shared__ float2 smem[4096]; // 32 KB SRAM

    const unsigned long long tiles_per_circuit = 1ULL << (N - 12);
    const unsigned long long gblk = (unsigned long long)blockIdx.x;
    const int b = (int)(gblk / tiles_per_circuit);
    const unsigned long long tile_id = gblk - (unsigned long long)b * tiles_per_circuit;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const unsigned long long dim = 1ULL << N;
    float2* psi_b = state_buf + (unsigned long long)b * dim + (tile_id << 12);
    const int base_param = b * L * N + l * N;

    if (init_zero_state) {
        for (int i = tid; i < 4096; i += blockDim.x) {
            smem[i] = (tile_id == 0ULL && i == 0) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
        }
    } else {
        // Vectorized 128-bit float4 coalesced loads (2 complex64 amplitudes per instruction!)
        float4* smem4 = reinterpret_cast<float4*>(smem);
        const float4* psi4 = reinterpret_cast<const float4*>(psi_b);
        for (int i = tid; i < 2048; i += blockDim.x) {
            smem4[i] = psi4[i];
        }
    }
    __syncthreads();

    // Qubits 0..4 via warp shuffle
    for (int q = 0; q < 5; ++q) {
        float ry = theta_ry[base_param + q];
        float rz = theta_rz[base_param + q];
        float c, s, cp, sp;
        __sincosf(0.5f * ry, &s, &c);
        __sincosf(0.5f * rz, &sp, &cp);
        int mask = 1 << q;
        int is_one = (lane >> q) & 1;
        float sign = is_one ? 1.0f : -1.0f;

        for (int i = tid; i < 4096; i += blockDim.x) {
            float2 amp = smem[i];
            float2 partner;
            partner.x = __shfl_xor_sync(0xffffffff, amp.x, mask);
            partner.y = __shfl_xor_sync(0xffffffff, amp.y, mask);
            float r_re = is_one ? (s * partner.x + c * amp.x) : (c * amp.x - s * partner.x);
            float r_im = is_one ? (s * partner.y + c * amp.y) : (c * amp.y - s * partner.y);
            smem[i] = make_float2(r_re * cp - sign * r_im * sp, r_im * cp + sign * r_re * sp);
        }
    }
    __syncthreads();

    // Qubits 5..11 in 32 KB shared memory
    for (int q = 5; q < 12; ++q) {
        float ry = theta_ry[base_param + q];
        float rz = theta_rz[base_param + q];
        float c, s, cp, sp;
        __sincosf(0.5f * ry, &s, &c);
        __sincosf(0.5f * rz, &sp, &cp);
        int stride = 1 << q;
        for (int i = tid; i < 4096; i += blockDim.x) {
            if ((i & stride) == 0) {
                int i1 = i | stride;
                float2 a0 = smem[i], a1 = smem[i1];
                float r0_re = c * a0.x - s * a1.x, r0_im = c * a0.y - s * a1.y;
                float r1_re = s * a0.x + c * a1.x, r1_im = s * a0.y + c * a1.y;
                smem[i]  = make_float2(r0_re * cp + r0_im * sp, r0_im * cp - r0_re * sp);
                smem[i1] = make_float2(r1_re * cp - r1_im * sp, r1_im * cp + r1_re * sp);
            }
        }
        __syncthreads();
    }

    // Vectorized 128-bit float4 coalesced stores
    float4* smem4 = reinterpret_cast<float4*>(smem);
    float4* psi4  = reinterpret_cast<float4*>(psi_b);
    for (int i = tid; i < 2048; i += blockDim.x) {
        psi4[i] = smem4[i];
    }
}

// ============================================================================
// TIER 3B (UPGRADED): Coalesced 2D High-6 Tile (32 lanes x 64 = 16 KB SRAM, 64-bit safe!)
// ============================================================================
__global__ void warpq_tile_high6_kernel(
    float2* __restrict__ state_buf,
    const float* __restrict__ theta_ry,
    const float* __restrict__ theta_rz,
    float* __restrict__ out_exp,
    int l, int L, int N,
    int q_start, int K,          // 1 <= K <= 6
    int apply_cz, int reduce_obs
) {
    __shared__ float2 smem[64 * 32]; // 2048 float2 = 16 KB SRAM
    __shared__ float reduce_buf[32];

    const int tile_h = 1 << K;
    const unsigned long long num_low_blks = 1ULL << (q_start - 5);
    const unsigned long long num_hi_blks  = 1ULL << (N - q_start - K);
    const unsigned long long blks_per_circuit = num_low_blks * num_hi_blks;

    const unsigned long long gblk = (unsigned long long)blockIdx.x;
    const int b = (int)(gblk / blks_per_circuit);
    const unsigned long long blk_id = gblk - (unsigned long long)b * blks_per_circuit;
    const unsigned long long low_blk = blk_id & (num_low_blks - 1ULL);
    const unsigned long long hi_blk  = blk_id >> (q_start - 5);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    const unsigned long long dim = 1ULL << N;
    float2* psi_b = state_buf + (unsigned long long)b * dim;
    const unsigned long long base_idx = (hi_blk << (q_start + K)) | (low_blk << 5);
    const int base_param = b * L * N + l * N;

    for (int h = warp_id; h < tile_h; h += num_warps) {
        unsigned long long full_idx = base_idx | ((unsigned long long)h << q_start) | (unsigned long long)lane;
        smem[h * 32 + lane] = psi_b[full_idx];
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float ry = theta_ry[base_param + q_start + k];
        float rz = theta_rz[base_param + q_start + k];
        float c, s, cp, sp;
        __sincosf(0.5f * ry, &s, &c);
        __sincosf(0.5f * rz, &sp, &cp);

        int stride_h = 1 << k;
        for (int h = warp_id; h < tile_h; h += num_warps) {
            if ((h & stride_h) == 0) {
                int h1 = h | stride_h;
                float2 a0 = smem[h * 32 + lane], a1 = smem[h1 * 32 + lane];
                float r0_re = c * a0.x - s * a1.x, r0_im = c * a0.y - s * a1.y;
                float r1_re = s * a0.x + c * a1.x, r1_im = s * a0.y + c * a1.y;
                smem[h * 32 + lane]  = make_float2(r0_re * cp + r0_im * sp, r0_im * cp - r0_re * sp);
                smem[h1 * 32 + lane] = make_float2(r1_re * cp - r1_im * sp, r1_im * cp + r1_re * sp);
            }
        }
        __syncthreads();
    }

    if (reduce_obs) {
        float local_sum = 0.0f;
        for (int h = warp_id; h < tile_h; h += num_warps) {
            unsigned long long full_idx = base_idx | ((unsigned long long)h << q_start) | (unsigned long long)lane;
            float2 amp = smem[h * 32 + lane];
            float prob = amp.x * amp.x + amp.y * amp.y;
            float z_w  = (float)(N - 2 * __popcll(full_idx));
            local_sum += prob * z_w;
        }
        float total = block_reduce_sum(local_sum, reduce_buf);
        if (tid == 0) atomicAdd(&out_exp[b], total);
    } else {
        for (int h = warp_id; h < tile_h; h += num_warps) {
            unsigned long long full_idx = base_idx | ((unsigned long long)h << q_start) | (unsigned long long)lane;
            float2 amp = smem[h * 32 + lane];
            if (apply_cz) {
                float sgn = cz_ring_sign64(full_idx, N);
                amp.x *= sgn;
                amp.y *= sgn;
            }
            psi_b[full_idx] = amp;
        }
    }
}

// Persistent GPU workspace pool (zero per-call allocation overhead!)
static torch::Tensor g_v6_workspace;

torch::Tensor warpq_v6_forward(torch::Tensor theta_ry, torch::Tensor theta_rz) {
    TORCH_CHECK(theta_ry.is_cuda() && theta_rz.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(theta_ry.dtype() == torch::kFloat32 && theta_rz.dtype() == torch::kFloat32, "Inputs must be float32");
    auto ry = theta_ry.contiguous();
    auto rz = theta_rz.contiguous();
    int B = ry.size(0);
    int L = ry.size(1);
    int N = ry.size(2);
    TORCH_CHECK(N >= 5 && N <= 28, "WarpQ v6 supports N in [5, 28] qubits (up to 2 GB state on 16 GB T4)");

    if (N <= 12) {
        auto out = torch::empty({B}, ry.options());
        int dim = 1 << N;
        int threads = (dim < 256) ? dim : 256;
        warpq_sram_forward_kernel<<<B, threads, dim * sizeof(float2)>>>(
            ry.data_ptr<float>(), rz.data_ptr<float>(), out.data_ptr<float>(), L, N
        );
        cudaError_t err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, "SRAM kernel error: ", cudaGetErrorString(err));
        return out;
    }

    auto out = torch::zeros({B}, ry.options());
    unsigned long long dim = 1ULL << N;
    int64_t needed_floats = (int64_t)B * (int64_t)dim * 2LL;
    if (!g_v6_workspace.defined() || g_v6_workspace.numel() < needed_floats) {
        g_v6_workspace = torch::empty({needed_floats}, ry.options());
    }
    float2* state_ptr = reinterpret_cast<float2*>(g_v6_workspace.data_ptr<float>());

    unsigned long long low_blocks = (unsigned long long)B * (1ULL << (N - 12));

    for (int l = 0; l < L; ++l) {
        // Pass 1: Fuse all 12 low qubits (q = 0..11) in 1 vectorized float4 HBM pass
        warpq_tile_low12_kernel<<<(unsigned int)low_blocks, 256>>>(
            state_ptr, ry.data_ptr<float>(), rz.data_ptr<float>(),
            l, L, N, (l == 0) ? 1 : 0
        );

        // Pass 2+: Fuse high qubits in chunks of up to 6 qubits (16 KB SRAM, 100% coalesced)
        int q_start = 12;
        while (q_start < N) {
            int rem = N - q_start;
            int K = (rem > 6) ? 6 : rem;
            int is_last_chunk = (q_start + K == N) ? 1 : 0;
            int is_final_layer = (l == L - 1) ? 1 : 0;

            unsigned long long num_low_blks = 1ULL << (q_start - 5);
            unsigned long long num_hi_blks  = 1ULL << (N - q_start - K);
            unsigned long long high_blocks  = (unsigned long long)B * num_low_blks * num_hi_blks;
            int threads = ((1 << K) * 32 < 256) ? ((1 << K) * 32) : 256;

            warpq_tile_high6_kernel<<<(unsigned int)high_blocks, threads>>>(
                state_ptr, ry.data_ptr<float>(), rz.data_ptr<float>(),
                out.data_ptr<float>(),
                l, L, N, q_start, K,
                is_last_chunk,
                (is_last_chunk && is_final_layer) ? 1 : 0
            );
            q_start += K;
        }
    }

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "Tier-3 v6 kernel error: ", cudaGetErrorString(err));
    return out;
}

__global__ void warpq_cuda_adjoint_kernel(
    const float* __restrict__ theta_ry,
    const float* __restrict__ theta_rz,
    float* __restrict__ out_exp,
    float* __restrict__ grad_ry,
    float* __restrict__ grad_rz,
    int L,
    int N
) {
    extern __shared__ float2 smem_all[];
    __shared__ float reduce_buf[32];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int dim = 1 << N;
    const int base_param = b * L * N;

    float2* psi = smem_all;
    float2* lam = smem_all + dim;

    for (int idx = tid; idx < dim; idx += blockDim.x) {
        psi[idx] = (idx == 0) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    for (int l = 0; l < L; ++l) {
        for (int q = 0; q < N; ++q) {
            float ry = theta_ry[base_param + l * N + q];
            float rz = theta_rz[base_param + l * N + q];
            float c, s, cp, sp;
            __sincosf(0.5f * ry, &s, &c);
            __sincosf(0.5f * rz, &sp, &cp);

            int stride = 1 << q;
            for (int idx = tid; idx < dim; idx += blockDim.x) {
                if ((idx & stride) == 0) {
                    int idx1 = idx | stride;
                    float2 a0 = psi[idx];
                    float2 a1 = psi[idx1];
                    float r0_re = c * a0.x - s * a1.x;
                    float r0_im = c * a0.y - s * a1.y;
                    float r1_re = s * a0.x + c * a1.x;
                    float r1_im = s * a0.y + c * a1.y;
                    psi[idx]  = make_float2(r0_re * cp + r0_im * sp, r0_im * cp - r0_re * sp);
                    psi[idx1] = make_float2(r1_re * cp - r1_im * sp, r1_im * cp + r1_re * sp);
                }
            }
            __syncthreads();
        }
        for (int idx = tid; idx < dim; idx += blockDim.x) {
            float sgn = cz_ring_sign64((unsigned long long)idx, N);
            psi[idx].x *= sgn;
            psi[idx].y *= sgn;
        }
        __syncthreads();
    }

    float local_exp = 0.0f;
    for (int idx = tid; idx < dim; idx += blockDim.x) {
        float2 p = psi[idx];
        float z_w = (float)(N - 2 * __popc(idx));
        lam[idx] = make_float2(p.x * z_w, p.y * z_w);
        local_exp += (p.x * p.x + p.y * p.y) * z_w;
    }
    float total_exp = block_reduce_sum(local_exp, reduce_buf);
    if (tid == 0) out_exp[b] = total_exp;

    for (int l = L - 1; l >= 0; --l) {
        for (int idx = tid; idx < dim; idx += blockDim.x) {
            float sgn = cz_ring_sign64((unsigned long long)idx, N);
            psi[idx].x *= sgn; psi[idx].y *= sgn;
            lam[idx].x *= sgn; lam[idx].y *= sgn;
        }
        __syncthreads();

        for (int q = N - 1; q >= 0; --q) {
            int p_idx = base_param + l * N + q;
            float ry = theta_ry[p_idx];
            float rz = theta_rz[p_idx];
            float c, s, cp, sp;
            __sincosf(0.5f * ry, &s, &c);
            __sincosf(0.5f * rz, &sp, &cp);
            int stride = 1 << q;

            float local_grz = 0.0f;
            for (int idx = tid; idx < dim; idx += blockDim.x) {
                float2 p = psi[idx];
                float2 lm = lam[idx];
                int is_one = (idx & stride) != 0;

                float dp_re = is_one ? (-0.5f * p.y) : (0.5f * p.y);
                float dp_im = is_one ? (0.5f * p.x)  : (-0.5f * p.x);
                local_grz += 2.0f * (lm.x * dp_re + lm.y * dp_im);

                float sgn = is_one ? -1.0f : 1.0f;
                psi[idx] = make_float2(p.x * cp - sgn * p.y * sp, p.y * cp + sgn * p.x * sp);
                lam[idx] = make_float2(lm.x * cp - sgn * lm.y * sp, lm.y * cp + sgn * lm.x * sp);
            }
            float grz = block_reduce_sum(local_grz, reduce_buf);
            if (tid == 0) grad_rz[p_idx] = grz;
            __syncthreads();

            float local_gry = 0.0f;
            for (int idx = tid; idx < dim; idx += blockDim.x) {
                if ((idx & stride) == 0) {
                    int idx1 = idx | stride;
                    float2 p0 = psi[idx],  p1 = psi[idx1];
                    float2 l0 = lam[idx],  l1 = lam[idx1];

                    float dp0_re = -0.5f * p1.x, dp0_im = -0.5f * p1.y;
                    float dp1_re =  0.5f * p0.x, dp1_im =  0.5f * p0.y;
                    local_gry += 2.0f * (l0.x * dp0_re + l0.y * dp0_im + l1.x * dp1_re + l1.y * dp1_im);

                    psi[idx]  = make_float2(c * p0.x + s * p1.x, c * p0.y + s * p1.y);
                    psi[idx1] = make_float2(-s * p0.x + c * p1.x, -s * p0.y + c * p1.y);
                    lam[idx]  = make_float2(c * l0.x + s * l1.x, c * l0.y + s * l1.y);
                    lam[idx1] = make_float2(-s * l0.x + c * l1.x, -s * l0.y + c * l1.y);
                }
            }
            float gry = block_reduce_sum(local_gry, reduce_buf);
            if (tid == 0) grad_ry[p_idx] = gry;
            __syncthreads();
        }
    }
}


std::vector<torch::Tensor> warpq_cuda_adjoint(torch::Tensor theta_ry, torch::Tensor theta_rz) {
    TORCH_CHECK(theta_ry.is_cuda() && theta_rz.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(theta_ry.dtype() == torch::kFloat32 && theta_rz.dtype() == torch::kFloat32, "Inputs must be float32");
    auto ry = theta_ry.contiguous();
    auto rz = theta_rz.contiguous();
    int B = ry.size(0);
    int L = ry.size(1);
    int N = ry.size(2);
    TORCH_CHECK(N >= 5 && N <= 11, "Shared-memory adjoint kernel supports N in [5, 11]");

    auto out = torch::empty({B}, ry.options());
    auto g_ry = torch::empty_like(ry);
    auto g_rz = torch::empty_like(rz);
    int dim = 1 << N;
    int threads = (dim < 256) ? dim : 256;
    size_t smem_bytes = 2 * dim * sizeof(float2);

    warpq_cuda_adjoint_kernel<<<B, threads, smem_bytes>>>(
        ry.data_ptr<float>(), rz.data_ptr<float>(),
        out.data_ptr<float>(), g_ry.data_ptr<float>(), g_rz.data_ptr<float>(), L, N
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA adjoint kernel error: ", cudaGetErrorString(err));
    return {out, g_ry, g_rz};
}

// Generic Bytecode OpCodes
#define OP_H   0
#define OP_X   1
#define OP_Y   2
#define OP_Z   3
#define OP_RX  4
#define OP_RY  5
#define OP_RZ  6
#define OP_CX  7
#define OP_CZ  8
#define OP_RZZ 9


// Apply any 1-qubit gate in-place on pair (a0, a1)
__device__ __forceinline__ void apply_1q_pair(
    int op, float angle, float2 a0, float2 a1, float2& b0, float2& b1
) {
    if (op == OP_H) {
        const float inv_s2 = 0.7071067811865475f;
        b0 = make_float2((a0.x + a1.x) * inv_s2, (a0.y + a1.y) * inv_s2);
        b1 = make_float2((a0.x - a1.x) * inv_s2, (a0.y - a1.y) * inv_s2);
    } else if (op == OP_X) {
        b0 = a1;
        b1 = a0;
    } else if (op == OP_Y) {
        b0 = make_float2(a1.y, -a1.x);
        b1 = make_float2(-a0.y, a0.x);
    } else if (op == OP_Z) {
        b0 = a0;
        b1 = make_float2(-a1.x, -a1.y);
    } else if (op == OP_RX) {
        float s, c;
        __sincosf(0.5f * angle, &s, &c);
        // Rx = [[c, -is], [-is, c]]
        b0 = make_float2(c * a0.x + s * a1.y, c * a0.y - s * a1.x);
        b1 = make_float2(s * a0.y + c * a1.x, -s * a0.x + c * a1.y);
    } else if (op == OP_RY) {
        float s, c;
        __sincosf(0.5f * angle, &s, &c);
        b0 = make_float2(c * a0.x - s * a1.x, c * a0.y - s * a1.y);
        b1 = make_float2(s * a0.x + c * a1.x, s * a0.y + c * a1.y);
    } else if (op == OP_RZ) {
        float s, c;
        __sincosf(0.5f * angle, &s, &c);
        b0 = make_float2(a0.x * c + a0.y * s, a0.y * c - a0.x * s);
        b1 = make_float2(a1.x * c - a1.y * s, a1.y * c + a1.x * s);
    } else {
        b0 = a0; b1 = a1;
    }
}

// ============================================================================
// TIER 1/2: Generic Bytecode SRAM-Resident Kernel (Arbitrary Gates & Paulis, N <= 12)
// ============================================================================
__global__ void warpq_generic_sram_kernel(
    const int* __restrict__ ops,          // [G, 4] -> (op, q0, q1, pidx)
    int G,
    const float* __restrict__ params,     // [B, P]
    int P,
    const float* __restrict__ pauli_coeff,// [M]
    const int* __restrict__ pauli_xmask,  // [M]
    const int* __restrict__ pauli_zmask,  // [M]
    const int* __restrict__ pauli_ycnt,   // [M]
    int M,
    float* __restrict__ out_exp,          // [B]
    int N
) {
    extern __shared__ float2 smem[];
    __shared__ float reduce_buf[32];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int dim = 1 << N;
    const float* p_b = params + (size_t)b * P;

    for (int idx = tid; idx < dim; idx += blockDim.x) {
        smem[idx] = (idx == 0) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    // Execute arbitrary gate bytecode in SRAM
    for (int g = 0; g < G; ++g) {
        int op   = ops[g * 4 + 0];
        int q0   = ops[g * 4 + 1];
        int q1   = ops[g * 4 + 2];
        int pidx = ops[g * 4 + 3];
        float angle = (pidx >= 0) ? p_b[pidx] : 0.0f;

        if (op <= OP_RZ) {
            int stride = 1 << q0;
            for (int idx = tid; idx < dim; idx += blockDim.x) {
                if ((idx & stride) == 0) {
                    int idx1 = idx | stride;
                    float2 b0, b1;
                    apply_1q_pair(op, angle, smem[idx], smem[idx1], b0, b1);
                    smem[idx]  = b0;
                    smem[idx1] = b1;
                }
            }
        } else if (op == OP_CX) {
            int c_mask = 1 << q0;
            int t_mask = 1 << q1;
            for (int idx = tid; idx < dim; idx += blockDim.x) {
                if ((idx & c_mask) && ((idx & t_mask) == 0)) {
                    int idx1 = idx | t_mask;
                    float2 tmp = smem[idx];
                    smem[idx]  = smem[idx1];
                    smem[idx1] = tmp;
                }
            }
        } else if (op == OP_CZ) {
            int both = (1 << q0) | (1 << q1);
            for (int idx = tid; idx < dim; idx += blockDim.x) {
                if ((idx & both) == both) {
                    smem[idx].x = -smem[idx].x;
                    smem[idx].y = -smem[idx].y;
                }
            }
        } else if (op == OP_RZZ) {
            // exp(-i * angle/2 * Z_q0 Z_q1): same bits -> exp(-i a/2), diff bits -> exp(+i a/2)
            float s, c;
            __sincosf(0.5f * angle, &s, &c);
            for (int idx = tid; idx < dim; idx += blockDim.x) {
                int b0 = (idx >> q0) & 1;
                int b1 = (idx >> q1) & 1;
                float sgn = (b0 == b1) ? -1.0f : 1.0f;
                float2 a = smem[idx];
                smem[idx] = make_float2(a.x * c - sgn * a.y * s, a.y * c + sgn * a.x * s);
            }
        }
        __syncthreads();
    }

    // Evaluate arbitrary Pauli-sum SpinOperator H = sum_m c_m P_m in SRAM
    float local_sum = 0.0f;
    for (int idx = tid; idx < dim; idx += blockDim.x) {
        float2 psi_j = smem[idx];
        for (int m = 0; m < M; ++m) {
            int xm = pauli_xmask[m];
            int zm = pauli_zmask[m];
            int yc = pauli_ycnt[m];
            float cm = pauli_coeff[m];

            float2 psi_k = smem[idx ^ xm];
            // conj(psi_k) * psi_j
            float prod_re = psi_k.x * psi_j.x + psi_k.y * psi_j.y;
            float prod_im = psi_k.x * psi_j.y - psi_k.y * psi_j.x;

            // Multiply by i^(yc mod 4) and take real part
            float val_re = 0.0f;
            int ym = yc & 3;
            if (ym == 0)      val_re =  prod_re;
            else if (ym == 1) val_re = -prod_im;
            else if (ym == 2) val_re = -prod_re;
            else              val_re =  prod_im;

            float z_sgn = (__popc(idx & zm) & 1) ? -1.0f : 1.0f;
            local_sum += cm * z_sgn * val_re;
        }
    }

    float total = block_reduce_sum(local_sum, reduce_buf);
    if (tid == 0) out_exp[b] = total;
}

// ============================================================================
// TIER 3: Persistent-Pool Fused Low-11 Tile + Coalesced High-6 Tile (N in [13, 22])
// ============================================================================
__global__ void warpq_generic_hbm_init_kernel(float2* __restrict__ state_buf, int B, size_t dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * dim;
    if (idx < total) {
        size_t local = idx & (dim - 1);
        state_buf[idx] = (local == 0) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
    }
}

// Executes a contiguous sub-sequence of gates [g_start, g_end) that only touch qubits < 11 (2048 amps = 16 KB SRAM!)
__global__ void warpq_generic_low11_tile_kernel(
    float2* __restrict__ state_buf,
    const int* __restrict__ ops,
    int g_start, int g_end,
    const float* __restrict__ params, int P,
    int N
) {
    __shared__ float2 smem[2048];
    const int tiles_per_circuit = 1 << (N - 11);
    const int b = blockIdx.x / tiles_per_circuit;
    const int tile_id = blockIdx.x % tiles_per_circuit;
    const int tid = threadIdx.x;
    const size_t dim = (size_t)1 << N;
    float2* psi_b = state_buf + (size_t)b * dim + ((size_t)tile_id << 11);
    const float* p_b = params + (size_t)b * P;

    for (int i = tid; i < 2048; i += blockDim.x) smem[i] = psi_b[i];
    __syncthreads();

    for (int g = g_start; g < g_end; ++g) {
        int op   = ops[g * 4 + 0];
        int q0   = ops[g * 4 + 1];
        int q1   = ops[g * 4 + 2];
        int pidx = ops[g * 4 + 3];
        float angle = (pidx >= 0) ? p_b[pidx] : 0.0f;

        if (op <= OP_RZ) {
            int stride = 1 << q0;
            for (int i = tid; i < 2048; i += blockDim.x) {
                if ((i & stride) == 0) {
                    int i1 = i | stride;
                    float2 b0, b1;
                    apply_1q_pair(op, angle, smem[i], smem[i1], b0, b1);
                    smem[i] = b0; smem[i1] = b1;
                }
            }
        } else if (op == OP_CX) {
            int cm = 1 << q0, tm = 1 << q1;
            for (int i = tid; i < 2048; i += blockDim.x) {
                if ((i & cm) && ((i & tm) == 0)) {
                    int i1 = i | tm;
                    float2 tmp = smem[i]; smem[i] = smem[i1]; smem[i1] = tmp;
                }
            }
        } else if (op == OP_CZ) {
            int both = (1 << q0) | (1 << q1);
            for (int i = tid; i < 2048; i += blockDim.x) {
                if ((i & both) == both) { smem[i].x = -smem[i].x; smem[i].y = -smem[i].y; }
            }
        } else if (op == OP_RZZ) {
            float s, c; __sincosf(0.5f * angle, &s, &c);
            for (int i = tid; i < 2048; i += blockDim.x) {
                float sgn = (((i >> q0) & 1) == ((i >> q1) & 1)) ? -1.0f : 1.0f;
                float2 a = smem[i];
                smem[i] = make_float2(a.x * c - sgn * a.y * s, a.y * c + sgn * a.x * s);
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < 2048; i += blockDim.x) psi_b[i] = smem[i];
}

// Executes a single general high-qubit gate (1Q, CX, CZ, or RZZ) across HBM
__global__ void warpq_generic_hbm_gate_kernel(
    float2* __restrict__ state_buf,
    int op, int q0, int q1, int pidx,
    const float* __restrict__ params, int P,
    int B, size_t dim
) {
    size_t half_dim = (op <= OP_RZ || op == OP_CX) ? (dim >> 1) : dim;
    size_t gidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * half_dim;
    if (gidx >= total) return;

    int b = (int)(gidx / half_dim);
    size_t local = gidx - (size_t)b * half_dim;
    float2* psi_b = state_buf + (size_t)b * dim;
    float angle = (pidx >= 0) ? params[(size_t)b * P + pidx] : 0.0f;

    if (op <= OP_RZ) {
        size_t stride = (size_t)1 << q0;
        size_t low_mask = stride - 1;
        size_t idx0 = ((local & ~low_mask) << 1) | (local & low_mask);
        size_t idx1 = idx0 | stride;
        float2 b0, b1;
        apply_1q_pair(op, angle, psi_b[idx0], psi_b[idx1], b0, b1);
        psi_b[idx0] = b0;
        psi_b[idx1] = b1;
    } else if (op == OP_CX) {
        size_t t_stride = (size_t)1 << q1;
        size_t low_mask = t_stride - 1;
        size_t idx0 = ((local & ~low_mask) << 1) | (local & low_mask);
        if ((idx0 >> q0) & 1) {
            size_t idx1 = idx0 | t_stride;
            float2 tmp = psi_b[idx0]; psi_b[idx0] = psi_b[idx1]; psi_b[idx1] = tmp;
        }
    } else if (op == OP_CZ) {
        if (((local >> q0) & 1) && ((local >> q1) & 1)) {
            psi_b[local].x = -psi_b[local].x;
            psi_b[local].y = -psi_b[local].y;
        }
    } else if (op == OP_RZZ) {
        float s, c; __sincosf(0.5f * angle, &s, &c);
        float sgn = (((local >> q0) & 1) == ((local >> q1) & 1)) ? -1.0f : 1.0f;
        float2 a = psi_b[local];
        psi_b[local] = make_float2(a.x * c - sgn * a.y * s, a.y * c + sgn * a.x * s);
    }
}

// Evaluates arbitrary Pauli-sum SpinOperator on HBM state vector
__global__ void warpq_generic_hbm_pauli_kernel(
    const float2* __restrict__ state_buf,
    const float* __restrict__ pauli_coeff,
    const int* __restrict__ pauli_xmask,
    const int* __restrict__ pauli_zmask,
    const int* __restrict__ pauli_ycnt,
    int M,
    float* __restrict__ out_exp,
    int B, size_t dim
) {
    __shared__ float reduce_buf[32];
    int blks_per_circuit = gridDim.x / B;
    int b = blockIdx.x / blks_per_circuit;
    int blk_local = blockIdx.x % blks_per_circuit;
    const float2* psi_b = state_buf + (size_t)b * dim;

    size_t start = (size_t)blk_local * blockDim.x + threadIdx.x;
    size_t step  = (size_t)blks_per_circuit * blockDim.x;

    float local_sum = 0.0f;
    for (size_t idx = start; idx < dim; idx += step) {
        float2 psi_j = psi_b[idx];
        for (int m = 0; m < M; ++m) {
            int xm = pauli_xmask[m];
            int zm = pauli_zmask[m];
            int yc = pauli_ycnt[m];
            float cm = pauli_coeff[m];

            float2 psi_k = psi_b[idx ^ (size_t)xm];
            float prod_re = psi_k.x * psi_j.x + psi_k.y * psi_j.y;
            float prod_im = psi_k.x * psi_j.y - psi_k.y * psi_j.x;

            float val_re = 0.0f;
            int ym = yc & 3;
            if (ym == 0)      val_re =  prod_re;
            else if (ym == 1) val_re = -prod_im;
            else if (ym == 2) val_re = -prod_re;
            else              val_re =  prod_im;

            float z_sgn = (__popcll(idx & (size_t)zm) & 1) ? -1.0f : 1.0f;
            local_sum += cm * z_sgn * val_re;
        }
    }

    float total = block_reduce_sum(local_sum, reduce_buf);
    if (threadIdx.x == 0) atomicAdd(&out_exp[b], total);
}

// Persistent GPU workspace buffer to eliminate per-call torch::empty allocations
static torch::Tensor g_workspace_buf;

torch::Tensor warpq_execute_generic(
    torch::Tensor ops_gpu,         // [G, 4] int32 on CUDA
    torch::Tensor ops_cpu,         // [G, 4] int32 on CPU (for Tier-3 fusion planning)
    torch::Tensor params,          // [B, P] float32 on CUDA
    torch::Tensor pauli_coeff,     // [M] float32 on CUDA
    torch::Tensor pauli_xmask,     // [M] int32 on CUDA
    torch::Tensor pauli_zmask,     // [M] int32 on CUDA
    torch::Tensor pauli_ycnt,      // [M] int32 on CUDA
    int N
) {
    int B = params.size(0);
    int P = params.size(1);
    int G = ops_gpu.size(0);
    int M = pauli_coeff.size(0);

    // Tier 1/2: Generic SRAM-resident bytecode execution (N <= 12)
    if (N <= 12) {
        auto out = torch::empty({B}, params.options());
        int dim = 1 << N;
        int threads = (dim < 256) ? dim : 256;
        warpq_generic_sram_kernel<<<B, threads, dim * sizeof(float2)>>>(
            ops_gpu.data_ptr<int>(), G,
            params.data_ptr<float>(), P,
            pauli_coeff.data_ptr<float>(),
            pauli_xmask.data_ptr<int>(),
            pauli_zmask.data_ptr<int>(),
            pauli_ycnt.data_ptr<int>(), M,
            out.data_ptr<float>(), N
        );
        cudaError_t err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, "Generic SRAM kernel error: ", cudaGetErrorString(err));
        return out;
    }

    // Tier 3: Persistent-pool HBM + automatic 11-qubit low-tile fusion
    size_t dim = (size_t)1 << N;
    int64_t needed_floats = (int64_t)B * (int64_t)dim * 2;
    if (!g_workspace_buf.defined() || g_workspace_buf.numel() < needed_floats) {
        g_workspace_buf = torch::empty({needed_floats}, params.options());
    }
    float2* state_ptr = reinterpret_cast<float2*>(g_workspace_buf.data_ptr<float>());

    int init_blocks = (int)(((size_t)B * dim + 255) / 256);
    warpq_generic_hbm_init_kernel<<<init_blocks, 256>>>(state_ptr, B, dim);

    const int* h_ops = ops_cpu.data_ptr<int>();
    int g = 0;
    while (g < G) {
        // Check if we can fuse a contiguous run of gates touching only qubits < 11
        int run_start = g;
        while (g < G) {
            int op = h_ops[g * 4 + 0];
            int q0 = h_ops[g * 4 + 1];
            int q1 = h_ops[g * 4 + 2];
            bool low_ok = (op <= OP_RZ) ? (q0 < 11) : (q0 < 11 && q1 < 11);
            if (!low_ok) break;
            ++g;
        }
        if (g > run_start) {
            int low_blocks = B * (1 << (N - 11));
            warpq_generic_low11_tile_kernel<<<low_blocks, 256>>>(
                state_ptr, ops_gpu.data_ptr<int>(), run_start, g,
                params.data_ptr<float>(), P, N
            );
        } else {
            int op   = h_ops[g * 4 + 0];
            int q0   = h_ops[g * 4 + 1];
            int q1   = h_ops[g * 4 + 2];
            int pidx = h_ops[g * 4 + 3];
            size_t half_dim = (op <= OP_RZ || op == OP_CX) ? (dim >> 1) : dim;
            int g_blocks = (int)(((size_t)B * half_dim + 255) / 256);
            warpq_generic_hbm_gate_kernel<<<g_blocks, 256>>>(
                state_ptr, op, q0, q1, pidx, params.data_ptr<float>(), P, B, dim
            );
            ++g;
        }
    }

    auto out = torch::zeros({B}, params.options());
    int blks_per_c = (dim / 256 < 256) ? (int)(dim / 256) : 256;
    if (blks_per_c < 1) blks_per_c = 1;
    warpq_generic_hbm_pauli_kernel<<<B * blks_per_c, 256>>>(
        state_ptr,
        pauli_coeff.data_ptr<float>(),
        pauli_xmask.data_ptr<int>(),
        pauli_zmask.data_ptr<int>(),
        pauli_ycnt.data_ptr<int>(), M,
        out.data_ptr<float>(), B, dim
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "Generic Tier-3 kernel error: ", cudaGetErrorString(err));
    return out;
}

__global__ void cz_ring_chunk_kernel(
    float2* __restrict__ chunk,
    unsigned long long base_offset,
    unsigned long long chunk_dim,
    int N
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < chunk_dim) {
        unsigned long long idx = base_offset + i;
        unsigned long long rot = (idx >> 1) | ((idx & 1ULL) << (N - 1));
        if (__popcll(idx & rot) & 1) {
            chunk[i].x = -chunk[i].x;
            chunk[i].y = -chunk[i].y;
        }
    }
}

__global__ void z_sum_chunk_kernel(
    const float2* __restrict__ chunk,
    unsigned long long base_offset,
    unsigned long long chunk_dim,
    int N,
    double* __restrict__ out_sum
) {
    __shared__ double sdata[256];
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    double val = 0.0;
    if (i < chunk_dim) {
        float2 a = chunk[i];
        double prob = (double)a.x * (double)a.x + (double)a.y * (double)a.y;
        double zw = (double)(N - 2 * __popcll(base_offset + i));
        val = prob * zw;
    }
    sdata[threadIdx.x] = val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out_sum, sdata[0]);
}

void warpq_cz_ring_chunk(torch::Tensor g, int64_t base_offset, int N) {
    unsigned long long chunk_dim = (unsigned long long)g.numel();
    float2* ptr = reinterpret_cast<float2*>(g.data_ptr());
    unsigned int blocks = (unsigned int)((chunk_dim + 255ULL) / 256ULL);
    cz_ring_chunk_kernel<<<blocks, 256>>>(ptr, (unsigned long long)base_offset, chunk_dim, N);
}

double warpq_z_sum_chunk(torch::Tensor g, int64_t base_offset, int N) {
    unsigned long long chunk_dim = (unsigned long long)g.numel();
    const float2* ptr = reinterpret_cast<const float2*>(g.data_ptr());
    auto out = torch::zeros({1}, torch::dtype(torch::kFloat64).device(g.device()));
    unsigned int blocks = (unsigned int)((chunk_dim + 255ULL) / 256ULL);
    z_sum_chunk_kernel<<<blocks, 256>>>(ptr, (unsigned long long)base_offset, chunk_dim, N, out.data_ptr<double>());
    return out.item<double>();
}
"""

CPP_DECL = r"""
torch::Tensor warpq_v6_forward(torch::Tensor theta_ry, torch::Tensor theta_rz);
std::vector<torch::Tensor> warpq_cuda_adjoint(torch::Tensor theta_ry, torch::Tensor theta_rz);
torch::Tensor warpq_execute_generic(
    torch::Tensor ops_gpu, torch::Tensor ops_cpu, torch::Tensor params,
    torch::Tensor pauli_coeff, torch::Tensor pauli_xmask,
    torch::Tensor pauli_zmask, torch::Tensor pauli_ycnt, int N
);
void warpq_cz_ring_chunk(torch::Tensor g, int64_t base_offset, int N);
double warpq_z_sum_chunk(torch::Tensor g, int64_t base_offset, int N);
"""
