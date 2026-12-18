/* r4d_nemochonk_elem_bf16.hip -- NemoChonk-Nano's (mistrallarge5) elementwise ops on bf16 rows:
 *
 *   relu2_clamped   y = max(limit tanh(x / limit), 0)^2, the experts' and dense FFN's activation
 *   wres_read       y = sum_k round(sigmoid(r_k)) s_k over the packed wide-residual streams
 *   wres_write      s_k = round(round(s_k gamma_k) + U beta_k), in place
 *   wres_write_read_rmsnorm   a junction: the write (optional), then one or two read ports and
 *                   their RMS norms, one workgroup a row (below)
 *
 * The arithmetic and every rounding point are libref's (ref_elementwise.cpp ref_relu2_clamped,
 * ref_wres.cpp), in the same order: libr4d builds -ffp-contract=off, so `acc + f * s` is a multiply
 * then an add, as there. What is not bit-for-bit is the transcendental: libm's tanhf / the host
 * exp against the device's tanhf / expf, each within an ulp or two of f32. Every one of them is
 * rounded to bf16 before it is used (the wres coefficients, relu2's clamp with `round`) or feeds
 * one bf16 rounding (relu2 without `round`), so the outputs agree but for the rare value an f32
 * ulp pushes across a bf16 rounding boundary: one bf16 ulp at most, which r4d_selftest allows. On
 * gfx1201 every case it runs (NemoChonk's widths, ragged widths, +-inf, NaN, values at and past
 * the clamp) came out bit-identical to libref.
 *
 * All three are memory-bound row ops; nothing here is worth a matrix core. Each thread owns eight
 * consecutive columns of one row when every row pitch and base allows a 16-byte access (the
 * model's widths -- 3072, 4096, 12288 -- always do), else one column. The grid is flat over
 * (row, column group) with a grid-stride loop, so a routed step's 10 x tokens rows (past
 * gridDim.y's 65535) need no second form.
 *
 * relu2_clamped and the junction have chained forms (r4d_chain.h), chosen at decode heights: a
 * NemoChonk decode step issues them about 130 times between chained GEMMs and reductions, each
 * of which would otherwise keep the packet processor's barrier on both sides.
 *
 * The wide-residual coefficients are per-layer constants (spec skeleton.md §3): one logit a stream,
 * at most 8 streams, read and turned into a bf16-rounded factor by each thread -- three to sixteen
 * transcendentals against a row of 3 x 3072 loads is noise, and it keeps the launch a single
 * kernel with no scratch.
 */
#include <hip/hip_runtime.h>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kThreads = 256;
/* The most rows a chained launch takes: a verify step's routed rows (1 + 3 tokens, ten experts a
 * token) and every junction of a decode or verify step. */
constexpr long kChainRows = 64;
constexpr int kMaxStreams = 8;   /* ref_wres.cpp's kMaxStreams */

/* bf16 rounding exactly as the host's rad_f32_to_bf16 (st_dt): nearest even, a NaN kept NaN. */
__device__ __forceinline__ uint16_t rne(float f) { return (uint16_t)(bf16_hi_rne_nan(f) >> 16); }
__device__ __forceinline__ float bf(uint16_t h) { return bf16_to_f32(h); }
__device__ __forceinline__ float rnd(float f) { return bf(rne(f)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

/* A coefficient operand (logit) as f32: f32 or bf16 storage, element k at stride `st`. */
__device__ __forceinline__ float coef(const void* p, int bf16, long st, int k) {
    return bf16 ? bf(((const uint16_t*)p)[(long)k * st]) : ((const float*)p)[(long)k * st];
}

/* ================================================================== relu2_clamped */
/* `inv` is 1 / limit when that is exact (limit a power of two, the model's 16), where x * inv is
 * x / limit to the bit and a multiply instead of a correctly rounded division; 0 otherwise. */
__device__ __forceinline__ float relu2c(float v, float limit, float inv, int round) {
    float t = limit * tanhf(inv != 0.0f ? v * inv : v / limit);
    if (round) t = rnd(t);
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;   /* max(t, 0), NaN propagating (libref's) */
    return t * t;
}

template <int V, class CH>
__global__ __launch_bounds__(kThreads) void relu2_clamped_kernel(
    const uint16_t* x, uint16_t* y, long rows, long n, long xld,
    long yld, float limit, float inv, int round) {
    if (CH::on) r4d_chain_wait();
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        if constexpr (V == 8) {
            const uint4 in = *(const uint4*)(x + r * xld + c);
            const uint32_t w[4] = { in.x, in.y, in.z, in.w };
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = relu2c(bf((uint16_t)w[q]), limit, inv, round);
                const float hi = relu2c(bf((uint16_t)(w[q] >> 16)), limit, inv, round);
                o[q] = (uint32_t)rne(lo) | ((uint32_t)rne(hi) << 16);
            }
            *(uint4*)(y + r * yld + c) = make_uint4(o[0], o[1], o[2], o[3]);
        } else {
            y[r * yld + c] = rne(relu2c(bf(x[r * xld + c]), limit, inv, round));
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== wres_read */
template <int V>
__global__ __launch_bounds__(kThreads) void wres_read_kernel(
    const uint16_t* __restrict__ s, const void* __restrict__ logit, uint16_t* __restrict__ y,
    long rows, long n, int ns, long sld, long yld, int lbf16, long lst) {
    float f[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) f[k] = k < ns ? rnd(sigm(coef(logit, lbf16, lst, k))) : 0.0f;
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        const uint16_t* srow = s + r * sld + c;
        float acc[V];
#pragma unroll
        for (int e = 0; e < V; ++e) acc[e] = 0.0f;
        for (int k = 0; k < ns; ++k) {
            const uint16_t* sk = srow + (long)k * n;
            if constexpr (V == 8) {
                const uint4 in = *(const uint4*)sk;
                const uint32_t w[4] = { in.x, in.y, in.z, in.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float p0 = f[k] * bf((uint16_t)w[q]);
                    const float p1 = f[k] * bf((uint16_t)(w[q] >> 16));
                    acc[2 * q] = acc[2 * q] + p0;
                    acc[2 * q + 1] = acc[2 * q + 1] + p1;
                }
            } else {
                const float p = f[k] * bf(sk[0]);
                acc[0] = acc[0] + p;
            }
        }
        if constexpr (V == 8) {
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q)
                o[q] = (uint32_t)rne(acc[2 * q]) | ((uint32_t)rne(acc[2 * q + 1]) << 16);
            *(uint4*)(y + r * yld + c) = make_uint4(o[0], o[1], o[2], o[3]);
        } else {
            y[r * yld + c] = rne(acc[0]);
        }
    }
}

/* ================================================================== wres_write */
template <int V>
__global__ __launch_bounds__(kThreads) void wres_write_kernel(
    const uint16_t* __restrict__ u, const uint16_t* __restrict__ u2, const void* __restrict__ wl,
    const void* __restrict__ rl, uint16_t* __restrict__ s, long rows, long n, int ns, long uld,
    long u2ld, long sld, int wbf16, long wst, int rbf16, long rst, float mf) {
    float beta[kMaxStreams], gamma[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) {
        if (k < ns) {
            beta[k] = rnd(2.0f * sigm(coef(wl, wbf16, wst, k)));
            const float fg = mf * sigm(-coef(rl, rbf16, rst, k));
            gamma[k] = rnd(1.0f - fg);
        } else {
            beta[k] = gamma[k] = 0.0f;
        }
    }
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        float uv[V];
        if constexpr (V == 8) {
            const uint4 a = *(const uint4*)(u + r * uld + c);
            const uint32_t wa[4] = { a.x, a.y, a.z, a.w };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uv[2 * q] = bf((uint16_t)wa[q]);
                uv[2 * q + 1] = bf((uint16_t)(wa[q] >> 16));
            }
            if (u2) {
                const uint4 b = *(const uint4*)(u2 + r * u2ld + c);
                const uint32_t wb[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uv[2 * q] = rnd(uv[2 * q] + bf((uint16_t)wb[q]));
                    uv[2 * q + 1] = rnd(uv[2 * q + 1] + bf((uint16_t)(wb[q] >> 16)));
                }
            }
        } else {
            uv[0] = bf(u[r * uld + c]);
            if (u2) uv[0] = rnd(uv[0] + bf(u2[r * u2ld + c]));
        }
        uint16_t* srow = s + r * sld + c;
        for (int k = 0; k < ns; ++k) {
            uint16_t* sk = srow + (long)k * n;
            const float g = gamma[k], b = beta[k];
            if constexpr (V == 8) {
                const uint4 in = *(const uint4*)sk;
                const uint32_t w[4] = { in.x, in.y, in.z, in.w };
                uint32_t o[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float k0 = rnd(bf((uint16_t)w[q]) * g);
                    const float k1 = rnd(bf((uint16_t)(w[q] >> 16)) * g);
                    const float a0 = uv[2 * q] * b, a1 = uv[2 * q + 1] * b;
                    o[q] = (uint32_t)rne(k0 + a0) | ((uint32_t)rne(k1 + a1) << 16);
                }
                *(uint4*)sk = make_uint4(o[0], o[1], o[2], o[3]);
            } else {
                const float kept = rnd(bf(sk[0]) * g);
                const float add = uv[0] * b;
                sk[0] = rne(kept + add);
            }
        }
    }
}

/* ================================================================== wres_write_read_rmsnorm */
/* One workgroup a row, of B threads, B the power of two from 64 to 1024 covering the row's
 * eight-column chunks (n <= 8192): thread j owns chunk j. It writes the streams of its chunk (when
 * the junction writes), keeps the port values x = round(sum_k a_k s_k) in registers and sums their
 * squares in column order -- libref's lane j (wres_ss: 1024 lanes, lane j's chunks j, j + 1024,
 * ...; here at most one). The lanes then combine as that xor butterfly, across waves through LDS
 * and within a wave by shuffles; the offsets from 512 down to B are left out, since every lane
 * past B holds an exact +0 and adding it changes nothing (a + b is also commutative bit for bit,
 * so every lane ends holding lane 0's sum). The coefficients are libref's, its double exp
 * computed once a workgroup and shared through LDS. With that the op is bit-identical to libref:
 * the write's and read's arithmetic are wres_write's and wres_read's, and the scale is
 * 1 / sqrtf(ss / n + eps), each correctly rounded as on the host. */
constexpr int kWrnMaxThreads = 1024;
constexpr int kWrnMaxN = kWrnMaxThreads * 8;

__device__ __forceinline__ float sigm_exact(float x) {
    return 1.0f / (1.0f + (float)exp((double)-x));
}

struct WrnArgs {
    const uint16_t* u; const uint16_t* u2; const void* wl; const void* rl;
    uint16_t* s; const void* r[2]; const float* g[2]; uint16_t* y[2];
    long n, uld, u2ld, sld, yld[2], gst[2];
    int ns, write, wbf16, rbf16, pbf16[2];
    long wst, rst, pst[2];
    float mf, eps;
};

__device__ __forceinline__ void unpack8(uint4 q, float* v) {
    const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
    for (int e = 0; e < 4; ++e) { v[2 * e] = bf((uint16_t)w[e]); v[2 * e + 1] = bf((uint16_t)(w[e] >> 16)); }
}
__device__ __forceinline__ uint4 pack8(const uint16_t* o) {
    return make_uint4((uint32_t)o[0] | ((uint32_t)o[1] << 16), (uint32_t)o[2] | ((uint32_t)o[3] << 16),
                      (uint32_t)o[4] | ((uint32_t)o[5] << 16), (uint32_t)o[6] | ((uint32_t)o[7] << 16));
}

template <int V, int PORTS, int C, class CH>
__global__ __launch_bounds__(kWrnMaxThreads) void wres_wrn_kernel(WrnArgs A) {
    if (CH::on) r4d_chain_wait();
    __shared__ float cf[4][kMaxStreams];   /* beta, gamma, a (port 0), a (port 1) */
    __shared__ float red[PORTS][kWrnMaxThreads];
    const int j = threadIdx.x, B = blockDim.x;
    const long row = blockIdx.x;
    if (j < 4 * kMaxStreams) {
        const int which = j / kMaxStreams, k = j % kMaxStreams;
        float v = 0.0f;
        if (k < A.ns) {
            if (which == 0 && A.write) v = rnd(2.0f * sigm_exact(coef(A.wl, A.wbf16, A.wst, k)));
            else if (which == 1 && A.write) {
                const float fg = A.mf * sigm_exact(-coef(A.rl, A.rbf16, A.rst, k));
                v = rnd(1.0f - fg);
            } else if (which >= 2 && which - 2 < PORTS) {
                const int p = which - 2;
                v = rnd(sigm_exact(coef(A.r[p], A.pbf16[p], A.pst[p], k)));
            }
        }
        cf[which][k] = v;
    }
    __syncthreads();

    const long n = A.n;
    float x[PORTS][C][8];
    float part[PORTS][C];
    int cnt[C];
#pragma unroll
    for (int t = 0; t < C; ++t) {
        const long c0 = ((long)t * B + j) * 8;
        cnt[t] = c0 >= n ? 0 : n - c0 < 8 ? (int)(n - c0) : 8;   /* 1..7 only on the scalar form */
#pragma unroll
        for (int p = 0; p < PORTS; ++p) {
            part[p][t] = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) x[p][t][e] = 0.0f;
        }
    }
#pragma unroll
    for (int t = 0; t < C; ++t) {
        if (!cnt[t]) continue;
        const long c0 = ((long)t * B + j) * 8;
        uint16_t* srow = A.s + row * A.sld + c0;
        float uv[8];
        if (A.write) {
            const uint16_t* ur = A.u + row * A.uld + c0;
            const uint16_t* vr = A.u2 ? A.u2 + row * A.u2ld + c0 : nullptr;
            if constexpr (V == 8) {
                unpack8(*(const uint4*)ur, uv);
                if (vr) {
                    float w2[8];
                    unpack8(*(const uint4*)vr, w2);
#pragma unroll
                    for (int e = 0; e < 8; ++e) uv[e] = rnd(uv[e] + w2[e]);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    uv[e] = e < cnt[t] ? bf(ur[e]) : 0.0f;
                    if (vr && e < cnt[t]) uv[e] = rnd(uv[e] + bf(vr[e]));
                }
            }
        }
        for (int k = 0; k < A.ns; ++k) {
            uint16_t* sk = srow + (long)k * n;
            float sv[8];
            if constexpr (V == 8) {
                unpack8(*(const uint4*)sk, sv);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) sv[e] = e < cnt[t] ? bf(sk[e]) : 0.0f;
            }
            if (A.write) {
                const float g = cf[1][k], b = cf[0][k];
                uint16_t o[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float kept = rnd(sv[e] * g);
                    const float add = uv[e] * b;
                    o[e] = rne(kept + add);
                    sv[e] = bf(o[e]);
                }
                if constexpr (V == 8) {
                    *(uint4*)sk = pack8(o);
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (e < cnt[t]) sk[e] = o[e];
                }
            }
#pragma unroll
            for (int p = 0; p < PORTS; ++p) {
                const float fk = cf[2 + p][k];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float pr = fk * sv[e];
                    x[p][t][e] = x[p][t][e] + pr;
                }
            }
        }
#pragma unroll
        for (int p = 0; p < PORTS; ++p)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (e >= cnt[t]) break;
                x[p][t][e] = rnd(x[p][t][e]);
                const float sq = x[p][t][e] * x[p][t][e];
                part[p][t] = part[p][t] + sq;
            }
    }

    /* The gains, loaded before the reduction so their latency hides behind its barriers. */
    float gv[PORTS][C][8];
#pragma unroll
    for (int p = 0; p < PORTS; ++p)
#pragma unroll
        for (int t = 0; t < C; ++t) {
            const long c0 = ((long)t * B + j) * 8;
            const float* g = A.g[p];
            const long gs = A.gst[p];
            if (V == 8 && gs == 1 && cnt[t]) {
                const float4 g0 = *(const float4*)(g + c0), g1 = *(const float4*)(g + c0 + 4);
                gv[p][t][0] = g0.x; gv[p][t][1] = g0.y; gv[p][t][2] = g0.z; gv[p][t][3] = g0.w;
                gv[p][t][4] = g1.x; gv[p][t][5] = g1.y; gv[p][t][6] = g1.z; gv[p][t][7] = g1.w;
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) gv[p][t][e] = e < cnt[t] ? g[(c0 + e) * gs] : 0.0f;
            }
        }

    /* The butterfly. Thread j holds lanes j + t B (t < C): the offsets C B / 2 down to B pair
     * lanes within the thread; then the offsets of a wave's width and up through LDS, the rest by
     * shuffles. */
    float pv[PORTS];
#pragma unroll
    for (int p = 0; p < PORTS; ++p) {
        if constexpr (C == 1) pv[p] = part[p][0];
        else if constexpr (C == 2) pv[p] = part[p][0] + part[p][1];
        else pv[p] = (part[p][0] + part[p][2]) + (part[p][1] + part[p][3]);
        red[p][j] = pv[p];
    }
    __syncthreads();
    for (int off = B / 2; off >= warpSize; off /= 2) {
        float v[PORTS];
#pragma unroll
        for (int p = 0; p < PORTS; ++p) v[p] = red[p][j] + red[p][j ^ off];
        __syncthreads();
#pragma unroll
        for (int p = 0; p < PORTS; ++p) red[p][j] = v[p];
        __syncthreads();
    }
    /* Every lane of the wave takes part in the shuffles, live or not. */
    float ssum[PORTS];
#pragma unroll
    for (int p = 0; p < PORTS; ++p) {
        float v = red[p][j];
        for (int off = warpSize / 2; off >= 1; off /= 2) {
            const float o = __shfl_xor(v, off);
            v = v + o;
        }
        ssum[p] = v;
    }
#pragma unroll
    for (int p = 0; p < PORTS; ++p) {
        const float sc = 1.0f / sqrtf(ssum[p] / (float)n + A.eps);
#pragma unroll
        for (int t = 0; t < C; ++t) {
            if (!cnt[t]) continue;
            const long c0 = ((long)t * B + j) * 8;
            uint16_t* yr = A.y[p] + row * A.yld[p] + c0;
            uint16_t o[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float xs = x[p][t][e] * sc;
                o[e] = rne(xs * gv[p][t][e]);
            }
            if constexpr (V == 8) {
                *(uint4*)yr = pack8(o);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (e < cnt[t]) yr[e] = o[e];
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

/* A flat grid over `total` work items: enough blocks to fill the card several times over, the
 * grid-stride loop covering the rest. */
unsigned grid_for(long total) {
    const long blocks = (total + kThreads - 1) / kThreads;
    return (unsigned)(blocks < 1 ? 1 : blocks > 8192 ? 8192 : blocks);
}

bool al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

/* A one-element-per-stream coefficient operand: f32 or bf16, at least `ns` elements, its last
 * axis' stride. */
int coef_operand(const RadTensor* t, int ns, int* is_bf16, long* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = t->dtype == RAD_BF16;
    *st = t->rank >= 1 && t->stride[t->rank - 1] > 0 ? t->stride[t->rank - 1] : 1;
    return RAD_OK;
}

int done() { return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE); }

}  /* namespace */

/* relu2_clamped over [M, n] bf16 rows, each operand at its own row pitch. */
extern "C" int r4d_rad_relu2_clamped(const RadArgs* a, RadStream stream) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* y = r4d_opt(a, 1);
    if (!x || !y || !x->data || !y->data) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const double limit = r4d_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return R4D_NO(RAD_E_SHAPE);
    const int round = r4d_geti_or(a, "round", 0) != 0;
    const long long n = r4d_geti_or(a, "n", y->rank ? y->shape[y->rank - 1] : 0);
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long rows = 0, xrows = 0;
    const long long yld = r4d_rows_pitch(y, n, &rows);
    const long long xld = r4d_rows_pitch(x, n, &xrows);
    if (yld < 0 || xld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || xrows < rows) return R4D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && xld % 8 == 0 && yld % 8 == 0 && al16(x->data) && al16(y->data);
    const long total = rows * (v8 ? n / 8 : n);
    /* The reciprocal only where it is exact: a power of two whose inverse is a normal float. */
    const float lf = (float)limit;
    int ex = 0;
    const float inv = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126 ? std::ldexp(1.0f, 1 - ex)
                                                                         : 0.0f;
    /* The chained form at decode heights (a verify step's routed rows, ten a token, included). */
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && rows <= kChainRows;
#define R4D_R2(V, CH)                                                                              \
    hipLaunchKernelGGL((relu2_clamped_kernel<V, CH>), dim3(grid_for(total)), dim3(kThreads), 0,  \
                       (hipStream_t)stream, (const uint16_t*)x->data, (uint16_t*)y->data,        \
                       (long)rows, (long)n, (long)xld, (long)yld, lf, inv, round)
    if (v8) { if (ch) R4D_R2(8, r4dchain); else R4D_R2(8, R4dUnchained); }
    else    { if (ch) R4D_R2(1, r4dchain); else R4D_R2(1, R4dUnchained); }
#undef R4D_R2
    return done();
}

/* wres_read: s [M, streams n], r [streams], y [M, n]. */
extern "C" int r4d_rad_wres_read(const RadArgs* a, RadStream stream) {
    if (!rad_args_have(a, 3)) return R4D_NO(RAD_E_INVAL);
    const RadTensor *s = &a->t[0], *r = &a->t[1], *y = &a->t[2];
    if (s->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    int rb = 0;
    long rst = 1;
    const int rc = coef_operand(r, (int)ns, &rb, &rst);
    if (rc != RAD_OK) return R4D_NO(rc);
    long long rows = 0, srows = 0;
    const long long yld = r4d_rows_pitch(y, n, &rows);
    const long long sld = r4d_rows_pitch(s, ns * n, &srows);
    if (yld < 0 || sld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || srows < rows) return R4D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && sld % 8 == 0 && yld % 8 == 0 && al16(s->data) && al16(y->data);
    const long total = rows * (v8 ? n / 8 : n);
#define R4D_WR(V)                                                                                  \
    hipLaunchKernelGGL(wres_read_kernel<V>, dim3(grid_for(total)), dim3(kThreads), 0,              \
                       (hipStream_t)stream, (const uint16_t*)s->data, r->data, (uint16_t*)y->data, \
                       (long)rows, (long)n, (int)ns, (long)sld, (long)yld, rb, rst)
    if (v8) R4D_WR(8);
    else    R4D_WR(1);
#undef R4D_WR
    return done();
}

/* wres_write: u [M, n], u2 [M, n] (optional), w [streams], ret [streams], s [M, streams n] in
 * place. */
extern "C" int r4d_rad_wres_write(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor* u  = r4d_opt(a, 0);
    const RadTensor* u2 = r4d_opt(a, 1);
    const RadTensor* wl = r4d_opt(a, 2);
    const RadTensor* rl = r4d_opt(a, 3);
    const RadTensor* s  = r4d_opt(a, 4);
    if (!u || !wl || !rl || !s || !u->data || !s->data) return R4D_NO(RAD_E_INVAL);
    if (u2 && !u2->data) u2 = nullptr;
    if (u->dtype != RAD_BF16 || s->dtype != RAD_BF16 || (u2 && u2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    const double mf = r4d_getf(a, "max_forget", -1.0);
    if (!(mf >= 0.0 && mf <= 1.0)) return R4D_NO(RAD_E_INVAL);
    int wb = 0, rb = 0;
    long wst = 1, rst = 1;
    int rc = coef_operand(wl, (int)ns, &wb, &wst);
    if (rc == RAD_OK) rc = coef_operand(rl, (int)ns, &rb, &rst);
    if (rc != RAD_OK) return R4D_NO(rc);
    long long rows = 0, urows = 0, u2rows = 0;
    const long long sld = r4d_rows_pitch(s, ns * n, &rows);
    const long long uld = r4d_rows_pitch(u, n, &urows);
    const long long u2ld = u2 ? r4d_rows_pitch(u2, n, &u2rows) : 0;
    if (sld < 0 || uld < 0 || u2ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || urows < rows || (u2 && u2rows < rows)) return R4D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && sld % 8 == 0 && uld % 8 == 0 && u2ld % 8 == 0 &&
                    al16(s->data) && al16(u->data) && (!u2 || al16(u2->data));
    const long total = rows * (v8 ? n / 8 : n);
#define R4D_WW(V)                                                                                  \
    hipLaunchKernelGGL(wres_write_kernel<V>, dim3(grid_for(total)), dim3(kThreads), 0,             \
                       (hipStream_t)stream, (const uint16_t*)u->data,                              \
                       u2 ? (const uint16_t*)u2->data : nullptr, wl->data, rl->data,               \
                       (uint16_t*)s->data, (long)rows, (long)n, (int)ns, (long)uld, (long)u2ld,    \
                       (long)sld, wb, wst, rb, rst, (float)mf)
    if (v8) R4D_WW(8);
    else    R4D_WW(1);
#undef R4D_WW
    return done();
}

/* wres_write_read_rmsnorm: 0 u?, 1 u2?, 2 w?, 3 ret?, 4 s [M, streams n], 5 r, 6 g, 7 y, 8 r2?,
 * 9 g2?, 10 y2?. bf16 rows, the gains f32, n <= 8192. */
extern "C" int r4d_rad_wres_write_read_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    const RadTensor* u  = r4d_opt(a, 0);
    const RadTensor* u2 = r4d_opt(a, 1);
    const RadTensor* wl = r4d_opt(a, 2);
    const RadTensor* rl = r4d_opt(a, 3);
    const RadTensor* s  = r4d_opt(a, 4);
    const RadTensor* rp[2] = { r4d_opt(a, 5), a->n_t > 8 ? r4d_opt(a, 8) : nullptr };
    const RadTensor* gp[2] = { r4d_opt(a, 6), a->n_t > 9 ? r4d_opt(a, 9) : nullptr };
    const RadTensor* yp[2] = { r4d_opt(a, 7), a->n_t > 10 ? r4d_opt(a, 10) : nullptr };
    if (u && !u->data) u = nullptr;
    if (u2 && !u2->data) u2 = nullptr;
    if (wl && !wl->data) wl = nullptr;
    if (rl && !rl->data) rl = nullptr;
    for (int p = 1; p < 2; ++p) {
        if (rp[p] && !rp[p]->data) rp[p] = nullptr;
        if (gp[p] && !gp[p]->data) gp[p] = nullptr;
        if (yp[p] && !yp[p]->data) yp[p] = nullptr;
    }
    if (!s || !s->data || !rp[0] || !gp[0] || !gp[0]->data || !yp[0] || !yp[0]->data)
        return R4D_NO(RAD_E_INVAL);
    if ((u != nullptr) != (wl != nullptr) || (u != nullptr) != (rl != nullptr) || (u2 && !u))
        return R4D_NO(RAD_E_INVAL);
    if ((rp[1] != nullptr) != (gp[1] != nullptr) || (rp[1] != nullptr) != (yp[1] != nullptr))
        return R4D_NO(RAD_E_INVAL);
    const int ports = rp[1] ? 2 : 1;
    if (s->dtype != RAD_BF16 || (u && u->dtype != RAD_BF16) || (u2 && u2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    if (n <= 0 || n > kWrnMaxN || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    const double eps = r4d_getf(a, "eps", -1.0);
    if (!(eps >= 0.0)) return R4D_NO(RAD_E_INVAL);
    const double mf = r4d_getf(a, "max_forget", -1.0);
    if (u && !(mf >= 0.0 && mf <= 1.0)) return R4D_NO(RAD_E_INVAL);

    WrnArgs A{};
    A.n = (long)n;
    A.ns = (int)ns;
    A.write = u != nullptr;
    A.mf = (float)mf;
    A.eps = (float)eps;
    long long rows = 0, srows = 0;
    const long long sld = r4d_rows_pitch(s, ns * n, &srows);
    if (sld < 0) return R4D_NO(RAD_E_STRIDE);
    bool v8 = n % 8 == 0 && sld % 8 == 0 && al16(s->data);
    for (int p = 0; p < ports; ++p) {
        if (yp[p]->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
        if (gp[p]->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
        if (r4d_numel(gp[p]) < n) return R4D_NO(RAD_E_SHAPE);
        long long yr = 0;
        const long long yld = r4d_rows_pitch(yp[p], n, &yr);
        if (yld < 0) return R4D_NO(RAD_E_STRIDE);
        if (p == 0) rows = yr;
        else if (yr < rows) return R4D_NO(RAD_E_SHAPE);
        int rc = coef_operand(rp[p], (int)ns, &A.pbf16[p], &A.pst[p]);
        if (rc != RAD_OK) return R4D_NO(rc);
        A.r[p] = rp[p]->data;
        A.g[p] = (const float*)gp[p]->data;
        A.gst[p] = gp[p]->rank >= 1 && gp[p]->stride[gp[p]->rank - 1] > 0
                       ? gp[p]->stride[gp[p]->rank - 1] : 1;
        A.y[p] = (uint16_t*)yp[p]->data;
        A.yld[p] = (long)yld;
        v8 = v8 && yld % 8 == 0 && al16(yp[p]->data) && (A.gst[p] != 1 || al16(gp[p]->data));
    }
    if (rows <= 0 || srows < rows) return R4D_NO(RAD_E_SHAPE);
    if (u) {
        int rc = coef_operand(wl, (int)ns, &A.wbf16, &A.wst);
        if (rc == RAD_OK) rc = coef_operand(rl, (int)ns, &A.rbf16, &A.rst);
        if (rc != RAD_OK) return R4D_NO(rc);
        long long urows = 0, u2rows = 0;
        const long long uld = r4d_rows_pitch(u, n, &urows);
        const long long u2ld = u2 ? r4d_rows_pitch(u2, n, &u2rows) : 0;
        if (uld < 0 || u2ld < 0) return R4D_NO(RAD_E_STRIDE);
        if (urows < rows || (u2 && u2rows < rows)) return R4D_NO(RAD_E_SHAPE);
        A.u = (const uint16_t*)u->data;
        A.u2 = u2 ? (const uint16_t*)u2->data : nullptr;
        A.wl = wl->data;
        A.rl = rl->data;
        A.uld = (long)uld;
        A.u2ld = (long)u2ld;
        v8 = v8 && uld % 8 == 0 && u2ld % 8 == 0 && al16(u->data) && (!u2 || al16(u2->data));
    }
    A.s = (uint16_t*)s->data;
    A.sld = (long)sld;
    if (rows > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    /* A thread a chunk at decode heights, where the launch is latency; two a thread at prefill
     * heights, which keeps twice the loads in flight a thread and wastes fewer threads on a row
     * that is not a power of two of chunks. A whole wave at least (the shuffles read every lane
     * of it). */
    const long long chunks = (n + 7) / 8;
    const int C = rows >= 64 && chunks > 64 ? 2 : 1;
    unsigned B = 64;
    while ((long long)B * C < chunks) B *= 2;
    /* The chained form at decode heights, where a row is one workgroup at one chunk a thread. */
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && rows <= kChainRows && C == 1;
#define R4D_WRN(V, P, CC, CH)                                                                      \
    hipLaunchKernelGGL((wres_wrn_kernel<V, P, CC, CH>), dim3((unsigned)rows), dim3(B), 0,        \
                       (hipStream_t)stream, A)
#define R4D_WRN_C(V, P)                                                                            \
    do {                                                                                           \
        if (C == 2) R4D_WRN(V, P, 2, R4dUnchained);                                                \
        else if (ch) R4D_WRN(V, P, 1, r4dchain);                                                   \
        else R4D_WRN(V, P, 1, R4dUnchained);                                                       \
    } while (0)
    if (v8) { if (ports == 2) R4D_WRN_C(8, 2); else R4D_WRN_C(8, 1); }
    else    { if (ports == 2) R4D_WRN_C(1, 2); else R4D_WRN_C(1, 1); }
#undef R4D_WRN_C
#undef R4D_WRN
    return done();
}
