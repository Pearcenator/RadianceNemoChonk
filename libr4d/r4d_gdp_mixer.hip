/* r4d_gdp_mixer.hip -- the rest of NemoChonk's GDP mixer (arch/mistrallarge5/rad_block_gdp.h)
 * on gfx1201, around the recurrence (r4d_gdp.hip):
 *
 *   ple_conv     the short convolution over [q|k|v]: depthwise, causal, 4 taps, dilation 1, no
 *                bias, silu, and the optional residual add (the KDA/RDA mixers' form has none, PLE's
 *                at dilation 1 would); its rolling window of raw inputs, prefill (has_init) and
 *                decode/verify (num_accepted) layouts
 *   gdp_o_norm   the output gate: x = o * silu(z), an RMS norm over each head's head_v, the f32
 *                per-element gain, rounded once
 *
 * The arithmetic and every rounding point are libref's (ref_ple.cpp depthwise_causal_conv,
 * ref_gdp.cpp ref_gdp_o_norm), in the same order: libr4d builds -ffp-contract=off, so `acc + v * w`
 * is a multiply then an add, as there. The conv's silu is libref's act_silu, whose exp is
 * rad_host::exp, (float)exp((double)x): dexp() here (the device's double exp is faithful, so the
 * f32 it rounds to is the host's), taken only near a bf16 rounding boundary (silu_add_bf16).
 * gdp_o_norm's silu is defined on rad_pexpf (abi/rad_pexp.h), an f32 exp of plain multiplies and
 * adds that host and card compute alike, and its sum of squares in libref's lane order (eight-
 * column chunks, then an xor butterfly), which shuffles reproduce. Both are therefore
 * bit-identical to libref, the conv's window included (tests/gdp_device_test.cpp counts any
 * element that is not).
 *
 * Both are memory-bound. The conv gives each thread eight consecutive channels (16-byte loads of x
 * and y, the 4 taps of each channel in registers) and walks a tile of 32 tokens with a three-row
 * shift register, so a token row is read once; the gate gives each (row, head) head_v / 8 lanes of
 * eight columns, which combine their sums of squares by shuffles. Each has a
 * one-element-a-thread form for operands the vector form's alignment does not fit.
 */
#include <hip/hip_runtime.h>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "rad_pexp.h"

#include <cstdint>

namespace {

/* bf16 rounding exactly as the host's rad_f32_to_bf16 (stt): nearest even, a NaN kept NaN. */
__device__ __forceinline__ uint16_t rne(float f) { return (uint16_t)(bf16_hi_rne_nan(f) >> 16); }
__device__ __forceinline__ float bf(uint16_t h) { return bf16_to_f32(h); }
__device__ __forceinline__ float lo16(uint32_t w) { return bf((uint16_t)(w & 0xffffu)); }
__device__ __forceinline__ float hi16(uint32_t w) { return bf((uint16_t)(w >> 16)); }

/* libref's act_silu: x * (1 / (1 + exp(-x))), exp as rad_host::exp computes it. */
__device__ __forceinline__ float dexp(float x) { return (float)exp((double)x); }
__device__ __forceinline__ float silu(float x) { return x * (1.0f / (1.0f + dexp(-x))); }

/* round(r + silu(acc)) to bf16 as libref does, without paying a double exp an element. gfx1201
 * runs f64 at 1/32 rate, and the conv's prefill is one exp a channel a token (35 M at 2048
 * tokens), so the double form alone took 1.8 ms where the whole op's memory traffic takes 0.2.
 * Instead silu goes through the f32 expf (within an ulp or two of the exact exp, so the sigmoid,
 * its product and the add land within a few f32 ulps of libref's: the margin below is 32 ulps of
 * the silu term and two of the sum) and the bf16 rounding of that is libref's unless v lies within the margin of a
 * rounding boundary -- a bf16 midpoint, the only place a few f32 ulps change the result. There
 * (about 0.2% of elements), and for anything not finite or tiny, the element is recomputed with
 * libref's exp exactly. */
/* Out of line: the double exp inlined into the conv's loop costs registers on every thread and
 * halved its decode rate, though almost no element takes it. */
__device__ __attribute__((noinline)) uint16_t silu_add_exact(float r, float acc) {
    return rne(r + silu(acc));
}
__device__ __forceinline__ uint16_t silu_add_bf16(float r, float acc) {
    const float sf = acc * (1.0f / (1.0f + expf(-acc)));
    const float v = r + sf;
    const uint32_t u = __float_as_uint(v);
    const float mid = __uint_as_float((u & 0xffff0000u) | 0x8000u);
    /* The silu term's error (eight times its bound), plus an ulp of v for the add's own rounding:
     * past that, libref's exact sum is on v's side of the midpoint and cannot round onto it. */
    const float margin = fabsf(sf) * 0x1p-18f + fabsf(v) * 0x1p-22f;
    if (isfinite(v) && fabsf(sf) > 0x1p-100f && fabsf(v - mid) > margin) return rne(v);
    return silu_add_exact(r, acc);
}

bool al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }
int done() { return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE); }

/* ================================================================== ple_conv, width 4 */

constexpr int kConvThreads = 64;   /* two waves: 512 channels a block in the vector form */
constexpr int kConvBT = 32;        /* tokens a thread walks; the window (3) lies inside tile 0 */
constexpr int kHist = 3;           /* (width - 1) * dilation */

struct ConvArgs {
    const uint16_t* x;  const uint16_t* w;  uint16_t* cs;  const int32_t* cu;
    const int32_t* sidx;  const int32_t* hini;  const int32_t* nacc;  uint16_t* y;
    const uint16_t* r;   /* the residual, or null */
    uint32_t n, xld, yld, wld, rld;
    long long cs_slot, cs_ch, cs_tok, state_len;
};

/* VEC channels a thread (8, or 1 for the scalar form). Token tiles are blockIdx.y; sequences
 * blockIdx.z. The window is read whole before tile 0 writes it back, by the thread that owns the
 * channel, so no barrier is needed (other tiles never read the window: t0 >= 32 > kHist). */
template <int VEC>
__global__ __launch_bounds__(kConvThreads) void ple_conv_w4_kernel(ConvArgs a) {
    const uint32_t c0 = (blockIdx.x * kConvThreads + threadIdx.x) * VEC;
    if (c0 >= a.n) return;
    const uint32_t s = blockIdx.z;
    const int32_t bos = a.cu[s];
    const int32_t slen = a.cu[s + 1] - bos;
    if (slen <= 0) return;
    const int32_t t0 = (int32_t)(blockIdx.y * kConvBT);
    if (t0 >= slen) return;
    const int32_t t1 = min(t0 + kConvBT, slen);
    const int32_t slot = a.sidx ? a.sidx[s] : (int32_t)s;
    if (slot < 0) return;
    const bool warm = a.cs && (!a.hini || a.hini[s] != 0);
    const long long off = a.nacc ? (long long)a.nacc[s] - 1 : 0;
    if (a.cs && (off < 0 || off + kHist > a.state_len)) return;

    float wt[VEC][4];
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
        const uint16_t* wr = a.w + (size_t)(c0 + k) * a.wld;
#pragma unroll
        for (int j = 0; j < 4; ++j) wt[k][j] = bf(wr[j]);
    }
    const uint16_t* xc = a.x + (size_t)bos * a.xld + c0;
    uint16_t* yc = a.y + (size_t)bos * a.yld + c0;
    const uint16_t* rc = a.r ? a.r + (size_t)bos * a.rld + c0 : nullptr;
    uint16_t* dst = a.cs ? a.cs + (size_t)slot * a.cs_slot + (size_t)c0 * a.cs_ch : nullptr;
    const uint16_t* hc = warm ? dst + off * a.cs_tok : nullptr;

    /* Row `src` of the step's input, or the window's slot src + 3 before the first token. */
    auto load = [&](int32_t src, float* v) {
        if (src >= 0) {
            const uint16_t* p = xc + (size_t)src * a.xld;
            if constexpr (VEC == 8) {
                const uint4 q = *(const uint4*)p;
                const uint32_t u[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) { v[2 * i] = lo16(u[i]); v[2 * i + 1] = hi16(u[i]); }
            } else {
                v[0] = bf(p[0]);
            }
            return;
        }
#pragma unroll
        for (int k = 0; k < VEC; ++k)
            v[k] = hc ? bf(hc[(size_t)k * a.cs_ch + (size_t)(src + kHist) * a.cs_tok]) : 0.0f;
    };

    float r0[VEC], r1[VEC], r2[VEC], r3[VEC];
    load(t0 - 3, r0);
    load(t0 - 2, r1);
    load(t0 - 1, r2);
    for (int32_t t = t0; t < t1; ++t) {
        load(t, r3);
        float res[VEC];
#pragma unroll
        for (int k = 0; k < VEC; ++k) res[k] = 0.0f;
        if (rc) {
            const uint16_t* p = rc + (size_t)t * a.rld;
            if constexpr (VEC == 8) {
                const uint4 q = *(const uint4*)p;
                const uint32_t u[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) { res[2 * i] = lo16(u[i]); res[2 * i + 1] = hi16(u[i]); }
            } else {
                res[0] = bf(p[0]);
            }
        }
        uint16_t out[VEC];
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            /* ref's order: acc starts at the (absent) bias 0 and adds tap j = 0..3, lag 3 - j. */
            float acc = 0.0f;
            acc = acc + r0[k] * wt[k][0];
            acc = acc + r1[k] * wt[k][1];
            acc = acc + r2[k] * wt[k][2];
            acc = acc + r3[k] * wt[k][3];
            out[k] = silu_add_bf16(res[k], acc);   /* ref's r + silu, r = 0 when absent */
        }
        uint16_t* yp = yc + (size_t)t * a.yld;
        if constexpr (VEC == 8) {
            *(uint4*)yp = make_uint4((uint32_t)out[0] | ((uint32_t)out[1] << 16),
                                     (uint32_t)out[2] | ((uint32_t)out[3] << 16),
                                     (uint32_t)out[4] | ((uint32_t)out[5] << 16),
                                     (uint32_t)out[6] | ((uint32_t)out[7] << 16));
        } else {
            yp[0] = out[0];
        }
#pragma unroll
        for (int k = 0; k < VEC; ++k) { r0[k] = r1[k]; r1[k] = r2[k]; r2[k] = r3[k]; }
    }

    /* The window this step leaves (ref_ple.cpp's two layouts), from tile 0, as bf16 bits. With
     * num_accepted: the read window shifted down by one, then the step's inputs from slot 2 on;
     * without: the step's last three inputs (reaching back into the read window for a step of
     * fewer than three tokens). Every value is loaded before the first store. */
    if (!dst || blockIdx.y != 0) return;
    if (a.nacc) {
        uint16_t keep[VEC][2];
#pragma unroll
        for (int k = 0; k < VEC; ++k)
#pragma unroll
            for (int i = 0; i < 2; ++i)
                keep[k][i] = hc ? hc[(size_t)k * a.cs_ch + (size_t)(i + 1) * a.cs_tok] : (uint16_t)0;
#pragma unroll
        for (int k = 0; k < VEC; ++k)
#pragma unroll
            for (int i = 0; i < 2; ++i) dst[(size_t)k * a.cs_ch + (size_t)i * a.cs_tok] = keep[k][i];
        for (int32_t t = 0; t < slen && (long long)kHist - 1 + t < a.state_len; ++t) {
            const uint16_t* p = xc + (size_t)t * a.xld;
#pragma unroll
            for (int k = 0; k < VEC; ++k)
                dst[(size_t)k * a.cs_ch + (size_t)(kHist - 1 + t) * a.cs_tok] = p[k];
        }
        return;
    }
    uint16_t keep[VEC][kHist];
#pragma unroll
    for (int i = 0; i < kHist; ++i) {
        const int32_t src = slen - kHist + i;
#pragma unroll
        for (int k = 0; k < VEC; ++k)
            keep[k][i] = src >= 0 ? xc[(size_t)src * a.xld + k]
                                  : (hc ? hc[(size_t)k * a.cs_ch + (size_t)(src + kHist) * a.cs_tok]
                                        : (uint16_t)0);
    }
#pragma unroll
    for (int k = 0; k < VEC; ++k)
#pragma unroll
        for (int i = 0; i < kHist; ++i) dst[(size_t)k * a.cs_ch + (size_t)i * a.cs_tok] = keep[k][i];
}

/* ================================================================== gdp_o_norm */

constexpr int kNormThreads = 256;

struct NormArgs {
    const uint16_t* z;  const uint16_t* o;  const float* w;  uint16_t* y;
    long long items;   /* rows * heads */
    int heads, V;
    long long zld, old, yld;
    float eps;
};

/* x = o * silu(z), silu on rad_pexpf: libref's to the bit at f32 rate (abi/rad_pexp.h). */
__device__ __forceinline__ float gate_x(float o, float z) { return o * rad_psilu(z); }

/* L lanes a (row, head), eight columns a lane: V = 8 L, the L lanes consecutive in one wave. Lane
 * c holds chunk c of the head, so the sum of squares is libref's lane order as it stands: each
 * lane sums its eight squares in column order, then the xor butterfly over the L lanes by
 * shuffles (a + b is commutative bit for bit, so every lane of the group ends with lane 0's sum).
 * No LDS, no barrier. */
template <int L>
__device__ __forceinline__ void gdp_o_norm_v8_body(NormArgs a) {
    const long long gid = (long long)blockIdx.x * kNormThreads + threadIdx.x;
    const long long item = gid / L;
    const int lane = (int)(threadIdx.x % L);
    const bool live = item < a.items;
    const long long r = live ? item / a.heads : 0;
    const int h = live ? (int)(item % a.heads) : 0;
    const long long col = (long long)h * a.V + lane * 8;
    float x[8];
    float part = 0.0f;
    float g[8];
    if (live) {
        const uint4 zq = *(const uint4*)(a.z + r * a.zld + col);
        const uint4 oq = *(const uint4*)(a.o + r * a.old + col);
        const float4 g0 = *(const float4*)(a.w + col), g1 = *(const float4*)(a.w + col + 4);
        g[0] = g0.x; g[1] = g0.y; g[2] = g0.z; g[3] = g0.w;
        g[4] = g1.x; g[5] = g1.y; g[6] = g1.z; g[7] = g1.w;
        const uint32_t zw[4] = { zq.x, zq.y, zq.z, zq.w }, ow[4] = { oq.x, oq.y, oq.z, oq.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[2 * i] = gate_x(lo16(ow[i]), lo16(zw[i]));
            x[2 * i + 1] = gate_x(hi16(ow[i]), hi16(zw[i]));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sq = x[i] * x[i];
            part = part + sq;
        }
    }
    /* Every lane shuffles (a dead one holds +0 and its group is dead too: items are whole groups). */
#pragma unroll
    for (int off = L / 2; off >= 1; off /= 2) {
        const float v = __shfl_xor(part, off);
        part = part + v;
    }
    if (!live) return;
    const float sc = 1.0f / sqrtf(part / (float)a.V + a.eps);
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        out[i] = (uint32_t)rne(x[2 * i] * sc * g[2 * i]) |
                 ((uint32_t)rne(x[2 * i + 1] * sc * g[2 * i + 1]) << 16);
    *(uint4*)(a.y + r * a.yld + col) = make_uint4(out[0], out[1], out[2], out[3]);
}

/* CH `r4dchain`: the chained form (r4d_chain.h), which a decode or verify step takes; the wrapper
 * brackets the body (whose dead lanes return early) so every block reaches the done. */
template <int L, class CH>
__global__ __launch_bounds__(kNormThreads) void gdp_o_norm_v8_kernel(NormArgs a) {
    if (CH::on) r4d_chain_wait();
    gdp_o_norm_v8_body<L>(a);
    if (CH::on) r4d_chain_done();
}

/* Any head_v up to 1024 at any alignment: one wave a (row, head). Lane j holds the chunks j,
 * j + 32, j + 64, j + 96 (eight columns each, cut at V) -- libref's lanes j + 32 t -- so the
 * butterfly's offsets of 32 and up pair chunks inside the thread and the rest are shuffles; lane 0
 * then broadcasts. The row is read twice (the squares, then the store) rather than held. */
constexpr int kWaveMaxV = 1024;
__global__ __launch_bounds__(kNormThreads) void gdp_o_norm_wave_kernel(NormArgs a, long long wstride) {
    const long long item = ((long long)blockIdx.x * kNormThreads + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    const bool live = item < a.items;
    const long long r = live ? item / a.heads : 0;
    const int h = live ? (int)(item % a.heads) : 0;
    const uint16_t* zr = a.z + r * a.zld + (long long)h * a.V;
    const uint16_t* orow = a.o + r * a.old + (long long)h * a.V;
    const int chunks = (a.V + 7) / 8;
    int P = 1;
    while (P < chunks) P *= 2;
    float p[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (live)
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int c = lane + 32 * t;
            for (int i = 8 * c; i < 8 * c + 8 && i < a.V; ++i) {
                const float xv = gate_x(bf(orow[i]), bf(zr[i]));
                const float sq = xv * xv;
                p[t] = p[t] + sq;
            }
        }
    /* Offsets 64 and 32 inside the thread (lanes j + 32 t), as far as P reaches. */
    float v;
    if (P > 64)      v = (p[0] + p[2]) + (p[1] + p[3]);
    else if (P > 32) v = p[0] + p[1];
    else             v = p[0];
    for (int off = (P < 32 ? P : 32) / 2; off >= 1; off /= 2) {
        const float o = __shfl_xor(v, off);
        v = v + o;
    }
    const float ss = __shfl(v, 0);
    if (!live) return;
    const float sc = 1.0f / sqrtf(ss / (float)a.V + a.eps);
    uint16_t* yr = a.y + r * a.yld + (long long)h * a.V;
    for (int i = lane; i < a.V; i += 32) {
        const float xv = gate_x(bf(orow[i]), bf(zr[i]));
        yr[i] = rne(xv * sc * a.w[((long long)h * a.V + i) * wstride]);
    }
}

unsigned blocks(long long threads, int per) { return (unsigned)((threads + per - 1) / per); }

}  /* namespace */

/* ple_conv at width 4, dilation 1: x [M, n] (a row view), w [n, 4], conv_state [slots, n,
 * state_len], cu, resid? [M, n], cache_idx?, has_init?, num_accepted?, y [M, n]. */
extern "C" int r4d_rad_ple_conv_w4(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *cs = r4d_opt(a, 2),
                    *cu = r4d_opt(a, 3), *resid = r4d_opt(a, 4), *cidx = r4d_opt(a, 5),
                    *hini = r4d_opt(a, 6), *nacc = r4d_opt(a, 7), *y = r4d_opt(a, 8);
    if (!x || !w || !cu || !y || !x->data || !w->data || !y->data) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (cs && cs->data && cs->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (resid && !resid->data) resid = nullptr;
    if (resid && resid->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (cu->dtype != RAD_I32 || (cidx && cidx->dtype != RAD_I32) ||
        (hini && hini->dtype != RAD_I32) || (nacc && nacc->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0 || r4d_geti_or(a, "width", 0) != 4 || r4d_geti_or(a, "dilation", 1) != 1)
        return R4D_NO(RAD_E_SHAPE);
    long long T = 0, ty = 0, wrows = 0;
    const long long xld = r4d_rows_pitch(x, n, &T), yld = r4d_rows_pitch(y, n, &ty);
    const long long wld = r4d_rows_pitch(w, 4, &wrows);
    if (xld < 0 || yld < 0 || wld < 0) return R4D_NO(RAD_E_STRIDE);
    if (T <= 0 || ty != T || wrows < n) return R4D_NO(RAD_E_SHAPE);
    long long tr = 0;
    const long long rld = resid ? r4d_rows_pitch(resid, n, &tr) : 0;
    if (rld < 0) return R4D_NO(RAD_E_STRIDE);
    if (resid && tr != T) return R4D_NO(RAD_E_SHAPE);
    const long long N = r4d_numel(cu) - 1;
    if (N <= 0 || N > 65535 || !r4d_contig(cu)) return R4D_NO(RAD_E_SHAPE);

    ConvArgs ca{};
    ca.x = (const uint16_t*)x->data; ca.w = (const uint16_t*)w->data;
    ca.cu = (const int32_t*)cu->data; ca.y = (uint16_t*)y->data;
    ca.sidx = cidx && cidx->data ? (const int32_t*)cidx->data : nullptr;
    ca.hini = hini && hini->data ? (const int32_t*)hini->data : nullptr;
    ca.nacc = nacc && nacc->data ? (const int32_t*)nacc->data : nullptr;
    ca.r = resid ? (const uint16_t*)resid->data : nullptr;
    ca.n = (uint32_t)n; ca.xld = (uint32_t)xld; ca.yld = (uint32_t)yld; ca.wld = (uint32_t)wld;
    ca.rld = (uint32_t)rld;
    if (cs && cs->data) {
        /* [n_slots, n, state_len]; a window too shallow for the taps is refused. The rollback
         * offset is checked on the device (a sequence whose offset does not fit writes nothing). */
        if (cs->rank != 3 || r4d_dim(cs, 1) < n || r4d_dim(cs, 2) < kHist) return R4D_NO(RAD_E_SHAPE);
        ca.cs = (uint16_t*)cs->data;
        ca.cs_slot = r4d_stride(cs, 0); ca.cs_ch = r4d_stride(cs, 1); ca.cs_tok = r4d_stride(cs, 2);
        ca.state_len = r4d_dim(cs, 2);
    }
    /* Eight channels a thread pays at prefill, where a thread walks a 32-token tile and the
     * 16-byte loads carry the traffic. At decode and verify heights (a few rows a sequence) the
     * launch is latency: one channel a thread puts 8x the threads on the card. */
    const bool v8 = T > 8 * N && n % 8 == 0 && xld % 8 == 0 && yld % 8 == 0 && al16(x->data) &&
                    al16(y->data) && (!resid || (rld % 8 == 0 && al16(resid->data)));
    const dim3 grid(blocks(v8 ? n / 8 : n, kConvThreads), (unsigned)((T + kConvBT - 1) / kConvBT),
                    (unsigned)N);
    if (v8) hipLaunchKernelGGL(ple_conv_w4_kernel<8>, grid, dim3(kConvThreads), 0, (hipStream_t)stream, ca);
    else    hipLaunchKernelGGL(ple_conv_w4_kernel<1>, grid, dim3(kConvThreads), 0, (hipStream_t)stream, ca);
    return done();
}

/* gdp_o_norm: z [M, heads*head_v] (a row view), o [M, heads*head_v], w f32 [heads*head_v],
 * y [M, heads*head_v]. */
extern "C" int r4d_rad_gdp_o_norm(const RadArgs* a, RadStream stream) {
    if (!rad_args_have(a, 4)) return R4D_NO(RAD_E_INVAL);
    const RadTensor *z = &a->t[0], *o = &a->t[1], *w = &a->t[2], *y = &a->t[3];
    if (z->dtype != RAD_BF16 || o->dtype != RAD_BF16 || y->dtype != RAD_BF16 ||
        w->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    const long long H = r4d_geti_or(a, "heads", 0), V = r4d_geti_or(a, "head_v", 0), n = H * V;
    if (H <= 0 || V <= 0 || V > 1024 || H > 65535) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, zm = 0, om = 0;
    const long long yld = r4d_rows_pitch(y, n, &M);
    const long long zld = r4d_rows_pitch(z, n, &zm), old = r4d_rows_pitch(o, n, &om);
    if (yld < 0 || zld < 0 || old < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || zm < M || om < M || r4d_numel(w) < n) return R4D_NO(RAD_E_SHAPE);
    const long long wst = w->rank >= 1 && w->stride[w->rank - 1] > 0 ? w->stride[w->rank - 1] : 1;

    NormArgs na{};
    na.z = (const uint16_t*)z->data; na.o = (const uint16_t*)o->data;
    na.w = (const float*)w->data; na.y = (uint16_t*)y->data;
    na.items = M * H; na.heads = (int)H; na.V = (int)V;
    na.zld = zld; na.old = old; na.yld = yld;
    na.eps = (float)r4d_getf(a, "eps", 1e-5);
    const long long L = V / 8;
    const bool v8 = V % 8 == 0 && (L & (L - 1)) == 0 && L <= 32 && zld % 8 == 0 &&
                    old % 8 == 0 && yld % 8 == 0 && al16(z->data) && al16(o->data) &&
                    al16(y->data) && wst == 1 && r4d_aligned(w->data, 16);
    if (v8) {
        const unsigned g = blocks(na.items * L, kNormThreads);
        /* The chained form at decode and verify heights; the wave form stays plain. */
        const bool ch = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
        switch (L) {
#define R4D_ON(Lv)                                                                                 \
    case Lv:                                                                                       \
        if (ch) hipLaunchKernelGGL((gdp_o_norm_v8_kernel<Lv, r4dchain>), dim3(g), dim3(kNormThreads), 0, (hipStream_t)stream, na); \
        else    hipLaunchKernelGGL((gdp_o_norm_v8_kernel<Lv, R4dUnchained>), dim3(g), dim3(kNormThreads), 0, (hipStream_t)stream, na); \
        break;
        R4D_ON(1) R4D_ON(2) R4D_ON(4) R4D_ON(8) R4D_ON(16) R4D_ON(32)
#undef R4D_ON
        default: return R4D_NO(RAD_E_SHAPE);
        }
    } else {
        hipLaunchKernelGGL(gdp_o_norm_wave_kernel, dim3(blocks(na.items * 32, kNormThreads)),
                           dim3(kNormThreads), 0, (hipStream_t)stream, na, wst);
    }
    return done();
}
