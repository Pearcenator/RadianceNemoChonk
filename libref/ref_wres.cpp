/* ref_wres.cpp -- NemoChonk's wide residual: the read port and the write port with retention.
 *
 * ============================== What it is ==============================
 *
 * The residual stream is `streams` (3) copies of the hidden state, one streams*n wide row, stream
 * k at columns [k*n, (k+1)*n) -- the packing hc_enter writes and hc_read reads (ref_hc.cpp). Unlike
 * Qwen4-Exp's gated residual or GLM's mHC, every coefficient is a learned constant of the layer,
 * not a function of the row (nemochonk-ref spec/skeleton.md §3):
 *
 *   wres_read   a_k  = round(sigmoid(r_k))                 r: the port's read_logit [streams]
 *               y    = sum_k a_k * S_k                     f32 accumulate, one rounding
 *   wres_write  beta_k  = round(2 * sigmoid(w_k))          w: write_logit [streams]
 *               gamma_k = round(1 - m * sigmoid(-rho_k))   rho: retention_logit, m = max_forget
 *               U       = u, or round(u + u2) with u2      the shortcut MoE's routed + shared
 *               S_k     = round(round(S_k * gamma_k) + U * beta_k)
 *
 * The read factors are independent sigmoids, not a softmax: they are not normalised (spec
 * skeleton.md §3.3). The same U goes into every stream; only beta and gamma differ (§3.4).
 *
 * Rounding follows the reference's torch path (vLLM's mistral_large5 wide_residual.py, which is
 * also what vLLM itself runs on ROCm, skeleton.md §6.1): a, beta and gamma are computed in f32 and
 * rounded to the stream dtype before use; the read is a matmul of those factors over the streams
 * (f32 accumulate, one rounding); the write rounds S_k * gamma_k to the stream dtype and then adds
 * U * beta_k with one more rounding (torch.addcmul's internal rounding is not pinned down by the
 * fork, skeleton.md U6; one f32 product-and-add is the reading taken here); the MoE's two branch
 * outputs are summed in the stream dtype first (wide_residual.py:524-525). The fused CUDA kernel
 * differs from this by one rounding at each of those points.
 *
 * The norm that follows every read is not part of the op: blocks issue `rmsnorm` (or a norm with a
 * quantiser) over `y`, so `y` is rounded once before the norm reads it, as the reference does.
 */
#include "ref_common.h"
#include "ref_ops.h"

#include <cmath>
#include <vector>

using namespace ref;

namespace {

/* The port's coefficients, each rounded through the stream dtype. At most 8 streams. */
constexpr int64_t kMaxStreams = 8;

}  // namespace

/* ------------------------------------------------------------------ wres_read */
int ref_wres_read(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor* s = &a->t[0];
    const RadTensor* r = &a->t[1];
    const RadTensor* y = &a->t[2];
    const int64_t n = p_int(a, "n", 0), ns = p_int(a, "streams", 0);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return RAD_E_SHAPE;
    const int64_t hn = ns * n;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(s) < rows * hn || numel(r) < ns) return RAD_E_SHAPE;

    float f[kMaxStreams];
    const int64_t rs = laststride(r);
    for (int64_t k = 0; k < ns; ++k) f[k] = round_dt(s->dtype, act_sigmoid(ldt(r, k * rs)));

    REF_PAR_FOR(rows * n)
    for (int64_t m = 0; m < rows; ++m) {
        const int64_t sb = rowoff(s, m, hn), yb = rowoff(y, m, n);
        const int64_t ss = laststride(s), ys = laststride(y);
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (int64_t k = 0; k < ns; ++k) {
                const float p = f[k] * ldt(s, sb + (k * n + i) * ss);
                acc = acc + p;
            }
            stt(y, yb + i * ys, acc);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ wres_write */
int ref_wres_write(const RadArgs* a, RadStream) {
    /* `u2` (operand 1) is optional; the other four are required. */
    if (a->n_t < 5 || !t_in(a, 0) || !t_in(a, 2) || !t_in(a, 3) || !t_in(a, 4))
        return RAD_E_INVAL;
    const RadTensor* u   = &a->t[0];
    const RadTensor* u2  = t_in(a, 1);
    const RadTensor* wl  = &a->t[2];
    const RadTensor* rl  = &a->t[3];
    const RadTensor* s   = &a->t[4];
    const int64_t n = p_int(a, "n", 0), ns = p_int(a, "streams", 0);
    const float mf = p_f32(a, "max_forget", -1.0f);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return RAD_E_SHAPE;
    if (!(mf >= 0.0f && mf <= 1.0f)) return RAD_E_INVAL;
    const int64_t hn = ns * n;
    const int64_t rows = rows_of(s, hn);
    if (rows <= 0 || numel(u) < rows * n || numel(wl) < ns || numel(rl) < ns) return RAD_E_SHAPE;
    if (u2 && numel(u2) < rows * n) return RAD_E_SHAPE;

    float beta[kMaxStreams], gamma[kMaxStreams];
    const int64_t ws = laststride(wl), qs = laststride(rl);
    for (int64_t k = 0; k < ns; ++k) {
        beta[k] = round_dt(s->dtype, 2.0f * act_sigmoid(ldt(wl, k * ws)));
        const float f = mf * act_sigmoid(-ldt(rl, k * qs));
        gamma[k] = round_dt(s->dtype, 1.0f - f);
    }

    REF_PAR_FOR(rows * hn)
    for (int64_t m = 0; m < rows; ++m) {
        const int64_t ub = rowoff(u, m, n), us = laststride(u);
        const int64_t vb = u2 ? rowoff(u2, m, n) : 0, vs = u2 ? laststride(u2) : 1;
        const int64_t sb = rowoff(s, m, hn), ss = laststride(s);
        for (int64_t i = 0; i < n; ++i) {
            float uv = ldt(u, ub + i * us);
            if (u2) uv = round_dt(u->dtype, uv + ldt(u2, vb + i * vs));
            for (int64_t k = 0; k < ns; ++k) {
                const int64_t o = sb + (k * n + i) * ss;
                const float kept = round_dt(s->dtype, ldt(s, o) * gamma[k]);
                const float add = uv * beta[k];
                stt(s, o, kept + add);
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ wres_write_read_rmsnorm */
/* A junction of the wide residual in one pass: the write port that closes one block (optional),
 * then the read port(s) that open the next, each followed by its RMSNorm.
 *
 *   write   wres_write's arithmetic, in place, when `u` is present
 *   read    for port p (one, or two with r2/g2/y2): x = round(sum_k a_k S_k), wres_read's sum
 *   norm    y_p = round((x * s) * g_p), s = 1 / sqrt(ss / n + eps)
 *
 * Every rounding is the unfused chain's (wres_write, wres_read into bf16, rmsnorm without wadd)
 * except one: the order of ss = sum x_i^2. rmsnorm sums it sequentially along the row; this op
 * fixes an order a workgroup can reproduce bit for bit (rad_wres_ss below), so every
 * plugin agrees exactly. The two orders differ by a few f32 ulps of ss, i.e. a rare one-ulp
 * change of a bf16 output. */
namespace {

/* ss over one row's port values, in the op's order: 1024 lanes; lane j sums, in f32 starting from
 * 0, the squares of the chunks c = j, j + 1024, j + 2048, ... of eight columns (8c .. 8c + 7, cut
 * at n), column by column; then the lanes combine as an xor butterfly with offsets 512, 256, ...,
 * 2, 1 (lane j adds lane j ^ off), whose lane 0 is ss. A row of at most 8192 gives a lane at most
 * one chunk, and a lane with none holds +0, which the butterfly adds exactly. */
constexpr int kSsLanes = 1024, kSsChunk = 8;

float wres_ss(const float* x, int64_t n) {
    std::vector<float> p((size_t)kSsLanes, 0.0f), q((size_t)kSsLanes);
    for (int64_t c = 0; c * kSsChunk < n; ++c) {
        float& acc = p[c % kSsLanes];
        for (int64_t i = c * kSsChunk; i < (c + 1) * kSsChunk && i < n; ++i) {
            const float sq = x[i] * x[i];
            acc = acc + sq;
        }
    }
    for (int off = kSsLanes / 2; off >= 1; off /= 2) {
        for (int j = 0; j < kSsLanes; ++j) q[j] = p[j] + p[j ^ off];
        for (int j = 0; j < kSsLanes; ++j) p[j] = q[j];
    }
    return p[0];
}

}  // namespace

int ref_wres_write_read_rmsnorm(const RadArgs* a, RadStream) {
    /* 0 u?, 1 u2?, 2 w?, 3 ret?, 4 s, 5 r, 6 g, 7 y, 8 r2?, 9 g2?, 10 y2? */
    if (!a || a->n_t < 8 || !t_in(a, 4) || !t_in(a, 5) || !t_in(a, 6) || !t_in(a, 7))
        return RAD_E_INVAL;
    const RadTensor* u  = t_in(a, 0);
    const RadTensor* u2 = t_in(a, 1);
    const RadTensor* wl = t_in(a, 2);
    const RadTensor* rl = t_in(a, 3);
    const RadTensor* s  = &a->t[4];
    const RadTensor* rp[2] = { &a->t[5], a->n_t > 8 ? t_in(a, 8) : nullptr };
    const RadTensor* gp[2] = { &a->t[6], a->n_t > 9 ? t_in(a, 9) : nullptr };
    const RadTensor* yp[2] = { &a->t[7], a->n_t > 10 ? t_in(a, 10) : nullptr };
    /* A write needs both of its logits; a second port all three of its operands; u2 needs u. */
    if ((u != nullptr) != (wl != nullptr) || (u != nullptr) != (rl != nullptr) || (u2 && !u))
        return RAD_E_INVAL;
    if ((rp[1] != nullptr) != (gp[1] != nullptr) || (rp[1] != nullptr) != (yp[1] != nullptr))
        return RAD_E_INVAL;
    const int ports = rp[1] ? 2 : 1;
    const int64_t n = p_int(a, "n", 0), ns = p_int(a, "streams", 0);
    const float eps = p_f32(a, "eps", -1.0f);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return RAD_E_SHAPE;
    if (!(eps >= 0.0f)) return RAD_E_INVAL;
    const float mf = p_f32(a, "max_forget", -1.0f);
    if (u && !(mf >= 0.0f && mf <= 1.0f)) return RAD_E_INVAL;
    const int64_t hn = ns * n;
    const int64_t rows = rows_of(yp[0], n);
    if (rows <= 0 || numel(s) < rows * hn) return RAD_E_SHAPE;
    if (u && (numel(u) < rows * n || numel(wl) < ns || numel(rl) < ns)) return RAD_E_SHAPE;
    if (u2 && numel(u2) < rows * n) return RAD_E_SHAPE;
    for (int p = 0; p < ports; ++p)
        if (numel(rp[p]) < ns || numel(gp[p]) < n || numel(yp[p]) < rows * n) return RAD_E_SHAPE;

    float beta[kMaxStreams] = {}, gamma[kMaxStreams] = {}, f[2][kMaxStreams] = {};
    if (u) {
        const int64_t ws = laststride(wl), qs = laststride(rl);
        for (int64_t k = 0; k < ns; ++k) {
            beta[k] = round_dt(s->dtype, 2.0f * act_sigmoid(ldt(wl, k * ws)));
            const float fg = mf * act_sigmoid(-ldt(rl, k * qs));
            gamma[k] = round_dt(s->dtype, 1.0f - fg);
        }
    }
    for (int p = 0; p < ports; ++p) {
        const int64_t rs = laststride(rp[p]);
        for (int64_t k = 0; k < ns; ++k)
            f[p][k] = round_dt(s->dtype, act_sigmoid(ldt(rp[p], k * rs)));
    }

    REF_PAR_FOR(rows * hn)
    for (int64_t m = 0; m < rows; ++m) {
        const int64_t sb = rowoff(s, m, hn), ss = laststride(s);
        if (u) {
            const int64_t ub = rowoff(u, m, n), us = laststride(u);
            const int64_t vb = u2 ? rowoff(u2, m, n) : 0, vs = u2 ? laststride(u2) : 1;
            for (int64_t i = 0; i < n; ++i) {
                float uv = ldt(u, ub + i * us);
                if (u2) uv = round_dt(u->dtype, uv + ldt(u2, vb + i * vs));
                for (int64_t k = 0; k < ns; ++k) {
                    const int64_t o = sb + (k * n + i) * ss;
                    const float kept = round_dt(s->dtype, ldt(s, o) * gamma[k]);
                    const float add = uv * beta[k];
                    stt(s, o, kept + add);
                }
            }
        }
        std::vector<float> x((size_t)n);
        for (int p = 0; p < ports; ++p) {
            const RadTensor* y = yp[p];
            for (int64_t i = 0; i < n; ++i) {
                float acc = 0.0f;
                for (int64_t k = 0; k < ns; ++k) {
                    const float prod = f[p][k] * ldt(s, sb + (k * n + i) * ss);
                    acc = acc + prod;
                }
                x[(size_t)i] = round_dt(y->dtype, acc);
            }
            const float sc = 1.0f / std::sqrt(wres_ss(x.data(), n) / (float)n + eps);
            const int64_t yb = rowoff(y, m, n), ys = laststride(y), gs = laststride(gp[p]);
            for (int64_t i = 0; i < n; ++i) stt(y, yb + i * ys, x[(size_t)i] * sc * ldt(gp[p], i * gs));
        }
    }
    return RAD_OK;
}
