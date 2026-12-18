/* avx_wres.cpp -- NemoChonk's wide residual: the read port and the write port with retention.
 *
 * The math and its rounding points are libref's (ref_wres.cpp): the port coefficients are learned
 * per-layer constants, computed once per launch in f32 and rounded to the stream dtype; the read is
 * an f32 sum over the streams with one rounding; the write rounds s_k * gamma_k to the stream dtype,
 * then adds U * beta_k with one more rounding, U the branch output (or the MoE's routed + shared,
 * summed in the branch dtype first).
 *
 * Rows convert once to f32 (in_row) and back once (out_row); the inner loops are plain f32 arrays
 * the compiler vectorises at each level. Both ops are memory-bound: a read moves streams*n in and n
 * out, a write n (or 2n) in and streams*n in and out.
 */
#include "avx_vec.h"
#include "avx_common.h"

#include <cmath>
#include <vector>

using namespace avx;

namespace {
constexpr int64_t kMaxStreams = 8;
inline float sig(float x) { return 1.0f / (1.0f + sc_exp(-x)); }
}  // namespace

/* wres_read: y = sum_k round(sigmoid(r_k)) * s_k, one rounding at the store. */
AVX_KERNEL(wres_read) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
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
    for (int64_t k = 0; k < ns; ++k) f[k] = narrow1(s->dtype, sig(ldt(r, k * rs)));

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t m = 0; m < rows; ++m) {
        float* sbuf = scratch_f32((size_t)hn);
        const float* row = in_row(s, rowoff(s, m, hn), hn, sbuf);
        float* yrow = scratch_f32_b((size_t)n);
        for (int64_t i = 0; i < n; ++i) yrow[i] = 0.0f;
        for (int64_t k = 0; k < ns; ++k) {
            const float fk = f[k];
            const float* sk = row + k * n;
            for (int64_t i = 0; i < n; ++i) {
                const float p = fk * sk[i];
                yrow[i] = yrow[i] + p;
            }
        }
        out_row(y, rowoff(y, m, n), n, yrow);
    }
    return RAD_OK;
}

/* wres_write: s_k = round(round(s_k * gamma_k) + U * beta_k), in place. */
AVX_KERNEL(wres_write) {
    if (a->n_t < 5 || !rad_arg_in(a, 0) || !rad_arg_in(a, 2) || !rad_arg_in(a, 3) ||
        !rad_arg_in(a, 4))
        return RAD_E_INVAL;
    const RadTensor* u  = &a->t[0];
    const RadTensor* u2 = rad_arg_in(a, 1);
    const RadTensor* wl = &a->t[2];
    const RadTensor* rl = &a->t[3];
    const RadTensor* s  = &a->t[4];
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
        beta[k] = narrow1(s->dtype, 2.0f * sig(ldt(wl, k * ws)));
        const float f = mf * sig(-ldt(rl, k * qs));
        gamma[k] = narrow1(s->dtype, 1.0f - f);
    }
    const uint32_t sdt = s->dtype, udt = u->dtype;

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t m = 0; m < rows; ++m) {
        float* ubuf = scratch_f32_b((size_t)n);
        const float* ur = in_row(u, rowoff(u, m, n), n, ubuf);
        float* uv = scratch_f32_c((size_t)n);
        if (u2) {
            float* vbuf = scratch_f32((size_t)n);
            const float* vr = in_row(u2, rowoff(u2, m, n), n, vbuf);
            for (int64_t i = 0; i < n; ++i) uv[i] = narrow1(udt, ur[i] + vr[i]);
        } else {
            for (int64_t i = 0; i < n; ++i) uv[i] = ur[i];
        }
        /* scratch_f32 is free again once U is formed. */
        float* srow = scratch_f32((size_t)hn);
        const float* sr = in_row(s, rowoff(s, m, hn), hn, srow);
        if (sr != srow)
            for (int64_t i = 0; i < hn; ++i) srow[i] = sr[i];
        for (int64_t k = 0; k < ns; ++k) {
            const float b = beta[k], g = gamma[k];
            float* sk = srow + k * n;
            for (int64_t i = 0; i < n; ++i) {
                const float kept = narrow1(sdt, sk[i] * g);
                const float add = uv[i] * b;
                sk[i] = kept + add;
            }
        }
        out_row(s, rowoff(s, m, hn), hn, srow);
    }
    return RAD_OK;
}

/* wres_write_read_rmsnorm: the optional write, then one or two read ports, each with its RMS
 * norm; libref's rounding points, and its order for the sum of squares (ref_wres.cpp wres_ss): 1024
 * lanes over eight-column chunks, then an xor butterfly. The squares are laid out lane-major
 * (t[e][j] for lane j's e-th column of an 8192-column block, zero past n, which adds exactly
 * nothing to a sum of squares), so a lane's sequential chain is a vector add across lanes. */
namespace {
constexpr int kSsLanes = 1024, kSsChunk = 8, kSsBlock = kSsLanes * kSsChunk;

float wres_ss(const float* x, int64_t n) {
    alignas(64) static thread_local float p[kSsLanes], t[kSsChunk][kSsLanes], q[kSsLanes];
    for (int j = 0; j < kSsLanes; ++j) p[j] = 0.0f;
    for (int64_t b = 0; b < n; b += kSsBlock) {
        for (int j = 0; j < kSsLanes; ++j)
            for (int e = 0; e < kSsChunk; ++e) {
                const int64_t i = b + (int64_t)j * kSsChunk + e;
                t[e][j] = i < n ? x[i] * x[i] : 0.0f;
            }
        for (int e = 0; e < kSsChunk; ++e)
            for (int j = 0; j < kSsLanes; ++j) p[j] = p[j] + t[e][j];
    }
    for (int off = kSsLanes / 2; off >= 1; off /= 2) {
        for (int j = 0; j < kSsLanes; ++j) q[j] = p[j] + p[j ^ off];
        for (int j = 0; j < kSsLanes; ++j) p[j] = q[j];
    }
    return p[0];
}
}  // namespace

AVX_KERNEL(wres_write_read_rmsnorm) {
    /* 0 u?, 1 u2?, 2 w?, 3 ret?, 4 s, 5 r, 6 g, 7 y, 8 r2?, 9 g2?, 10 y2? */
    if (!a || a->n_t < 8 || !rad_arg_in(a, 4) || !rad_arg_in(a, 5) || !rad_arg_in(a, 6) ||
        !rad_arg_in(a, 7))
        return RAD_E_INVAL;
    const RadTensor* u  = rad_arg_in(a, 0);
    const RadTensor* u2 = rad_arg_in(a, 1);
    const RadTensor* wl = rad_arg_in(a, 2);
    const RadTensor* rl = rad_arg_in(a, 3);
    const RadTensor* s  = &a->t[4];
    const RadTensor* rp[2] = { &a->t[5], a->n_t > 8 ? rad_arg_in(a, 8) : nullptr };
    const RadTensor* gp[2] = { &a->t[6], a->n_t > 9 ? rad_arg_in(a, 9) : nullptr };
    const RadTensor* yp[2] = { &a->t[7], a->n_t > 10 ? rad_arg_in(a, 10) : nullptr };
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
            beta[k] = narrow1(s->dtype, 2.0f * sig(ldt(wl, k * ws)));
            const float fg = mf * sig(-ldt(rl, k * qs));
            gamma[k] = narrow1(s->dtype, 1.0f - fg);
        }
    }
    for (int p = 0; p < ports; ++p) {
        const int64_t rs = laststride(rp[p]);
        for (int64_t k = 0; k < ns; ++k) f[p][k] = narrow1(s->dtype, sig(ldt(rp[p], k * rs)));
    }
    /* The gains as f32 rows, once. */
    std::vector<float> gain((size_t)(ports * n));
    for (int p = 0; p < ports; ++p) {
        const int64_t gs = laststride(gp[p]);
        for (int64_t i = 0; i < n; ++i) gain[(size_t)(p * n + i)] = ldt(gp[p], i * gs);
    }
    const uint32_t sdt = s->dtype;

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t m = 0; m < rows; ++m) {
        float* srow = scratch_f32((size_t)hn);
        const float* sr = in_row(s, rowoff(s, m, hn), hn, srow);
        if (sr != srow)
            for (int64_t i = 0; i < hn; ++i) srow[i] = sr[i];
        if (u) {
            float* ubuf = scratch_f32_b((size_t)n);
            const float* ur = in_row(u, rowoff(u, m, n), n, ubuf);
            float* uv = scratch_f32_c((size_t)n);
            if (u2) {
                /* The three scratch rows are taken (s, u, U): u2 converts into a row of its own. */
                thread_local std::vector<float> vb;
                vb.resize((size_t)n);
                const float* vr = in_row(u2, rowoff(u2, m, n), n, vb.data());
                for (int64_t i = 0; i < n; ++i) uv[i] = narrow1(u->dtype, ur[i] + vr[i]);
            } else {
                for (int64_t i = 0; i < n; ++i) uv[i] = ur[i];
            }
            for (int64_t k = 0; k < ns; ++k) {
                const float b = beta[k], g = gamma[k];
                float* sk = srow + k * n;
                for (int64_t i = 0; i < n; ++i) {
                    const float kept = narrow1(sdt, sk[i] * g);
                    const float add = uv[i] * b;
                    sk[i] = narrow1(sdt, kept + add);
                }
            }
            out_row(s, rowoff(s, m, hn), hn, srow);
        }
        float* x = scratch_f32_b((size_t)n);
        float* yrow = scratch_f32_c((size_t)n);
        for (int p = 0; p < ports; ++p) {
            const RadTensor* y = yp[p];
            for (int64_t i = 0; i < n; ++i) x[i] = 0.0f;
            for (int64_t k = 0; k < ns; ++k) {
                const float fk = f[p][k];
                const float* sk = srow + k * n;
                for (int64_t i = 0; i < n; ++i) {
                    const float pr = fk * sk[i];
                    x[i] = x[i] + pr;
                }
            }
            for (int64_t i = 0; i < n; ++i) x[i] = narrow1(y->dtype, x[i]);
            const float sc = 1.0f / std::sqrt(wres_ss(x, n) / (float)n + eps);
            const float* gr = gain.data() + p * n;
            for (int64_t i = 0; i < n; ++i) yrow[i] = x[i] * sc * gr[i];
            out_row(y, rowoff(y, m, n), n, yrow);
        }
    }
    return RAD_OK;
}
