/* avx_gdp.cpp -- the gated DeltaProduct (gdp_update, gdp_chunk): libref/ref_gdp.cpp's arithmetic
 * with the head_k reductions and the rank-1 updates in this ISA level's vectors.
 *
 * Both run one (sequence, head) per task, the state [head_v, head_k] in f32 thread scratch. A
 * token widens its q row and its n key and value rows once (in_row: a dense f32 row is read in
 * place). The recurrent form is ref's loop; the chunked form is ref's WY blocking over `chunk`
 * expanded steps with the step Gram matrix formed once a chunk and the forward substitution run
 * as row AXPYs over head_v. Every decay factor is e^{x}, x <= 0 (ref_gdp.cpp). */
#include "avx_vec.h"
#include "avx_common.h"

#include <cmath>
#include <cstring>

using namespace avx;

namespace {

enum { GDP_MAX_DIM = 128, GDP_MAX_N = 4 };

struct Rows {
    const RadTensor* t = nullptr;
    int64_t rs = 0, es = 1;
    int64_t at(int64_t row, int64_t col) const { return row * rs + col * es; }
};

bool rows_of_width(const RadTensor& t, int64_t T, int64_t width, Rows* out) {
    if (!t.data || t.rank < 1 || t.shape[0] != T) return false;
    int64_t inner = 1;
    for (uint32_t i = 1; i < t.rank; ++i) inner *= t.shape[i];
    if (inner != width) return false;
    const int64_t es = laststride(&t);
    int64_t span = es;
    for (int i = (int)t.rank - 1; i >= 1; --i) {
        if (t.shape[i] != 1 && t.stride[i] != span) return false;
        span *= t.shape[i];
    }
    *out = Rows{ &t, t.rank >= 2 ? t.stride[0] : width * es, es };
    return true;
}

float softplus20(float x) { return x > 20.0f ? x : (x > 0 ? x + sc_log1p(sc_exp(-x)) : sc_log1p(sc_exp(x))); }

/* x += s * y over n. */
void axpy(float* x, float s, const float* y, int64_t n) {
    const vf vs = vf_set1(s);
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) vf_storeu(x + i, vf_fma(vs, vf_loadu(y + i), vf_loadu(x + i)));
    for (; i < n; ++i) x[i] += s * y[i];
}
void scal(float* x, float s, int64_t n) {
    const vf vs = vf_set1(s);
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) vf_storeu(x + i, vf_mul(vs, vf_loadu(x + i)));
    for (; i < n; ++i) x[i] *= s;
}

struct Gdp {
    int64_t H = 0, K = 0, V = 0, n = 0, T = 0, N = 0, width = 0, slots = 0;
    float scale = 1, eps = 1e-6f;
    Rows q, k, v, a, b, o;
    const RadTensor *alog = nullptr, *dtb = nullptr, *state = nullptr, *idx = nullptr,
                    *cu = nullptr, *accepted = nullptr, *init = nullptr;

    int64_t begin(int64_t s) const { return ldi(cu, s * cu->stride[0]); }
    int64_t end(int64_t s) const { return ldi(cu, (s + 1) * cu->stride[0]); }
    int64_t slot(int64_t s, int64_t col) const {
        return ldi(idx, s * idx->stride[0] + col * idx->stride[1]);
    }
    int64_t na(int64_t s) const { return accepted ? ldi(accepted, offlin(accepted, s)) : 1; }
    bool warm(int64_t s) const { return !init || ldi(init, offlin(init, s)) != 0; }
    int64_t soff(int64_t slot, int64_t h) const {
        return slot * state->stride[0] + h * state->stride[1];
    }
    bool state_dense() const {
        return state->stride[3] == 1 && state->stride[2] == K;
    }
    float decay(int64_t t, int64_t h) const {
        const float x = ldt(a.t, a.at(t, h)) + ldt(dtb, h * laststride(dtb));
        return -sc_exp(ldt(alog, h * laststride(alog))) * softplus20(x);
    }
    float beta(int64_t t, int64_t h, int64_t j) const {
        const float x = ldt(b.t, b.at(t, h * n + j));
        return 1.0f / (1.0f + sc_exp(-x));
    }
    /* Row-normalised copies into dst (q scaled), as libref: eps inside the root. */
    void load_qk(const Rows& r, int64_t t, int64_t col, float mult, float* dst) const {
        const float* src = in_row(r.t, r.at(t, col), K, dst);
        if (src != dst) std::memcpy(dst, src, (size_t)K * sizeof(float));
        const float m = mult / std::sqrt(dotf(dst, dst, K) + eps);
        scal(dst, m, K);
    }
    void load_q(int64_t t, int64_t h, float* dst) const { load_qk(q, t, h * K, scale, dst); }
    void load_k(int64_t t, int64_t h, int64_t j, float* dst) const {
        load_qk(k, t, (h * n + j) * K, 1.0f, dst);
    }
    void load_v(int64_t t, int64_t h, int64_t j, float* dst) const {
        const float* src = in_row(v.t, v.at(t, (h * n + j) * V), V, dst);
        if (src != dst) std::memcpy(dst, src, (size_t)V * sizeof(float));
    }
    void load_state(int64_t slot, int64_t h, bool warm_, float* S) const {
        if (!warm_) {
            std::memset(S, 0, (size_t)(V * K) * sizeof(float));
            return;
        }
        const int64_t base = soff(slot, h);
        for (int64_t e = 0; e < V; ++e) {
            const float* src = in_row(state, base + e * state->stride[2], K, S + e * K);
            if (src != S + e * K) std::memcpy(S + e * K, src, (size_t)K * sizeof(float));
        }
    }
    void store_state(int64_t slot, int64_t h, const float* S) const {
        const int64_t base = soff(slot, h);
        for (int64_t e = 0; e < V; ++e) out_row(state, base + e * state->stride[2], K, S + e * K);
    }
};

int gdp_parse(const RadArgs* a, int acc_at, bool verify, Gdp* g) {
    const int n_opd = acc_at < 0 ? 12 : 13;
    if (!a || a->n_t < n_opd) return RAD_E_INVAL;
    for (int i = 0; i < 10; ++i)
        if (!rad_arg_in(a, i)) return RAD_E_INVAL;
    const int init_at = acc_at < 0 ? 10 : 11, out_at = n_opd - 1;
    if (!a->t[out_at].data) return RAD_E_INVAL;
    g->H = p_int(a, "heads", 0);
    g->K = p_int(a, "head_k", 0);
    g->V = p_int(a, "head_v", 0);
    g->n = p_int(a, "householder", 0);
    g->scale = p_f32(a, "scale", 1.0f);
    g->eps = p_f32(a, "l2_eps", 1e-6f);
    if (g->H < 1 || g->K < 1 || g->K > GDP_MAX_DIM || g->V < 1 || g->V > GDP_MAX_DIM ||
        g->n < 1 || g->n > GDP_MAX_N || !std::isfinite(g->scale) || !std::isfinite(g->eps) ||
        g->eps <= 0)
        return RAD_E_SHAPE;
    const RadTensor& cu = a->t[9];
    if (cu.rank != 1 || cu.dtype != RAD_I32 || cu.shape[0] < 2) return RAD_E_SHAPE;
    g->T = a->t[0].rank >= 1 ? a->t[0].shape[0] : 0;
    g->N = cu.shape[0] - 1;
    if (g->T < 1) return RAD_E_SHAPE;
    const int64_t H = g->H, K = g->K, V = g->V, n = g->n, T = g->T;
    if (!rows_of_width(a->t[0], T, H * K, &g->q) || !rows_of_width(a->t[1], T, H * n * K, &g->k) ||
        !rows_of_width(a->t[2], T, H * n * V, &g->v) || !rows_of_width(a->t[3], T, H, &g->a) ||
        !rows_of_width(a->t[4], T, H * n, &g->b) ||
        !rows_of_width(a->t[out_at], T, H * V, &g->o))
        return RAD_E_SHAPE;
    g->alog = &a->t[5];
    g->dtb = &a->t[6];
    g->state = &a->t[7];
    g->idx = &a->t[8];
    g->cu = &cu;
    g->accepted = acc_at < 0 ? nullptr : rad_arg_in(a, acc_at);
    g->init = rad_arg_in(a, init_at);
    const RadTensor &st = *g->state, &idx = *g->idx;
    if (numel(g->alog) != H || numel(g->dtb) != H) return RAD_E_SHAPE;
    if (st.rank != 4 || st.shape[1] != H || st.shape[2] != V || st.shape[3] != K)
        return RAD_E_SHAPE;
    if (st.dtype != RAD_F32) return RAD_E_UNSUPPORTED;
    if (idx.dtype != RAD_I32 || idx.rank != 2 || idx.shape[0] < g->N || idx.shape[1] < 1 ||
        (g->accepted && (g->accepted->dtype != RAD_I32 || numel(g->accepted) < g->N)) ||
        (g->init && (g->init->dtype != RAD_I32 || numel(g->init) < g->N)))
        return RAD_E_SHAPE;
    g->width = idx.shape[1];
    g->slots = st.shape[0];
    for (int64_t s = 0; s < g->N; ++s) {
        const int64_t b0 = g->begin(s), e0 = g->end(s), na = g->na(s);
        if (b0 < 0 || e0 < b0 || e0 > T || na < 1 || na > g->width ||
            (verify && e0 - b0 > g->width))
            return RAD_E_SHAPE;
        for (int64_t j = 0; j < g->width; ++j)
            if (g->slot(s, j) >= g->slots) return RAD_E_SHAPE;
    }
    return RAD_OK;
}

void zero_rows(const Gdp& g, int64_t h, int64_t b0, int64_t e0) {
    for (int64_t t = b0; t < e0; ++t)
        for (int64_t e = 0; e < g.V; ++e) stt(g.o.t, g.o.at(t, h * g.V + e), 0.0f);
}

}  // namespace

AVX_KERNEL(gdp_update) {
    const char* mode = p_str(a, "mode", "");
    const bool verify = !std::strcmp(mode, "verify");
    if (!verify && std::strcmp(mode, "prefill")) return RAD_E_INVAL;
    Gdp g;
    const int rc = gdp_parse(a, 10, verify, &g);
    if (rc != RAD_OK) return rc;
    const int64_t H = g.H, K = g.K, V = g.V, n = g.n;
    AVX_PARALLEL_FOR_IF(g.N * H * V * K * n >= AVX_PAR_MIN)
    for (int64_t sh = 0; sh < g.N * H; ++sh) {
        const int64_t s = sh / H, h = sh % H;
        const int64_t b0 = g.begin(s), e0 = g.end(s);
        if (b0 == e0) continue;
        const int64_t read = g.slot(s, verify ? g.na(s) - 1 : 0);
        if (read < 0) {
            zero_rows(g, h, b0, e0);
            continue;
        }
        float* S = scratch_f32((size_t)(V * K + 2 * K + 2 * V));
        float *qn = S + V * K, *kn = qn + K, *vv = kn + K, *ov = vv + V;
        g.load_state(read, h, g.warm(s), S);
        for (int64_t t = b0; t < e0; ++t) {
            scal(S, sc_exp(g.decay(t, h)), V * K);
            for (int64_t j = 0; j < n; ++j) {
                g.load_k(t, h, j, kn);
                g.load_v(t, h, j, vv);
                const float bt = g.beta(t, h, j);
                for (int64_t e = 0; e < V; ++e) {
                    float* row = S + e * K;
                    axpy(row, bt * (vv[e] - dotf(row, kn, K)), kn, K);
                }
            }
            g.load_q(t, h, qn);
            for (int64_t e = 0; e < V; ++e) ov[e] = dotf(S + e * K, qn, K);
            out_row(g.o.t, g.o.at(t, h * V), V, ov);
            if (verify || t + 1 == e0) {
                const int64_t write = g.slot(s, verify ? t - b0 : 0);
                if (write >= 0) g.store_state(write, h, S);
            }
        }
    }
    return RAD_OK;
}

AVX_KERNEL(gdp_chunk) {
    Gdp g;
    const int rc = gdp_parse(a, -1, false, &g);
    if (rc != RAD_OK) return rc;
    const int64_t L = p_int(a, "chunk", 64);
    if (L < 1 || L > 1024) return RAD_E_SHAPE;
    const int64_t H = g.H, K = g.K, V = g.V, n = g.n;
    AVX_PARALLEL_FOR_IF(g.N * H * V * K * n >= AVX_PAR_MIN)
    for (int64_t sh = 0; sh < g.N * H; ++sh) {
        const int64_t s = sh / H, h = sh % H;
        const int64_t b0 = g.begin(s), e0 = g.end(s);
        if (b0 == e0) continue;
        const int64_t slot = g.slot(s, 0);
        if (slot < 0) {
            zero_rows(g, h, b0, e0);
            continue;
        }
        /* State, keys, u, queries, betas, the step Gram matrix, decays, a row of output. */
        float* S = scratch_f32((size_t)(V * K + 2 * L * K + L * V + L + L * L + L + V));
        float *Kc = S + V * K, *Qc = Kc + L * K, *U = Qc + L * K, *B = U + L * V,
              *KK = B + L, *EG = KK + L * L, *ov = EG + L;
        /* The decay cumsum in double: a strongly decaying head spans thousands of nats in a
         * chunk, where f32 offsets would lose the differences between neighbours. */
        double* GD = reinterpret_cast<double*>(scratch_f32_b((size_t)(2 * L)));
        g.load_state(slot, h, g.warm(s), S);
        const int64_t steps = (e0 - b0) * n;
        for (int64_t c0 = 0; c0 < steps; c0 += L) {
            const int64_t Lc = steps - c0 < L ? steps - c0 : L;
            /* The chunk's inputs, its decay cumsum and the right-hand side beta (v - e^G H0 k^). */
            double acc = 0;
            for (int64_t i = 0; i < Lc; ++i) {
                const int64_t st = c0 + i, t = b0 + st / n, j = st % n;
                if (j == 0) acc += (double)g.decay(t, h);
                GD[i] = acc;
                EG[i] = (float)std::exp(acc);
                g.load_k(t, h, j, Kc + i * K);
                B[i] = g.beta(t, h, j);
                if (j == n - 1) g.load_q(t, h, Qc + i * K);
                float* u = U + i * V;
                g.load_v(t, h, j, u);
                for (int64_t e = 0; e < V; ++e)
                    u[e] = B[i] * (u[e] - EG[i] * dotf(S + e * K, Kc + i * K, K));
                for (int64_t jj = 0; jj <= i; ++jj) KK[i * L + jj] = dotf(Kc + i * K, Kc + jj * K, K);
            }
            /* (I + A) U = rhs by forward substitution, A_ij = beta_i (k_i . k_j) e^{G_i - G_j}. */
            for (int64_t i = 1; i < Lc; ++i) {
                float* u = U + i * V;
                for (int64_t jj = 0; jj < i; ++jj) {
                    const float aij = B[i] * KK[i * L + jj] * sc_exp((float)(GD[i] - GD[jj]));
                    if (aij != 0.0f) axpy(u, -aij, U + jj * V, V);
                }
            }
            for (int64_t i = 0; i < Lc; ++i) {
                const int64_t st = c0 + i, t = b0 + st / n;
                if (st % n != n - 1) continue;
                const float* qi = Qc + i * K;
                for (int64_t e = 0; e < V; ++e) ov[e] = EG[i] * dotf(S + e * K, qi, K);
                for (int64_t jj = 0; jj <= i; ++jj) {
                    const float w = dotf(qi, Kc + jj * K, K) * sc_exp((float)(GD[i] - GD[jj]));
                    if (w != 0.0f) axpy(ov, w, U + jj * V, V);
                }
                out_row(g.o.t, g.o.at(t, h * V), V, ov);
            }
            const double gl = GD[Lc - 1];
            scal(S, EG[Lc - 1], V * K);
            for (int64_t i = 0; i < Lc; ++i) {
                const float w = sc_exp((float)(gl - GD[i]));
                if (w == 0.0f) continue;
                for (int64_t e = 0; e < V; ++e) axpy(S + e * K, w * U[i * V + e], Kc + i * K, K);
            }
        }
        g.store_state(slot, h, S);
    }
    return RAD_OK;
}
