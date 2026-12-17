/* NemoChonk's gated DeltaProduct mixer on the card: libr4d's gdp_update and gdp_chunk rows
 * (libr4d/r4d_gdp.hip) against libref's launches of the same ops, and the libgeneric rows that
 * serve the rest of the mixer (arch/mistrallarge5/rad_block_gdp.h: ple_conv, act_mul, the
 * gainless rmsnorm over head_v groups, mul_weight) against libref at the mixer's shapes.
 *
 * Every token operand is laid out as the block issues it: q, k and v are column slices of the
 * convolution's [T, q|k|v] rows, a and b of the [T, a|b] projection's, each read at the fused
 * row's pitch. Inputs draw a release-like spread of decays (one head at layer 0's A_log 7.84,
 * dt_bias 3.5, whose state is wiped every token), a few zero keys (the L2 eps alone in the root),
 * decay logits past softplus's threshold and saturated betas. Both plugins are dlopen'd and rows
 * found by name, so the device answer is the one the engine would reach.
 *
 * Usage: gdp_device_test libr4d.so libref.so [--perf]. Exits 77 when no gfx12 card is visible.
 * --perf adds the timing table at NemoChonk's shapes (24 heads, TP1; 12, TP2; 40, Flash) and
 * libr4d's gdn_chunk_scan at the equivalent expanded-step count for comparison. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"
#include "rad_gdp_anchor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using Fn = int (*)(const RadArgs*, RadStream);

constexpr int K = 128;

std::mt19937 rng(20261217);
float nrm() { static std::normal_distribution<float> d(0.f, 1.f); return d(rng); }
float uni(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
uint16_t bf(float x) { return rad_f32_to_bf16(x); }
float fb(uint16_t h) { return rad_bf16_to_f32(h); }

RadTensor tensor(const void* p, uint32_t dt, std::vector<int64_t> shape,
                 std::vector<int64_t> strides = {}) {
    RadTensor t{};
    t.data = const_cast<void*>(p);
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = strides.empty() ? st : strides[i];
        st *= shape[i];
    }
    return t;
}

struct Params {
    std::vector<RadParam> p;
    void i(const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); }
    void f(const char* k, double v) { RadParam x{}; x.key = k; x.kind = RAD_P_F64; x.dval = v; p.push_back(x); }
    void s(const char* k, const char* v) { RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = v; p.push_back(x); }
};

double rel_l2_bf(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, double* norm) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = fb(ref[i]), g = fb(got[i]);
        se += (g - r) * (g - r);
        sr += r * r;
    }
    if (norm) *norm = std::sqrt(sr);
    return std::sqrt(se / std::max(sr, 1e-30));
}
double rel_l2_f(const std::vector<float>& ref, const std::vector<float>& got, double* maxabs) {
    double se = 0, sr = 0, ma = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double)got[i] - ref[i];
        se += d * d;
        sr += (double)ref[i] * ref[i];
        ma = std::max(ma, std::fabs(d));
        if (std::isnan(got[i]) != std::isnan(ref[i])) ma = INFINITY;
    }
    if (maxabs) *maxabs = ma;
    return std::sqrt(se / std::max(sr, 1e-30));
}

/* ================================================================== the gated DeltaProduct */

struct Case {
    const char* name;
    bool chunk;
    std::vector<int> len;       /* tokens a sequence */
    int H = 24, V = 64, n = 3;
    int width = 1;              /* state_idx columns (verify: candidates a row) */
    std::vector<int> accepted;  /* verify: num_accepted a sequence (empty: all 1) */
    std::vector<int> init;      /* has_init a sequence (empty: all 1) */
    int dead = -1;              /* a sequence whose slot is -1 */
    bool edges = true;          /* zero keys, softplus past 20, saturated betas */
    int chunk_param = 64;
    bool perf = false;          /* a timing row, not a correctness one */
    const char* form = nullptr; /* state_form, when stated */
};

struct Data {
    int T = 0, N = 0, cw = 0, abw = 0, slots = 0;
    std::vector<uint16_t> qkv, ab, o;
    std::vector<float> alog, dtb, state;
    std::vector<int32_t> idx, cu, acc, init;
};

Data make(const Case& c) {
    Data d;
    d.N = (int)c.len.size();
    d.cu.assign(d.N + 1, 0);
    for (int s = 0; s < d.N; ++s) d.cu[s + 1] = d.cu[s] + c.len[s];
    d.T = d.cu[d.N];
    const int H = c.H, V = c.V, n = c.n;
    /* The fused rows, each a little wider than its parts so the views carry a real pitch. */
    d.cw = H * K + H * n * K + H * n * V + 16;
    d.abw = H + H * n + 8;
    d.qkv.resize((size_t)d.T * d.cw);
    for (auto& x : d.qkv) x = bf(nrm());
    d.ab.resize((size_t)d.T * d.abw);
    for (int t = 0; t < d.T; ++t) {
        for (int h = 0; h < H; ++h) d.ab[(size_t)t * d.abw + h] = bf(1.5f * nrm());
        for (int j = 0; j < H * n; ++j) d.ab[(size_t)t * d.abw + H + j] = bf(1.5f * nrm());
        for (int j = H + H * n; j < d.abw; ++j) d.ab[(size_t)t * d.abw + j] = bf(9.f);
    }
    if (c.edges) {
        for (int t = 0; t < d.T; t += 7) {
            const int h = t % H, j = t % n;
            uint16_t* kp = &d.qkv[(size_t)t * d.cw + H * K + (size_t)(h * n + j) * K];
            std::fill(kp, kp + K, (uint16_t)0);                             /* a zero key */
        }
        for (int t = 3; t < d.T; t += 11) d.ab[(size_t)t * d.abw + (t % H)] = bf(30.f);
        for (int t = 5; t < d.T; t += 13) {
            d.ab[(size_t)t * d.abw + H + (t % (H * n))] = bf(t % 2 ? 25.f : -25.f);
        }
        for (int t = 2; t < d.T; t += 17) d.ab[(size_t)t * d.abw + ((t + 1) % H)] = bf(-30.f);
    }
    d.alog.resize(H);
    d.dtb.resize(H);
    for (int h = 0; h < H; ++h) { d.alog[h] = uni(-4.f, 1.5f); d.dtb[h] = uni(-5.f, 1.f); }
    d.alog[0] = 7.84f; d.dtb[0] = 3.5f;           /* layer 0's head 5: g = -8900 a token */
    if (H > 2) { d.alog[1] = -8.f; d.dtb[1] = -6.f; }   /* almost no decay */
    /* Slots: width a sequence, shuffled, and two the batch never names. */
    d.slots = d.N * c.width + 2;
    std::vector<int32_t> perm(d.slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    d.idx.resize((size_t)d.N * c.width);
    for (int s = 0; s < d.N; ++s)
        for (int j = 0; j < c.width; ++j) d.idx[(size_t)s * c.width + j] = perm[(size_t)s * c.width + j];
    if (c.dead >= 0)
        for (int j = 0; j < c.width; ++j) d.idx[(size_t)c.dead * c.width + j] = -1;
    d.state.resize((size_t)d.slots * H * V * K);
    for (auto& x : d.state) x = 0.3f * nrm();
    d.acc = c.accepted.empty() ? std::vector<int32_t>(d.N, 1) : c.accepted;
    d.init = c.init.empty() ? std::vector<int32_t>(d.N, 1) : c.init;
    d.o.assign((size_t)d.T * H * V, bf(7.f));
    return d;
}

struct Bufs { const void *qkv, *ab, *alog, *dtb, *idx, *cu, *acc, *init; void *state, *o; };

int launch_gdp(const Case& c, const Data& d, const Bufs& b, Fn fn, RadStream stream = nullptr,
               void* scratch = nullptr, int64_t scratch_bytes = 0) {
    const int H = c.H, V = c.V, n = c.n, T = d.T;
    const uint16_t* base = (const uint16_t*)b.qkv;
    const uint16_t* abb = (const uint16_t*)b.ab;
    std::vector<RadTensor> t;
    t.push_back(tensor(base, RAD_BF16, { T, H, K }, { d.cw, K, 1 }));
    t.push_back(tensor(base + H * K, RAD_BF16, { T, H, n, K }, { d.cw, n * K, K, 1 }));
    t.push_back(tensor(base + H * K + H * n * K, RAD_BF16, { T, H, n, V }, { d.cw, n * V, V, 1 }));
    t.push_back(tensor(abb, RAD_BF16, { T, H }, { d.abw, 1 }));
    t.push_back(tensor(abb + H, RAD_BF16, { T, H, n }, { d.abw, n, 1 }));
    t.push_back(tensor(b.alog, RAD_F32, { H }));
    t.push_back(tensor(b.dtb, RAD_F32, { H }));
    t.push_back(tensor(b.state, RAD_F32, { d.slots, H, V, K }));
    t.push_back(tensor(b.idx, RAD_I32, { d.N, c.width }));
    t.push_back(tensor(b.cu, RAD_I32, { d.N + 1 }));
    if (!c.chunk) t.push_back(tensor(b.acc, RAD_I32, { d.N }));
    t.push_back(tensor(b.init, RAD_I32, { d.N }));
    t.push_back(tensor(b.o, RAD_BF16, { T, H, V }));
    Params P;
    P.i("M", T); P.i("heads", H); P.i("head_k", K); P.i("head_v", V); P.i("householder", n);
    if (c.chunk) P.i("chunk", c.chunk_param);
    P.f("scale", 1.0 / std::sqrt((double)K)); P.f("l2_eps", 1e-6);
    if (!c.chunk) P.s("mode", "verify");
    P.s("dtype", "bf16");
    if (c.form) P.s("state_form", c.form);
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size(); a.p = P.p.data(); a.n_p = (int)P.p.size();
    a.scratch = scratch; a.scratch_bytes = scratch_bytes;
    return fn(&a, stream);
}

/* gdp_chunk's scratch at this case's M, from the row's own hook (0: the row asks for none). */
int64_t chunk_scratch_bytes(const Case& c, const Data& d, const RadKernelInfo* k) {
    if (!k->scratch) return 0;
    Params P;
    P.i("M", d.T); P.i("heads", c.H); P.i("head_k", K); P.i("head_v", c.V); P.i("householder", c.n);
    P.i("chunk", c.chunk_param); P.s("dtype", "bf16");
    RadArgs a{};
    a.p = P.p.data(); a.n_p = (int)P.p.size();
    return k->scratch(&a);
}

/* A device scratch buffer, poisoned so a read of anything the preamble did not write shows. */
struct Scratch {
    void* p = nullptr;
    int64_t bytes = 0;
    explicit Scratch(int64_t b) : bytes(b) {
        if (b > 0) {
            hipcheck(hipMalloc(&p, (size_t)b), "scratch");
            hipcheck(hipMemset(p, 0xff, (size_t)b), "scratch poison");
        }
    }
    ~Scratch() { if (p) (void)hipFree(p); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
};

/* gdp_update in prefill mode: the same operands, mode "prefill". */
int launch_gdp_prefill(const Case& c, const Data& d, const Bufs& b, Fn fn, const char* form = nullptr) {
    const int H = c.H, V = c.V, n = c.n, T = d.T;
    const uint16_t* base = (const uint16_t*)b.qkv;
    const uint16_t* abb = (const uint16_t*)b.ab;
    RadTensor t[13] = {
        tensor(base, RAD_BF16, { T, H, K }, { d.cw, K, 1 }),
        tensor(base + H * K, RAD_BF16, { T, H, n, K }, { d.cw, n * K, K, 1 }),
        tensor(base + H * K + H * n * K, RAD_BF16, { T, H, n, V }, { d.cw, n * V, V, 1 }),
        tensor(abb, RAD_BF16, { T, H }, { d.abw, 1 }),
        tensor(abb + H, RAD_BF16, { T, H, n }, { d.abw, n, 1 }),
        tensor(b.alog, RAD_F32, { H }), tensor(b.dtb, RAD_F32, { H }),
        tensor(b.state, RAD_F32, { d.slots, H, V, K }),
        tensor(b.idx, RAD_I32, { d.N, c.width }), tensor(b.cu, RAD_I32, { d.N + 1 }),
        RadTensor{}, tensor(b.init, RAD_I32, { d.N }), tensor(b.o, RAD_BF16, { T, H, V }) };
    Params P;
    P.i("M", T); P.i("heads", H); P.i("head_k", K); P.i("head_v", V); P.i("householder", n);
    P.f("scale", 1.0 / std::sqrt((double)K)); P.f("l2_eps", 1e-6);
    P.s("mode", "prefill"); P.s("dtype", "bf16");
    if (form) P.s("state_form", form);
    RadArgs a{};
    a.t = t; a.n_t = 13; a.p = P.p.data(); a.n_p = (int)P.p.size();
    return fn(&a, nullptr);
}

int g_fail = 0;

struct DevData {
    Device<uint16_t> qkv, ab, o;
    Device<float> alog, dtb, state;
    Device<int32_t> idx, cu, acc, init;
    explicit DevData(const Data& d)
        : qkv(d.qkv), ab(d.ab), o(d.o), alog(d.alog), dtb(d.dtb), state(d.state), idx(d.idx),
          cu(d.cu), acc(d.acc), init(d.init) {}
    Bufs bufs() const {
        return { qkv.p, ab.p, alog.p, dtb.p, idx.p, cu.p, acc.p, init.p, state.p, o.p };
    }
};

/* Bounds: libref is f32 throughout and so are these kernels' state products, so the gap is
 * summation order plus bf16 output rounding. The kbench tolerance of the gdn rows is 2e-2; these
 * hold the device ten to a hundred times tighter. */
constexpr double kOutTol = 2e-3, kStateTol = 2e-4;

void check_case(const Case& c, const KernelPlugin& r4d, const KernelPlugin& ref, bool prefill_mode) {
    const Data d = make(c);
    const char* ref_name = c.chunk ? "ref_gdp_chunk" : "ref_gdp_update";
    const char* dev_name = c.chunk ? "gdp_chunk_k128_c64_bf16" : "gdp_update_k128_bf16";
    const RadKernelInfo* rk = ref.row(ref_name);
    const RadKernelInfo* dk = r4d.row(dev_name);
    if (!rk || !dk) { std::printf("  missing row %s or %s\n", ref_name, dev_name); ++g_fail; return; }
    std::vector<uint16_t> ro = d.o;
    std::vector<float> rs = d.state;
    Bufs hb{ d.qkv.data(), d.ab.data(), d.alog.data(), d.dtb.data(), d.idx.data(), d.cu.data(),
             d.acc.data(), d.init.data(), rs.data(), ro.data() };
    const int rrc = prefill_mode ? launch_gdp_prefill(c, d, hb, rk->launch) : launch_gdp(c, d, hb, rk->launch);
    /* gdp_chunk twice: the fused kernel (no scratch) and the split prep + scan (the row's
     * scratch); gdp_update once. */
    const int forms = c.chunk ? 2 : 1;
    for (int f = 0; f < forms; ++f) {
        DevData dd(d);
        Scratch scr(c.chunk && f == 1 ? chunk_scratch_bytes(c, d, dk) : 0);
        if (c.chunk && f == 1 && !scr.p) {
            std::printf("  %-70s the row asks for no scratch  FAIL\n", c.name);
            ++g_fail;
            continue;
        }
        const int drc = prefill_mode ? launch_gdp_prefill(c, d, dd.bufs(), dk->launch)
                                     : launch_gdp(c, d, dd.bufs(), dk->launch, nullptr, scr.p, scr.bytes);
        hipcheck(hipDeviceSynchronize(), "sync");
        const std::string name = std::string(c.name) + (!c.chunk ? "" : f ? " [split]" : " [fused]");
        if (rrc != RAD_OK || drc != RAD_OK) {
            std::printf("  %-70s ref rc %d, card rc %d  FAIL\n", name.c_str(), rrc, drc);
            ++g_fail;
            continue;
        }
        double onorm = 0, sma = 0;
        const double eo = rel_l2_bf(ro, dd.o.get(), &onorm);
        const double es = rel_l2_f(rs, dd.state.get(), &sma);
        /* Untouched slots and a dead sequence's rows must match exactly; rel_l2 covers both, and a
         * zero reference must still be a real answer. */
        const bool ok = eo < kOutTol && es < kStateTol && onorm > 0 && std::isfinite(sma);
        std::printf("  %-70s o rel_l2 %.2e  state rel_l2 %.2e (max abs %.1e)  %s\n", name.c_str(), eo, es,
                    sma, ok ? "PASS" : "FAIL");
        if (!ok) ++g_fail;
    }
}

/* The chunk must agree with the sequential recurrence on the same inputs (gdp_update prefill). */
void check_chunk_vs_update(const Case& c, const KernelPlugin& r4d) {
    const Data d = make(c);
    const RadKernelInfo* ck = r4d.row("gdp_chunk_k128_c64_bf16");
    const RadKernelInfo* uk = r4d.row("gdp_update_k128_bf16");
    DevData a(d), b(d);
    Case cc = c; cc.chunk = true;
    Scratch scr(chunk_scratch_bytes(cc, d, ck));
    const int r1 = launch_gdp(cc, d, a.bufs(), ck->launch, nullptr, scr.p, scr.bytes);
    const int r2 = launch_gdp_prefill(c, d, b.bufs(), uk->launch);
    hipcheck(hipDeviceSynchronize(), "sync");
    double sma = 0;
    const double eo = rel_l2_bf(b.o.get(), a.o.get(), nullptr);
    const double es = rel_l2_f(b.state.get(), a.state.get(), &sma);
    const bool ok = r1 == RAD_OK && r2 == RAD_OK && eo < kOutTol && es < kStateTol;
    std::printf("  %-70s o rel_l2 %.2e  state rel_l2 %.2e  %s\n",
                (std::string(c.name) + ": chunk [split] vs update prefill").c_str(), eo, es, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}


/* ================================================================== the anchor state form
 *
 * A speculating deployment keeps one committed state a sequence (state_idx column 0) and a
 * scratch slot of replay records (column width / 2 = 3 of six), abi/rad_gdp_anchor.h. A chain of
 * verify steps, each a window of fresh rows and the previous window's num_accepted, runs three
 * ways on the same inputs:
 *
 *   anchor, libr4d     the row under test
 *   anchor, libref     the oracle's arithmetic: o and every slot (the committed state and the
 *                      records) within the device bounds above
 *   one token a launch libr4d's gdp_update at M = 1 from the committed state, a row at a time,
 *                      the accepted row's state becoming the next committed one: the plain decode
 *                      a speculating serve must reproduce. The anchor row's o and its published
 *                      state must equal it TO THE BIT: a replayed record is the same arithmetic
 *                      as the step that wrote it.
 */
struct AnchorSeq {
    std::vector<float> committed;   /* the plain decode's state, H * V * K */
    std::vector<std::vector<float>> cand;   /* its state after each row of the last window */
    bool cold = false, dead = false;
};

void check_anchor_chain(const KernelPlugin& r4d, const KernelPlugin& ref, const char* name, int H,
                        int V, int n, const std::vector<std::vector<int>>& windows,
                        const std::vector<std::vector<int>>& accepted, std::vector<int> cold = {},
                        int dead = -1) {
    const RadKernelInfo* rk = ref.row("ref_gdp_update");
    const RadKernelInfo* dk = r4d.row("gdp_update_k128_bf16");
    if (!rk || !dk) { std::printf("  missing gdp_update rows\n"); ++g_fail; return; }
    const int N = (int)windows[0].size(), W = 6;
    const int64_t blk = (int64_t)H * V * K;
    /* Two slots a sequence (anchor, scratch), shuffled, and two the batch never names. */
    const int slots = 2 * N + 2;
    std::vector<int32_t> perm(slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> idx((size_t)N * W);
    for (int s = 0; s < N; ++s)
        for (int j = 0; j < W; ++j) idx[(size_t)s * W + j] = s == dead ? -1 : perm[2 * s + (j >= W / 2)];
    std::vector<float> st0((size_t)slots * blk);
    for (auto& x : st0) x = 0.3f * nrm();
    /* Every scratch block starts as a prefill leaves it: count 0, garbage records behind it. */
    const int groups = (int)rad_gdp_anchor_groups(V);
    for (int s = 0; s < N; ++s)
        if (s != dead)
            for (int h = 0; h < H; ++h)
                for (int gi = 0; gi < groups; ++gi) st0[(size_t)idx[(size_t)s * W + 3] * blk + (size_t)h * V * K + gi] = 0.f;
    std::vector<AnchorSeq> seq(N);
    for (int s = 0; s < N; ++s) {
        seq[s].dead = s == dead;
        seq[s].cold = std::find(cold.begin(), cold.end(), s) != cold.end();
        if (seq[s].dead) continue;
        const float* a0 = st0.data() + (size_t)idx[(size_t)s * W] * blk;
        seq[s].committed.assign(a0, a0 + blk);
        if (seq[s].cold) std::fill(seq[s].committed.begin(), seq[s].committed.end(), 0.f);
    }
    std::vector<float> rs = st0;                   /* libref's cache */
    Device<float> dst(st0);                        /* libr4d's */
    const RadKernelInfo* one = dk;
    double worst_o = 0, worst_s = 0;
    long exact_o = 0, exact_s = 0, total_o = 0;
    bool ok = true;
    for (size_t k = 0; k < windows.size(); ++k) {
        Case c{ name, false, windows[k] };
        c.H = H; c.V = V; c.n = n; c.width = W; c.form = "anchor";
        c.accepted = accepted[k];
        c.init.assign(N, 1);
        if (k == 0)
            for (int s = 0; s < N; ++s) c.init[s] = seq[s].cold ? 0 : 1;
        Data d = make(c);
        d.slots = slots;
        d.idx = idx;
        /* The plain decode's committed state for this step: the previous window's accepted row. */
        for (int s = 0; s < N; ++s)
            if (!seq[s].dead && k > 0) seq[s].committed = seq[s].cand[(size_t)c.accepted[s] - 1];
        /* libref, then libr4d, on the same operands and their own caches. */
        std::vector<uint16_t> ro = d.o;
        Bufs hb{ d.qkv.data(), d.ab.data(), d.alog.data(), d.dtb.data(), d.idx.data(), d.cu.data(),
                 d.acc.data(), d.init.data(), rs.data(), ro.data() };
        const int rrc = launch_gdp(c, d, hb, rk->launch);
        Device<uint16_t> dq(d.qkv), dab(d.ab), dout(d.o);
        Device<float> dal(d.alog), ddt(d.dtb);
        Device<int32_t> di(d.idx), dcu(d.cu), dacc(d.acc), dini(d.init);
        Bufs db{ dq.p, dab.p, dal.p, ddt.p, di.p, dcu.p, dacc.p, dini.p, dst.p, dout.p };
        const int drc = launch_gdp(c, d, db, dk->launch);
        hipcheck(hipDeviceSynchronize(), "sync");
        if (rrc != RAD_OK || drc != RAD_OK) {
            std::printf("  %-70s step %zu: ref rc %d, card rc %d  FAIL\n", name, k, rrc, drc);
            ++g_fail;
            return;
        }
        const std::vector<uint16_t> go = dout.get();
        const std::vector<float> gs = dst.get();
        worst_o = std::max(worst_o, rel_l2_bf(ro, go, nullptr));
        worst_s = std::max(worst_s, rel_l2_f(rs, gs, nullptr));
        /* The plain decode, a row a launch, from each sequence's committed state. */
        for (int s = 0; s < N; ++s) {
            const int b0 = d.cu[s], e0 = d.cu[s + 1];
            if (seq[s].dead) {
                for (int t = b0; t < e0; ++t)
                    for (int x = 0; x < H * V; ++x)
                        if (go[(size_t)t * H * V + x] != 0) ok = false;
                continue;
            }
            /* The published anchor is the committed state, to the bit. */
            const float* pub = gs.data() + (size_t)idx[(size_t)s * W] * blk;
            for (int64_t i = 0; i < blk; ++i) {
                ++exact_s;
                if (std::memcmp(&pub[i], &seq[s].committed[(size_t)i], 4)) { ok = false; --exact_s; }
            }
            std::vector<float> cur = seq[s].committed;
            seq[s].cand.clear();
            for (int t = b0; t < e0; ++t) {
                Case oc{ "one", false, { 1 } };
                oc.H = H; oc.V = V; oc.n = n; oc.width = 1;
                Data od;
                od.T = 1; od.N = 1; od.cw = d.cw; od.abw = d.abw; od.slots = 1;
                od.qkv.assign(d.qkv.begin() + (size_t)t * d.cw, d.qkv.begin() + (size_t)(t + 1) * d.cw);
                od.ab.assign(d.ab.begin() + (size_t)t * d.abw, d.ab.begin() + (size_t)(t + 1) * d.abw);
                od.alog = d.alog; od.dtb = d.dtb; od.state = cur;
                od.idx = { 0 }; od.cu = { 0, 1 }; od.acc = { 1 }; od.init = { 1 };
                od.o.assign((size_t)H * V, 0);
                DevData dd(od);
                if (launch_gdp(oc, od, dd.bufs(), one->launch) != RAD_OK) ok = false;
                hipcheck(hipDeviceSynchronize(), "sync");
                cur = dd.state.get();
                seq[s].cand.push_back(cur);
                const std::vector<uint16_t> oo = dd.o.get();
                for (int x = 0; x < H * V; ++x) {
                    ++total_o;
                    if (oo[(size_t)x] == go[(size_t)t * H * V + x]) ++exact_o;
                }
            }
        }
    }
    const bool pass = ok && exact_o == total_o && worst_o < kOutTol && worst_s < kStateTol;
    std::printf("  %-70s o vs one-token decode %ld/%ld exact, anchor bit-exact %s; vs ref o %.2e "
                "state %.2e  %s\n", name, exact_o, total_o, ok ? "yes" : "NO", worst_o, worst_s,
                pass ? "PASS" : "FAIL");
    if (!pass) ++g_fail;
}

/* A prefill under the anchor form commits column 0 and clears the scratch slot's count, so the
 * verify after it replays nothing whatever its num_accepted: gdp_chunk's and gdp_update's prefill
 * mode, each followed by a verify with num_accepted 3 over a scratch block that held 4 records. */
void check_anchor_prefill(const KernelPlugin& r4d, const KernelPlugin& ref) {
    for (int via_chunk = 1; via_chunk >= 0; --via_chunk) {
        const int H = 12, V = 64, n = 3, W = 6;
        Case c{ via_chunk ? "anchor: gdp_chunk prefill clears the count, then a verify"
                          : "anchor: gdp_update prefill mode clears the count, then a verify",
                (bool)via_chunk, { 70, 33 } };
        c.H = H; c.V = V; c.n = n; c.width = W; c.form = "anchor";
        c.edges = true;
        Data d = make(c);
        /* Sequence s: anchor slot 2s, scratch 2s + 1, each scratch claiming 4 records. */
        d.slots = 4;
        d.idx = { 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3 };
        const int64_t blk = (int64_t)H * V * K;
        d.state.assign((size_t)d.slots * blk, 0.f);
        for (auto& x : d.state) x = 0.3f * nrm();
        for (int sc : { 1, 3 })
            for (int h = 0; h < H; ++h)
                for (int gi = 0; gi < 2; ++gi) d.state[(size_t)sc * blk + (size_t)h * V * K + gi] = 4.f;
        std::vector<float> rs = d.state;
        std::vector<uint16_t> ro = d.o;
        Bufs hb{ d.qkv.data(), d.ab.data(), d.alog.data(), d.dtb.data(), d.idx.data(), d.cu.data(),
                 d.acc.data(), d.init.data(), rs.data(), ro.data() };
        const RadKernelInfo* rk = ref.row(via_chunk ? "ref_gdp_chunk" : "ref_gdp_update");
        const RadKernelInfo* dk = r4d.row(via_chunk ? "gdp_chunk_k128_c64_bf16" : "gdp_update_k128_bf16");
        const int r1 = via_chunk ? launch_gdp(c, d, hb, rk->launch) : launch_gdp_prefill(c, d, hb, rk->launch, "anchor");
        DevData dd(d);
        Scratch scr(via_chunk ? chunk_scratch_bytes(c, d, dk) : 0);
        const int g1 = via_chunk ? launch_gdp(c, d, dd.bufs(), dk->launch, nullptr, scr.p, scr.bytes)
                                 : launch_gdp_prefill(c, d, dd.bufs(), dk->launch, "anchor");
        hipcheck(hipDeviceSynchronize(), "sync");
        std::vector<float> gs = dd.state.get();
        bool cleared = true;
        for (int sc : { 1, 3 })
            for (int h = 0; h < H; ++h)
                for (int gi = 0; gi < 2; ++gi)
                    cleared = cleared && rs[(size_t)sc * blk + (size_t)h * V * K + gi] == 0.f &&
                              gs[(size_t)sc * blk + (size_t)h * V * K + gi] == 0.f;
        const double ep = rel_l2_f(rs, gs, nullptr);
        /* The verify: one row a sequence, num_accepted 3, from the committed state alone. */
        Case v{ "verify", false, { 1, 1 } };
        v.H = H; v.V = V; v.n = n; v.width = W; v.form = "anchor"; v.accepted = { 3, 3 };
        Data vd = make(v);
        vd.slots = d.slots; vd.idx = d.idx; vd.state = gs;
        Device<float> vs(gs);
        DevData vdd(vd);
        const int g2 = launch_gdp(v, vd, vdd.bufs(), r4d.row("gdp_update_k128_bf16")->launch);
        hipcheck(hipDeviceSynchronize(), "sync");
        /* The plain decode from the committed state (column 0's slot) for each sequence. */
        const std::vector<uint16_t> vo = vdd.o.get();
        long same = 0;
        for (int s = 0; s < 2; ++s) {
            Case oc{ "one", false, { 1 } };
            oc.H = H; oc.V = V; oc.n = n; oc.width = 1;
            Data od;
            od.T = 1; od.N = 1; od.cw = vd.cw; od.abw = vd.abw; od.slots = 1;
            od.qkv.assign(vd.qkv.begin() + (size_t)s * vd.cw, vd.qkv.begin() + (size_t)(s + 1) * vd.cw);
            od.ab.assign(vd.ab.begin() + (size_t)s * vd.abw, vd.ab.begin() + (size_t)(s + 1) * vd.abw);
            od.alog = vd.alog; od.dtb = vd.dtb;
            od.state.assign(gs.begin() + (size_t)(2 * s) * blk, gs.begin() + (size_t)(2 * s + 1) * blk);
            od.idx = { 0 }; od.cu = { 0, 1 }; od.acc = { 1 }; od.init = { 1 };
            od.o.assign((size_t)H * V, 0);
            DevData odd(od);
            (void)launch_gdp(oc, od, odd.bufs(), r4d.row("gdp_update_k128_bf16")->launch);
            hipcheck(hipDeviceSynchronize(), "sync");
            const std::vector<uint16_t> oo = odd.o.get();
            for (int x = 0; x < H * V; ++x) same += oo[(size_t)x] == vo[(size_t)s * H * V + x];
        }
        const bool pass = r1 == RAD_OK && g1 == RAD_OK && g2 == RAD_OK && cleared && ep < kStateTol &&
                          same == 2L * H * V;
        std::printf("  %-70s count cleared %s, state vs ref %.2e, next verify = plain decode %ld/%d  %s\n",
                    c.name, cleared ? "yes" : "NO", ep, same, 2 * H * V, pass ? "PASS" : "FAIL");
        if (!pass) ++g_fail;
    }
}

/* ================================================================== the rest of the mixer */

/* ple_conv over the block's [q|k|v] slice of the gdp_in row, prefill (has_init) and a decode step
 * (num_accepted), against libref; then act_mul, the per-head rmsnorm and mul_weight. */
void check_mixer_ops(const KernelPlugin& r4d, const KernelPlugin& ref, int H) {
    const int n = 3, V = 64;
    const int conv = H * K + H * n * K + H * n * V, zd = H * V, inw = conv + zd;
    struct Shape { const char* name; std::vector<int> len; bool decode; };
    const Shape shapes[] = { { "prefill 2 sequences (300, 212 rows)", { 300, 212 }, false },
                             { "decode 4 sequences, one row each", { 1, 1, 1, 1 }, true } };
    for (const Shape& sh : shapes) {
        const int N = (int)sh.len.size();
        std::vector<int32_t> cu(N + 1, 0);
        for (int s = 0; s < N; ++s) cu[s + 1] = cu[s] + sh.len[s];
        const int T = cu[N];
        std::vector<uint16_t> in((size_t)T * inw), w((size_t)conv * 4), core((size_t)T * zd);
        for (auto& x : in) x = bf(nrm());
        for (auto& x : w) x = bf(0.5f * nrm());
        for (auto& x : core) x = bf(nrm());
        const int slots = N + 3, SL = 3;
        std::vector<uint16_t> cst((size_t)slots * conv * SL);
        for (auto& x : cst) x = bf(nrm());
        std::vector<int32_t> cidx(N), hinit(N), nacc(N, 1);
        for (int s = 0; s < N; ++s) { cidx[s] = slots - 1 - s; hinit[s] = s % 2; }
        std::vector<float> gain(zd);
        for (auto& x : gain) x = uni(0.5f, 1.5f);

        auto run_conv = [&](Fn fn, void* x, void* wv, void* st, void* c, void* ci, void* hi,
                            void* na, void* y) {
            RadTensor t[9] = {
                tensor(x, RAD_BF16, { T, conv }, { inw, 1 }), tensor(wv, RAD_BF16, { conv, 4 }),
                tensor(st, RAD_BF16, { slots, conv, SL }), tensor(c, RAD_I32, { N + 1 }), RadTensor{},
                tensor(ci, RAD_I32, { N }), sh.decode ? RadTensor{} : tensor(hi, RAD_I32, { N }),
                sh.decode ? tensor(na, RAD_I32, { N }) : RadTensor{}, tensor(y, RAD_BF16, { T, conv }) };
            Params P;
            P.i("M", T); P.i("n", conv); P.i("width", 4); P.i("dilation", 1); P.s("dtype", "bf16");
            RadArgs a{};
            a.t = t; a.n_t = 9; a.p = P.p.data(); a.n_p = (int)P.p.size();
            return fn(&a, nullptr);
        };
        /* conv */
        {
            std::vector<uint16_t> ry((size_t)T * conv, 0), rst = cst;
            const RadKernelInfo* rk = ref.row("ref_ple_conv");
            const RadKernelInfo* gk = r4d.row("ple_conv_bf16");
            const int rrc = run_conv(rk->launch, in.data(), w.data(), rst.data(), cu.data(),
                                     cidx.data(), hinit.data(), nacc.data(), ry.data());
            Device<uint16_t> din(in), dw(w), dst(cst), dy(std::vector<uint16_t>((size_t)T * conv, 0));
            Device<int32_t> dcu(cu), dci(cidx), dhi(hinit), dna(nacc);
            const int grc = run_conv(gk->launch, din.p, dw.p, dst.p, dcu.p, dci.p, dhi.p, dna.p, dy.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            double nn = 0;
            const double ey = rel_l2_bf(ry, dy.get(), &nn), es = rel_l2_bf(rst, dst.get(), nullptr);
            const bool ok = rrc == RAD_OK && grc == RAD_OK && ey < 4e-3 && es == 0.0 && nn > 0;
            std::printf("  ple_conv_bf16 (libgeneric), n %d, %-36s y %.2e  window %.1e  %s\n", conv,
                        sh.name, ey, es, ok ? "PASS" : "FAIL");
            if (!ok) ++g_fail;
        }
        /* act_mul(silu(z), o) with z the gate slice of the gdp_in row */
        std::vector<uint16_t> ry((size_t)T * zd, 0);
        {
            auto run = [&](Fn fn, void* z, void* o, void* y) {
                RadTensor t[3] = { tensor(z, RAD_BF16, { T, zd }, { inw, 1 }),
                                   tensor(o, RAD_BF16, { T, zd }), tensor(y, RAD_BF16, { T, zd }) };
                Params P;
                P.i("M", T); P.i("n", zd); P.s("act", "silu"); P.s("dtype", "bf16");
                RadArgs a{};
                a.t = t; a.n_t = 3; a.p = P.p.data(); a.n_p = (int)P.p.size();
                return fn(&a, nullptr);
            };
            const int rrc = run(ref.row("ref_act_mul")->launch, in.data() + conv, core.data(), ry.data());
            Device<uint16_t> din(in), dc(core), dy(std::vector<uint16_t>((size_t)T * zd, 0));
            const int grc = run(r4d.row("act_mul_bf16")->launch, din.p + conv, dc.p, dy.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            const double e = rel_l2_bf(ry, dy.get(), nullptr);
            const bool ok = rrc == RAD_OK && grc == RAD_OK && e < 4e-3;
            std::printf("  act_mul_bf16 (libgeneric), silu gate, n %d, %-36s %.2e  %s\n", zd, sh.name, e,
                        ok ? "PASS" : "FAIL");
            if (!ok) ++g_fail;
        }
        /* rmsnorm with no gain over rows of head_v (M = T * H), in place, then mul_weight */
        {
            auto run_norm = [&](Fn fn, void* x) {
                RadTensor t[3] = { tensor(x, RAD_BF16, { (int64_t)T * H, V }), RadTensor{},
                                   tensor(x, RAD_BF16, { (int64_t)T * H, V }) };
                Params P;
                P.i("M", (int64_t)T * H); P.i("n", V); P.f("eps", 1e-5); P.s("dtype", "bf16");
                RadArgs a{};
                a.t = t; a.n_t = 3; a.p = P.p.data(); a.n_p = (int)P.p.size();
                return fn(&a, nullptr);
            };
            auto run_gain = [&](Fn fn, void* x, void* gw) {
                RadTensor t[3] = { tensor(x, RAD_BF16, { T, zd }), tensor(gw, RAD_F32, { zd }),
                                   tensor(x, RAD_BF16, { T, zd }) };
                Params P;
                P.i("M", T); P.i("n", zd); P.s("dtype", "bf16");
                RadArgs a{};
                a.t = t; a.n_t = 3; a.p = P.p.data(); a.n_p = (int)P.p.size();
                return fn(&a, nullptr);
            };
            std::vector<uint16_t> rx = ry;
            const int r1 = run_norm(ref.row("ref_rmsnorm")->launch, rx.data());
            std::vector<uint16_t> rn = rx;
            const int r2 = run_gain(ref.row("ref_mul_weight")->launch, rx.data(), gain.data());
            Device<uint16_t> dx(ry);
            Device<float> dg(gain);
            const int g1 = run_norm(r4d.row("rmsnorm_bf16")->launch, dx.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            const std::vector<uint16_t> dn = dx.get();
            const int g2 = run_gain(r4d.row("mul_weight_bf16")->launch, dx.p, dg.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            const double en = rel_l2_bf(rn, dn, nullptr), eg = rel_l2_bf(rx, dx.get(), nullptr);
            const bool ok = r1 == RAD_OK && r2 == RAD_OK && g1 == RAD_OK && g2 == RAD_OK && en < 4e-3 &&
                            eg < 6e-3;
            std::printf("  rmsnorm_bf16 gainless (n %d) + mul_weight_bf16 f32 gain, %-26s %.2e / %.2e  %s\n",
                        V, sh.name, en, eg, ok ? "PASS" : "FAIL");
            if (!ok) ++g_fail;
        }
    }
}

/* ================================================================== timing */

float time_ms(const std::function<void()>& f, int iters) {
    hipEvent_t a, b;
    hipcheck(hipEventCreate(&a)); hipcheck(hipEventCreate(&b));
    f();
    hipcheck(hipDeviceSynchronize(), "warm");
    hipcheck(hipEventRecord(a, nullptr));
    for (int i = 0; i < iters; ++i) f();
    hipcheck(hipEventRecord(b, nullptr));
    hipcheck(hipEventSynchronize(b));
    float ms = 0;
    hipcheck(hipEventElapsedTime(&ms, a, b));
    (void)hipEventDestroy(a); (void)hipEventDestroy(b);
    return ms / iters;
}

void perf(const KernelPlugin& r4d) {
    std::printf("\ntiming (us a launch, mean of 20 after one warm-up):\n");
    const RadKernelInfo* ck = r4d.row("gdp_chunk_k128_c64_bf16");
    const RadKernelInfo* uk = r4d.row("gdp_update_k128_bf16");
    for (int H : { 24, 12, 40 }) {
        for (int M : { 512, 2048 }) {
            Case c{ "perf", true, { M } };
            c.H = H;
            c.edges = false;
            const Data d = make(c);
            DevData dd(d);
            Scratch scr(chunk_scratch_bytes(c, d, ck));
            const float uf = 1e3f * time_ms([&] { (void)launch_gdp(c, d, dd.bufs(), ck->launch); }, 20);
            const float us = 1e3f * time_ms([&] {
                (void)launch_gdp(c, d, dd.bufs(), ck->launch, nullptr, scr.p, scr.bytes); }, 20);
            std::printf("  gdp_chunk   heads %2d  prefill M=%4d (one sequence)  fused %9.1f us  split %9.1f us"
                        "  (%.2f us a token, scratch %.1f MB)\n", H, M, uf, us, us / M, scr.bytes / 1e6);
        }
        for (int N : { 1, 8, 32 }) {
            Case c{ "perf", false, std::vector<int>(N, 1) };
            c.H = H;
            c.edges = false;
            const Data d = make(c);
            DevData dd(d);
            const float us = 1e3f * time_ms([&] { (void)launch_gdp(c, d, dd.bufs(), uk->launch); }, 20);
            std::printf("  gdp_update  heads %2d  decode M=1 x %2d sequences (verify)   %9.1f us\n", H, N, us);
        }
    }
    /* libr4d's gated delta net chunk scan over the same expanded-step count (3 x M steps), for
     * scale: its value head is 128 wide where GDP's is 64, and it takes A from gdn_kkt_solve. */
    const RadKernelInfo* gk = r4d.row("gdn_chunk_scan_k128_v128_c64_bf16");
    if (gk) {
        for (int M : { 512, 2048 }) {
            const int T = 3 * M, H = 24;
            std::vector<uint16_t> q((size_t)T * H * K), A((size_t)T * H * 64, bf(0.01f)), vv((size_t)T * H * 128);
            for (auto& x : q) x = bf(0.1f * nrm());
            for (auto& x : vv) x = bf(nrm());
            std::vector<float> g((size_t)T * H, -0.01f), be((size_t)T * H, 0.5f), st((size_t)H * 128 * K, 0.f);
            std::vector<int32_t> cu = { 0, T }, sidx = { 0 };
            Device<uint16_t> dq(q), dA(A), dv(vv), dout(std::vector<uint16_t>((size_t)T * H * 128));
            Device<float> dg(g), db(be), dst(st);
            Device<int32_t> dcu(cu), dsi(sidx);
            RadTensor t[11] = {
                tensor(dq.p, RAD_BF16, { T, H, K }), tensor(dq.p, RAD_BF16, { T, H, K }),
                tensor(dv.p, RAD_BF16, { T, H, 128 }), tensor(dA.p, RAD_BF16, { T, H, 64 }),
                tensor(dg.p, RAD_F32, { T, H }), tensor(db.p, RAD_F32, { T, H }),
                tensor(dst.p, RAD_F32, { 1, H, 128, K }), tensor(dcu.p, RAD_I32, { 2 }),
                tensor(dout.p, RAD_BF16, { T, H, 128 }), tensor(dst.p, RAD_F32, { 1, H, 128, K }),
                tensor(dsi.p, RAD_I32, { 1, 1 }) };
            Params P;
            P.i("M", T); P.i("head_k", K); P.i("head_v", 128); P.i("chunk", 64); P.f("scale", 0.088);
            RadArgs a{};
            a.t = t; a.n_t = 11; a.p = P.p.data(); a.n_p = (int)P.p.size();
            const float us = 1e3f * time_ms([&] { (void)gk->launch(&a, nullptr); }, 20);
            std::printf("  gdn_chunk_scan (reference) heads 24, V 128, %5d steps (= 3 x %4d)  %9.1f us\n",
                        T, M, us);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s libr4d.so libref.so [--perf]\n", argv[0]);
        return 2;
    }
    const bool want_perf = argc > 3 && !std::strcmp(argv[3], "--perf");
    if (int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin r4d, ref;
    if (!rad_devtest::open_r4d_and_ref(r4d, ref, argv[1], argv[2])) return 1;

    std::printf("gdp_chunk / gdp_update against libref (o: bf16 output, state: f32 slots):\n");
    std::vector<Case> cases;
    /* prefill (gdp_chunk) */
    cases.push_back({ "chunk: one sequence of 512 tokens, 24 heads", true, { 512 } });
    cases.push_back({ "chunk: one sequence of 2048 tokens, 24 heads", true, { 2048 } });
    {
        Case c{ "chunk: ragged 1, 21, 22, 300, 7 tokens; cold, dead and warm", true, { 1, 21, 22, 300, 7 } };
        c.init = { 1, 0, 1, 1, 0 };
        c.dead = 3;
        cases.push_back(c);
    }
    { Case c{ "chunk: 12 heads (TP2), 3 sequences of 100, 64 and 333", true, { 100, 64, 333 } }; c.H = 12; cases.push_back(c); }
    { Case c{ "chunk: 40 heads (Flash), 200 tokens", true, { 200 } }; c.H = 40; cases.push_back(c); }
    { Case c{ "chunk: householder 2, head_v 32, 4 heads, 257 tokens", true, { 257 } }; c.H = 4; c.V = 32; c.n = 2; cases.push_back(c); }
    { Case c{ "chunk: householder 4, head_v 128, 3 heads, 130 tokens", true, { 130 } }; c.H = 3; c.V = 128; c.n = 4; cases.push_back(c); }
    { Case c{ "chunk: `chunk` 16 requested (blocks of 64 served), 150 tokens", true, { 150 } }; c.chunk_param = 16; cases.push_back(c); }
    { Case c{ "chunk: no edge inputs, 24 heads, 1000 tokens", true, { 1000 } }; c.edges = false; cases.push_back(c); }
    /* decode and verify (gdp_update) */
    cases.push_back({ "update: decode, 1 sequence, 24 heads", false, { 1 } });
    { Case c{ "update: decode, 32 sequences, 24 heads, one cold, one dead", false, std::vector<int>(32, 1) };
      c.init = std::vector<int>(32, 1); c.init[5] = 0; c.dead = 9; cases.push_back(c); }
    { Case c{ "update: verify 4 candidates, num_accepted 1..4, 12 heads", false, { 4, 3, 4, 2 } };
      c.H = 12; c.width = 4; c.accepted = { 1, 2, 4, 3 }; cases.push_back(c); }
    { Case c{ "update: 40 heads (Flash), decode 8 sequences", false, std::vector<int>(8, 1) }; c.H = 40; cases.push_back(c); }
    { Case c{ "update: householder 1, head_v 128, 2 heads", false, { 1, 1 } }; c.H = 2; c.V = 128; c.n = 1; cases.push_back(c); }
    for (const Case& c : cases) check_case(c, r4d, ref, false);
    /* gdp_update's prefill mode: a sequential run of tokens, column 0 read and written once. */
    { Case c{ "update: prefill mode, 2 sequences of 37 and 90 tokens", false, { 37, 90 } };
      check_case(c, r4d, ref, true); }
    { Case c{ "chunk vs update, 24 heads, 700 tokens", false, { 700 } }; check_chunk_vs_update(c, r4d); }

    std::printf("\ngdp_update state_form anchor (verify chains; libr4d vs libref, and vs a one-token decode):\n");
    /* One sequence, depth-3 windows (4 rows), every num_accepted 1..4, runs of rejections and of
     * full acceptances. */
    check_anchor_chain(r4d, ref, "anchor: 1 seq, 4-row windows, accepted 1,2,3,4,4,1,1,3", 24, 64, 3,
                       { { 4 }, { 4 }, { 4 }, { 4 }, { 4 }, { 4 }, { 4 }, { 4 } },
                       { { 1 }, { 1 }, { 2 }, { 3 }, { 4 }, { 4 }, { 1 }, { 1 } });
    /* Ragged: every sequence its own window and acceptance a step; a cold start and a dead one. */
    check_anchor_chain(r4d, ref, "anchor: 5 ragged seqs (TP2 heads), cold + dead, 6 steps", 12, 64, 3,
                       { { 4, 1, 3, 2, 4 }, { 2, 4, 1, 4, 3 }, { 4, 2, 4, 1, 1 }, { 1, 1, 2, 4, 4 },
                         { 3, 4, 4, 2, 1 }, { 4, 3, 1, 1, 2 } },
                       { { 1, 1, 1, 1, 1 }, { 4, 1, 3, 2, 4 }, { 1, 4, 1, 3, 2 }, { 3, 2, 4, 1, 1 },
                         { 1, 1, 2, 4, 3 }, { 3, 4, 1, 2, 1 } },
                       { 1 }, 3);
    /* TP4's six heads; the widest window the layout holds (8 rows at householder 3). */
    check_anchor_chain(r4d, ref, "anchor: TP4 6 heads, windows up to 8 rows (tmax)", 6, 64, 3,
                       { { 8, 5 }, { 8, 8 }, { 2, 8 }, { 8, 1 } },
                       { { 1, 1 }, { 8, 2 }, { 5, 8 }, { 2, 1 } });
    /* Other geometries the row serves: householder 2 at head_v 32 (one group), 4 at head_v 128. */
    check_anchor_chain(r4d, ref, "anchor: householder 2, head_v 32, 4 heads", 4, 32, 2,
                       { { 4, 3 }, { 4, 4 }, { 4, 2 } }, { { 1, 1 }, { 2, 3 }, { 4, 1 } });
    check_anchor_chain(r4d, ref, "anchor: householder 4, head_v 128, 3 heads", 3, 128, 4,
                       { { 4 }, { 4 }, { 4 }, { 4 } }, { { 1 }, { 3 }, { 1 }, { 4 } });
    check_anchor_prefill(r4d, ref);

    std::printf("\nthe rest of the mixer (libgeneric rows the selector reaches on gfx1201) against libref:\n");
    check_mixer_ops(r4d, ref, 24);

    if (want_perf) perf(r4d);
    std::printf("\ngdp device test: %d failure(s)\n", g_fail);
    return g_fail ? 1 : 0;
}
