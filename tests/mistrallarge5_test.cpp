/* mistrallarge5_test.cpp -- Mistral Large 5 (NemoChonk-Nano) plugin declared and stepped against the
 * recording builder of arch_fakes.h.
 *
 * The metadata is the release's params.json as a synthetic config.json would carry it (the keys
 * flattened by dotted path, booleans 1/0), cut to nine sublayers that hold every block kind:
 * `M-M*EMEM-` is GDP + dense FFN, GDP alone, SDSA + shortcut MoE, GDP + shortcut MoE, GDP + dense.
 * The GDP, SDSA and MoE blocks are the real ones (rad_block_gdp.h, rad_block_sdsa.h,
 * rad_block_latent_moe.h); this file checks the schedule, the wide residual's reads and writes,
 * the dense FFN, the embedding and head, the checkpoint name map and the refusals. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include <set>

/* ==================================================================== the plugin under test */
#include "../arch/mistrallarge5/mistrallarge5.cpp"

namespace {

const char* const kRelease72 =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

const char* const k_chonk[][2] = {
    { "hybrid_layer_pattern", "M-M*EMEM-" },
    { "layer_naming_convention", "megatron" },
    { "tied_embeddings", "0" },
    { "nope", "nope" },
    { "ffn_type", "squared_relu" },
    { "squared_relu_tanh_clamp_scale", "16" },
    { "unemb_logits_in_fp32", "1" },
    { "ssmax_scaling", "0" },
    { "lerope", "0" },
    { "dsa.topk", "2048" },
    { "dsa.n_heads", "4" },
    { "dsa.head_dim", "128" },
    { "dsa.rope_head_dim", "0" },
    { "dsa.match_nope", "1" },
    { "dsa.ssmax_scaling", "0" },
    { "dsa.norm_eps", "9.9999999999999995e-07" },
    { "dsa.sharing", "off off off full off off off off off" },
    { "dsa.fp8_indexer", "1" },
    { "dsa.fp8_kv_cache", "1" },
    { "moe.expert_parallel", "1" },
    { "moe.route_every_n", "1" },
    { "moe.first_k_dense_replace", "0" },
    { "moe.num_experts", "512" },
    { "moe.num_experts_per_tok", "10" },
    { "moe.num_expert_groups", "1" },
    { "moe.num_expert_groups_per_tok", "1" },
    { "moe.routed_scale", "3.1600000000000001" },
    { "moe.expert_hidden_dim", "4096" },
    { "moe.num_shared_experts", "1" },
    { "moe.expert_latent_dim", "768" },
    { "moe.expert_latent_rms_norm", "1" },
    { "moe.shortcut_moe_pos1", "1" },
    { "moe.experts_fake_quant", "mxfp4" },
    { "moe.renorm_strategy", "NORMALIZED_SIGMOID" },
    { "moe.use_load_balancing_bias", "1" },
    { "moe.router_bias_space", "score" },
    { "gdp.n_qk_heads", "24" },
    { "gdp.n_v_heads", "24" },
    { "gdp.qk_head_dim", "128" },
    { "gdp.v_head_dim", "64" },
    { "gdp.conv_kernel_size", "4" },
    { "gdp.output_gate", "mamba2" },
    { "gdp.decay.activation", "softplus" },
    { "gdp.num_householder", "3" },
    { "residual.wide_residual.num_residuals", "3" },
    { "residual.wide_residual.wide_embedding", "0" },
    { "residual.wide_residual.write_init_scale", "0.01" },
    { "residual.wide_residual.retention.init", "0.999" },
    { "residual.wide_residual.retention.max_forget", "0.10000000000000001" },
    { "mtp.n_layers", "1" },
    { "mtp.depth", "3" },
};

/* The metadata as rad-info --meta would print a container converted with it. */
struct Chonk {
    MetaKV kv;
    Chonk() : kv(base()) {
        for (const auto& p : k_chonk) kv.set(p[0], p[1]);
    }
    static RadModelMeta base() {
        RadModelMeta m{};
        m.arch_id     = "mistrallarge5";
        m.name        = "test-nemochonk-nano-c9";
        m.quant       = "";
        m.n_layers    = 9;
        m.n_embd      = 3072;
        m.n_head      = 16;
        m.n_head_kv   = 1;
        m.head_dim    = 256;
        m.n_ff        = 12288;
        m.n_vocab     = 262144;
        m.n_ctx_train = 1048576;
        m.rms_eps     = 1e-5f;
        m.rope_theta  = 10000.0f;
        m.rope_scale  = 1.0f;
        return m;
    }
    /* The release's own 72-sublayer schedule. */
    Chonk& release() {
        kv.m.n_layers = 72;
        kv.set("hybrid_layer_pattern", kRelease72);
        std::string sh;
        for (const char* p = kRelease72; *p; ++p) sh += std::string(sh.empty() ? "" : " ") +
                                                       (*p == '*' ? "full" : "off");
        kv.set("dsa.sharing", sh.c_str());
        return *this;
    }
    const RadModelMeta* meta() { return kv.meta(); }
};

/* The release as stored: every trunk weight plain bf16, the routed experts OCP MXFP4 (E2M1 + E8M0
 * per 32, U8 codes beside their scales). */
void native_encs(RadBuilder& b) {
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    b.encs = { { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps },
               { "", rad_enc_plain(RAD_BF16) } };
}

/* The IQ8R recipe's trunk: the dense FFN's linears int8 with a u8 scale per (row, 256 of K) under
 * a bf16 one a row, every 128 of K rotated; everything else bf16. */
void iq8r_encs(RadBuilder& b) {
    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    b.encs = { { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps }, { "ffn.ffn.", iq8r },
               { "ffn_up.", iq8r }, { "ffn_down.", iq8r }, { "", rad_enc_plain(RAD_BF16) } };
}

int count_ops(const RadBuilder& b, const char* op) {
    int n = 0;
    for (const RecOp& o : b.ops) n += o.op == op;
    return n;
}
int buf_named(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.bufs.size(); ++i)
        if (b.bufs[i].name == name) return (int)(i + 1);
    return 0;
}
/* The checkpoint sources the name maps read, and whether any source starts with `prefix`. */
std::set<std::string> sources(const RadBuilder& b) {
    std::set<std::string> s;
    for (const RecMap& m : b.maps)
        for (const std::string& q : m.src) s.insert(q);
    return s;
}
bool any_source_under(const RadBuilder& b, const std::string& prefix) {
    for (const std::string& q : sources(b))
        if (q.rfind(prefix, 0) == 0) return true;
    return false;
}

const std::set<std::string>& libref_vocab() {
    static std::set<std::string> v;
    static bool tried = false;
    if (tried) return v;
    tried = true;
    for (const auto& [op, _] : load_kernel_schemas({ "libref.so" }).ops) v.insert(op);
    return v;
}

}  // namespace

/* The release's pattern is 40 blocks: 32 GDP, 8 SDSA, 4 dense FFNs, 28 shortcut MoEs, with
 * skeleton.md §2.4's indices: block 3 is `*E` at sublayer 5 with its MoE under 5, block 38 is
 * `M-` at 68 with its FFN under 69, block 6 a GDP with no FFN. */
TEST(mistrallarge5_reads_the_release_schedule) {
    Chonk f;
    f.release();
    mistrallarge5::Shape s;
    REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s), RAD_OK);
    CHECK_EQ(s.n_sub, (int64_t)72);
    CHECK_EQ(s.blocks.size(), (size_t)40);
    CHECK_EQ(s.n_gdp, 32);
    CHECK_EQ(s.n_sdsa, 8);
    CHECK_EQ(s.n_dense, 4);
    CHECK_EQ(s.n_moe, 28);
    REQUIRE(s.blocks.size() == 40);
    CHECK_EQ(s.blocks[3].mixer, '*');
    CHECK_EQ(s.blocks[3].mix, 5);
    CHECK_EQ(s.blocks[3].ffn, 'E');
    CHECK_EQ(s.blocks[3].ffn_at, 5);
    CHECK_EQ(s.blocks[6].mix, 11);
    CHECK_EQ((int)s.blocks[6].ffn, 0);
    CHECK_EQ(s.blocks[38].mix, 68);
    CHECK_EQ(s.blocks[38].ffn, '-');
    CHECK_EQ(s.blocks[38].ffn_at, 69);
    CHECK_EQ(s.blocks[39].ffn_at, 71);
    std::vector<int> sdsa;
    for (const auto& bl : s.blocks)
        if (bl.mixer == '*') sdsa.push_back(bl.mix);
    CHECK(sdsa == std::vector<int>({ 5, 12, 21, 30, 39, 48, 57, 64 }));
    CHECK_EQ(s.wr.streams, (int64_t)3);
    CHECK_NEAR(s.wr.max_forget, 0.1, 1e-12);
    CHECK_EQ(s.moe.shared_ff, (int64_t)4096);
}

/* The cut at one, two and four ranks: declare, then a mixed step (two decode rows and an 8-token
 * prompt) is lint-clean. The wide residual reads once per mixer, once per FFN, and once more for a
 * shortcut MoE's route (the router's input). The five blocks are 4 GDP and 1 SDSA mixer, and
 * 2 dense and 2 shortcut MoE FFNs: 5 + 4 + 2 = 11 reads, plus the final readout, 12. Writes are
 * one per mixer and one per FFN, 5 + 4 = 9. One hc_enter, and the two MoE writes take the shared
 * expert's output as `u2`. */
TEST(mistrallarge5_declares_and_steps_lint_clean) {
    Chonk f;
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            native_encs(b);
            const RadBuildCtx ctx = build_ctx(rank, world);
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            CHECK(mistrallarge5::models[rank]->g.w_bf16);
            CHECK_EQ(count_ops(b, "wres_read"), 12);
            CHECK_EQ(count_ops(b, "wres_write"), 9);
            CHECK_EQ(count_ops(b, "hc_enter"), 1);
            const int s = buf_named(b, "wres"), b2 = buf_named(b, "mistrallarge5_moe.shared_out");
            REQUIRE(s != 0 && b2 != 0);
            CHECK_EQ(b.bufs[(size_t)s - 1].d.shape[1], (int64_t)3 * 3072);
            int u2 = 0;
            for (const RecOp& o : b.ops)
                if (o.op == "wres_write")
                    for (rad_buf r : o.reads) u2 += r == (rad_buf)b2;
            CHECK_EQ(u2, 2);
            /* The dense FFN is replicated on every rank (NemoChonkDense), so its w1 output is the
             * full 12288-wide row, not a slice. */
            const int up = buf_named(b, "mistrallarge5_dense.up");
            REQUIRE(up != 0);
            CHECK_EQ(b.bufs[(size_t)up - 1].d.shape[1], (int64_t)12288);
            /* The all-reduces at world > 1, one per reducing op the real graph declares: the vocab
             * embedding's (exact), each GDP mixer's out projection (Config own_reduce, on), each
             * SDSA mixer's wo output (Sdsa::Config reduce_out, on) and each shortcut MoE's latent
             * sum (MoeQ, no_reduce 0, one collective: no separate fp32 combine). The dense FFN and
             * the shared expert reduce nothing: both are replicated. This cut has 1 + 4 + 1 + 2. */
            mistrallarge5::Shape s9;
            REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s9), RAD_OK);
            CHECK_EQ(count_ops(b, "all_reduce"), world > 1 ? 1 + s9.n_gdp + s9.n_sdsa + s9.n_moe : 0);
            auto trunk = kit(b, { 1, 1 }, { 8 });
            auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, world);
            CHECK_PASSES(b, v);
            const auto issued = issued_ops(b, *v[0]);
            CHECK_EQ(count_issued(issued, "wres_read"), 12);
            CHECK_EQ(count_issued(issued, "wres_write"), 9);
            CHECK_EQ(count_issued(issued, "logits_gemm"), 1);
        }
}

/* The checkpoint side of the name map follows skeleton.md §7: the mixer's ports under its own
 * index, a dense FFN's under the `-` index, every MoE tensor of a shortcut block under the MIXER's
 * index and nothing under the `E` index; the top-level embedding, readout, norm and untied head. */
TEST(mistrallarge5_maps_mistral_checkpoint_names) {
    Chonk f;
    RadBuilder b;
    native_encs(b);
    const RadBuildCtx ctx = build_ctx(0, 1);
    REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
    const std::set<std::string> src = sources(b);
    for (const char* n : {
             "tok_embeddings.weight", "output.weight", "norm.weight",
             "wide_residual_readout.read_logit",
             "layers.0.attention_connection.reader.read_logit", "layers.0.attention_norm.weight",
             "layers.0.attention_connection.writer.write_logit",
             "layers.0.attention_connection.writer.discount.retention_logit",
             "layers.1.ffn_connection.reader.read_logit", "layers.1.ffn_norm.weight",
             "layers.1.ffn_connection.writer.write_logit",
             "layers.1.ffn_connection.writer.discount.retention_logit",
             "layers.1.ffn.ffn.w1.weight", "layers.1.ffn.ffn.w2.weight",
             "layers.3.shortcut_moe_reader.read_logit", "layers.3.shortcut_moe_pre_norm.weight",
             "layers.3.ffn_connection.reader.read_logit", "layers.3.ffn_norm.weight",
             "layers.3.gate.weight", "layers.3.router_biases",
             "layers.3.attention.indexer.wq_b.weight", "layers.5.gate.weight",
             "layers.2.attention.wk.weight", "layers.8.ffn.ffn.w2.weight" }) {
        if (!src.count(n)) fprintf(stderr, "    no map reads '%s'\n", n);
        CHECK(src.count(n) == 1);
    }
    for (const char* none : { "layers.4.", "layers.6." }) {
        if (any_source_under(b, none)) fprintf(stderr, "    something maps under '%s'\n", none);
        CHECK(!any_source_under(b, none));
    }
    /* Nothing reads the MX scales beside the bf16 trunk, the MTP head or the vision tower. */
    for (const std::string& q : src) {
        CHECK(q.find("qscale_weight") == std::string::npos);
        CHECK(q.rfind("mtp_", 0) != 0);
        CHECK(q.rfind("vision_encoder", 0) != 0);
    }
}

/* The IQ8R recipe's trunk at one and two ranks: the dense FFN runs int8 GEMMs, its slice is whole
 * 256-column groups, and a step is lint-clean. */
TEST(mistrallarge5_serves_an_iq8r_trunk) {
    Chonk f;
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            iq8r_encs(b);
            const RadBuildCtx ctx = build_ctx(rank, world);
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            CHECK(mistrallarge5::models[rank]->trunk_i8);
            CHECK(!mistrallarge5::models[rank]->g.w_bf16);
            int q = 0;
            for (const RecOp& o : b.ops)
                if (o.op == "gemm_nt_q")
                    for (const RecParam& p : o.p) q += p.key == "dtype";
            CHECK_EQ(q, 4);   /* two dense FFNs of two linears */
            auto trunk = kit(b, { 1, 1 }, { 8 });
            auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, world);
            CHECK_PASSES(b, v);
        }
}

/* Every op the skeleton (with the placeholders) declares is in libref's vocabulary, so a CPU-only
 * engine could start it: the two wide-residual ops included. */
TEST(mistrallarge5_declares_on_librefs_vocabulary) {
    const std::set<std::string>& vocab = libref_vocab();
    if (vocab.empty()) ARTIFACT_MISSING("libref.so under $RADIANCE_HOME/kernels");
    CHECK(vocab.count("wres_read") == 1);
    CHECK(vocab.count("wres_write") == 1);
    Chonk f;
    RadBuilder b;
    native_encs(b);
    b.vocab = &vocab;
    const RadBuildCtx ctx = build_ctx(0, 1);
    REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
    for (const auto& op : b.asked_undeclared) fprintf(stderr, "    asks for '%s'\n", op.c_str());
    CHECK(b.asked_undeclared.empty());
}

/* The engine's arena levels declare again at a smaller max_tok and must get the same graph. */
TEST(mistrallarge5_sizing_declares_match_the_real_graph) {
    Chonk f;
    for (int world : { 1, 2 }) {
        RadBuildCtx c = build_ctx(0, world);
        c.max_tok = 4096;
        c.max_seqs = 16;
        RadBuilder full;
        native_encs(full);
        REQUIRE_EQ(mistrallarge5::declare(&full, f.meta(), &c), RAD_OK);
        RadBuildCtx p = c;
        p.max_tok = 256;
        p.shape_probe = 1;
        RadBuilder small;
        native_encs(small);
        REQUIRE_EQ(mistrallarge5::declare(&small, f.meta(), &p), RAD_OK);
        REQUIRE_EQ(small.ops.size(), full.ops.size());
        int differ = 0;
        for (size_t i = 0; i < full.ops.size(); ++i) {
            if (small.ops[i].op != full.ops[i].op) { ++differ; continue; }
            for (size_t k = 0; k < full.ops[i].p.size() && k < small.ops[i].p.size(); ++k) {
                const RecParam& a = full.ops[i].p[k];
                const RecParam& q = small.ops[i].p[k];
                if (a.kind == RAD_P_RANGE) continue;
                differ += a.ival != q.ival || a.sval != q.sval || a.dval != q.dval;
            }
        }
        CHECK_EQ(differ, 0);
        REQUIRE_EQ(small.bufs.size(), full.bufs.size());
        for (size_t i = 0; i < full.bufs.size(); ++i) CHECK_EQ(small.bufs[i].name, full.bufs[i].name);
    }
}

/* What the release does not have is refused by name, never served approximately. */
TEST(mistrallarge5_refuses_unsupported_variants) {
    const struct {
        const char* key;
        const char* val;
    } bad[] = {
        { "tied_embeddings", "1" },
        { "residual.wide_residual.wide_embedding", "1" },
        { "residual_in_fp32", "1" },
        { "softmax_tanh_gating", "30" },
        { "hybrid_layer_pattern", "M-E*EMEM-" },     /* an FFN after an FFN */
        { "hybrid_layer_pattern", "M-M*EMEMX" },     /* an unknown symbol */
        { "hybrid_layer_pattern", "M-M*EMEM" },      /* 8 sublayers, num_hidden_layers 9 */
        { "dsa.rope_head_dim", "64" },
        { "dsa.sharing", "off off off off full off off off off" },
        { "moe.renorm_strategy", "SOFTMAX" },
        { "moe.router_bias_space", "logit" },
        { "moe.num_expert_groups", "8" },
        { "moe.shortcut_moe_pos1", "0" },
        { "moe.expert_latent_rms_norm", "0" },
        { "moe.num_experts", "1024" },
        { "gdp.output_gate", "sigmoid" },
        { "gdp.decay.activation", "exp" },
        { "ffn_type", "swiglu" },
        { "layer_naming_convention", "hf" },
        { "residual.wide_residual.retention.max_forget", "1.5" },
        /* Object-valued settings arrive only as dotted children (checkpoint.cpp flatten_json). */
        { "yarn.factor", "4" },
        { "llama_4_scaling.beta", "0.1" },
        { "kv_sharing.source_layers_str", "0" },
        { "residual.residual_discount.init", "0.5" },
        { "lerope.factor", "2" },
        { "ssmax_scaling.scale", "1" },
        { "yarn", "1" },
    };
    for (const auto& e : bad) {
        Chonk f;
        f.kv.set(e.key, e.val);
        RadBuilder b;
        native_encs(b);
        const RadBuildCtx ctx = build_ctx(0, 1);
        const int rc = stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); });
        if (rc != RAD_E_UNSUPPORTED) fprintf(stderr, "    %s=%s: %d\n", e.key, e.val, rc);
        CHECK_EQ(rc, (int)RAD_E_UNSUPPORTED);
    }
    /* Three ranks, speculation (no MTP yet), and a trunk that is neither bf16 nor int8. */
    {
        Chonk f;
        RadBuilder b;
        native_encs(b);
        const RadBuildCtx ctx = build_ctx(0, 3);
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
    {
        Chonk f;
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 3;
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
    {
        Chonk f;
        RadBuilder b;   /* no encodings: the trunk's form is unknown */
        const RadBuildCtx ctx = build_ctx(0, 1);
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
}

TEST(mistrallarge5_probe_opts_into_shape_probes) {
    Chonk f;
    RadArchProbe pr{};
    REQUIRE_EQ(mistrallarge5::probe(f.meta(), &pr), RAD_OK);
    CHECK_EQ(pr.shape_probe_ok, 1);
    CHECK_EQ(pr.draft_depth, 0);
}

RAD_TEST_MAIN()
