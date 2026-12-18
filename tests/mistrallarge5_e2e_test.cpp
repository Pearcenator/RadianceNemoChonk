/* mistrallarge5_e2e_test.cpp -- a small NemoChonk checkpoint in Mistral's native form
 * (tiny_model.h: write_mistrallarge5), converted with data/recipes/nemochonk-nano-native.recipe and
 * served by the radiance binary on the host backend.
 *
 * The case here is speculative decoding's contract on the GDP mixer's anchor form (gdp_update
 * state_form "anchor"): a verify of drafts from the MTP head or from prompt lookup returns exactly
 * the tokens one-at-a-time greedy decoding gives. A verify replays the accepted prefix of the last
 * window onto the committed state and records its own rows; a token the plain run computes once
 * is computed in the speculative run as a verified row, and the recurrent state that the next
 * window reads is the replayed one, so any slip in the replay shows as a different token. */
#include "decision_e2e.h"

using namespace decision_e2e;

namespace {

struct Ml5World {
    tiny::TempDir dir{ "ml5_e2e" };
    std::string ckpt, rad, log;
    bool ok = false;

    Ml5World() {
        if (!dir.ok()) return;
        ckpt = dir / "nemochonk";
        rad = dir / "nemochonk.rad";
        if (mkdir(ckpt.c_str(), 0755) != 0) return;
        if (!tiny::write_mistrallarge5(ckpt, {})) return;
        const int st = tiny::run({ RAD_E2E_CONVERT, ckpt, "-o", rad, "--recipe",
                                   std::string(RAD_E2E_RECIPES) + "/nemochonk-nano-native.recipe",
                                   "--kernels", "libref" },
                                 engine_env(), &log);
        if (st != 0) {
            fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(log, 40).c_str());
            return;
        }
        ok = true;
    }
};

Ml5World& ml5() {
    static Ml5World w;
    return w;
}

json post_json(int port, const json& body) {
    int status = 0;
    json r = call(port, "POST", "/completion", body, &status);
    if (status != 200) fprintf(stderr, "    /completion: HTTP %d %s\n", status, r.dump().c_str());
    return r;
}

json greedy(const std::vector<int32_t>& prompt, int n) {
    return { { "prompt", prompt }, { "n_predict", n }, { "temperature", 0.0 },
             { "ignore_eos", true }, { "return_tokens", true } };
}

std::vector<int32_t> tokens(const json& reply) {
    if (!reply.is_object() || !reply.contains("tokens")) return {};
    return reply["tokens"].get<std::vector<int32_t>>();
}

int64_t timing(const json& reply, const char* field) {
    return reply.value(json::json_pointer(std::string("/timings/") + field), (int64_t)-1);
}

std::string show(const std::vector<int32_t>& t) {
    std::string s;
    for (int32_t v : t) s += std::to_string(v) + " ";
    return s;
}

/* Prompts of varied length, one repetitive so prompt lookup finds n-grams in it. */
std::vector<std::vector<int32_t>> prompts() {
    return { tiny::byte_ids("one two three four one two three four one two three four one two"),
             tiny::byte_ids("The quick brown fox"),
             tiny::byte_ids("a"),
             tiny::byte_ids("Sparse attention reads the top keys; the delta product keeps a "
                            "state of every head, rolled back on a rejected draft.") };
}

const std::vector<std::string> kPlain = { "--num-speculative-tokens", "0", "--no-prefix-cache" };

}  /* namespace */

/* The MTP head drafts three tokens a step: two sequences run at once, so windows of four rows from
 * both share a step. This checkpoint's head is noise, so its drafts are nearly all rejected: every
 * verify rolls the recurrent state back to the anchor plus the one accepted row. Then the verify
 * harness (--debug-draft-oracle) proposes each prompt's plain continuation with 30% of the drafts
 * corrupted, so windows accept 0 to 3 drafts and the replay covers every accepted count. Both must
 * return the plain run's tokens. */
TEST(mistrallarge5_speculation_returns_the_greedy_tokens) {
    REQUIRE(ml5().ok);
    constexpr int kN = 40;
    const auto ps = prompts();
    Server plain;
    REQUIRE(plain.start(ml5().rad, kPlain));
    std::vector<std::vector<int32_t>> want;
    for (const auto& p : ps) {
        want.push_back(tokens(post_json(plain.port, greedy(p, kN))));
        CHECK_EQ(want.back().size(), (size_t)kN);
    }
    CHECK_EQ(plain.stop(), 0);

    auto check = [&](const char* arm, size_t i, const json& reply, int64_t* drafted,
                     int64_t* accepted) {
        const std::vector<int32_t> t = tokens(reply);
        if (t != want[i])
            fprintf(stderr, "    %s prompt %zu\n      plain %s\n      spec  %s\n", arm, i,
                    show(want[i]).c_str(), show(t).c_str());
        CHECK(t == want[i]);
        *drafted += std::max<int64_t>(timing(reply, "draft_n"), 0);
        *accepted += std::max<int64_t>(timing(reply, "draft_n_accepted"), 0);
    };

    {
        Server spec;
        REQUIRE(spec.start(ml5().rad, { "--num-speculative-tokens", "3", "--no-prefix-cache" }));
        std::vector<json> got(ps.size());
        for (size_t i = 0; i < ps.size(); i += 2) {
            std::thread other;
            if (i + 1 < ps.size())
                other = std::thread([&, i] { got[i + 1] = post_json(spec.port, greedy(ps[i + 1], kN)); });
            got[i] = post_json(spec.port, greedy(ps[i], kN));
            if (other.joinable()) other.join();
        }
        int64_t drafted = 0, accepted = 0;
        for (size_t i = 0; i < ps.size(); ++i) check("mtp", i, got[i], &drafted, &accepted);
        fprintf(stderr, "    mtp drafted %lld, accepted %lld\n", (long long)drafted,
                (long long)accepted);
        CHECK(drafted > 0);
        CHECK(drafted >= accepted);
        CHECK_EQ(spec.stop(), 0);
    }

    int64_t drafted = 0, accepted = 0;
    for (size_t i = 0; i < ps.size(); ++i) {
        const std::string oracle = ml5().dir / ("oracle" + std::to_string(i) + ".txt");
        REQUIRE(tiny::write_text(oracle, show(want[i])));
        Server orc;
        REQUIRE(orc.start(ml5().rad, { "--spec-ngram", "3", "--no-prefix-cache",
                                       "--debug-draft-oracle", oracle }));
        check("oracle", i, post_json(orc.port, greedy(ps[i], kN)), &drafted, &accepted);
        CHECK_EQ(orc.stop(), 0);
    }
    fprintf(stderr, "    oracle drafted %lld, accepted %lld\n", (long long)drafted,
            (long long)accepted);
    CHECK(accepted > 0);
    CHECK(drafted > accepted);
}

/* Tensor parallelism on the host backend's ranks (RADIANCE_HOST_DEVICES): the GDP and SDSA heads,
 * the experts, the shared expert's and the dense FFN's hidden width (NemoChonkRelu2Mlp, ff / world
 * a rank) split, partial products summed by all-reduces. A checkpoint whose GDP heads (4) and MLP
 * widths (512) split over four ranks. At two and four ranks:
 *   - MTP speculation returns that run's own greedy tokens, as at one rank;
 *   - while a run's tokens are one rank's (the same context), each token's log-probability is one
 *     rank's within rounding. The all-reduce sums partial products in another order, and this
 *     random model turns that into a flipped near tie within two or three tokens on some prompts
 *     (it does so with the MLPs replicated too), so the tokens themselves are not compared past
 *     the first; a rank reading the wrong slice of a sharded weight moves the log-probabilities
 *     by nats from the first token. */
/* The worst gap over the shared prefixes, measured on this checkpoint: 0.13 at two ranks and 0.59
 * at four with the MLPs sharded, 0.11 and 1.04 with them replicated (the trunk's other splits
 * alone); a rank that skips the MLPs' reduce differs from the first token. */
constexpr double kLpTol = 1.5;

TEST(mistrallarge5_two_and_four_ranks_speculate_and_follow_one_rank) {
    tiny::TempDir d("ml5_e2e_tp");
    REQUIRE(d.ok());
    const std::string ckpt = d / "nemochonk", rad = d / "nemochonk.rad";
    REQUIRE(mkdir(ckpt.c_str(), 0755) == 0);
    tiny::MistralLarge5 s;
    s.gdp_heads = 4;
    s.ffn = 512;
    s.expert_ff = 512;
    REQUIRE(tiny::write_mistrallarge5(ckpt, s));
    std::string log;
    REQUIRE_EQ(tiny::run({ RAD_E2E_CONVERT, ckpt, "-o", rad, "--recipe",
                           std::string(RAD_E2E_RECIPES) + "/nemochonk-nano-native.recipe",
                           "--kernels", "libref" },
                         engine_env(), &log), 0);
    constexpr int kN = 24;
    const auto ps = prompts();
    struct Run { std::vector<int32_t> t; std::vector<double> lp; };
    auto run = [&](int tp, int spec, std::vector<Run>* out) {
        Server srv;
        srv.host_vram_mib = 2048;
        std::vector<std::string> args = { "--num-speculative-tokens", std::to_string(spec),
                                          "--no-prefix-cache", "--max-num-seqs", "1" };
        std::vector<std::string> env;
        if (tp > 1) {
            args.insert(args.end(), { "--tp", std::to_string(tp) });
            env.push_back("RADIANCE_HOST_DEVICES=" + std::to_string(tp));
        }
        REQUIRE(srv.start(rad, args, env));
        out->clear();
        for (const auto& p : ps) {
            json body = greedy(p, kN);
            body["n_probs"] = 1;
            const json r = post_json(srv.port, body);
            Run x;
            x.t = tokens(r);
            if (r.contains("completion_probabilities"))
                for (const auto& e : r["completion_probabilities"])
                    x.lp.push_back(e.value("logprob", 0.0));
            out->push_back(std::move(x));
        }
        CHECK_EQ(srv.stop(), 0);
    };
    std::vector<Run> one;
    run(1, 0, &one);
    for (const auto& r : one) REQUIRE(r.t.size() == (size_t)kN && r.lp.size() == (size_t)kN);
    for (int tp : { 2, 4 }) {
        std::vector<Run> plain, spec;
        run(tp, 0, &plain);
        run(tp, 3, &spec);
        double worst = 0.0;
        for (size_t i = 0; i < ps.size(); ++i) {
            REQUIRE(plain[i].t.size() == (size_t)kN && plain[i].lp.size() == (size_t)kN);
            if (spec[i].t != plain[i].t)
                fprintf(stderr, "    tp %d prompt %zu\n      plain %s\n      spec  %s\n", tp, i,
                        show(plain[i].t).c_str(), show(spec[i].t).c_str());
            CHECK(spec[i].t == plain[i].t);
            CHECK_EQ(plain[i].t[0], one[i].t[0]);
            size_t same = 0;
            for (; same < (size_t)kN && plain[i].t[same] == one[i].t[same]; ++same)
                worst = std::max(worst, std::fabs(plain[i].lp[same] - one[i].lp[same]));
            fprintf(stderr, "    tp %d prompt %zu: %zu of %d tokens one rank's\n", tp, i, same, kN);
        }
        fprintf(stderr, "    tp %d: worst log-probability gap to one rank over the shared prefixes %.3g\n",
                tp, worst);
        CHECK(worst < kLpTol);
    }
}

/* --draft-coupling on with --draft-depth adaptive (rad_block_ml5_mtp.h, coupled drafting): the
 * head's logits through a top-8 shortlist (merged over the ranks' vocabulary slices at TP > 1) and
 * mtp_couple_propose a round. At one, two and four ranks: a greedy request keeps the greedy
 * proposal, so the tokens are the plain run's; a sampled request drafts from Q and verifies with
 * the maximal coupling, so it drafts, accepts some, and returns the requested count. */
TEST(mistrallarge5_coupled_adaptive_drafting_at_one_two_and_four_ranks) {
    tiny::TempDir d("ml5_e2e_couple");
    REQUIRE(d.ok());
    const std::string ckpt = d / "nemochonk", rad = d / "nemochonk.rad";
    REQUIRE(mkdir(ckpt.c_str(), 0755) == 0);
    tiny::MistralLarge5 s;
    s.gdp_heads = 4;
    s.ffn = 512;
    s.expert_ff = 512;
    REQUIRE(tiny::write_mistrallarge5(ckpt, s));
    std::string log;
    REQUIRE_EQ(tiny::run({ RAD_E2E_CONVERT, ckpt, "-o", rad, "--recipe",
                           std::string(RAD_E2E_RECIPES) + "/nemochonk-nano-native.recipe",
                           "--kernels", "libref" },
                         engine_env(), &log), 0);
    constexpr int kN = 24;
    const auto ps = prompts();
    for (int tp : { 1, 2, 4 }) {
        std::vector<std::string> base = { "--no-prefix-cache", "--max-num-seqs", "1" };
        std::vector<std::string> env;
        if (tp > 1) {
            base.insert(base.end(), { "--tp", std::to_string(tp) });
            env.push_back("RADIANCE_HOST_DEVICES=" + std::to_string(tp));
        }
        std::vector<std::vector<int32_t>> want;
        {
            Server plain;
            plain.host_vram_mib = 2048;
            auto a = base;
            a.insert(a.end(), { "--num-speculative-tokens", "0" });
            REQUIRE(plain.start(rad, a, env));
            for (const auto& p : ps) want.push_back(tokens(post_json(plain.port, greedy(p, kN))));
            CHECK_EQ(plain.stop(), 0);
        }
        Server cs;
        cs.host_vram_mib = 2048;
        auto a = base;
        /* spechub serves the coupling's ops (its host rows beside libref here). */
        a.insert(a.end(), { "--kernels", "libref,spechub", "--num-speculative-tokens", "3",
                            "--draft-coupling", "on", "--draft-depth", "adaptive" });
        REQUIRE(cs.start(rad, a, env));
        CHECK(cs.log.find("MTP coupled LIVE") != std::string::npos);
        int64_t drafted = 0, accepted = 0;
        for (size_t i = 0; i < ps.size(); ++i) {
            const json r = post_json(cs.port, greedy(ps[i], kN));
            const std::vector<int32_t> t = tokens(r);
            if (t != want[i])
                fprintf(stderr, "    tp %d prompt %zu\n      plain   %s\n      coupled %s\n", tp, i,
                        show(want[i]).c_str(), show(t).c_str());
            CHECK(t == want[i]);
        }
        for (size_t i = 0; i < ps.size(); ++i) {
            json body = greedy(ps[i], kN);
            body["temperature"] = 0.8;
            body["seed"] = 11 + (int)i;
            const json r = post_json(cs.port, body);
            CHECK_EQ(tokens(r).size(), (size_t)kN);
            drafted += std::max<int64_t>(timing(r, "draft_n"), 0);
            accepted += std::max<int64_t>(timing(r, "draft_n_accepted"), 0);
        }
        fprintf(stderr, "    tp %d coupled sampled: drafted %lld, accepted %lld\n", tp,
                (long long)drafted, (long long)accepted);
        CHECK(drafted > 0);
        CHECK(accepted > 0);
        CHECK(drafted >= accepted);
        CHECK_EQ(cs.stop(), 0);
    }
}
