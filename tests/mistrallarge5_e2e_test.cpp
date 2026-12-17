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
