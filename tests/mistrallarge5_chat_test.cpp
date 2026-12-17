/* NemoChonk-Nano (Mistral Tekken v15): [THINK] reasoning, [TOOL_CALLS]NAME[ARGS]{json} calls,
 * streaming, the lazy call grammar, and deploy/chat-templates/mistrallarge5.jinja.
 *
 * The expected renders are mistral_common's v15 rendering of the same conversations, as printed
 * by `tools/mistrallarge5_chat_check.py --print` (which restates mistral_common's rules and checks
 * the template against them with jinja2). Here the same template runs through Radiance's own
 * Jinja engine and chat layer. */
#include "rad_test.h"
#include "chatparse_test_util.h"
#include "text/chat.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "../arch/mistrallarge5/chat.h"

#include "util/json.h"
#include <string>

using namespace rad;
using json = Json;

static const json& tools() {
    static const json t = json::parse(R"([
      {"type":"function","function":{"name":"get_weather","description":"Weather for a city.",
        "parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},
                      "required":["city"]}}},
      {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}
    ])");
    return t;
}

static ChatFormat format() { return rad_chattest::format_from_abi(mistrallarge5::mistrallarge5_chat_format()); }

/* The template ends the prompt at [/INST] or [/TOOL_RESULTS]: the generation prompt is empty. */
static std::shared_ptr<const ReplyParser> parser(bool with_tools = true) {
    return rad_chattest::make_parser(format(), "", with_tools ? &tools() : nullptr, true, { "</s>" });
}

TEST(mistrallarge5_format_is_valid_and_names_its_markers) {
    const ChatFormat f = format();
    CHECK(f.has_reasoning());
    CHECK(f.has_tools());
    CHECK(f.object_args());
    CHECK(f.reasoning_in_prompt == ChatThink::Never);
    /* The decoder must render these special tokens for the parser to see them. */
    const std::vector<std::string> m = chat_format_markers(f);
    for (const char* want : { "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]" })
        CHECK(std::find(m.begin(), m.end(), std::string(want)) != m.end());
}

TEST(mistrallarge5_reasoning_then_answer) {
    auto p = parser(false);
    REQUIRE(p != nullptr);
    const std::string s = "[THINK]The user greets me.\nReply briefly.[/THINK]Hello! How can I help?";
    const ReplyMessage m = reply_parse(*p, s);
    CHECK_EQ(m.reasoning, std::string("The user greets me.\nReply briefly."));
    CHECK_EQ(m.content, std::string("Hello! How can I help?"));
    CHECK(m.calls.empty());
    rad_chattest::check_one_byte_stream(*p, s, m);
    /* No block (low effort may skip it): all content. */
    const ReplyMessage n = reply_parse(*p, "Just the answer.");
    CHECK(n.reasoning.empty());
    CHECK_EQ(n.content, std::string("Just the answer."));
    /* An empty block, the other way low effort could go. */
    const ReplyMessage e = reply_parse(*p, "[THINK][/THINK]Short.");
    CHECK(e.reasoning.empty());
    CHECK_EQ(e.content, std::string("Short."));
}

TEST(mistrallarge5_parallel_calls_after_reasoning_survive_one_byte_streaming) {
    auto p = parser();
    REQUIRE(p != nullptr);
    const std::string s =
        "[THINK]Two lookups.[/THINK]"
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}"
        "[TOOL_CALLS]ping[ARGS]{}";
    bool strict = false;
    const ReplyMessage m = reply_parse(*p, s, &strict);
    CHECK(strict);
    CHECK_EQ(m.reasoning, std::string("Two lookups."));
    CHECK(m.content.empty());
    REQUIRE_EQ(m.calls.size(), (size_t)2);
    CHECK_EQ(m.calls[0].name, std::string("get_weather"));
    const json a = json::parse(m.calls[0].arguments);
    CHECK_EQ(a["city"].get<std::string>(), std::string("Paris"));
    CHECK_EQ(a["days"].get<int>(), 3);
    CHECK_EQ(m.calls[1].name, std::string("ping"));
    CHECK(json::parse(m.calls[1].arguments) == json::object());
    CHECK(m.calls[0].closed);
    CHECK(m.calls[1].closed);
    rad_chattest::check_one_byte_stream(*p, s, m);
}

TEST(mistrallarge5_content_before_a_call_and_unclosed_reasoning) {
    auto p = parser();
    REQUIRE(p != nullptr);
    const ReplyMessage a = reply_parse(*p, "Let me check.[TOOL_CALLS]ping[ARGS]{}");
    CHECK_EQ(a.content, std::string("Let me check."));
    REQUIRE_EQ(a.calls.size(), (size_t)1);
    CHECK_EQ(a.calls[0].name, std::string("ping"));
    /* [TOOL_CALLS] inside an unclosed block ends it (MistralParser, parser:241-245). */
    const ReplyMessage b =
        reply_parse(*p, "[THINK]I need the weather.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"}");
    CHECK_EQ(b.reasoning, std::string("I need the weather."));
    REQUIRE_EQ(b.calls.size(), (size_t)1);
    CHECK_EQ(json::parse(b.calls[0].arguments)["city"].get<std::string>(), std::string("Oslo"));
    /* Without tools in the request, call syntax is content. */
    auto np = parser(false);
    REQUIRE(np != nullptr);
    const ReplyMessage c = reply_parse(*np, "Text [TOOL_CALLS]ping[ARGS]{}");
    CHECK(c.calls.empty());
}

TEST(mistrallarge5_grammar_starts_on_tool_calls) {
    const ChatFormat f = format();
    ChatGrammarRequest req;
    req.tools = &tools();
    ChatGrammar g;
    std::string why;
    CHECK_OK(chat_format_grammar(f, req, &g, &why));
    CHECK(g.lazy);
    CHECK(!g.text.empty());
    REQUIRE_EQ(g.trigger_words.size(), (size_t)1);
    CHECK_EQ(g.trigger_words[0], std::string("[TOOL_CALLS]"));
}

static ChatTemplate& tmpl() {
    static ChatTemplate t;
    static bool loaded = false;
    if (!loaded) {
        const std::string path =
            std::string(RAD_CHAT_FIXTURES) + "/../../../deploy/chat-templates/mistrallarge5.jinja";
        const std::string src = rad_chattest::read_text_file(path);
        CHECK(!src.empty());
        CHECK_EQ(t.load(src, "<s>", "</s>"), RAD_OK);
        loaded = true;
    }
    return t;
}

static std::string render(const json& messages, const json& tools, const ChatOptions& opt,
                          int* rc = nullptr) {
    ChatPrompt p;
    const int r = tmpl().apply(messages, tools, opt, &p);
    if (rc) *rc = r;
    else CHECK_EQ(r, RAD_OK);
    return p.prompt;
}

TEST(mistrallarge5_template_renders_settings_and_effort_levels) {
    REQUIRE(tmpl().ready());
    CHECK(tmpl().caps().tools);
    CHECK(tmpl().caps().tool_calls);
    CHECK(tmpl().caps().system_role);
    const json hello = json::parse(R"([{"role":"user","content":"Hello"}])");
    CHECK_EQ(render(hello, json::array(), ChatOptions{}),
             std::string("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                         "[INST]Hello[/INST]"));
    for (const char* level : { "low", "high", "max" }) {
        ChatOptions o;
        o.template_kwargs["reasoning_effort"] = json(level).dump();
        CHECK(render(hello, json::array(), o).find(std::string("{\"reasoning_effort\": \"") + level +
                                                   "\"}") != std::string::npos);
    }
    for (const char* bad : { "none", "medium", "xhigh" }) {
        ChatOptions o;
        o.quiet = true;
        o.template_kwargs["reasoning_effort"] = json(bad).dump();
        int rc = 0;
        render(hello, json::array(), o, &rc);
        CHECK(rc < 0);
    }
    ChatOptions off;
    off.enable_thinking = false;
    CHECK(render(hello, json::array(), off).find("{\"reasoning_effort\": \"low\"}") != std::string::npos);

    const json sys = json::parse(R"([{"role":"system","content":"Be terse."},{"role":"user","content":"Hi"},
                                     {"role":"user","content":"there"}])");
    ChatOptions low;
    low.template_kwargs["reasoning_effort"] = "\"low\"";
    CHECK_EQ(render(sys, json::array(), low),
             std::string("<s>[SYSTEM_PROMPT]Be terse.[/SYSTEM_PROMPT]"
                         "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"
                         "[INST]Hi\n\nthere[/INST]"));
}

TEST(mistrallarge5_template_matches_mistral_common_for_tools_history) {
    const json history = json::parse(R"([
      {"role":"system","content":"Use tools."},
      {"role":"user","content":"Weather in Paris and ping?"},
      {"role":"assistant","content":"","reasoning_content":"Two calls.","tool_calls":[
        {"id":"abc123def","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":3}"}},
        {"id":"zzz999yyy","type":"function","function":{"name":"ping","arguments":"{}"}}]},
      {"role":"tool","tool_call_id":"zzz999yyy","content":"pong"},
      {"role":"tool","tool_call_id":"abc123def","content":"{\"temp\": 21}"},
      {"role":"assistant","content":"21 °C and pong.","reasoning_content":"Report."},
      {"role":"user","content":"Thanks"}
    ])");
    ChatOptions o;
    o.template_kwargs["reasoning_effort"] = "\"high\"";
    const std::string got = render(history, tools(), o);
    const std::string want =
        "<s>[SYSTEM_PROMPT]Use tools.[/SYSTEM_PROMPT]"
        "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
        "\"description\": \"Weather for a city.\", \"parameters\": {\"type\": \"object\", "
        "\"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, "
        "\"required\": [\"city\"]}}}, {\"type\": \"function\", \"function\": {\"name\": \"ping\", "
        "\"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}]"
        "[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
        "[INST]Weather in Paris and ping?[/INST][THINK]Two calls.[/THINK]"
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}[TOOL_CALLS]ping[ARGS]{}</s>"
        "[TOOL_RESULTS]{\"temp\": 21}[/TOOL_RESULTS][TOOL_RESULTS]pong[/TOOL_RESULTS]"
        "[THINK]Report.[/THINK]21 °C and pong.</s>[INST]Thanks[/INST]";
    CHECK_EQ(got, want);
}

TEST(mistrallarge5_template_output_reads_back_through_the_parser) {
    /* What the template writes for an assistant turn is what the parser reads as that turn. */
    const json history = json::parse(R"([
      {"role":"user","content":"Ping?"},
      {"role":"assistant","content":"Sure.","reasoning_content":"Call it.","tool_calls":[
        {"id":"c1","type":"function","function":{"name":"ping","arguments":"{}"}}]}
    ])");
    ChatOptions o;
    o.add_generation_prompt = false;
    const std::string prompt = render(history, tools(), o);
    const std::string head = "[INST]Ping?[/INST]";
    const size_t at = prompt.find(head);
    REQUIRE(at != std::string::npos);
    std::string turn = prompt.substr(at + head.size());
    REQUIRE(turn.size() > 4 && turn.ends_with("</s>"));
    turn.resize(turn.size() - 4);
    auto p = parser();
    REQUIRE(p != nullptr);
    const ReplyMessage m = reply_parse(*p, turn);
    CHECK_EQ(m.reasoning, std::string("Call it."));
    CHECK_EQ(m.content, std::string("Sure."));
    REQUIRE_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(m.calls[0].name, std::string("ping"));
}

RAD_TEST_MAIN()
