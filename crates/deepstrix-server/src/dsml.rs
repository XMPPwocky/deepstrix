//! Token-driven DSML scanner.
//!
//! V4-Flash encodes tool calls as **DSML text** anchored on a single
//! special token, `｜DSML｜` (id loaded from GGUF at vocab init —
//! `vocab.dsml_id`, typically 128825). The surrounding characters
//! (`<`, `>`, `tool_calls`, `invoke`, `parameter`, attribute names,
//! parameter values) are regular BPE-encoded text.
//!
//! The scanner is driven by **TOK_DSML transitions**, not by byte
//! patterns. That has two important properties:
//!
//! 1. **No false positives on user content.** A user message that
//!    literally contains the characters `｜DSML｜` produces regular
//!    BPE tokens (`28217, 10525, 7398, 28217`) — not TOK_DSML — and
//!    the scanner ignores them.
//!
//! 2. **TOK_DSML bytes are never emitted as content.** When the
//!    worker decodes TOK_DSML it produces 10 UTF-8 bytes that look
//!    like `｜DSML｜`. If those bytes went out as `delta.content`,
//!    letta would store them, the next request would re-encode them
//!    as regular BPE tokens, and the model would see literal
//!    `｜DSML｜` in its input and learn to mimic it back. We close
//!    that cycle by suppressing TOK_DSML's bytes unconditionally —
//!    inside markup (structural) or outside (stray — warn + drop).

use crate::openai::types::{ToolCall, ToolDef};
use crate::prompt::Seg;

// ---------------------------------------------------------------------------
// Renderer. Emits [`Seg`]s rather than one flat string so the caller can tell
// text WE authored (special-token literals inside it materialise as their real
// ids, matching `ds4_tokenize_rendered_chat`) from text the CLIENT supplied
// (never allowed to forge a special token). Used to build the system-prompt
// schema block and to re-render assistant turns that had tool_calls.
//
// Every literal below is verbatim from `tokenizer.chat_template` in the model
// GGUF (`tools_header` / `tools_footer`, template lines 46-47), verified by
// `scripts/gen_tool_prompt_vectors.py` against the live file.
// ---------------------------------------------------------------------------

/// `tools_header` — everything from `## Tools` down to the schema list.
pub const TOOLS_HEADER: &str = "## Tools\n\n\
     You have access to a set of tools to help answer the user's question. \
     You can invoke tools by writing a \"<\u{ff5c}DSML\u{ff5c}tool_calls>\" block like the following:\n\n\
     <\u{ff5c}DSML\u{ff5c}tool_calls>\n\
     <\u{ff5c}DSML\u{ff5c}invoke name=\"$TOOL_NAME\">\n\
     <\u{ff5c}DSML\u{ff5c}parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</\u{ff5c}DSML\u{ff5c}parameter>\n\
     ...\n\
     </\u{ff5c}DSML\u{ff5c}invoke>\n\
     <\u{ff5c}DSML\u{ff5c}invoke name=\"$TOOL_NAME2\">\n\
     ...\n\
     </\u{ff5c}DSML\u{ff5c}invoke>\n\
     </\u{ff5c}DSML\u{ff5c}tool_calls>\n\n\
     String parameters should be specified as is and set `string=\"true\"`. \
     For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
     If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n\
     Otherwise, output directly after </think> with tool calls or final response.\n\n\
     ### Available Tool Schemas\n\n";

/// `tools_footer`. Note the single leading newline (the schema list already
/// ends in one) and the trailing newline before the first `<｜User｜>`.
pub const TOOLS_FOOTER: &str =
    "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

/// Format an `f64` the way CPython's `repr` does, which is what
/// `json.dumps` emits for a float.
///
/// Rust and Python both print the shortest round-tripping digit string, but
/// they disagree on the packaging:
///
///   * Python switches to exponent notation when the decimal point sits
///     outside `-3 ..= 16`; Rust's `Display` keeps fixed notation further out
///     (`1e-5` → Python `1e-05`, serde_json `0.00001`).
///   * Python pads the exponent to at least two digits (`1e-7` → `1e-07`);
///     serde_json does not (`1e-7`). Both emit the `+` on a positive
///     exponent, so that part already agreed.
///   * Python appends `.0` to a float with no fractional digits in fixed
///     notation (`1e9` → `1000000000.0`); serde_json agrees here.
///
/// Reachable from any tool schema or tool-call argument carrying a
/// scientific-notation bound or default (`"default": 1e-06`,
/// `"maximum": 1e30`), where a different byte stream is a different token
/// stream. Pinned by the `tool_schema_exponent_floats` golden case.
///
/// KNOWN RESIDUAL (parser, not formatter). This only re-packages the digits
/// serde_json already produced, so a literal serde_json *parses* differently
/// from CPython still differs. serde_json's default decimal fast path is not
/// correctly rounded: `1e-30` lands one ULP below CPython's value and
/// therefore renders `9.999999999999999e-31` where `json.dumps` writes
/// `1e-30` (`2.5e-30` likewise). Rust's own `str::parse::<f64>()` gets both
/// right, so the fix is serde_json's `float_roundtrip` feature on the
/// workspace dependency — a Cargo.toml change, deliberately NOT made here.
/// Reach: extreme exponents only; every exponent inside roughly `1e-20 ..
/// 1e+30`, which is where real schema bounds live, parses exactly. The
/// `tool_schema_exponent_floats` golden case is built from exactly-parsed
/// literals so it pins the formatting rather than the parser.
fn fmt_f64_python(v: f64) -> String {
    if !v.is_finite() {
        // serde_json cannot hold these in a `Value` (they deserialize as an
        // error), and `json.dumps` would write `NaN`/`Infinity`. Unreachable
        // via `Value`; keep it total rather than panicking.
        return "null".to_string();
    }
    // `{:e}` is the shortest round-tripping digit string in scientific form:
    // "1.5e-5", "1e30", "-2.5e-8", "0e0".
    let sci = format!("{v:e}");
    let (mant, exp) = match sci.split_once('e') {
        Some(p) => p,
        None => return sci,
    };
    let exp: i32 = match exp.parse() {
        Ok(e) => e,
        Err(_) => return sci,
    };
    let neg = mant.starts_with('-');
    let mant = mant.strip_prefix('-').unwrap_or(mant);
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let sign = if neg { "-" } else { "" };
    // `value == 0.<digits> * 10^decpt`, matching CPython's `decpt`.
    let decpt = exp + 1;
    if (-3..=16).contains(&decpt) {
        // Fixed notation, always with at least one fractional digit.
        let n = digits.len() as i32;
        if decpt <= 0 {
            format!("{sign}0.{}{digits}", "0".repeat((-decpt) as usize))
        } else if decpt >= n {
            format!("{sign}{digits}{}.0", "0".repeat((decpt - n) as usize))
        } else {
            let (a, b) = digits.split_at(decpt as usize);
            format!("{sign}{a}.{b}")
        }
    } else {
        // Exponent notation: one leading digit, exponent signed and padded
        // to two digits.
        let e = decpt - 1;
        let head = &digits[..1];
        let tail = &digits[1..];
        let frac = if tail.is_empty() {
            String::new()
        } else {
            format!(".{tail}")
        };
        format!("{sign}{head}{frac}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
    }
}

/// Serialize a JSON value the way HF `transformers` binds jinja's `tojson`:
/// `json.dumps(v, ensure_ascii=False)`, i.e. compact but with Python's
/// DEFAULT separators — `", "` between items and `": "` after a key — and
/// Python's float formatting (see [`fmt_f64_python`]).
/// `serde_json::to_string` uses `","`/`":"`, which is a different token
/// stream for identical semantics.
pub fn to_json_hf(v: &serde_json::Value) -> String {
    struct HfFormatter;
    impl serde_json::ser::Formatter for HfFormatter {
        fn write_f64<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
            value: f64,
        ) -> std::io::Result<()> {
            w.write_all(fmt_f64_python(value).as_bytes())
        }
        fn write_f32<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
            value: f32,
        ) -> std::io::Result<()> {
            w.write_all(fmt_f64_python(value as f64).as_bytes())
        }
        fn begin_array_value<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if first {
                Ok(())
            } else {
                w.write_all(b", ")
            }
        }
        fn begin_object_key<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if first {
                Ok(())
            } else {
                w.write_all(b", ")
            }
        }
        fn begin_object_value<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
        ) -> std::io::Result<()> {
            w.write_all(b": ")
        }
    }
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, HfFormatter);
    match serde::Serialize::serialize(v, &mut ser) {
        Ok(()) => String::from_utf8(buf).unwrap_or_else(|_| "null".into()),
        Err(_) => "null".into(),
    }
}

/// The `## Tools` block that is appended to the system turn.
///
/// Template lines 75-88: the block is emitted whenever `tools` is a non-empty
/// list (even if no entry has `type == "function"`, in which case the schema
/// list is empty), and each function schema is `tool['function'] | tojson`
/// followed by `'\n'` — one compact object per line, unwrapped, no array, no
/// indentation.
pub fn push_tools_prompt(tools: &[ToolDef], out: &mut Vec<Seg>) {
    if tools.is_empty() {
        return;
    }
    out.push(Seg::Ours(TOOLS_HEADER.to_string()));
    let mut schemas = String::new();
    for t in tools {
        if t.kind != "function" {
            continue;
        }
        schemas.push_str(&to_json_hf(&t.function));
        schemas.push('\n');
    }
    // Client-authored: a tool description must not be able to forge
    // `<｜User｜>` / `<think>` / `｜DSML｜`. (The reference implementations
    // tokenize this span with specials enabled and ARE forgeable there.)
    out.push(Seg::Client(schemas));
    out.push(Seg::Ours(TOOLS_FOOTER.to_string()));
}

/// Flat-string form of [`push_tools_prompt`] (tests / diagnostics).
pub fn render_tools_prompt(tools: &[ToolDef]) -> String {
    let mut segs = Vec::new();
    push_tools_prompt(tools, &mut segs);
    segs.iter().map(Seg::text).collect()
}

/// Re-render an assistant history turn's `tool_calls` as DSML markup.
/// Template lines 240-258.
pub fn push_tool_calls_in_history(calls: &[ToolCall], out: &mut Vec<Seg>) {
    if calls.is_empty() {
        return;
    }
    out.push(Seg::Ours(
        "\n\n<\u{ff5c}DSML\u{ff5c}tool_calls>\n".to_string(),
    ));
    for tc in calls {
        out.push(Seg::Ours("<\u{ff5c}DSML\u{ff5c}invoke name=\"".to_string()));
        let mut name = String::new();
        push_dsml_attr(&mut name, &tc.function.name);
        out.push(Seg::Client(name));
        out.push(Seg::Ours("\">\n".to_string()));
        match serde_json::from_str::<serde_json::Value>(&tc.function.arguments) {
            Ok(serde_json::Value::Object(map)) => {
                for (key, val) in &map {
                    let is_string = matches!(val, serde_json::Value::String(_));
                    let mut body = String::new();
                    match val {
                        serde_json::Value::String(s) => push_dsml_parameter_text(&mut body, s),
                        // `val | tojson` — HF spacing, same as the schema block.
                        other => push_dsml_json_literal(&mut body, &to_json_hf(other)),
                    }
                    push_dsml_parameter(out, key, is_string, body);
                }
            }
            // Not a JSON object (or not JSON at all): pass the raw argument
            // string through as a single string parameter, as before.
            _ => {
                let mut body = String::new();
                push_dsml_parameter_text(&mut body, &tc.function.arguments);
                push_dsml_parameter(out, "arguments", true, body);
            }
        }
        out.push(Seg::Ours("</\u{ff5c}DSML\u{ff5c}invoke>\n".to_string()));
    }
    out.push(Seg::Ours("</\u{ff5c}DSML\u{ff5c}tool_calls>".to_string()));
}

fn push_dsml_parameter(out: &mut Vec<Seg>, key: &str, is_string: bool, body: String) {
    out.push(Seg::Ours(
        "<\u{ff5c}DSML\u{ff5c}parameter name=\"".to_string(),
    ));
    let mut k = String::new();
    push_dsml_attr(&mut k, key);
    out.push(Seg::Client(k));
    out.push(Seg::Ours(
        format!("\" string=\"{}\">", if is_string { "true" } else { "false" }),
    ));
    out.push(Seg::Client(body));
    out.push(Seg::Ours("</\u{ff5c}DSML\u{ff5c}parameter>\n".to_string()));
}

/// Flat-string form of [`push_tool_calls_in_history`] (tests / diagnostics).
pub fn render_tool_calls_in_history(calls: &[ToolCall]) -> String {
    let mut segs = Vec::new();
    push_tool_calls_in_history(calls, &mut segs);
    segs.iter().map(Seg::text).collect()
}

/// DELIBERATE deviation from the template (line 244/251, which interpolates
/// `func['name']` and `key` raw): entity-escape `& < > "` inside an attribute
/// value so a tool name or an argument key cannot close the attribute or the
/// tag. Costs byte-identity with the template only for names/keys that
/// actually contain one of those four characters — none do in any real schema.
/// Pinned by `dsml_attr_escaping_is_a_deliberate_deviation`.
fn push_dsml_attr(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            other => out.push(other),
        }
    }
}

/// DELIBERATE deviation from the template (line 251, which interpolates the
/// string value raw): rewrite an embedded `</｜DSML｜parameter>` to
/// `&lt;/｜DSML｜parameter>` so replayed tool-call arguments cannot terminate
/// the parameter early.
///
/// WATCH-ITEM (D6). The old off-template header carried a sentence telling the
/// model to write that escape itself; the header is now the template's
/// verbatim text (`TOOLS_HEADER`) and no longer says so, while
/// [`dsml_attr_decode`] still un-escapes entities in every string parameter
/// the model emits. So the model sees escaped forms in its own replayed
/// history with nothing in the prompt explaining them. If truncated string
/// parameters start showing up in production, the fix belongs on the SCANNER
/// side — tolerate a raw closing tag while a matching `<｜DSML｜parameter` is
/// still open — NOT by re-adding off-template prose to the header.
/// Pinned by `dsml_parameter_body_defangs_the_closing_tag`.
fn push_dsml_parameter_text(out: &mut String, s: &str) {
    let end = "</\u{ff5c}DSML\u{ff5c}parameter>";
    let mut i = 0;
    let bytes = s.as_bytes();
    let end_bytes = end.as_bytes();
    while i < bytes.len() {
        if bytes[i..].starts_with(end_bytes) {
            out.push_str("&lt;");
            i += 1;
        } else {
            let ch_len = utf8_char_len(bytes[i]);
            if let Ok(s) = std::str::from_utf8(&bytes[i..i + ch_len]) {
                out.push_str(s);
            }
            i += ch_len;
        }
    }
}

fn push_dsml_json_literal(out: &mut String, s: &str) {
    let end = "</\u{ff5c}DSML\u{ff5c}parameter>";
    let mut i = 0;
    let bytes = s.as_bytes();
    let end_bytes = end.as_bytes();
    while i < bytes.len() {
        if bytes[i..].starts_with(end_bytes) {
            out.push_str("\\u003c");
            i += 1;
        } else {
            let ch_len = utf8_char_len(bytes[i]);
            if let Ok(s) = std::str::from_utf8(&bytes[i..i + ch_len]) {
                out.push_str(s);
            }
            i += ch_len;
        }
    }
}

fn utf8_char_len(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first < 0xC0 {
        1
    } else if first < 0xE0 {
        2
    } else if first < 0xF0 {
        3
    } else {
        4
    }
}

// ---------------------------------------------------------------------------
// Scanner — token-driven.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum DsmlEvent {
    /// Plain assistant text outside any DSML markup. Bytes are NOT
    /// UTF-8-validated — caller maintains its own cross-chunk buffer.
    Text(Vec<u8>),
    /// An `<invoke>` opened (only from a scanner with
    /// [`DsmlScanner::stream_tool_calls`] on, and only for a non-empty
    /// name). `index` is the call's position on the wire; the same index is
    /// on its `ToolCallArgs` and its closing `ToolCall`.
    ToolCallStart { index: u32, id: String, name: String },
    /// The next piece of a started call's `arguments` JSON text. The pieces
    /// of one call concatenate to its closing `ToolCall`'s `arguments`
    /// (duplicate parameter names aside: the pieces carry both, the last
    /// wins when parsed, as in the closing event).
    ToolCallArgs { index: u32, fragment: String },
    /// One completed `<invoke>` block.
    ToolCall {
        index: u32,
        id: String,
        name: String,
        arguments: String,
    },
    /// `</tool_calls>` — outer block closed.
    ToolCallsEnd,
}

/// Sentinel value: "no token, just process the leftover bytes." Used
/// when a header-completion (`>` found) leaves bytes that the new
/// mode should also see.
const NO_TOKEN: i32 = -1;

#[derive(Debug)]
enum Frame {
    /// Inside `<｜DSML｜tool_calls>…</｜DSML｜tool_calls>`.
    ToolCalls { next_invoke_index: u32 },
    /// Inside `<｜DSML｜invoke …>…</｜DSML｜invoke>`.
    Invoke {
        index: u32,
        id: String,
        name: String,
        params: Vec<(String, bool, String)>,
        /// `Some(wire index)`: a `ToolCallStart` went out and the arguments
        /// are being streamed as `ToolCallArgs`.
        wire: Option<u32>,
        /// Parameters whose key has been streamed.
        n_sent: u32,
    },
}

#[derive(Debug, PartialEq, Eq)]
enum Mode {
    /// Streaming text. Outside frames → emit as `Text(bytes)`. Inside
    /// frames → drop (between tags).
    Text,
    /// Accumulating bytes between `<｜DSML｜` and the next `>`.
    OpenHeader,
    /// Accumulating bytes between `</｜DSML｜` and the next `>`.
    CloseHeader,
    /// Inside a `<｜DSML｜parameter …>…</｜DSML｜parameter>` body.
    ParameterBody,
    /// After the outer `</tool_calls>` — anything else is ignored.
    Done,
}

pub struct DsmlScanner {
    tok_dsml: i32,
    frames: Vec<Frame>,
    mode: Mode,
    /// Trailing 0–2 bytes that might be `<` or `</` — used to
    /// disambiguate tag direction when the next token is TOK_DSML.
    /// Reset to empty by every TOK_DSML transition and on byte flush.
    tail: Vec<u8>,
    /// Mode-specific accumulator (header bytes for OpenHeader /
    /// CloseHeader; parameter value bytes for ParameterBody).
    buf: Vec<u8>,
    /// Set when mode == ParameterBody or we just transitioned into
    /// CloseHeader from ParameterBody. `(name, is_string, body)` —
    /// the body slot is filled when we leave ParameterBody so
    /// dispatch_close("parameter") can finalize it.
    current_param: Option<(String, bool, Vec<u8>)>,
    /// The last few content bytes emitted at top level (for
    /// [`newlines_skipped_before`]).
    recent_text: Vec<u8>,
    /// The in-flight parameter is V4.1 markup (` parameter`, leading space):
    /// its body is the model's raw text, exactly as DeepSeek's reference
    /// parser keeps it. The V4-Flash escapes ([`push_dsml_parameter_text`],
    /// [`push_dsml_json_literal`]) are never applied by the V4.1 renderer,
    /// so un-escaping them would corrupt a literal `&lt;/｜DSML｜parameter>`.
    param_raw: bool,
    /// Sticky flag: true once any unknown-tag fallback occurred
    /// (e.g. the model emitted `<｜DSML｜command name="ls"…>` instead
    /// of `<｜DSML｜parameter name="command"…>ls`) or an orphan
    /// closing tag arrived with no matching open frame. The handler
    /// checks this at end-of-turn and reports
    /// `finish_reason: "error"` so letta knows the turn is broken
    /// rather than treating the corrupted markup as content.
    ///
    /// NOTE: since the DSML-repair port (upstream ds4 0ffaabd/596f49c/
    /// 7bcc4e8), plain truncation (EOS mid-DSML) no longer sets this
    /// when the open frames can be repaired into valid tool calls —
    /// see `finish()`.
    malformed: bool,
    /// Count of ToolCall events emitted this turn (streaming closes +
    /// repair). Used by `finish()` to decide between "repaired tool
    /// call" and "hallucinated / unrecoverable" outcomes.
    tool_calls_emitted: u32,
    /// True once a closing tag arrived with no matching open frame
    /// (closes outnumber opens). Not a truncation pattern — when set,
    /// `finish()` refuses to repair (upstream 7bcc4e8 guard b; there
    /// the unsigned open-minus-close subtraction would underflow, here
    /// the stack makes underflow impossible but the refusal semantics
    /// are kept).
    saw_orphan_close: bool,
    /// Text captured while inside a bare `<tool_calls>` block that has
    /// not opened any `<invoke>` yet. Normally inter-tag whitespace
    /// (discarded once an invoke opens); but when the model
    /// hallucinates `<tool_calls>…plain prose…</tool_calls>` (or
    /// truncates before any invoke), upstream ds4 (596f49c/20df6c7)
    /// strips the tags and returns the prose as plain content — this
    /// buffer is what lets us do the same.
    halluc_buf: Vec<u8>,
    /// True once `finish(true)` dropped a tool call the token cap cut
    /// off mid-markup instead of repairing it. The handler reports
    /// finish_reason=length for the turn rather than tool_calls.
    cut_by_length: bool,
    /// Emit `ToolCallStart` / `ToolCallArgs` as a call is generated (the SSE
    /// path). Off: one `ToolCall` per closed invoke and nothing else.
    stream_calls: bool,
    /// Next wire index (streaming only): one per started call, and one per
    /// unstarted call at its closing event.
    next_wire: u32,
    /// The in-flight parameter's string value is being streamed: `(wire
    /// index, body bytes already sent)`. Its `"key":"` is out; the closing
    /// quote goes out when the parameter ends.
    param_streamed: Option<(u32, usize)>,
}

impl DsmlScanner {
    /// Stream tool calls as they are generated: see [`DsmlEvent::ToolCallStart`].
    pub fn stream_tool_calls(mut self, on: bool) -> Self {
        self.stream_calls = on;
        self
    }

    /// True if the scanner ever encountered an unknown DSML tag and
    /// fell back to Text mode. Sticky for the lifetime of the
    /// scanner — caller queries at end-of-turn.
    pub fn saw_malformed(&self) -> bool {
        self.malformed
    }

    /// True if `finish(true)` dropped an in-flight tool call cut off by
    /// the token cap. Calls closed before the cut were emitted and
    /// stand; the turn's finish_reason must be "length", not
    /// "tool_calls", so the client knows the call block is incomplete.
    pub fn cut_by_length(&self) -> bool {
        self.cut_by_length
    }
}

impl DsmlScanner {
    /// A scanner whose stream starts INSIDE a `<｜DSML｜ calls>` block: the
    /// prompt of a required / named `tool_choice` ends with the opening tag
    /// (`prompt_v41::request_starts_in_tool_calls`), so the model's first
    /// tokens are an invoke.
    pub fn new_in_tool_calls(tok_dsml: i32) -> Self {
        let mut s = Self::new(tok_dsml);
        s.frames.push(Frame::ToolCalls { next_invoke_index: 0 });
        s
    }

    pub fn new(tok_dsml: i32) -> Self {
        Self {
            tok_dsml,
            frames: Vec::new(),
            mode: Mode::Text,
            tail: Vec::new(),
            buf: Vec::new(),
            current_param: None,
            recent_text: Vec::new(),
            param_raw: false,
            malformed: false,
            tool_calls_emitted: 0,
            saw_orphan_close: false,
            halluc_buf: Vec::new(),
            cut_by_length: false,
            stream_calls: false,
            next_wire: 0,
            param_streamed: None,
        }
    }

    pub fn push_token(&mut self, tok: i32, bytes: &[u8]) -> Vec<DsmlEvent> {
        let mut events = Vec::new();
        let mut leftover = self.step(tok, bytes, &mut events);
        while !leftover.is_empty() {
            let next = self.step(NO_TOKEN, &leftover, &mut events);
            if next.len() == leftover.len() && next == leftover {
                // No progress — bail out (defensive, shouldn't happen).
                break;
            }
            leftover = next;
        }
        self.stream_param_progress(&mut events);
        events
    }

    /// Send the part of a streamed string parameter's body that arrived
    /// with this token (all but a held `<` / `</` and an incomplete UTF-8
    /// sequence).
    fn stream_param_progress(&mut self, events: &mut Vec<DsmlEvent>) {
        if self.mode != Mode::ParameterBody {
            return;
        }
        let Some((wire, from)) = self.param_streamed else { return };
        let (text, upto) = lossy_from(&self.buf, from, false);
        self.param_streamed = Some((wire, upto));
        if !text.is_empty() {
            events.push(DsmlEvent::ToolCallArgs { index: wire, fragment: json_string_inner(&text) });
        }
    }

    /// End a streamed string parameter whose whole body is `body`: the rest
    /// of the value, then the closing quote. No-op when none is streaming.
    fn end_param_stream(&mut self, body: &[u8], events: &mut Vec<DsmlEvent>) {
        let Some((wire, from)) = self.param_streamed.take() else { return };
        let (text, _) = lossy_from(body, from, true);
        let mut fragment = json_string_inner(&text);
        fragment.push('"');
        events.push(DsmlEvent::ToolCallArgs { index: wire, fragment });
    }

    /// `length_cut`: the stream ended because the token cap
    /// (max_tokens / context) was hit, not because the model emitted
    /// EOS. See case 2 below.
    pub fn finish(&mut self, length_cut: bool) -> Vec<DsmlEvent> {
        let mut events = Vec::new();
        // End-of-stream cleanup. There are three cases:
        //
        // 1. Clean end (Mode::Text + no open frames): flush pending tail
        //    bytes as text. The normal-path case.
        //
        // 2. Mid-stream EOS inside an open DSML frame (Mode::Text +
        //    frames non-empty, or Mode in {OpenHeader, CloseHeader,
        //    ParameterBody}): the model dropped the closing tags during
        //    a long generation (its attention degrades past ~2000 tokens
        //    of tool-call output). Port of
        //    upstream ds4's `try_repair_dsml` (0ffaabd, 596f49c,
        //    20df6c7, guards from 7bcc4e8): instead of failing the
        //    turn, finalize the in-flight parameter into the open
        //    invoke, emit a ToolCall for each recoverable open invoke,
        //    and close the tool_calls block. Upstream measured 100%
        //    repair success in production (0 finish=error across 156+
        //    requests).
        //    NOT on a length cut: there the in-flight call stops at an
        //    arbitrary byte (half a file body, half a shell command),
        //    and repairing it would hand the client a truncated call
        //    as complete. It is dropped and `cut_by_length` set; calls
        //    closed before the cut were already emitted and stand.
        //
        // 3. Repair impossible (no recoverable invoke): fall back to
        //    the pre-repair behavior — flush whatever bytes we have as
        //    plain text (so letta gets a non-empty turn instead of
        //    "Empty LLM response" + retry) and mark the turn malformed
        //    so the handler reports finish_reason=internal_error.
        //
        // Think-boundary guard (upstream 7bcc4e8 guard a): upstream's
        // text-level repair had to explicitly ignore DSML tags before
        // the last `</think>` — DSML *quoted inside reasoning* would
        // otherwise inflate the tag counts and trigger false-positive
        // repairs. Our architecture enforces that guard upstream of
        // the scanner, twice over:
        //   1. The engine worker tracks `in_think` off the dedicated
        //      TOK_THINK_BEGIN / TOK_THINK_END special tokens and tags
        //      every chunk with `reasoning: in_think`
        //      (engine_worker.rs); both scanner call sites
        //      (`accumulate()` and the SSE stream loop in
        //      openai/handler.rs) `continue` on reasoning chunks
        //      BEFORE calling `push_token` — think-internal tokens
        //      never reach the scanner at all.
        //   2. The scanner is TOK_DSML-driven, not byte-driven: DSML
        //      markup *quoted as text* (in thinking or anywhere else)
        //      BPE-encodes to regular tokens, never opens a frame, and
        //      therefore can neither trigger nor distort repair. See
        //      the module docs and `think_quoted_dsml_text_is_inert`.
        //
        // Extra-closing-tags guard (upstream 7bcc4e8 guard b): upstream
        // counted opens minus closes with size_t arithmetic and had to
        // refuse repair when closes outnumbered opens (the subtraction
        // underflowed and appended a huge suffix). Our scanner tracks
        // nesting structurally with a frame stack, so a "negative"
        // count cannot exist by construction: an orphan closing tag
        // finds no matching open frame in `dispatch_close`, marks the
        // turn malformed there, and `finish()` only ever repairs
        // frames that were genuinely opened. No subtraction anywhere.
        //
        // The recovered bytes are guaranteed not to contain literal
        // `｜DSML｜` chars (the markers themselves were consumed by
        // TOK_DSML transitions and stripped from tail).
        let in_open_frame = !self.frames.is_empty();
        let mid_tag = matches!(
            self.mode,
            Mode::OpenHeader | Mode::CloseHeader | Mode::ParameterBody
        );
        if self.mode == Mode::Text && !in_open_frame {
            // Case 1: clean end.
            if !self.tail.is_empty() {
                let drained = std::mem::take(&mut self.tail);
                events.push(DsmlEvent::Text(drained));
            }
        } else if in_open_frame || mid_tag {
            self.repair_truncated(length_cut, &mut events);
        }
        self.mode = Mode::Done;
        events
    }

    /// Case 2/3 of `finish()`: EOS arrived mid-DSML. Try to repair
    /// (upstream semantics: append missing closing tags in reverse
    /// nesting order parameter → invoke → tool_calls, then verify the
    /// result parses); fall back to the malformed flush when no valid
    /// invoke can be recovered. With `length_cut` an opened invoke is
    /// dropped instead of repaired (see `finish()` case 2).
    fn repair_truncated(&mut self, length_cut: bool, events: &mut Vec<DsmlEvent>) {
        // Snapshot the raw buffered bytes first — the fallback path
        // flushes them as text so letta gets a non-empty turn (the
        // pre-repair behavior).
        let mut recovered_snapshot: Vec<u8> = Vec::new();
        recovered_snapshot.extend_from_slice(&self.buf);
        recovered_snapshot.extend_from_slice(&self.tail);

        // Guard b (7bcc4e8): closing tags outnumbered opening tags at
        // some point in this turn. That is corruption, not truncation
        // — refuse to fabricate a repair.
        if self.saw_orphan_close {
            self.malformed = true;
            self.frames.clear();
            self.current_param = None;
            self.param_streamed = None;
            self.buf.clear();
            self.tail.clear();
            if !recovered_snapshot.is_empty() {
                events.push(DsmlEvent::Text(recovered_snapshot));
            }
            tracing::warn!(
                "DSML stream ended mid-markup after orphan closing tags; \
                 refusing repair (closes outnumbered opens)"
            );
            return;
        }

        // Step 1: resolve the mode-specific in-flight state, i.e. the
        // implicit `</parameter>`.
        match self.mode {
            Mode::ParameterBody => {
                // Truncated mid-parameter-body: buf holds the body so
                // far, tail may hold a `<` / `</` lookahead that never
                // became a tag. Both are body bytes.
                let mut body = std::mem::take(&mut self.buf);
                body.extend(std::mem::take(&mut self.tail));
                if let Some((_, _, slot)) = self.current_param.as_mut() {
                    *slot = body;
                }
                self.finalize_current_param(events);
            }
            Mode::CloseHeader => {
                // Truncated inside a `</｜DSML｜…` header. If we came
                // from ParameterBody the body was already stashed into
                // current_param; the partial header text in buf is
                // markup, not content — drop it.
                self.buf.clear();
                self.tail.clear();
                self.finalize_current_param(events);
            }
            Mode::OpenHeader => {
                // Truncated inside a `<｜DSML｜…` header. The tag never
                // completed (no `name="…"` guaranteed, no body) — drop
                // the partial header and repair the frames below it.
                tracing::warn!(
                    header = %String::from_utf8_lossy(&self.buf),
                    "DSML stream truncated mid open-tag header; dropping partial tag"
                );
                self.buf.clear();
                self.tail.clear();
            }
            Mode::Text => {
                // Truncated between tags inside an open frame. Route
                // any held-back tail like regular inter-tag text
                // (hallucination capture or drop).
                self.flush_tail_to_current_mode(events);
            }
            Mode::Done => {}
        }

        // Step 2: did any invoke ever open? Distinguishes truncation
        // (repairable) from a hallucinated `<tool_calls>` block that
        // wraps plain prose (strip tags, return prose — upstream
        // 596f49c/20df6c7 mode 3).
        let mut had_tool_calls_frame = false;
        let mut any_invoke_opened = self.tool_calls_emitted > 0;
        for f in &self.frames {
            match f {
                Frame::Invoke { .. } => any_invoke_opened = true,
                Frame::ToolCalls { next_invoke_index } => {
                    had_tool_calls_frame = true;
                    if *next_invoke_index > 0 {
                        any_invoke_opened = true;
                    }
                }
            }
        }

        if length_cut && any_invoke_opened {
            // Token cap hit inside a tool call: drop the open frames and
            // the partial body (markup / argument bytes, not content).
            // No ToolCallsEnd: the block did not close.
            let dropped = self
                .frames
                .iter()
                .filter(|f| matches!(f, Frame::Invoke { .. }))
                .count();
            self.frames.clear();
            self.cut_by_length = true;
            tracing::warn!(
                dropped,
                kept = self.tool_calls_emitted,
                "token cap cut a DSML tool call block; dropping the \
                 truncated call instead of repairing it (finish_reason=length)"
            );
            return;
        }

        // Step 3: implicit `</invoke>` for every open invoke frame
        // (reverse nesting order), then the implicit `</tool_calls>`.
        let emitted_before = self.tool_calls_emitted;
        self.close_open_invokes(events);
        self.frames.clear();

        if self.tool_calls_emitted > 0 {
            // Repair succeeded — at least one structurally valid tool
            // call this turn (recovered now or streamed earlier).
            events.push(DsmlEvent::ToolCallsEnd);
            tracing::warn!(
                recovered = self.tool_calls_emitted - emitted_before,
                total = self.tool_calls_emitted,
                "repaired unterminated DSML tool call block \
                 (appended missing closing tags)"
            );
        } else if had_tool_calls_frame && !any_invoke_opened {
            // Hallucinated tool_calls: the block never contained an
            // invoke. Strip the tags and surface the captured inner
            // text as plain content; NOT an error (upstream 20df6c7).
            let halluc = std::mem::take(&mut self.halluc_buf);
            tracing::warn!(
                bytes = halluc.len(),
                "DSML stream ended inside a tool_calls block with no \
                 invoke; treating block contents as plain text"
            );
            if !halluc.is_empty() {
                events.push(DsmlEvent::Text(halluc));
            }
        } else {
            // Unrecoverable (e.g. open invoke with an empty name, or
            // a parameter with no enclosing invoke). Pre-repair
            // behavior: flush recovered bytes as text + flag malformed
            // so the handler reports a retryable error.
            self.malformed = true;
            if !recovered_snapshot.is_empty() {
                tracing::warn!(
                    bytes = recovered_snapshot.len(),
                    "DSML stream ended mid-markup and repair found no \
                     valid invoke; flushing partial bytes as text to \
                     avoid empty response"
                );
                events.push(DsmlEvent::Text(recovered_snapshot));
            } else {
                tracing::warn!(
                    "DSML stream ended mid-markup with no buffered bytes \
                     and no recoverable invoke; reporting malformed so \
                     handler returns retryable error"
                );
            }
        }
    }

    /// Finalize the in-flight `current_param` (if any) into the
    /// innermost open invoke frame. No-op when there is no pending
    /// parameter; the parameter is dropped when no invoke frame is
    /// open to receive it.
    fn finalize_current_param(&mut self, events: &mut Vec<DsmlEvent>) {
        if let Some((name, is_string, body_bytes)) = self.current_param.take() {
            let was_streamed = self.param_streamed.is_some();
            self.end_param_stream(&body_bytes, events);
            let body_str = if self.param_raw {
                String::from_utf8_lossy(&body_bytes).into_owned()
            } else if is_string {
                dsml_param_decode_string(&String::from_utf8_lossy(&body_bytes))
            } else {
                dsml_param_decode_json_literal(&String::from_utf8_lossy(&body_bytes))
            };
            if let Some(Frame::Invoke { params, wire, n_sent, .. }) = self.frames.last_mut() {
                params.push((name, is_string, body_str));
                if let (Some(w), false) = (*wire, was_streamed) {
                    // A value that is not streamed (JSON, or V4-Flash
                    // markup): key and value in one piece, now.
                    let (k, _, v) = params.last().unwrap();
                    let mut fragment = param_key_fragment(*n_sent, k);
                    fragment.push_str(&param_value_json(is_string, v));
                    *n_sent += 1;
                    events.push(DsmlEvent::ToolCallArgs { index: w, fragment });
                }
            }
        }
    }

    /// The closing events of a popped invoke: the end of its streamed
    /// arguments (when started), then the whole call.
    fn emit_tool_call(&mut self, index: u32, id: String, name: String, params: &[(String, bool, String)], wire: Option<u32>, n_sent: u32, events: &mut Vec<DsmlEvent>) {
        let index = match wire {
            Some(w) => {
                let fragment = if n_sent == 0 { "{}" } else { "}" };
                events.push(DsmlEvent::ToolCallArgs { index: w, fragment: fragment.into() });
                w
            }
            None if self.stream_calls => {
                self.next_wire += 1;
                self.next_wire - 1
            }
            None => index,
        };
        events.push(DsmlEvent::ToolCall { index, id, name, arguments: params_to_json(params) });
        self.tool_calls_emitted += 1;
    }

    /// Pop every open `Frame::Invoke` off the stack (innermost first)
    /// and emit a ToolCall for each one that has a non-empty name.
    /// Used by repair paths: an explicit `</invoke>` goes through
    /// `dispatch_close` instead.
    fn close_open_invokes(&mut self, events: &mut Vec<DsmlEvent>) {
        while matches!(self.frames.last(), Some(Frame::Invoke { .. })) {
            if let Some(Frame::Invoke { index, id, name, params, wire, n_sent }) = self.frames.pop() {
                if name.is_empty() {
                    tracing::warn!(
                        index,
                        "dropping open DSML invoke with empty name during repair"
                    );
                    continue;
                }
                self.emit_tool_call(index, id, name, &params, wire, n_sent, events);
            }
        }
    }

    fn step(&mut self, tok: i32, bytes: &[u8], events: &mut Vec<DsmlEvent>) -> Vec<u8> {
        if self.mode == Mode::Done {
            return Vec::new();
        }

        // TOK_DSML is always a structural marker. Its bytes never
        // reach the output. The transition depends on `tail`.
        if tok == self.tok_dsml {
            return self.on_tok_dsml(bytes, events);
        }

        // Regular bytes — behaviour per mode.
        match self.mode {
            Mode::Text => self.consume_text_bytes(bytes, events),
            Mode::OpenHeader => self.consume_header_bytes(bytes, false, events),
            Mode::CloseHeader => self.consume_header_bytes(bytes, true, events),
            Mode::ParameterBody => self.consume_param_body_bytes(bytes),
            Mode::Done => Vec::new(),
        }
    }

    /// Handle a TOK_DSML token. The token's byte content is dropped
    /// regardless of context (it's purely structural — `bytes` is
    /// accepted as a parameter only to match the step() signature
    /// and is otherwise ignored).
    fn on_tok_dsml(&mut self, _bytes_ignored: &[u8], events: &mut Vec<DsmlEvent>) -> Vec<u8> {
        match self.mode {
            Mode::Text | Mode::ParameterBody => {
                // The tail tells us whether this is `<` (open) or
                // `</` (close). Trim that suffix from tail, treat any
                // remaining tail bytes appropriately, transition.
                let is_close = self.tail.ends_with(b"</");
                let is_open = !is_close && self.tail.ends_with(b"<");
                if is_close {
                    self.tail.truncate(self.tail.len() - 2);
                    self.flush_tail_to_current_mode(events);
                    // If we were accumulating a parameter body in buf,
                    // hand it off to current_param so the upcoming
                    // CloseHeader's "parameter>" tag can find it.
                    if self.mode == Mode::ParameterBody {
                        let body = std::mem::take(&mut self.buf);
                        if let Some((_, _, slot)) = self.current_param.as_mut() {
                            *slot = body;
                        }
                    }
                    self.mode = Mode::CloseHeader;
                    self.buf.clear();
                } else if is_open {
                    self.tail.truncate(self.tail.len() - 1);
                    if self.mode == Mode::Text && self.frames.is_empty() {
                        // The held newlines before the opener (see
                        // `consume_text_bytes`) are dropped, as the
                        // reference's matcher counts them.
                        let run = self.tail.iter().rev().take_while(|&&b| b == b'\n').count();
                        let keep = run - newlines_skipped_before(&self.recent_text, run, DSML_OPENER);
                        self.tail.truncate(self.tail.len() - run + keep);
                    }
                    self.flush_tail_to_current_mode(events);
                    if self.mode == Mode::ParameterBody {
                        // An opener inside a parameter body: the body is
                        // discarded below; what was streamed of it stands.
                        let body = std::mem::take(&mut self.buf);
                        self.end_param_stream(&body, events);
                    }
                    self.mode = Mode::OpenHeader;
                    self.buf.clear();
                } else {
                    // Stray TOK_DSML — neither `<` nor `</` preceded
                    // it. Flush tail as content (text or body), warn,
                    // and silently drop the DSML marker.
                    self.flush_tail_to_current_mode(events);
                    tracing::warn!(
                        mode = ?self.mode,
                        frames = self.frames.len(),
                        "stray TOK_DSML in stream (no preceding `<` or `</`); dropping the marker bytes"
                    );
                }
            }
            Mode::OpenHeader | Mode::CloseHeader => {
                // TOK_DSML inside a tag header is malformed. The only
                // valid headers are `tool_calls>`, `invoke ...>`,
                // `parameter ...>` — none contain DSML markers
                // internally. Log and drop.
                tracing::warn!(
                    mode = ?self.mode,
                    "TOK_DSML inside tag header; dropping"
                );
            }
            Mode::Done => {}
        }
        // TOK_DSML's bytes are NEVER content; always return empty so
        // the outer leftover-loop doesn't reprocess them as text.
        Vec::new()
    }

    /// Flush the `tail` buffer as content appropriate to the current
    /// mode (text emit, body append, or drop).
    fn flush_tail_to_current_mode(&mut self, events: &mut Vec<DsmlEvent>) {
        if self.tail.is_empty() {
            return;
        }
        let drained = std::mem::take(&mut self.tail);
        match self.mode {
            Mode::Text => {
                if self.frames.is_empty() {
                    events.push(DsmlEvent::Text(drained));
                } else if self.in_bare_tool_calls() {
                    // Inside <tool_calls> before any <invoke>: keep the
                    // bytes so a hallucinated block can be surfaced as
                    // plain text (see halluc_buf).
                    self.halluc_buf.extend(drained);
                }
                // else: inside an Invoke frame (or after invokes
                // started), between tags. Drop.
            }
            Mode::ParameterBody => {
                self.buf.extend(drained);
            }
            _ => {}
        }
    }

    /// True when the innermost open frame is a `<tool_calls>` block
    /// that has not opened any `<invoke>` yet — the only position
    /// where inter-tag text might be hallucinated prose we need to
    /// keep (rather than structural whitespace).
    fn in_bare_tool_calls(&self) -> bool {
        matches!(
            self.frames.last(),
            Some(Frame::ToolCalls {
                next_invoke_index: 0
            })
        )
    }

    fn consume_text_bytes(&mut self, bytes: &[u8], events: &mut Vec<DsmlEvent>) -> Vec<u8> {
        self.tail.extend_from_slice(bytes);
        let mut hold = tag_lookahead(&self.tail);
        if self.frames.is_empty() && hold < 2 {
            // Newlines right before a `<｜DSML｜` opener are dropped
            // (DeepSeek's reference parser: content keeps "text", not
            // "text\n\n", before a calls block), so hold them until the next
            // token shows whether an opener follows.
            hold += self.tail[..self.tail.len() - hold].iter().rev().take_while(|&&b| b == b'\n').count();
        }
        if self.tail.len() > hold {
            let emit: Vec<u8> = self.tail.drain(..self.tail.len() - hold).collect();
            if self.frames.is_empty() {
                note_recent(&mut self.recent_text, &emit);
                events.push(DsmlEvent::Text(emit));
            } else if self.in_bare_tool_calls() {
                // Possible hallucinated-block prose — keep it (see
                // halluc_buf). Discarded as soon as a real invoke
                // opens.
                self.halluc_buf.extend(emit);
            }
            // else: drop — we're between tags inside a frame.
        }
        Vec::new()
    }

    fn consume_header_bytes(
        &mut self,
        bytes: &[u8],
        is_close: bool,
        events: &mut Vec<DsmlEvent>,
    ) -> Vec<u8> {
        self.buf.extend_from_slice(bytes);
        if let Some(gt_pos) = self.buf.iter().position(|&b| b == b'>') {
            let head_str = String::from_utf8_lossy(&self.buf[..gt_pos]).into_owned();
            let leftover = self.buf[gt_pos + 1..].to_vec();
            self.buf.clear();
            if is_close {
                self.dispatch_close(&head_str, events);
            } else {
                self.dispatch_open(&head_str, events);
            }
            return leftover;
        }
        Vec::new()
    }

    fn consume_param_body_bytes(&mut self, bytes: &[u8]) -> Vec<u8> {
        // In ParameterBody, bytes accumulate into the param value.
        // Only the trailing `</` is held back (for the next TOK_DSML
        // check). Everything else goes to `buf` (the body).
        self.tail.extend_from_slice(bytes);
        let hold = tag_lookahead(&self.tail);
        if self.tail.len() > hold {
            let absorbed: Vec<u8> = self.tail.drain(..self.tail.len() - hold).collect();
            self.buf.extend(absorbed);
        }
        Vec::new()
    }

    /// Parse an opening-tag header (already with the leading
    /// `<｜DSML｜` stripped and the trailing `>` consumed). The
    /// header is one of: `tool_calls`, `invoke …`, `parameter …`.
    fn dispatch_open(&mut self, head: &str, events: &mut Vec<DsmlEvent>) {
        let trimmed = head.trim_start();
        if trimmed.starts_with("tool_calls") || trimmed.starts_with("calls") {  // V4-Flash `tool_calls`, V4.1 ` calls`
            self.halluc_buf.clear();
            self.frames.push(Frame::ToolCalls {
                next_invoke_index: 0,
            });
            self.mode = Mode::Text;
            return;
        }
        // V4.1 tag names carry a leading space (` calls`, ` invoke`,
        // ` parameter`); its attribute values are raw text (the V4.1
        // renderer escapes nothing, and DeepSeek's reference parser decodes
        // nothing). V4-Flash's are entity-escaped by `push_dsml_attr`.
        let raw = head.starts_with(' ');
        let attr = |name: &str| if raw { parse_attr_raw(trimmed, name) } else { parse_attr(trimmed, name) };
        if trimmed.starts_with("invoke") {
            // A real invoke: whatever text sat between <tool_calls>
            // and here was structural whitespace, not hallucinated
            // prose. Discard it.
            self.halluc_buf.clear();
            let name = attr("name").unwrap_or_default();
            let next_invoke_index = match self.frames.last_mut() {
                Some(Frame::ToolCalls { next_invoke_index }) => {
                    let i = *next_invoke_index;
                    *next_invoke_index += 1;
                    i
                }
                _ => 0,
            };
            let id = format!("call_{}", uuid::Uuid::now_v7().simple());
            let wire = (self.stream_calls && !name.is_empty()).then(|| {
                self.next_wire += 1;
                self.next_wire - 1
            });
            if let Some(index) = wire {
                events.push(DsmlEvent::ToolCallStart { index, id: id.clone(), name: name.clone() });
            }
            self.frames.push(Frame::Invoke {
                index: next_invoke_index,
                id,
                name,
                params: Vec::new(),
                wire,
                n_sent: 0,
            });
            self.mode = Mode::Text;
            return;
        }
        if trimmed.starts_with("parameter") {
            let name = attr("name").unwrap_or_default();
            let is_string = attr("string")
                .map(|s| s == "true")
                .unwrap_or(true);
            // A parameter still pending here (its close tag was unknown) is
            // replaced below; a streamed value of it ends with what it had.
            let pending = self.current_param.take().map(|(_, _, b)| b).unwrap_or_default();
            self.end_param_stream(&pending, events);
            // A V4.1 string value is the model's raw text: stream it. (JSON
            // values and V4-Flash markup go out whole when the parameter
            // ends: they are parsed / un-escaped first.)
            if raw && is_string {
                if let Some(Frame::Invoke { wire: Some(w), n_sent, .. }) = self.frames.last_mut() {
                    let mut fragment = param_key_fragment(*n_sent, &name);
                    fragment.push('"');
                    *n_sent += 1;
                    self.param_streamed = Some((*w, 0));
                    events.push(DsmlEvent::ToolCallArgs { index: *w, fragment });
                }
            }
            self.current_param = Some((name, is_string, Vec::new()));
            self.param_raw = raw;
            self.buf.clear();
            self.mode = Mode::ParameterBody;
            return;
        }
        tracing::warn!(head, "unknown DSML open tag; falling back to Text");
        self.malformed = true;
        self.mode = Mode::Text;
    }

    fn dispatch_close(&mut self, head: &str, events: &mut Vec<DsmlEvent>) {
        let trimmed = head.trim_start();
        if trimmed.starts_with("tool_calls") || trimmed.starts_with("calls") {  // V4-Flash `tool_calls`, V4.1 ` calls`
            // Repair (upstream 596f49c mode 2 — outer tags balanced,
            // inner tags dropped): finalize any in-flight parameter
            // and close any still-open invokes before closing the
            // block, so `…<parameter …>body</tool_calls>` still yields
            // the tool call.
            self.finalize_current_param(events);
            self.close_open_invokes(events);
            match self.frames.pop() {
                Some(Frame::ToolCalls { next_invoke_index })
                    if next_invoke_index == 0 && self.tool_calls_emitted == 0 =>
                {
                    // Hallucinated tool_calls: a closed block that
                    // never contained an invoke. Upstream (596f49c /
                    // 20df6c7) strips the tags and treats the contents
                    // as plain text rather than an error. Keep
                    // scanning in Text mode — the model is still
                    // producing prose.
                    let halluc = std::mem::take(&mut self.halluc_buf);
                    tracing::warn!(
                        bytes = halluc.len(),
                        "DSML tool_calls block closed with no invoke; \
                         treating block contents as plain text"
                    );
                    if !halluc.is_empty() {
                        events.push(DsmlEvent::Text(halluc));
                    }
                    self.mode = Mode::Text;
                }
                Some(_) => {
                    // Real block close.
                    self.halluc_buf.clear();
                    self.frames.clear();
                    events.push(DsmlEvent::ToolCallsEnd);
                    self.mode = Mode::Done;
                }
                None => {
                    // Orphan `</tool_calls>` — closes outnumber opens.
                    // Not a truncation pattern; record it so `finish()`
                    // refuses to fabricate a repair (7bcc4e8 guard b).
                    tracing::warn!(
                        "orphan </tool_calls> with no open block; repair disabled for this turn"
                    );
                    self.saw_orphan_close = true;
                    self.mode = Mode::Text;
                }
            }
            return;
        }
        if trimmed.starts_with("invoke") {
            // Repair (upstream mode 2): a missing `</parameter>` right
            // before `</invoke>` leaves current_param pending —
            // finalize it into this invoke first.
            self.finalize_current_param(events);
            if matches!(self.frames.last(), Some(Frame::Invoke { .. })) {
                if let Some(Frame::Invoke { index, id, name, params, wire, n_sent }) = self.frames.pop() {
                    self.emit_tool_call(index, id, name, &params, wire, n_sent, events);
                }
            } else {
                // Orphan `</invoke>` — no matching open frame. Don't
                // pop (it would swallow an enclosing ToolCalls frame,
                // the pre-fix behavior); record it so `finish()`
                // refuses to repair (7bcc4e8 guard b).
                tracing::warn!(
                    "orphan </invoke> with no open invoke; repair disabled for this turn"
                );
                self.saw_orphan_close = true;
            }
            self.mode = Mode::Text;
            return;
        }
        if trimmed.starts_with("parameter") {
            // Finalise the current parameter (body was stashed when
            // we left ParameterBody → CloseHeader).
            self.finalize_current_param(events);
            self.mode = Mode::Text;
            return;
        }
        tracing::warn!(head, "unknown DSML close tag; falling back to Text");
        self.malformed = true;
        self.mode = Mode::Text;
    }
}

impl Default for DsmlScanner {
    fn default() -> Self {
        // For tests that don't have a vocab: 128825 is the V4-Flash
        // value. Callers in production pass it explicitly via `new()`.
        Self::new(128825)
    }
}

const DSML_OPENER: &[u8] = "<\u{ff5c}DSML\u{ff5c}".as_bytes();
const THINK_CLOSER: &[u8] = b"</think>";

/// Keep the last 16 bytes of a text stream.
fn note_recent(recent: &mut Vec<u8>, emitted: &[u8]) {
    recent.extend_from_slice(emitted);
    if recent.len() > 16 {
        recent.drain(..recent.len() - 16);
    }
}

/// How many of the `run` newlines right before `marker` DeepSeek's
/// reference parser drops (`MatchState::NewlinesAndString`): all of them,
/// except that a newline arriving while the text before it is a partial
/// match of `marker` (it ends in a non-empty proper prefix, e.g. `<`)
/// resets the match without being counted. `before` = the bytes just before
/// the run.
fn newlines_skipped_before(before: &[u8], run: usize, marker: &[u8]) -> usize {
    let partial = (1..marker.len()).any(|k| before.ends_with(&marker[..k]));
    if run > 0 && partial {
        run - 1
    } else {
        run
    }
}

/// Largest number of trailing bytes in `b` that are a strict prefix
/// of `</` — i.e. could be the start of a closing tag waiting for
/// TOK_DSML. Returns 0, 1 (just `<`), or 2 (`</`).
fn tag_lookahead(b: &[u8]) -> usize {
    if b.ends_with(b"</") {
        2
    } else if b.ends_with(b"<") {
        1
    } else {
        0
    }
}

fn parse_attr(header: &str, attr: &str) -> Option<String> {
    parse_attr_raw(header, attr).map(|v| dsml_attr_decode(&v))
}

fn parse_attr_raw(header: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=\"");
    let start = header.find(&needle)? + needle.len();
    let rest = &header[start..];
    let end_rel = rest.find('"')?;
    Some(rest[..end_rel].to_string())
}

fn dsml_attr_decode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '&' {
            let mut peek = String::new();
            for _ in 0..5 {
                match it.peek() {
                    Some(&ch) => {
                        peek.push(ch);
                        it.next();
                        if ch == ';' {
                            break;
                        }
                    }
                    None => break,
                }
            }
            match peek.as_str() {
                "amp;" => out.push('&'),
                "lt;" => out.push('<'),
                "gt;" => out.push('>'),
                "quot;" => out.push('"'),
                _ => {
                    out.push('&');
                    out.push_str(&peek);
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Inverse of [`push_dsml_parameter_text`], and nothing more: the only escape
/// a string parameter body ever carries is the defanged closing tag. Bodies
/// are otherwise raw (template line 251; the upstream convention unescapes
/// only this sequence), so general entity decoding -- as for attribute values
/// -- would turn a literal `&lt;` in, say, a Write tool call's HTML into `<`.
fn dsml_param_decode_string(s: &str) -> String {
    s.replace("&lt;/\u{ff5c}DSML\u{ff5c}parameter>", "</\u{ff5c}DSML\u{ff5c}parameter>")
}

fn dsml_param_decode_json_literal(s: &str) -> String {
    s.replace("\\u003c", "<")
}

/// A parameter's value in the call's `arguments`: a string, or (for
/// `string="false"`) the JSON it parses to -- a JSON string of the raw body
/// when it does not parse.
fn param_value(is_string: bool, body: &str) -> serde_json::Value {
    if is_string {
        return serde_json::Value::String(body.to_string());
    }
    serde_json::from_str::<serde_json::Value>(body.trim()).unwrap_or_else(|_| serde_json::Value::String(body.to_string()))
}

fn params_to_json(params: &[(String, bool, String)]) -> String {
    let mut map = serde_json::Map::new();
    for (k, is_string, body) in params {
        map.insert(k.clone(), param_value(*is_string, body));
    }
    serde_json::Value::Object(map).to_string()
}

/// [`param_value`] as [`params_to_json`] writes it.
fn param_value_json(is_string: bool, body: &str) -> String {
    param_value(is_string, body).to_string()
}

/// The streamed text that opens parameter number `n_sent` of a call:
/// `{"key":` for the first, `,"key":` after.
fn param_key_fragment(n_sent: u32, key: &str) -> String {
    let mut s = String::from(if n_sent == 0 { "{" } else { "," });
    s.push_str(&serde_json::Value::String(key.to_string()).to_string());
    s.push(':');
    s
}

/// `s` as the inside of a JSON string (serde_json's escapes, no quotes).
fn json_string_inner(s: &str) -> String {
    let q = serde_json::Value::String(s.to_string()).to_string();
    q[1..q.len() - 1].to_string()
}

/// `String::from_utf8_lossy(body)` taken in steps: the text of
/// `body[from..]` and how far it reached. Unless `last`, an incomplete
/// sequence at the end is left for the next step (the bytes that complete it
/// have not arrived).
fn lossy_from(body: &[u8], mut from: usize, last: bool) -> (String, usize) {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(&body[from..]) {
            Ok(s) => {
                out.push_str(s);
                return (out, body.len());
            }
            Err(e) => {
                let valid = from + e.valid_up_to();
                out.push_str(std::str::from_utf8(&body[from..valid]).unwrap());
                match e.error_len() {
                    Some(n) => {
                        out.push('\u{fffd}');
                        from = valid + n;
                    }
                    None if last => {
                        out.push('\u{fffd}');
                        return (out, body.len());
                    }
                    None => return (out, valid),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Output splitter: reasoning vs content, then the scanner.
// ---------------------------------------------------------------------------

/// One piece of an assistant turn as the client sees it.
#[derive(Debug, Clone)]
pub enum SplitEvent {
    /// `reasoning_content` bytes (not UTF-8-validated, like `DsmlEvent::Text`).
    Reasoning(Vec<u8>),
    /// Content / tool calls, from the DSML scanner.
    Dsml(DsmlEvent),
}

/// Any id that is not the DSML token, for bytes we feed the scanner ourselves.
const SYNTHETIC_TOKEN: i32 = i32::MIN;

/// Splits the worker's chunk stream (each chunk tagged `reasoning` = the
/// worker's `in_think`) into reasoning and content the way DeepSeek's
/// reference output parser (deepseek-recipe `stream/state_machine.rs`) does,
/// then drives the DSML scanner with the content. Shared by the
/// non-streaming (`engine_worker::accumulate`) and SSE
/// (`handler::drive_sse_stream`) paths so both give the same message.
///
/// The reference's rules, on the special tokens the worker sees:
/// * reasoning drops its leading newlines and the newlines right before
///   `</think>` (newlines at the end of a stream with no `</think>` stay);
/// * a `<｜DSML｜` opener INSIDE the reasoning ends it and starts the tool
///   calls there (the model skipped `</think>`); the newlines before it are
///   dropped;
/// * content drops its leading newlines (and, in the scanner, the newlines
///   right before a calls block);
/// * once content has started, a later `<think>` does not re-open
///   reasoning (the reference reads it as text; the worker suppresses the
///   token's own bytes, so it is simply dropped here).
pub struct OutputSplitter {
    scanner: DsmlScanner,
    tok_dsml: i32,
    /// Reasoning is over (content or a tool call started).
    reasoning_done: bool,
    /// No reasoning byte kept yet: leading newlines are dropped.
    reasoning_leading: bool,
    /// Trailing reasoning bytes that may still be dropped: `\n*` or `\n*<`.
    reasoning_held: Vec<u8>,
    /// The last few reasoning bytes emitted (for `newlines_skipped_before`).
    reasoning_recent: Vec<u8>,
    /// No content byte kept yet: leading newlines are dropped.
    content_leading: bool,
}

impl OutputSplitter {
    /// `start_in_tool_calls`: see [`DsmlScanner::new_in_tool_calls`].
    pub fn new(tok_dsml: i32, start_in_tool_calls: bool) -> Self {
        let scanner = if start_in_tool_calls { DsmlScanner::new_in_tool_calls(tok_dsml) } else { DsmlScanner::new(tok_dsml) };
        Self {
            scanner,
            tok_dsml,
            reasoning_done: false,
            reasoning_leading: true,
            reasoning_held: Vec::new(),
            reasoning_recent: Vec::new(),
            content_leading: true,
        }
    }

    pub fn scanner(&self) -> &DsmlScanner {
        &self.scanner
    }

    /// See [`DsmlScanner::stream_tool_calls`].
    pub fn stream_tool_calls(mut self, on: bool) -> Self {
        self.scanner = self.scanner.stream_tool_calls(on);
        self
    }

    pub fn push(&mut self, token_id: i32, bytes: &[u8], reasoning: bool) -> Vec<SplitEvent> {
        let mut out = Vec::new();
        if reasoning && !self.reasoning_done {
            if token_id == self.tok_dsml && self.reasoning_held.ends_with(b"<") {
                // A tool call straight out of the reasoning; the newlines
                // before its opener are dropped.
                let run = self.reasoning_held.len() - 1;
                let keep = run - newlines_skipped_before(&self.reasoning_recent, run, DSML_OPENER);
                if keep > 0 {
                    out.push(SplitEvent::Reasoning(self.reasoning_held[..keep].to_vec()));
                }
                self.reasoning_held.clear();
                self.reasoning_done = true;
                self.content_leading = false;
                self.feed_scanner(SYNTHETIC_TOKEN, b"<", &mut out);
                self.feed_scanner(token_id, bytes, &mut out);
            } else {
                // Includes a stray DSML token: the reference reads its bytes
                // as reasoning text.
                self.push_reasoning(bytes, &mut out);
            }
            return out;
        }
        if !self.reasoning_done {
            // First content: the reasoning ended with `</think>`. Newlines
            // directly before it are dropped; a held `<` (and the newlines
            // before it) was reasoning text after all.
            self.reasoning_done = true;
            let held = std::mem::take(&mut self.reasoning_held);
            if held.ends_with(b"<") {
                out.push(SplitEvent::Reasoning(held));
            } else {
                let keep = held.len() - newlines_skipped_before(&self.reasoning_recent, held.len(), THINK_CLOSER);
                if keep > 0 {
                    out.push(SplitEvent::Reasoning(held[..keep].to_vec()));
                }
            }
        }
        let mut bytes = bytes;
        if self.content_leading && token_id != self.tok_dsml {
            let n = bytes.iter().take_while(|&&b| b == b'\n').count();
            bytes = &bytes[n..];
            if bytes.is_empty() {
                return out;
            }
        }
        self.content_leading = false;
        self.feed_scanner(token_id, bytes, &mut out);
        out
    }

    /// End of the stream (`length_cut`: see [`DsmlScanner::finish`]).
    pub fn finish(&mut self, length_cut: bool) -> Vec<SplitEvent> {
        let mut out = Vec::new();
        if !self.reasoning_held.is_empty() {
            out.push(SplitEvent::Reasoning(std::mem::take(&mut self.reasoning_held)));
        }
        out.extend(self.scanner.finish(length_cut).into_iter().map(SplitEvent::Dsml));
        out
    }

    fn push_reasoning(&mut self, bytes: &[u8], out: &mut Vec<SplitEvent>) {
        for &b in bytes {
            if self.reasoning_leading && b == b'\n' {
                continue;
            }
            self.reasoning_leading = false;
            self.reasoning_held.push(b);
        }
        let h = &self.reasoning_held;
        let mut keep = h.len();
        if keep > 0 && h[keep - 1] == b'<' {
            keep -= 1;
        }
        while keep > 0 && h[keep - 1] == b'\n' {
            keep -= 1;
        }
        if keep > 0 {
            let emit: Vec<u8> = self.reasoning_held.drain(..keep).collect();
            note_recent(&mut self.reasoning_recent, &emit);
            out.push(SplitEvent::Reasoning(emit));
        }
    }

    fn feed_scanner(&mut self, token_id: i32, bytes: &[u8], out: &mut Vec<SplitEvent>) {
        out.extend(self.scanner.push_token(token_id, bytes).into_iter().map(SplitEvent::Dsml));
    }
}

/// Convenience for the non-streaming path: take a token-id stream and
/// fully-decoded byte payload-per-token, run the scanner to
/// completion, and return the final event vector.
pub fn tool_calls_from_events(events: Vec<DsmlEvent>) -> Vec<ToolCall> {
    use crate::openai::types::ToolCallFunction;
    events
        .into_iter()
        .filter_map(|ev| {
            if let DsmlEvent::ToolCall {
                id,
                name,
                arguments,
                ..
            } = ev
            {
                Some(ToolCall {
                    id,
                    kind: "function".into(),
                    function: ToolCallFunction { name, arguments },
                })
            } else {
                None
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Synthetic vocab: token IDs map to ASCII bytes by convention.
    // Token 0 = TOK_DSML (with bytes `｜DSML｜`).
    // Token N (N>0) = bytes derived from the lower 7 bits as ASCII.
    // Tests construct sequences directly with bytes.

    const TOK_DSML_TEST: i32 = 999;

    // ---- renderer: the deliberate deviations from the chat template -----
    //
    // The golden corpus (`tests/tool_prompt_goldens.rs`) proves the renderer
    // is byte-identical to the template everywhere it is exercised. These
    // four tests pin the places where it deliberately is NOT, so dropping or
    // widening one is a test failure rather than a silent change.

    fn call(name: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: "call_1".into(),
            kind: "function".into(),
            function: crate::openai::types::ToolCallFunction {
                name: name.into(),
                arguments: arguments.into(),
            },
        }
    }

    /// DEVIATION 1. The template writes `name="' + func['name'] + '"` raw;
    /// we entity-escape `& < > "` in both the tool name and the parameter
    /// keys so neither can close the attribute.
    #[test]
    fn dsml_attr_escaping_is_a_deliberate_deviation() {
        let s = render_tool_calls_in_history(&[call(
            "a&b<c>\"d",
            r#"{"k&<>\"y": "v"}"#,
        )]);
        assert!(
            s.contains(r#"invoke name="a&amp;b&lt;c&gt;&quot;d""#),
            "tool name not escaped: {s}"
        );
        assert!(
            s.contains(r#"parameter name="k&amp;&lt;&gt;&quot;y""#),
            "parameter key not escaped: {s}"
        );
        // The template would have emitted these raw — spelled out so the
        // deviation is visible at the diff:
        assert!(!s.contains(r#"name="a&b<c>"#));
        // A name with none of the four characters is byte-identical to the
        // template, which is why the golden corpus still passes.
        let plain = render_tool_calls_in_history(&[call("search_repo", r#"{"pattern": "x"}"#)]);
        assert!(plain.contains(r#"invoke name="search_repo""#));
        assert!(plain.contains(r#"parameter name="pattern" string="true">x<"#));
    }

    /// DEVIATION 2. A string parameter body may not carry the literal
    /// closing tag; it is rewritten to `&lt;/｜DSML｜parameter>`. A JSON
    /// (`string="false"`) body gets the JSON-escape form instead, so the
    /// value still parses.
    #[test]
    fn dsml_parameter_body_defangs_the_closing_tag() {
        let end = "</\u{ff5c}DSML\u{ff5c}parameter>";
        let payload = format!("before{end}after");
        let s = render_tool_calls_in_history(&[call(
            "bash",
            &serde_json::json!({ "command": payload }).to_string(),
        )]);
        assert!(s.contains("before&lt;/\u{ff5c}DSML\u{ff5c}parameter>after"), "{s}");
        // Exactly the closing tags WE emitted survive: one per parameter.
        assert_eq!(s.matches(end).count(), 1);
        // JSON-valued parameters use the \u003c escape so the value still
        // parses as JSON on the way back in.
        let s2 = render_tool_calls_in_history(&[call(
            "bash",
            &serde_json::json!({ "argv": [payload] }).to_string(),
        )]);
        assert!(s2.contains("\\u003c/\u{ff5c}DSML\u{ff5c}parameter>after"), "{s2}");
        assert_eq!(s2.matches(end).count(), 1);
    }

    /// A string parameter decodes exactly the one escape the renderer adds:
    /// literal entities in the model's argument (HTML, XML, shell) survive.
    #[test]
    fn dsml_string_param_decodes_only_the_defanged_closing_tag() {
        let end = "</\u{ff5c}DSML\u{ff5c}parameter>";
        let raw = format!("<p>a &lt; b &amp;&amp; c &gt; d &quot;q&quot;</p> x{end}y");
        let mut rendered = String::new();
        push_dsml_parameter_text(&mut rendered, &raw);
        assert_eq!(dsml_param_decode_string(&rendered), raw);
        assert_eq!(dsml_param_decode_string("if (a &lt; b) {}"), "if (a &lt; b) {}");
    }

    /// DEVIATION 4 lives in `prompt.rs`; DEVIATION 3 (`</tool_result>`) is
    /// pinned by `prompt::tests::tool_result_body_is_literal_except_closing_sentinel`.
    /// This one pins the float formatting that makes `to_json_hf` match
    /// `json.dumps` rather than `serde_json::to_string`.
    #[test]
    fn to_json_hf_matches_python_float_repr() {
        let cases = [
            ("1e30", "1e+30"),
            ("1e-7", "1e-07"),
            ("1e-6", "1e-06"),
            ("1e9", "1000000000.0"),
            ("1e15", "1000000000000000.0"),
            ("1e16", "1e+16"),
            ("1e17", "1e+17"),
            ("1.5e-5", "1.5e-05"),
            ("1e-5", "1e-05"),
            ("1e-4", "0.0001"),
            ("0.0001", "0.0001"),
            ("3.14", "3.14"),
            ("-2.5e-8", "-2.5e-08"),
            ("1e100", "1e+100"),
            ("0.0", "0.0"),
            ("-0.0", "-0.0"),
            ("2.0", "2.0"),
            // Integers stay integers — `json.dumps(120000)` is "120000".
            ("120000", "120000"),
        ];
        for (input, want) in cases {
            let v: serde_json::Value = serde_json::from_str(input).expect(input);
            assert_eq!(to_json_hf(&v), want, "input {input}");
        }
        // Separators, too: `", "` and `": "`, not serde's `","`/`":"`.
        let v: serde_json::Value =
            serde_json::from_str(r#"{"a": [1, 2], "b": {"c": 1e-6}}"#).unwrap();
        assert_eq!(to_json_hf(&v), r#"{"a": [1, 2], "b": {"c": 1e-06}}"#);
    }

    /// Feed a sequence of (tok, bytes) pairs to the scanner and
    /// collect all events.
    fn drive(seq: &[(i32, &[u8])]) -> Vec<DsmlEvent> {
        drive_sc(seq).0
    }

    /// Like `drive` but also returns the scanner so tests can inspect
    /// `saw_malformed()`. The stream ends with EOS.
    fn drive_sc(seq: &[(i32, &[u8])]) -> (Vec<DsmlEvent>, DsmlScanner) {
        drive_sc_end(seq, false)
    }

    /// `drive_sc` with the stream ended by the token cap (finish=Length).
    fn drive_sc_end(seq: &[(i32, &[u8])], length_cut: bool) -> (Vec<DsmlEvent>, DsmlScanner) {
        let mut sc = DsmlScanner::new(TOK_DSML_TEST);
        let mut out = Vec::new();
        for &(t, b) in seq {
            out.extend(sc.push_token(t, b));
        }
        out.extend(sc.finish(length_cut));
        (out, sc)
    }

    /// Collect all Text-event bytes.
    fn all_text(ev: &[DsmlEvent]) -> Vec<u8> {
        ev.iter()
            .filter_map(|e| {
                if let DsmlEvent::Text(b) = e {
                    Some(b.clone())
                } else {
                    None
                }
            })
            .flatten()
            .collect()
    }

    /// Collect all (name, arguments) pairs from ToolCall events.
    fn all_calls(ev: &[DsmlEvent]) -> Vec<(String, String)> {
        ev.iter()
            .filter_map(|e| {
                if let DsmlEvent::ToolCall {
                    name, arguments, ..
                } = e
                {
                    Some((name.clone(), arguments.clone()))
                } else {
                    None
                }
            })
            .collect()
    }

    /// DeepSeek-V4.1 emits the same DSML markup with a leading space in the
    /// tag names and ` calls` as the block name (`encoding/encoding.py`).
    #[test]
    fn v41_leading_space_tag_names_parse() {
        const D: &[u8] = b"\xef\xbd\x9cDSML\xef\xbd\x9c";
        let ev = drive(&[
            (1, b"Reading.\n\n<"),
            (TOK_DSML_TEST, D),
            (1, b" calls>\n<"),
            (TOK_DSML_TEST, D),
            (1, b" invoke name=\"read_file\">\n<"),
            (TOK_DSML_TEST, D),
            (1, b" parameter name=\"path\" string=\"true\">a.rs</"),
            (TOK_DSML_TEST, D),
            (1, b" parameter>\n<"),
            (TOK_DSML_TEST, D),
            (1, b" parameter name=\"lines\" string=\"false\">3</"),
            (TOK_DSML_TEST, D),
            (1, b" parameter>\n</"),
            (TOK_DSML_TEST, D),
            (1, b" invoke>\n</"),
            (TOK_DSML_TEST, D),
            (1, b" calls>"),
        ]);
        let calls: Vec<(String, String)> = ev
            .iter()
            .filter_map(|e| match e {
                DsmlEvent::ToolCall { name, arguments, .. } => Some((name.clone(), arguments.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1, "events: {ev:?}");
        assert_eq!(calls[0].0, "read_file");
        let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["path"], "a.rs");
        assert_eq!(args["lines"], 3);
        assert!(ev.iter().any(|e| matches!(e, DsmlEvent::ToolCallsEnd)));
        let text: Vec<u8> = ev.iter().filter_map(|e| if let DsmlEvent::Text(b) = e { Some(b.clone()) } else { None }).flatten().collect();
        // The newlines before the opener are dropped (as by the reference parser).
        assert_eq!(text, b"Reading.".to_vec(), "prose before the block");
    }

    #[test]
    fn plain_text_pass_through() {
        let ev = drive(&[(1, b"hello world")]);
        assert_eq!(ev.len(), 1);
        match &ev[0] {
            DsmlEvent::Text(b) => assert_eq!(b.as_slice(), b"hello world"),
            other => panic!("unexpected {:?}", other),
        }
    }

    #[test]
    fn stray_tok_dsml_dropped() {
        let ev = drive(&[(1, b"hello "), (TOK_DSML_TEST, b"\xef\xbd\x9cDSML\xef\xbd\x9c"), (1, b" world")]);
        // The stray TOK_DSML's bytes must NOT appear in the output.
        let combined: Vec<u8> = ev
            .iter()
            .filter_map(|e| if let DsmlEvent::Text(b) = e { Some(b.clone()) } else { None })
            .flatten()
            .collect();
        assert_eq!(combined, b"hello  world".to_vec());
        // No tool_call event.
        assert!(!ev.iter().any(|e| matches!(e, DsmlEvent::ToolCall { .. })));
    }

    #[test]
    fn single_tool_call() {
        // "<｜DSML｜tool_calls>" then "<｜DSML｜invoke name=\"bash\">" then
        // "<｜DSML｜parameter name=\"cmd\" string=\"true\">ls</｜DSML｜parameter>"
        // then "</｜DSML｜invoke>" then "</｜DSML｜tool_calls>"
        //
        // We model TOK_DSML's bytes as the actual `｜DSML｜` UTF-8
        // (10 bytes) — the scanner must drop them regardless.
        let dsml_bytes: &[u8] = b"\xef\xbd\x9cDSML\xef\xbd\x9c";
        let ev = drive(&[
            (1, b"Sure! "),
            (1, b"<"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"tool_calls>\n<"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"invoke name=\"bash\">\n<"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"parameter name=\"cmd\" string=\"true\">ls -la</"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"parameter>\n</"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"invoke>\n</"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"tool_calls>"),
        ]);
        // No literal `｜DSML｜` bytes anywhere in Text events.
        for e in &ev {
            if let DsmlEvent::Text(b) = e {
                assert!(
                    !contains_subseq(b, b"\xef\xbd\x9cDSML\xef\xbd\x9c"),
                    "Text event leaked literal ｜DSML｜ bytes: {:?}",
                    String::from_utf8_lossy(b)
                );
            }
        }
        // First event is "Sure! " text.
        assert!(matches!(&ev[0], DsmlEvent::Text(t) if t.as_slice() == b"Sure! "));
        // Has a ToolCall with name="bash" and args containing "ls -la".
        let tc = ev.iter().find_map(|e| {
            if let DsmlEvent::ToolCall { name, arguments, .. } = e {
                Some((name.clone(), arguments.clone()))
            } else {
                None
            }
        });
        let (name, args) = tc.expect("expected a ToolCall event");
        assert_eq!(name, "bash");
        let v: serde_json::Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v["cmd"], "ls -la");
        // ToolCallsEnd at the end.
        assert!(ev.iter().any(|e| matches!(e, DsmlEvent::ToolCallsEnd)));
    }

    #[test]
    fn parallel_tool_calls_indices() {
        let dsml_bytes: &[u8] = b"\xef\xbd\x9cDSML\xef\xbd\x9c";
        let ev = drive(&[
            (1, b"<"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"tool_calls>\n<"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"invoke name=\"a\">\n</"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"invoke>\n<"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"invoke name=\"b\">\n</"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"invoke>\n</"),
            (TOK_DSML_TEST, dsml_bytes),
            (1, b"tool_calls>"),
        ]);
        let calls: Vec<_> = ev
            .iter()
            .filter_map(|e| {
                if let DsmlEvent::ToolCall { index, name, .. } = e {
                    Some((*index, name.clone()))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(calls, vec![(0, "a".into()), (1, "b".into())]);
    }

    // ------------------------------------------------------------------
    // DSML repair suite — port of upstream ds4's
    // test_dsml_repair_produces_parseable_calls (0ffaabd / 596f49c /
    // 20df6c7) plus the 7bcc4e8 edge-case guards (tests 11-13). Where
    // upstream repairs a text buffer by appending closing tags and
    // re-parsing, our event scanner repairs at finish() by finalizing
    // the in-flight parameter and closing open frames — the assertions
    // check the same structural outcomes (tool name + arguments).
    // ------------------------------------------------------------------

    const DSML_B: &[u8] = b"\xef\xbd\x9cDSML\xef\xbd\x9c";

    #[test]
    fn repair_missing_tool_calls_close() {
        // Upstream TEST 1: complete invoke, missing only </tool_calls>.
        // Previously: finish=error "unterminated tool call" even though
        // a full ToolCall had already streamed. Now: emit ToolCallsEnd,
        // no malformed.
        let (ev, sc) = drive_sc(&[
            (1, b"thinking done\n\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke name=\"bash\">\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter name=\"command\" string=\"true\">ls -la</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter>\n</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke>\n"),
            // EOS — missing </tool_calls>.
        ]);
        let calls = all_calls(&ev);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "bash");
        let v: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["command"], "ls -la");
        assert!(ev.iter().any(|e| matches!(e, DsmlEvent::ToolCallsEnd)));
        assert!(!sc.saw_malformed(), "repairable truncation must not flag malformed");
    }

    #[test]
    fn repair_missing_invoke_and_tool_calls_close() {
        // Upstream TEST 2: missing </invoke> AND </tool_calls>. The
        // open invoke (with its completed parameter) is finalized at
        // finish().
        let (ev, sc) = drive_sc(&[
            (1, b"\n\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke name=\"edit\">\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter name=\"path\" string=\"true\">/tmp/test.c</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter>\n"),
            // EOS — missing </invoke> + </tool_calls>.
        ]);
        let calls = all_calls(&ev);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "edit");
        let v: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["path"], "/tmp/test.c");
        assert!(ev.iter().any(|e| matches!(e, DsmlEvent::ToolCallsEnd)));
        assert!(!sc.saw_malformed());
    }

    #[test]
    fn repair_missing_parameter_close() {
        // Upstream TEST 3: the model emits EOS mid parameter BODY —
        // missing </parameter>, </invoke> and </tool_calls>. The
        // in-flight parameter body is finalized into the invoke. (A
        // token-cap cut at the same point is NOT repaired:
        // `length_cut_mid_parameter_drops_the_call`.)
        let (ev, sc) = drive_sc(&[
            (1, b"\n\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke name=\"bash\">\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter name=\"command\" string=\"true\">echo hello"),
            // EOS — nothing closed.
        ]);
        let calls = all_calls(&ev);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "bash");
        let v: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["command"], "echo hello");
        assert!(ev.iter().any(|e| matches!(e, DsmlEvent::ToolCallsEnd)));
        assert!(!sc.saw_malformed());
        assert!(!sc.cut_by_length());
        // The recovered body must NOT also leak out as text.
        assert!(!contains_subseq(&all_text(&ev), b"echo hello"));
    }

    #[test]
    fn length_cut_mid_parameter_drops_the_call() {
        // Same stream as `repair_missing_parameter_close`, but ended by
        // the token cap: `rm -rf /tmp/build` cut to `rm -rf /` must not
        // reach the client as a complete call. Nothing is emitted for
        // it (no ToolCall, no ToolCallsEnd, no body bytes as text), the
        // turn is not malformed, and `cut_by_length` asks the handler
        // for finish_reason=length.
        let (ev, sc) = drive_sc_end(
            &[
                (1, b"Cleaning.\n\n<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"tool_calls>\n<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"invoke name=\"bash\">\n<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"parameter name=\"command\" string=\"true\">rm -rf /"),
                // Token cap.
            ],
            true,
        );
        assert!(all_calls(&ev).is_empty());
        assert!(!ev.iter().any(|e| matches!(e, DsmlEvent::ToolCallsEnd)));
        assert_eq!(all_text(&ev), b"Cleaning.".to_vec());
        assert!(!sc.saw_malformed());
        assert!(sc.cut_by_length());
    }

    #[test]
    fn length_cut_keeps_calls_closed_before_the_cut() {
        // Two parallel calls; the cap lands inside the second one's
        // parameter list (path written, content not started). Repair
        // would fabricate `write_file(path)` with no content. The first
        // call closed properly and stands; the second is dropped.
        let (ev, sc) = drive_sc_end(
            &[
                (1, b"<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"tool_calls>\n<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"invoke name=\"bash\">\n<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"parameter name=\"command\" string=\"true\">ls</"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"parameter>\n</"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"invoke>\n<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"invoke name=\"write_file\">\n<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"parameter name=\"path\" string=\"true\">/tmp/out.txt</"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"parameter>\n"),
                // Token cap.
            ],
            true,
        );
        let calls = all_calls(&ev);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "bash");
        assert!(!sc.saw_malformed());
        assert!(sc.cut_by_length());
    }

    #[test]
    fn length_cut_outside_dsml_is_not_a_cut_call() {
        // A cap that lands in plain text, or right after a balanced
        // block, cut no call: text flushes as usual, the closed call
        // stands, `cut_by_length` stays false (finish_reason stays
        // tool_calls / length as before).
        let (ev, sc) = drive_sc_end(&[(1, b"partial answer <")], true);
        assert_eq!(all_text(&ev), b"partial answer <".to_vec());
        assert!(!sc.cut_by_length());
        let (ev, sc) = drive_sc_end(
            &[
                (1, b"<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"tool_calls>\n<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"invoke name=\"bash\">\n<"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"parameter name=\"command\" string=\"true\">ls</"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"parameter>\n</"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"invoke>\n</"),
                (TOK_DSML_TEST, DSML_B),
                (1, b"tool_calls>"),
            ],
            true,
        );
        assert_eq!(all_calls(&ev).len(), 1);
        assert!(!sc.cut_by_length());
        assert!(!sc.saw_malformed());
    }

    #[test]
    fn repair_missing_parameter_close_with_explicit_invoke_close() {
        // Upstream mode 2 (596f49c): outer tags present but the inner
        // </parameter> was dropped — `…>pwd</invoke></tool_calls>`.
        // dispatch_close("invoke") finalizes the pending parameter.
        let (ev, sc) = drive_sc(&[
            (1, b"<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke name=\"execute_command\">\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter name=\"command\" string=\"true\">pwd</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke>\n</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>"),
        ]);
        let calls = all_calls(&ev);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "execute_command");
        let v: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["command"], "pwd");
        assert!(!sc.saw_malformed());
    }

    #[test]
    fn repair_multi_parameter_missing_tool_calls_close() {
        // Upstream TEST 4 analog: two parameters, missing only the
        // outer close.
        let (ev, sc) = drive_sc(&[
            (1, b"<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke name=\"write_file\">\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter name=\"path\" string=\"true\">/tmp/out.txt</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter>\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter name=\"content\" string=\"true\">hello world</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter>\n</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke>\n"),
            // EOS — missing </tool_calls>.
        ]);
        let calls = all_calls(&ev);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "write_file");
        let v: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["path"], "/tmp/out.txt");
        assert_eq!(v["content"], "hello world");
        assert!(!sc.saw_malformed());
    }

    #[test]
    fn hallucinated_tool_calls_closed_block_is_plain_text() {
        // Upstream 596f49c/20df6c7 mode 3: <tool_calls> wrapping plain
        // prose with no <invoke> inside. The tags are stripped and the
        // prose surfaces as content; not an error, and NOT reported as
        // a tool_calls finish (no ToolCallsEnd).
        let (ev, sc) = drive_sc(&[
            (1, b"<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>I should probably call bash here.</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls> More text after."),
        ]);
        assert!(all_calls(&ev).is_empty());
        assert!(!ev.iter().any(|e| matches!(e, DsmlEvent::ToolCallsEnd)));
        let text = all_text(&ev);
        assert!(
            contains_subseq(&text, b"I should probably call bash here."),
            "hallucinated block contents must surface as text, got {:?}",
            String::from_utf8_lossy(&text)
        );
        // Scanning continues after the stripped block.
        assert!(contains_subseq(&text, b" More text after."));
        assert!(!sc.saw_malformed());
    }

    #[test]
    fn hallucinated_tool_calls_truncated_is_plain_text() {
        // Mode 3 + truncation: <tool_calls> then prose then EOS with
        // no invoke and no closing tag.
        let (ev, sc) = drive_sc(&[
            (1, b"<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>Let me think about this instead."),
            // EOS.
        ]);
        assert!(all_calls(&ev).is_empty());
        assert!(!ev.iter().any(|e| matches!(e, DsmlEvent::ToolCallsEnd)));
        assert!(contains_subseq(
            &all_text(&ev),
            b"Let me think about this instead."
        ));
        assert!(!sc.saw_malformed());
    }

    #[test]
    fn truncated_bare_tool_calls_is_stripped_not_error() {
        // Model opens <｜DSML｜tool_calls> then EOS immediately. Zero
        // invokes → hallucinated-block handling (upstream repairs to
        // an empty content turn, not an error). Must not panic.
        let (ev, sc) = drive_sc(&[
            (1, b"preamble <"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>"),
        ]);
        assert!(all_calls(&ev).is_empty());
        assert!(!ev.iter().any(|e| matches!(e, DsmlEvent::ToolCallsEnd)));
        assert!(!sc.saw_malformed());
        assert_eq!(all_text(&ev), b"preamble ".to_vec());
    }

    #[test]
    fn extra_closing_tags_refuse_repair() {
        // Upstream 7bcc4e8 TEST 12: closing tags outnumber opening
        // tags. Upstream's size_t open-minus-close subtraction would
        // underflow and append a huge suffix; the guard refuses
        // instead. Our frame stack cannot underflow by construction —
        // assert nothing is fabricated and nothing panics.
        let (ev, _sc) = drive_sc(&[
            (1, b"done\n\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls></"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls></"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>"),
        ]);
        assert!(all_calls(&ev).is_empty());
        assert!(!ev.iter().any(|e| matches!(e, DsmlEvent::ToolCallsEnd)));
    }

    #[test]
    fn orphan_close_then_truncation_refuses_repair() {
        // 7bcc4e8 guard b at finish(): an orphan </invoke> earlier in
        // the turn means tag structure is corrupted, not truncated —
        // refuse to fabricate tool calls from the open frames.
        let (ev, sc) = drive_sc(&[
            (1, b"<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls></"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke>\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke name=\"bash\">"),
            // EOS with an open invoke — would normally repair, but the
            // orphan close disables it.
        ]);
        assert!(all_calls(&ev).is_empty());
        assert!(sc.saw_malformed(), "orphan closes + truncation must be malformed");
    }

    #[test]
    fn unrecoverable_truncation_still_flushes_text_and_marks_malformed() {
        // Fallback path (pre-repair behavior): a parameter with no
        // enclosing invoke is not a recoverable tool call. The partial
        // body is flushed as text (letta must not see an empty turn)
        // and the turn is flagged malformed.
        let (ev, sc) = drive_sc(&[
            (1, b"<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter name=\"cmd\" string=\"true\">curl --max-time 30"),
            // EOS.
        ]);
        assert!(all_calls(&ev).is_empty());
        assert!(sc.saw_malformed());
        assert!(contains_subseq(&all_text(&ev), b"curl --max-time 30"));
    }

    #[test]
    fn open_invoke_with_empty_name_is_not_recovered() {
        // "Emit a ToolCall for each open Frame::Invoke that has a
        // non-empty name" — an invoke without a name cannot be
        // executed; with nothing else recoverable the turn falls back
        // to malformed.
        let (ev, sc) = drive_sc(&[
            (1, b"<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke>"),
            // EOS — open invoke, no name.
        ]);
        assert!(all_calls(&ev).is_empty());
        assert!(sc.saw_malformed());
    }

    #[test]
    fn think_quoted_dsml_text_is_inert() {
        // Upstream 7bcc4e8 TESTS 11+13: DSML quoted inside <think> must
        // neither trigger nor distort repair. Our architecture enforces
        // the guard upstream of the scanner (see the finish() comment):
        //
        //  1. Think-internal tokens NEVER reach the scanner: the engine
        //     worker tags chunks with `reasoning: in_think` (tracked
        //     off TOK_THINK_BEGIN/TOK_THINK_END special tokens,
        //     engine_worker.rs) and both call sites skip reasoning
        //     chunks before push_token. This test therefore simply does
        //     not feed the quoted-DSML think tokens — exactly what the
        //     callers guarantee.
        //
        //  2. Even if quoted DSML *text* reaches the scanner (model
        //     quoting markup in its answer), it arrives as regular BPE
        //     bytes without TOK_DSML transitions and cannot open a
        //     frame or affect repair accounting.
        //
        // Both properties together are the event-scanner equivalent of
        // upstream's "only scan DSML tags after the last </think>".
        let (ev, sc) = drive_sc(&[
            // Property 2: literal DSML-looking bytes, NO TOK_DSML.
            (1, b"The protocol uses <"),
            (2, DSML_B), // regular token whose bytes merely LOOK like the marker
            (1, b"tool_calls> tags, but this is only a quote.\n\n<"),
            // Property 1 aftermath / TEST 13: real DSML after the quote
            // still repairs normally.
            (TOK_DSML_TEST, DSML_B),
            (1, b"tool_calls>\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke name=\"bash\">\n<"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter name=\"command\" string=\"true\">date</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"parameter>\n</"),
            (TOK_DSML_TEST, DSML_B),
            (1, b"invoke>\n"),
            // EOS — missing </tool_calls>; repair must recover exactly
            // ONE call (the quoted tags must not distort the repair).
        ]);
        let calls = all_calls(&ev);
        assert_eq!(calls.len(), 1, "quoted DSML must not add or block tool calls");
        assert_eq!(calls[0].0, "bash");
        let v: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["command"], "date");
        assert!(!sc.saw_malformed());
        // The quoted markup passes through as plain text.
        let text = all_text(&ev);
        assert!(contains_subseq(&text, b"tool_calls> tags, but this is only a quote."));
    }

    #[test]
    fn balanced_tool_calls_not_modified_by_finish() {
        // Upstream TEST 6: a fully balanced block needs no repair —
        // finish() after Mode::Done must add nothing.
        let dsml_bytes: &[u8] = DSML_B;
        let mut sc = DsmlScanner::new(TOK_DSML_TEST);
        let mut ev = Vec::new();
        for &(t, b) in &[
            (1i32, &b"<"[..]),
            (TOK_DSML_TEST, dsml_bytes),
            (1, &b"tool_calls>\n<"[..]),
            (TOK_DSML_TEST, dsml_bytes),
            (1, &b"invoke name=\"bash\">\n<"[..]),
            (TOK_DSML_TEST, dsml_bytes),
            (1, &b"parameter name=\"command\" string=\"true\">ls</"[..]),
            (TOK_DSML_TEST, dsml_bytes),
            (1, &b"parameter>\n</"[..]),
            (TOK_DSML_TEST, dsml_bytes),
            (1, &b"invoke>\n</"[..]),
            (TOK_DSML_TEST, dsml_bytes),
            (1, &b"tool_calls>"[..]),
        ] {
            ev.extend(sc.push_token(t, b));
        }
        let pre_finish = ev.len();
        ev.extend(sc.finish(false));
        assert_eq!(ev.len(), pre_finish, "finish() added events to a balanced turn");
        assert_eq!(all_calls(&ev).len(), 1);
        assert!(!sc.saw_malformed());
    }

    /// Split `text` at every `D` (one DSML token each) and every `|` (a
    /// token boundary), run a streaming scanner over it, and return the
    /// events and the scanner.
    fn drive_stream(text: &[u8], end: Option<bool>) -> (Vec<DsmlEvent>, DsmlScanner) {
        let mut sc = DsmlScanner::new(TOK_DSML_TEST).stream_tool_calls(true);
        let mut ev = Vec::new();
        let mut piece: Vec<u8> = Vec::new();
        for &b in text {
            if b == b'D' || b == b'|' {
                if !piece.is_empty() {
                    ev.extend(sc.push_token(1, &piece));
                    piece.clear();
                }
                if b == b'D' {
                    ev.extend(sc.push_token(TOK_DSML_TEST, DSML_B));
                }
            } else {
                piece.push(b);
            }
        }
        if !piece.is_empty() {
            ev.extend(sc.push_token(1, &piece));
        }
        if let Some(length_cut) = end {
            ev.extend(sc.finish(length_cut));
        }
        (ev, sc)
    }

    /// Per wire index: (name, streamed arguments text), from the start and
    /// argument events alone.
    fn streamed_calls(ev: &[DsmlEvent]) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for e in ev {
            match e {
                DsmlEvent::ToolCallStart { index, name, .. } => {
                    assert_eq!(*index as usize, out.len(), "starts are dense and in order");
                    out.push((name.clone(), String::new()));
                }
                DsmlEvent::ToolCallArgs { index, fragment } => out[*index as usize].1.push_str(fragment),
                _ => {}
            }
        }
        out
    }

    /// The closing events of the same stream: (index, id, name, arguments).
    fn closed_calls(ev: &[DsmlEvent]) -> Vec<(u32, String, String, String)> {
        ev.iter()
            .filter_map(|e| match e {
                DsmlEvent::ToolCall { index, id, name, arguments } => Some((*index, id.clone(), name.clone(), arguments.clone())),
                _ => None,
            })
            .collect()
    }

    const TWO_CALLS: &str = "hi\n\n<D calls>\n<D invoke name=\"write\">\n<D parameter name=\"path\" string=\"true\">/tmp/a \"b\".txt</D parameter>\n<D parameter name=\"body\" string=\"true\">li|ne 1\n\tx < y </ z \\ \u{1}|</D parameter>\n<D parameter name=\"n\" string=\"false\">[1, 2,| {\"a\": null}]</D parameter>\n<D parameter name=\"bad\" string=\"false\">ten</D parameter>\n</D invoke>\n<D invoke name=\"noargs\">\n</D invoke>\n</D calls>";

    #[test]
    fn streamed_arguments_concatenate_to_the_closing_call() {
        let (ev, sc) = drive_stream(TWO_CALLS.as_bytes(), Some(false));
        assert!(!sc.saw_malformed());
        let streamed = streamed_calls(&ev);
        let closed = closed_calls(&ev);
        assert_eq!(streamed.len(), 2);
        assert_eq!(closed.len(), 2);
        for (i, (index, _, name, arguments)) in closed.iter().enumerate() {
            assert_eq!(*index as usize, i);
            assert_eq!(&streamed[i].0, name);
            assert_eq!(&streamed[i].1, arguments, "call {i}");
        }
        assert_eq!(closed[1].3, "{}");
        let v: serde_json::Value = serde_json::from_str(&closed[0].3).unwrap();
        assert_eq!(v["body"], "line 1\n\tx < y </ z \\ \u{1}");
        assert_eq!(v["n"], serde_json::json!([1, 2, {"a": null}]));
        assert_eq!(v["bad"], "ten");
        // The start carries the id of the closing call.
        let ids: Vec<&String> = ev.iter().filter_map(|e| if let DsmlEvent::ToolCallStart { id, .. } = e { Some(id) } else { None }).collect();
        assert_eq!(ids, closed.iter().map(|c| &c.1).collect::<Vec<_>>());
    }

    #[test]
    fn streaming_does_not_change_the_closing_calls_or_text() {
        let strip: Vec<u8> = TWO_CALLS.bytes().collect();
        let (on, _) = drive_stream(&strip, Some(false));
        // The same tokens through a scanner that does not stream.
        let mut sc = DsmlScanner::new(TOK_DSML_TEST);
        let mut off = Vec::new();
        for piece in TWO_CALLS.split_inclusive(|c| c == 'D' || c == '|') {
            let (body, mark) = match piece.chars().last() {
                Some(m @ ('D' | '|')) => (&piece[..piece.len() - 1], Some(m)),
                _ => (piece, None),
            };
            if !body.is_empty() {
                off.extend(sc.push_token(1, body.as_bytes()));
            }
            if mark == Some('D') {
                off.extend(sc.push_token(TOK_DSML_TEST, DSML_B));
            }
        }
        off.extend(sc.finish(false));
        assert!(off.iter().all(|e| !matches!(e, DsmlEvent::ToolCallStart { .. } | DsmlEvent::ToolCallArgs { .. })));
        let strip_ids = |v: Vec<(u32, String, String, String)>| v.into_iter().map(|(i, _, n, a)| (i, n, a)).collect::<Vec<_>>();
        assert_eq!(strip_ids(closed_calls(&on)), strip_ids(closed_calls(&off)));
        assert_eq!(all_text(&on), all_text(&off));
    }

    #[test]
    fn a_string_argument_streams_token_by_token() {
        // The name is out before any argument byte, and the body follows its
        // tokens: nothing waits for the closing tag but a held `<`.
        let (ev, _) = drive_stream(b"<D calls>\n<D invoke name=\"sh\">\n<D parameter name=\"cmd\" string=\"true\">ec|ho <|b>", None);
        let got: Vec<String> = ev
            .iter()
            .map(|e| match e {
                DsmlEvent::ToolCallStart { name, index, .. } => format!("start {index} {name}"),
                DsmlEvent::ToolCallArgs { fragment, .. } => fragment.clone(),
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(got, ["start 0 sh", "{\"cmd\":\"", "ec", "ho ", "<b>"]);
    }

    #[test]
    fn a_split_utf8_sequence_is_held_and_bad_bytes_match_the_lossy_whole() {
        let mut text = b"<D calls>\n<D invoke name=\"sh\">\n<D parameter name=\"c\" string=\"true\">a\xe2\x82|\xac b\xff|c \xf0\x9f|</D parameter>\n</D invoke>\n</D calls>".to_vec();
        let (ev, _) = drive_stream(&text, Some(false));
        let streamed = streamed_calls(&ev);
        let closed = closed_calls(&ev);
        assert_eq!(streamed[0].1, closed[0].3);
        let v: serde_json::Value = serde_json::from_str(&closed[0].3).unwrap();
        assert_eq!(v["c"], "a\u{20ac} b\u{fffd}c \u{fffd}");
        // No fragment ever carried half a character.
        text.clear();
        for e in &ev {
            if let DsmlEvent::ToolCallArgs { fragment, .. } = e {
                assert!(!fragment.contains('\u{fffd}') || fragment.contains("b\u{fffd}") || fragment.starts_with('\u{fffd}'), "{fragment:?}");
            }
        }
    }

    #[test]
    fn eos_mid_argument_closes_the_streamed_json() {
        let (ev, sc) = drive_stream(b"<D calls>\n<D invoke name=\"sh\">\n<D parameter name=\"cmd\" string=\"true\">ls -l", Some(false));
        assert!(!sc.saw_malformed());
        let (streamed, closed) = (streamed_calls(&ev), closed_calls(&ev));
        assert_eq!(streamed[0].1, "{\"cmd\":\"ls -l\"}");
        assert_eq!(streamed[0].1, closed[0].3);
    }

    #[test]
    fn a_length_cut_leaves_the_streamed_call_unfinished() {
        // The call is not completed (no closing event, finish = length); the
        // client has the name and the arguments so far, as with any
        // truncated stream.
        let (ev, sc) = drive_stream(b"<D calls>\n<D invoke name=\"sh\">\n<D parameter name=\"cmd\" string=\"true\">rm -rf /tm", Some(true));
        assert!(sc.cut_by_length());
        assert!(closed_calls(&ev).is_empty());
        let streamed = streamed_calls(&ev);
        assert_eq!(streamed[0].0, "sh");
        assert!(streamed[0].1.starts_with("{\"cmd\":\"rm -rf /tm"));
        assert!(serde_json::from_str::<serde_json::Value>(&streamed[0].1).is_err(), "not valid JSON: the call was cut");
    }

    #[test]
    fn an_empty_name_is_not_started_and_keeps_the_indices_dense() {
        let (ev, _) = drive_stream(b"<D calls>\n<D invoke name=\"\">\n<D parameter name=\"a\" string=\"true\">x</D parameter>\n</D invoke>\n<D invoke name=\"b\">\n</D invoke>\n</D calls>", Some(false));
        let closed = closed_calls(&ev);
        assert_eq!(closed.iter().map(|c| (c.0, c.2.as_str())).collect::<Vec<_>>(), [(0, ""), (1, "b")]);
        let starts: Vec<u32> = ev.iter().filter_map(|e| if let DsmlEvent::ToolCallStart { index, .. } = e { Some(*index) } else { None }).collect();
        assert_eq!(starts, [1]);
    }

    fn contains_subseq(haystack: &[u8], needle: &[u8]) -> bool {
        if needle.is_empty() {
            return true;
        }
        haystack
            .windows(needle.len())
            .any(|w| w == needle)
    }
}
