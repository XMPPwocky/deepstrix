//! `/v1/chat/completions` handler.
//!
//! Two response paths:
//!   * `stream:false` (default) → JSON `chat.completion` after the model
//!     finishes. Accumulates worker events; runs them through the DSML
//!     scanner; assembles tool_calls + text into the `Choice::message`.
//!   * `stream:true` → SSE stream of `chat.completion.chunk` events,
//!     emitting text deltas as they arrive and synthesizing
//!     `delta.tool_calls` events for each DSML invoke block.

use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::stream::poll_fn;

/// Drop guard: flips the engine's cancel bool when the HTTP response
/// future is dropped (i.e. when the client disconnects mid-decode).
/// The worker's decode loop polls the bool and breaks out of the
/// generation as soon as it sees true.
struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

use crate::dsml::{DsmlEvent, OutputSplitter, SplitEvent};
use crate::engine_worker::{accumulate_with, EngineHandle, GenerateReq, SubmitError, WorkerEvent};
use crate::openai::error::ApiError;
use crate::openai::sse::{
    encode_chunk, reasoning_delta, role_delta, text_delta, tool_call_args_delta,
    tool_call_start_delta, ChunkDelta,
};
use crate::openai::stop::{stop_sequences, StopMatcher};
use crate::openai::types::{
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, Choice, Role, ToolCall,
    ToolCallFunction, Usage,
};
#[cfg_attr(feature = "v41", allow(unused_imports))]
use crate::prompt::render_prompt;
use crate::vision_prompt::{expand_images, ImageSpan, PreparedImage, VlPrompt};

const DEFAULT_TEMPERATURE: f32 = 1.0;
const DEFAULT_MIN_P_REL: f32 = 0.0;
/// Nucleus cutoff used when the request omits `top_p`, and the default for
/// `--default-top-p`.
///
/// 0.95 is DeepSeek's own agentic recipe for this model (temperature 1.0 +
/// top_p 0.95 at maximum reasoning effort). Before this, `top_p` was
/// accepted by the API and silently dropped, so every token was drawn from
/// the untruncated 129,280-way distribution — strictly noisier than the
/// configuration the model's agent benchmarks were measured under, with the
/// whole 5% tail live on the token that decides "open a tool call" vs
/// "start prose".
///
/// This is a SAMPLING change only: it does not touch the rendered prompt,
/// so the on-disk KV snapshot cache stays valid. Put it back to 1.0 with
/// `--default-top-p 1.0` (no rebuild needed) to restore the old behaviour
/// exactly — 1.0 takes the pre-top_p kernel chain bit-for-bit.
pub const DEFAULT_TOP_P: f32 = 0.95;
/// Lower clamp for `top_p`. The sampler needs a strictly positive cutoff,
/// and anything at or below this is already indistinguishable from greedy
/// decoding (the nucleus collapses to the argmax token).
pub const MIN_TOP_P: f32 = 1e-6;

/// Resolve the request's `top_p` against the server default and clamp it
/// into (0, 1].
///
/// Style matches the other sampling params: no 400 for an out-of-range
/// value, just a clamp (`temperature <= 0` likewise falls through to argmax
/// rather than erroring). A NaN falls back to the server default.
pub fn resolve_top_p(requested: Option<f32>, default_top_p: f32) -> f32 {
    let v = requested.unwrap_or(default_top_p);
    let v = if v.is_nan() { default_top_p } else { v };
    v.clamp(MIN_TOP_P, 1.0)
}

/// Resolve the request's `min_p` (vLLM / llama.cpp extension) into
/// `GenerateReq::min_p_rel`, clamped into [0, 1]; absent or NaN -> 0 (off).
/// Both samplers already implement it (the device chain and
/// `TargetDist`, which the DSpark verify and the head-candidate band use
/// too), so this only plumbs the value through.
pub fn resolve_min_p(requested: Option<f32>) -> f32 {
    requested.filter(|v| !v.is_nan()).unwrap_or(DEFAULT_MIN_P_REL).clamp(0.0, 1.0)
}

/// The OpenAI request fields this server does not implement that the request
/// sets to something other than their "off" value. They used to be dropped by
/// serde with no trace. `n != 1` is always a 400 (the response could not have
/// the shape asked for); the sampling modifiers are returned by name for the
/// caller to warn about, or, with `strict` (`V41_API_STRICT`), the first is a
/// 400 naming it. Not a 400 by default: client presets send `top_k: 40` or
/// `repetition_penalty: 1.1` on every request, and refusing those would fail
/// whole clients over a nudge to the distribution.
///
/// `top_k`, the penalties and `logit_bias` are not implemented because they
/// would have to change the SAME distribution in every sampler: the serial
/// path's device chain (`launch_multinomial_topp`), the arena's `TargetDist`,
/// the device head prefilter (`launch_nucleus_cands` ships only candidates
/// within `HEAD_CAND_BAND` of the max -- a bias or penalty can move a token
/// across that band), and the DSpark verify, where a penalty on row j depends
/// on the drafts accepted before it. Untestable here without a GPU; a wrong
/// half-implementation would be worse than a clear 400.
pub fn check_unsupported_params(req: &ChatCompletionRequest, strict: bool) -> Result<Vec<&'static str>, String> {
    if let Some(n) = req.n.filter(|&n| n != 1) {
        return Err(format!("n: only n=1 is supported, got {n}"));
    }
    let mut set: Vec<(&'static str, String)> = Vec::new();
    // 0 is OpenAI-ish "off", -1 vLLM's.
    if let Some(k) = req.top_k.filter(|&k| k != 0 && k != -1) {
        set.push(("top_k", format!("top_k: not supported (got {k}); omit it or send 0")));
    }
    for (name, v, off) in [
        ("presence_penalty", req.presence_penalty, 0.0),
        ("frequency_penalty", req.frequency_penalty, 0.0),
        ("repetition_penalty", req.repetition_penalty, 1.0),
    ] {
        if let Some(v) = v.filter(|&v| v != off) {
            set.push((name, format!("{name}: not supported (got {v}); omit it or send {off}")));
        }
    }
    if req.logit_bias.as_ref().is_some_and(|m| !m.is_empty()) {
        set.push(("logit_bias", "logit_bias: not supported; omit it or send {}".to_string()));
    }
    match set.first() {
        Some((_, msg)) if strict => Err(msg.clone()),
        _ => Ok(set.into_iter().map(|(name, _)| name).collect()),
    }
}

/// Assemble the worker request's sampling parameters from an OpenAI
/// request. Split out of `chat_completions` so the mapping (in particular
/// `top_p`, which used to be accepted and silently dropped) is directly
/// testable without a loaded model.
pub fn build_generate_req(
    req: &ChatCompletionRequest,
    tokens: Vec<i32>,
    images: Vec<PreparedImage>,
    image_spans: Vec<ImageSpan>,
    default_top_p: f32,
) -> GenerateReq {
    GenerateReq {
        tokens,
        images,
        image_spans,
        max_new: req
            .max_tokens
            .map(|m| m as usize)
            .unwrap_or(DEFAULT_MAX_NEW),
        max_new_defaulted: req.max_tokens.is_none(),
        temperature: req.temperature.unwrap_or(DEFAULT_TEMPERATURE),
        min_p_rel: resolve_min_p(req.min_p),
        top_p: resolve_top_p(req.top_p, default_top_p),
        seed: req.seed.unwrap_or_else(default_seed),
    }
}
// Per-turn completion cap applied when the request omits `max_tokens`.
// Letta-code's pi-ai only sends max_tokens when the registered model
// has it set explicitly (pi-stream-adapter.ts:486-487); when it
// doesn't, we apply this default. 2048 (the OpenAI-historical default)
// is far too low for think-mode + a non-trivial Write/Edit tool call:
// `<think>` typically eats 500–2000 tokens at long ctx, leaving
// almost nothing for the actual response, and the model truncates
// mid-DSML — surfaces to letta as "Empty LLM response, retrying"
// (now caught by `DsmlScanner::finish()`'s mid-markup flush) or as
// malformed tool args even when caught. 16K was the cap until 2026-09-23,
// when an agent turn ended `finish=Length` at exactly 16384 tokens; DeepSeek's
// model card recommends max_tokens >= 256K for V4.1-Flash. 64K still bounds a
// runaway generation. A DEFAULTED cap is clamped to the context the prompt
// leaves (`GenerateReq::max_new_defaulted`), so a long prompt never fails for a
// budget the client did not ask for. Clients can override either direction by
// sending max_tokens explicitly in the request.
const DEFAULT_MAX_NEW: usize = 65536;

pub async fn chat_completions(
    State(engine): State<EngineHandle>,
    // `Result<_, JsonRejection>` rather than `Json<_>`: a bare extractor
    // rejection short-circuits before this body runs and logs as a reasonless
    // `status=400`, which reads exactly like the `context_length_exceeded` 400
    // raised below. Taking the rejection lets `ApiError` attach the real cause.
    payload: Result<Json<ChatCompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ApiError> {
    // Earliest point a request is known: the host leaves low power while it is tokenized and queued.
    crate::power::busy();
    let Json(req) = payload.map_err(ApiError::from_json_rejection)?;
    // What the CLIENT actually asked for. Without this an empty-content report
    // cannot be told apart from a too-small budget: "Empty LLM response" is the
    // documented symptom of `max_tokens` leaving no room after `<think>` (see
    // DEFAULT_MAX_NEW above), and the request's own cap was invisible in the log.
    tracing::info!(
        model = %req.model,
        max_tokens = ?req.max_tokens,
        temperature = ?req.temperature,
        top_p = ?req.top_p,
        reasoning_effort = ?req.reasoning_effort,
        n_messages = req.messages.len(),
        n_tools = req.tools.as_ref().map(|t| t.len()).unwrap_or(0),
        stream = ?req.stream,
        min_p = ?req.min_p,
        n_stop = req.stop.as_ref().map(|s| s.to_vec().len()).unwrap_or(0),
        "chat request"
    );
    let ignored = check_unsupported_params(&req, crate::knobs::API_STRICT.on()).map_err(ApiError::BadRequest)?;
    if !ignored.is_empty() {
        tracing::warn!(params = ?ignored, "request sets sampling parameters this server does not implement; served without them (V41_API_STRICT=1 refuses them)");
    }
    let stop = stop_sequences(req.stop.as_ref()).map_err(ApiError::BadRequest)?;
    let stream = req.stream.unwrap_or(false);

    // V4-Flash 0731 reasoning effort. Both request fields map to one
    // 4-state level (Off/Low/High/Max); `reasoning_effort` wins when
    // both are set; absent → Low (thinking on, no preamble — same as
    // the historical think-mode default). Unknown strings are an
    // invalid parameter → HTTP 400, matching the render_prompt
    // BadRequest convention below.
    // A NUMERIC `reasoning_effort` is V4.1's native 1..=100 budget
    // (`prompt_v41::request_effort`).
    #[cfg_attr(feature = "v41", allow(unused_variables))]
    let (effort, _numeric_budget) =
        crate::prompt_v41::request_effort(&req, engine.default_reasoning_effort).map_err(ApiError::BadRequest)?;
    // Vision-Exp: image parts are allowed only when the worker loaded a
    // tower (`--mmproj`) AND the vocab has the placeholder token. Reject
    // up front with a clear 400 rather than failing inside the worker.
    let has_images = req.messages.iter().any(|m| m.has_images());
    if has_images && !engine.vision_enabled {
        return Err(ApiError::BadRequest(
            "request contains image parts but this server has no vision tower loaded \
             (start with --mmproj <mmproj-F16.gguf> on a Vision-Exp GGUF)"
                .to_string(),
        ));
    }
    // V4.1 ships its OWN chat template (`<|System|>`, DSML tool blocks, an
    // integer reasoning budget). Rendering a V4.1 model with V4-Flash's
    // template puts every prompt slightly out of distribution, which costs
    // quality on tool paths and plausibly costs DSpark acceptance too -- the
    // drafter is predicting text it was trained to see in the other format.
    #[cfg(feature = "v41")]
    // The whole request -> prompt mapping lives in `prompt_v41::request_segments_v41`
    // so `tests/oracle_prompt.rs` diffs exactly this path against DeepSeek's
    // reference implementation.
    let (tokens, image_order) = crate::prompt_v41::render_request_v41(
        &engine.vocab,
        &req,
        engine.default_reasoning_effort,
        engine.image_placeholder_id,
    )
    .map_err(|e| ApiError::BadRequest(format!("{e:#}")))?;
    #[cfg(not(feature = "v41"))]
    let image_order: Vec<usize> = (0..req.messages.iter().map(|m| m.images().count()).sum()).collect();
    #[cfg(not(feature = "v41"))]
    let tokens = render_prompt(
        &engine.vocab,
        &req.messages,
        req.tools.as_deref(),
        effort,
        engine.image_placeholder_id,
    )
    .map_err(|e| ApiError::BadRequest(format!("{e:#}")))?;
    // Expand each placeholder into its synthetic image block (decode +
    // resize + layout; CPU-only, ~10-100 ms per image). Also validates the
    // image sources: http(s) URLs / bad base64 / denied paths → 400.
    //
    // PNG/JPEG decode plus a scalar bicubic resample is tens of ms of
    // pure CPU, so it must not run inline on the async task —
    // `block_in_place` hands this worker's other tasks to a sibling
    // thread for the duration (needs the multi-thread runtime, which
    // `main`'s `#[tokio::main]` gives us). Cheaper than `spawn_blocking`
    // here because it borrows `req` instead of cloning every payload.
    let vl = if has_images {
        // In PROMPT order: V4.1 reorders tool results (and the images in
        // them) to the assistant's call order, so message order is not the
        // placeholder order.
        let by_msg: Vec<&crate::openai::types::ImageInput> =
            req.messages.iter().flat_map(|m| m.images()).collect();
        if image_order.len() != by_msg.len() {
            return Err(ApiError::BadRequest(format!(
                "prompt renders {} image placeholders for {} images",
                image_order.len(),
                by_msg.len()
            )));
        }
        let inputs: Vec<&crate::openai::types::ImageInput> = image_order.iter().map(|&k| by_msg[k]).collect();
        let placeholder = engine
            .image_placeholder_id
            .expect("vision_enabled implies placeholder id");
        let policy = engine.image_policy.clone();
        tokio::task::block_in_place(|| expand_images(tokens, &inputs, placeholder, &policy))
            .map_err(|e| ApiError::BadRequest(format!("{e:#}")))?
    } else {
        VlPrompt { tokens, images: Vec::new(), spans: Vec::new() }
    };
    let VlPrompt { tokens, images, spans: image_spans } = vl;
    let prompt_tokens_count = tokens.len() as u32;

    // Up-front ctx check. Without this, an over-long prompt
    // surfaces as `ERROR engine error during stream` mid-SSE —
    // letta treats that as an opaque model failure. A proper
    // HTTP 400 with a clear message lets letta drop/summarize
    // history and retry cleanly.
    if prompt_tokens_count >= engine.n_kv_max {
        // Include the literal marker `context_length_exceeded` so
        // letta's `isContextWindowOverflowError` matcher recognises
        // it and triggers conversation compaction instead of bailing
        // the agent loop. See letta-code
        // `src/backend/dev/context-window-overflow.ts:44`.
        return Err(ApiError::ContextExhausted(format!(
            "context_length_exceeded: prompt length {} >= maximum context length {}",
            prompt_tokens_count, engine.n_kv_max
        )));
    }

    let gen_req =
        build_generate_req(&req, tokens, images, image_spans, engine.default_top_p);

    let id = format!("chatcmpl-{}", uuid::Uuid::now_v7().simple());
    let model = engine.model_name.as_str().to_string();

    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|s| s.include_usage)
        .unwrap_or(false);

    let (rx, cancel) = engine.submit(gen_req, req.session_id.clone()).map_err(|e| match e {
        SubmitError::Busy => ApiError::Busy(format!("{e}")),
        SubmitError::WorkerDead => {
            ApiError::EngineFailed(color_eyre::eyre::eyre!("{e}"))
        }
    })?;

    let tok_dsml = engine.vocab.dsml_id;
    // A required / named tool choice ends the V4.1 prompt inside an open
    // `<｜DSML｜ calls>` block: the output scanner starts in it.
    #[cfg(feature = "v41")]
    let start_in_tool_calls = crate::prompt_v41::request_starts_in_tool_calls(&req, engine.default_reasoning_effort);
    #[cfg(not(feature = "v41"))]
    let start_in_tool_calls = false;
    if stream {
        // The cancel guard moves into the SSE driver. When the
        // SSE response (and its task) is dropped — e.g. client
        // disconnect — the guard fires and flips the cancel bool.
        let guard = CancelOnDrop(cancel);
        let (tx, mut sse_rx) =
            tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
        tokio::spawn(drive_sse_stream(
            id.clone(),
            model.clone(),
            rx,
            tx,
            guard,
            include_usage,
            prompt_tokens_count,
            tok_dsml,
            stop,
            start_in_tool_calls,
        ));
        let stream = poll_fn::<Result<Event, Infallible>, _>(move |cx| sse_rx.poll_recv(cx));
        Ok(Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response())
    } else {
        let guard = CancelOnDrop(cancel);
        let result = accumulate_with(rx, tok_dsml, stop, start_in_tool_calls).await.map_err(ApiError::from)?;
        // Also how a stop-string match ends the generation (`openai::stop`).
        drop(guard);
        let completion_tokens = result.completion_tokens;
        let (finish_reason, message) = nonstream_message(result);
        let resp = ChatCompletionResponse {
            id,
            object: "chat.completion",
            created: unix_now(),
            model,
            choices: vec![Choice {
                index: 0,
                message,
                finish_reason,
            }],
            usage: Usage {
                prompt_tokens: prompt_tokens_count,
                completion_tokens,
                total_tokens: prompt_tokens_count + completion_tokens,
            },
        };
        Ok(Json(resp).into_response())
    }
}

/// The non-streaming response's finish reason and assistant message for an
/// accumulated generation (split out of `chat_completions` so
/// `tests/oracle_prompt.rs` diffs exactly this mapping).
pub fn nonstream_message(result: crate::engine_worker::GenerateResult) -> (&'static str, ChatMessage) {
    // Malformed DSML wins over everything else — the turn is
    // corrupted, don't pretend it succeeded as text/tool_calls.
    // Drop both content and tool_calls so letta records an empty
    // assistant turn with finish_reason="internal_error" rather
    // than storing partial garbage that taints subsequent turns.
    //
    // Why "internal_error" and not "error": pi-ai forwards unknown
    // finish_reasons verbatim as "Provider finish_reason: <reason>"
    // and letta's retryable-error detector substring-matches that
    // string against a fixed pattern list. "internal_error" is in
    // the list (local-provider-errors.ts); bare "error" is not, so
    // letta would surface a non-retryable hard error.
    let (finish_reason, content, tool_calls) = if result.saw_malformed {
        tracing::warn!(
            "non-streaming: scanner saw malformed DSML; reporting finish_reason=internal_error"
        );
        ("internal_error", None, Vec::new())
    } else if result.saw_tool {
        ("tool_calls", if result.text.is_empty() {
            None
        } else {
            Some(result.text)
        }, result.tool_calls)
    } else {
        (result.finish_reason.as_openai(), if result.text.is_empty() {
            None
        } else {
            Some(result.text)
        }, result.tool_calls)
    };
    (
        finish_reason,
        ChatMessage {
            role: Role::Assistant,
            content,
            parts: Vec::new(),
            tool_calls,
            tool_call_id: None,
            name: None,
            // Kept on the malformed-DSML branch too: it is the
            // model's own reasoning, not the corrupted markup.
            reasoning_content: result.reasoning,
        },
    )
}

/// GET /v1/models — minimal listing for letta's provider auth flow.
/// We surface `max_context_length` and `loaded_context_length` to
/// match LM Studio's API shape — letta's pi-ai stream adapter reads
/// these to know how much prompt the model can take. Both values are
/// our `--ctx` (= `n_kv_max`) since deepstrix-server doesn't
/// distinguish "supported" from "currently-loaded" ctx.
pub async fn list_models(State(engine): State<EngineHandle>) -> Json<serde_json::Value> {
    let id = engine.model_name.as_str().to_string();
    let ctx = engine.n_kv_max as u64;
    let mut data = vec![serde_json::json!({
        "id": id,
        "object": "model",
        "type": "llm",
        "created": 0,
        "owned_by": "deepstrix",
        "max_context_length": ctx,
        "loaded_context_length": ctx,
        "context_window": ctx,
        "context_length": ctx,
        "max_completion_tokens": DEFAULT_MAX_NEW as u64,
        "max_output_tokens": DEFAULT_MAX_NEW as u64,
        "state": "loaded"
    })];
    // The chat model stays first: clients that take `data[0]` keep working.
    if let Some(e) = engine.embed.as_ref() {
        data.push(serde_json::json!({
            "id": e.model_name,
            "object": "model",
            "type": "embeddings",
            "created": 0,
            "owned_by": "deepstrix",
            "max_context_length": e.max_input_tokens as u64,
            "context_length": e.max_input_tokens as u64,
            "embedding_dimensions": e.n_embd as u64,
            "state": "loaded"
        }));
    }
    Json(serde_json::json!({ "object": "list", "data": data }))
}

/// GET /api/v1/models — LM Studio-compatible model listing.
///
/// Exists so Hermes can discover that this server supports reasoning:
/// Hermes hard-codes `supports_reasoning = false` for custom OpenAI
/// endpoints, but when its provider is set to `lmstudio` it probes
/// `{server_root}/api/v1/models` for a `models` list (NOT OpenAI's
/// `data` envelope) and reads `capabilities.reasoning.allowed_options`
/// per model (matched on `key` or `id`). Any option besides "off"
/// enables reasoning, after which Hermes sends a flat top-level
/// `reasoning_effort` string — our native format.
///
/// The advertised options are LM Studio's vocabulary (its ladder tops
/// out at "xhigh"; Hermes statically clamps its max/ultra to xhigh
/// before the allowed-set check, which is why our parse_str maps
/// xhigh -> Max). Advertising exactly what we accept means Hermes
/// clamps rather than sending something we would 400 on.
pub async fn lmstudio_models(State(engine): State<EngineHandle>) -> Json<serde_json::Value> {
    let id = engine.model_name.as_str().to_string();
    let ctx = engine.n_kv_max as u64;
    Json(serde_json::json!({
        "models": [{
            "key": id,
            "id": id,
            "object": "model",
            "type": "llm",
            "state": "loaded",
            "max_context_length": ctx,
            "loaded_context_length": ctx,
            "capabilities": {
                "reasoning": {
                    "allowed_options": ["off", "minimal", "low", "medium", "high", "xhigh"]
                }
            }
        }]
    }))
}

/// GET /healthz — process-level liveness. Always 200 once the HTTP
/// stack is up. Does NOT detect a wedged engine; use /readyz for that.
pub async fn healthz() -> &'static str {
    "ok\n"
}

/// GET /readyz — engine-level readiness. 200 if the worker is either
/// idle or making forward progress; 503 if a request has been in-
/// flight for longer than the watchdog deadline (engine likely wedged,
/// abort imminent).
///
/// Body is a one-line summary so an operator curling the endpoint can
/// see why a 503 fired.
/// The hang deadline the watchdog was armed with (env > CLI flag > default),
/// published by `main` so /readyz judges staleness by the same number.
pub static HANG_DEADLINE_MS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(60_000);

pub async fn readyz(
    State(engine): State<crate::engine_worker::EngineHandle>,
) -> Response {
    use axum::http::StatusCode;
    let p = &engine.progress;
    let inflight = p.inflight.load(std::sync::atomic::Ordering::Relaxed);
    let stale_ms = p.stale_ms();
    let deadline_ms = HANG_DEADLINE_MS.load(std::sync::atomic::Ordering::Relaxed);
    if inflight && stale_ms > deadline_ms {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            format!(
                "engine stalled: inflight=true stale_ms={stale_ms} deadline_ms={deadline_ms}\n"
            ),
        )
            .into_response()
    } else {
        (
            StatusCode::OK,
            // `v4flash_core::mirror_check`: expert-mirror shards refused as not a copy of the primary (nonzero = a
            // stale or half-copied mirror; those shards read the primary only) and absent from the mirror dir.
            {
                let (_, mis, miss) = v4flash_core::mirror_check::counters();
                format!("ok inflight={inflight} stale_ms={stale_ms} mirror_mismatched={mis} mirror_missing={miss}\n")
            },
        )
            .into_response()
    }
}


/// Drives the SSE stream forward: pulls `WorkerEvent`s, runs them
/// through the DSML scanner, and pushes encoded `Event`s into `out`.
async fn drive_sse_stream(
    id: String,
    model: String,
    mut rx: tokio::sync::mpsc::Receiver<WorkerEvent>,
    out: tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    cancel_guard: CancelOnDrop,
    include_usage: bool,
    prompt_tokens: u32,
    tok_dsml: Option<i32>,
    stop: Vec<String>,
    start_in_tool_calls: bool,
) {
    let created = unix_now();
    let send = |delta: ChunkDelta,
                finish_reason: Option<&'static str>|
     -> Result<Event, Infallible> {
        let s = encode_chunk(&id, &model, created, delta, finish_reason);
        // axum's Event::data adds back the "data: " + "\n\n" framing.
        let payload = s
            .trim_start_matches("data: ")
            .trim_end_matches("\n\n")
            .to_string();
        Ok(Event::default().data(payload))
    };

    if out.send(send(role_delta(), None)).await.is_err() {
        return;
    }

    // The scanner is driven by TOK_DSML (vocab-dependent). If the
    // vocab didn't expose a dsml_id (non-V4-Flash model), fall back
    // to a sentinel that never matches — effectively disabling DSML
    // detection.
    let scanner_tok_dsml = tok_dsml.unwrap_or(-1);
    // Reasoning / content split + the scanner, shared with `accumulate`.
    let mut splitter = OutputSplitter::new(scanner_tok_dsml, start_in_tool_calls);
    let mut sent_tool_index: u32 = 0;
    let mut saw_tool = false;
    let mut finish_reason: &'static str = "stop";
    let mut completion_tokens: u32 = 0;
    // UTF-8 buffers per channel. Applied to *bytes the scanner emits
    // as Text*, not to raw worker bytes — so the scanner sees the
    // raw byte stream including TOK_DSML's bytes, which it discards.
    let mut content_pending: Vec<u8> = Vec::new();
    let mut reasoning_pending: Vec<u8> = Vec::new();
    // Stop strings (`openai::stop`): content passes through the matcher after
    // its UTF-8 assembly, which holds back a tail that could still grow into
    // a stop string so a match split across tokens is never sent.
    let mut stop = StopMatcher::new(stop);
    let mut n_chunks: u32 = 0;

    fn drain_valid_utf8(pending: &mut Vec<u8>, chunk: &[u8]) -> String {
        pending.extend_from_slice(chunk);
        let valid_to = match std::str::from_utf8(pending) {
            Ok(_) => pending.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid_to == 0 {
            return String::new();
        }
        let drained: Vec<u8> = pending.drain(..valid_to).collect();
        String::from_utf8(drained).unwrap()
    }

    // Race rx.recv() against out.closed(). Without this we'd park
    // on rx.recv() during long prefills — the worker emits zero
    // events while batching — and never observe the client
    // disconnect. CancelOnDrop only fires when this task exits, so
    // a parked task means cancel stays false even though the SSE
    // consumer (sse_rx) was dropped seconds ago. Exiting on
    // out.closed() drops _cancel_guard, flips the bool, and the
    // worker's per-chunk cancel check picks it up at the next
    // prefill chunk boundary.
    loop {
        let ev = tokio::select! {
            biased;
            _ = out.closed() => {
                tracing::debug!("sse: downstream closed during generation; cancelling");
                return;
            }
            ev = rx.recv() => ev,
        };
        let Some(ev) = ev else { break };
        match ev {
            WorkerEvent::Chunk {
                token_id,
                bytes,
                reasoning,
            } => {
                n_chunks += 1;
                // The splitter drives the scanner with the actual token-id
                // + bytes; it suppresses TOK_DSML bytes regardless and
                // emits clean Reasoning/Text/ToolCall events.
                for se in splitter.push(token_id, &bytes, reasoning) {
                    let de = match se {
                        SplitEvent::Reasoning(b) => {
                            let s = drain_valid_utf8(&mut reasoning_pending, &b);
                            if !s.is_empty()
                                && out.send(send(reasoning_delta(s), None)).await.is_err()
                            {
                                return;
                            }
                            continue;
                        }
                        SplitEvent::Dsml(de) => de,
                    };
                    match de {
                        DsmlEvent::Text(t) => {
                            let s = stop.push(&drain_valid_utf8(&mut content_pending, &t));
                            if !s.is_empty()
                                && out.send(send(text_delta(s), None)).await.is_err()
                            {
                                return;
                            }
                            if stop.hit() {
                                break;
                            }
                        }
                        DsmlEvent::ToolCall {
                            id: tid,
                            name,
                            arguments,
                            ..
                        } => {
                            // Text on the far side of a tool frame is not
                            // contiguous with the held-back tail.
                            let held = stop.flush();
                            if !held.is_empty()
                                && out.send(send(text_delta(held), None)).await.is_err()
                            {
                                return;
                            }
                            saw_tool = true;
                            let tc = ToolCall {
                                id: tid,
                                kind: "function".into(),
                                function: ToolCallFunction { name, arguments },
                            };
                            if out
                                .send(send(
                                    tool_call_start_delta(&tc, sent_tool_index),
                                    None,
                                ))
                                .await
                                .is_err()
                            {
                                return;
                            }
                            if out
                                .send(send(
                                    tool_call_args_delta(&tc, sent_tool_index),
                                    None,
                                ))
                                .await
                                .is_err()
                            {
                                return;
                            }
                            sent_tool_index += 1;
                        }
                        DsmlEvent::ToolCallsEnd => {
                            saw_tool = true;
                        }
                    }
                }
                if stop.hit() {
                    // End the generation through the cancel path (the
                    // worker frees the slot as for a disconnect) and the
                    // turn here; nothing after the stop string is sent.
                    tracing::info!(completion_tokens = n_chunks, "stream: stop sequence matched; cancelling the generation");
                    cancel_guard.0.store(true, Ordering::Relaxed);
                    completion_tokens = n_chunks;
                    finish_reason = if saw_tool { "tool_calls" } else { "stop" };
                    break;
                }
            }
            WorkerEvent::Done {
                finish,
                completion_tokens: ct,
                ..
            } => {
                completion_tokens = ct;
                // Drain anything still buffered in the scanner. Since
                // the DSML-repair port, finish() can also emit
                // ToolCall / ToolCallsEnd events (truncated tool-call
                // blocks recovered by appending the missing closing
                // tags) — stream them exactly like live ones. A call the
                // token cap cut off is dropped, not repaired, and the
                // turn reports "length" below, not "tool_calls".
                for se in splitter.finish(matches!(
                    finish,
                    crate::engine_worker::FinishReason::Length
                )) {
                    let de = match se {
                        SplitEvent::Reasoning(b) => {
                            let s = drain_valid_utf8(&mut reasoning_pending, &b);
                            if !s.is_empty()
                                && out.send(send(reasoning_delta(s), None)).await.is_err()
                            {
                                return;
                            }
                            continue;
                        }
                        SplitEvent::Dsml(de) => de,
                    };
                    match de {
                        DsmlEvent::Text(t) => {
                            let s = stop.push(&drain_valid_utf8(&mut content_pending, &t));
                            if !s.is_empty()
                                && out.send(send(text_delta(s), None)).await.is_err()
                            {
                                return;
                            }
                            if stop.hit() {
                                break;
                            }
                        }
                        DsmlEvent::ToolCall {
                            id: tid,
                            name,
                            arguments,
                            ..
                        } => {
                            let held = stop.flush();
                            if !held.is_empty()
                                && out.send(send(text_delta(held), None)).await.is_err()
                            {
                                return;
                            }
                            saw_tool = true;
                            let tc = ToolCall {
                                id: tid,
                                kind: "function".into(),
                                function: ToolCallFunction { name, arguments },
                            };
                            if out
                                .send(send(
                                    tool_call_start_delta(&tc, sent_tool_index),
                                    None,
                                ))
                                .await
                                .is_err()
                            {
                                return;
                            }
                            if out
                                .send(send(
                                    tool_call_args_delta(&tc, sent_tool_index),
                                    None,
                                ))
                                .await
                                .is_err()
                            {
                                return;
                            }
                            sent_tool_index += 1;
                        }
                        DsmlEvent::ToolCallsEnd => {
                            saw_tool = true;
                        }
                    }
                }
                // Lossy-flush any trailing partial bytes, then the stop
                // matcher's held-back tail (no match can complete now).
                if !content_pending.is_empty() && !stop.hit() {
                    let s = stop.push(&String::from_utf8_lossy(&content_pending));
                    content_pending.clear();
                    if !s.is_empty()
                        && out.send(send(text_delta(s), None)).await.is_err()
                    {
                        return;
                    }
                }
                let held = stop.flush();
                if !held.is_empty()
                    && out.send(send(text_delta(held), None)).await.is_err()
                {
                    return;
                }
                if !reasoning_pending.is_empty() {
                    let s = String::from_utf8_lossy(&reasoning_pending).into_owned();
                    reasoning_pending.clear();
                    if !s.is_empty()
                        && out.send(send(reasoning_delta(s), None)).await.is_err()
                    {
                        return;
                    }
                }
                finish_reason = if saw_tool && !splitter.scanner().cut_by_length() {
                    "tool_calls"
                } else {
                    finish.as_openai()
                };
                // A stop string in the scanner's leftovers: "stop" even
                // when the worker hit its length cap.
                if stop.hit() && !saw_tool {
                    finish_reason = "stop";
                }
            }
            WorkerEvent::Error(e) => {
                tracing::error!(error=%e, "engine error during stream");
                // "internal_error" — see retryable-naming note on the
                // malformed-DSML branch below.
                finish_reason = "internal_error";
            }
        }
    }

    // Malformed DSML overrides whatever finish we picked above. We
    // can't unsend already-emitted text chunks (streaming), but at
    // least the terminating finish_reason tells letta the turn is
    // broken. "internal_error" rather than "error" so letta's
    // substring-based retryable-error classifier matches — see the
    // longer note on the non-streaming branch above.
    //
    // Caveat: letta also gates retry on whether ANY model output
    // (text_delta / thinking_delta / toolcall_end) was emitted before
    // the error (pi-stream-adapter.ts: `emittedModelOutput`). For
    // bad-DSML *before* any text/tool deltas the retry will fire; for
    // bad-DSML *after* we've already streamed text, letta will surface
    // the error without retrying even though we mark it retryable.
    if splitter.scanner().saw_malformed() {
        tracing::warn!(
            "stream: scanner saw malformed DSML; reporting finish_reason=internal_error"
        );
        finish_reason = "internal_error";
    }

    // Final terminating chunk with finish_reason.
    let _ = out
        .send(send(ChunkDelta::default(), Some(finish_reason)))
        .await;
    // Optional usage chunk (OpenAI sends this after the finish chunk
    // when stream_options.include_usage=true).
    if include_usage {
        let total = prompt_tokens + completion_tokens;
        let payload = serde_json::json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": unix_now(),
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total,
            }
        });
        let _ = out
            .send(Ok(Event::default().data(payload.to_string())))
            .await;
    }
    // [DONE] sentinel.
    let _ = out
        .send(Ok(Event::default().data("[DONE]".to_string())))
        .await;
}

/// Test hook: run the SSE driver over `evs` (the worker side closed after
/// them) and return every `data:` payload except `[DONE]`, parsed. Lets
/// `tests/oracle_prompt.rs` diff the STREAMING output path against DeepSeek's
/// reference parser, not only `accumulate`. Not used by the server.
#[doc(hidden)]
pub async fn sse_transcript(evs: Vec<WorkerEvent>, tok_dsml: Option<i32>, stop: Vec<String>, start_in_tool_calls: bool) -> Vec<serde_json::Value> {
    let (wtx, wrx) = tokio::sync::mpsc::channel(evs.len() + 1);
    for e in evs {
        if wtx.send(e).await.is_err() {
            break;
        }
    }
    drop(wtx);
    let (tx, mut sse_rx) = tokio::sync::mpsc::channel(64);
    let guard = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let driver = drive_sse_stream("id".into(), "m".into(), wrx, tx, guard, false, 0, tok_dsml, stop, start_in_tool_calls);
    let collect = async move {
        let mut out = Vec::new();
        while let Some(Ok(ev)) = sse_rx.recv().await {
            out.push(ev);
        }
        out
    };
    let ((), events) = tokio::join!(driver, collect);
    let sse = Sse::new(futures_util::stream::iter(events.into_iter().map(Ok::<Event, Infallible>)));
    let body = axum::body::to_bytes(sse.into_response().into_body(), usize::MAX).await.unwrap_or_default();
    std::str::from_utf8(&body)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str(d).ok())
        .collect()
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn default_seed() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0xD5C0DE);
    nanos ^ 0xD5C0DE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_worker::FinishReason;

    fn chunk(bytes: &[u8], reasoning: bool) -> WorkerEvent {
        WorkerEvent::Chunk { token_id: 1, bytes: bytes.to_vec(), reasoning }
    }

    /// What a client sees from `drive_sse_stream`.
    #[derive(Debug, Default)]
    struct Seen {
        /// Every content delta, in order (to check no stop string ever went out).
        deltas: Vec<String>,
        reasoning: String,
        finish: Option<String>,
        completion_tokens: Option<u64>,
    }

    /// Run `drive_sse_stream` over `evs`. With `keep_open` the worker side
    /// stays open with no `Done`, as a worker still decoding would: the
    /// driver then only returns if a stop match ends the turn by itself.
    async fn drive(evs: Vec<WorkerEvent>, stop: &[&str], keep_open: bool) -> Seen {
        let (wtx, wrx) = tokio::sync::mpsc::channel(evs.len() + 1);
        for e in evs {
            wtx.send(e).await.unwrap();
        }
        let _hold = keep_open.then_some(wtx);
        let (tx, mut sse_rx) = tokio::sync::mpsc::channel(1024);
        let stop = stop.iter().map(|s| s.to_string()).collect();
        let guard = CancelOnDrop(Arc::new(AtomicBool::new(false)));
        drive_sse_stream("id".into(), "m".into(), wrx, tx, guard, true, 5, Some(128825), stop, false).await;
        let sse = Sse::new(poll_fn::<Result<Event, Infallible>, _>(move |cx| sse_rx.poll_recv(cx)));
        let body = axum::body::to_bytes(sse.into_response().into_body(), usize::MAX).await.unwrap();
        let mut seen = Seen::default();
        for line in std::str::from_utf8(&body).unwrap().lines() {
            let Some(d) = line.strip_prefix("data: ") else { continue };
            if d == "[DONE]" {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(d).unwrap();
            if let Some(u) = v.get("usage") {
                seen.completion_tokens = u["completion_tokens"].as_u64();
                continue;
            }
            let c = &v["choices"][0];
            if let Some(s) = c["delta"]["content"].as_str() {
                seen.deltas.push(s.to_string());
            }
            if let Some(s) = c["delta"]["reasoning_content"].as_str() {
                seen.reasoning.push_str(s);
            }
            if let Some(f) = c["finish_reason"].as_str() {
                seen.finish = Some(f.to_string());
            }
        }
        seen
    }

    #[tokio::test]
    async fn streaming_stop_split_across_tokens_is_never_sent() {
        let s = drive(
            vec![
                chunk(b"plan: say\nObservation: x", true),
                chunk(b"Action: ls\nObs", false),
                chunk(b"ervati", false),
                chunk(b"on: made up", false),
                chunk(b"more", false),
            ],
            &["\nObservation:"],
            true,
        )
        .await;
        assert_eq!(s.deltas.concat(), "Action: ls");
        assert!(s.deltas.iter().all(|d| !d.contains('\n')), "held-back partial leaked: {:?}", s.deltas);
        assert_eq!(s.reasoning, "plan: say\nObservation: x", "reasoning is not stop-matched");
        assert_eq!(s.finish.as_deref(), Some("stop"));
        assert_eq!(s.completion_tokens, Some(4), "tokens seen up to the match");
    }

    #[tokio::test]
    async fn streaming_partial_that_never_completes_is_flushed_at_done() {
        let s = drive(
            vec![
                chunk(b"a\nObs", false),
                chunk(b"erv", false),
                WorkerEvent::Done { prompt_tokens: 5, completion_tokens: 2, finish: FinishReason::Length },
            ],
            &["\nObservation:"],
            false,
        )
        .await;
        assert_eq!(s.deltas.concat(), "a\nObserv");
        assert_eq!(s.finish.as_deref(), Some("length"));
        assert_eq!(s.completion_tokens, Some(2));
    }

    #[tokio::test]
    async fn streaming_without_stop_is_unchanged() {
        let s = drive(
            vec![chunk(b"hello ", false), chunk(b"world", false), WorkerEvent::Done { prompt_tokens: 5, completion_tokens: 2, finish: FinishReason::Stop }],
            &[],
            false,
        )
        .await;
        assert_eq!(s.deltas, vec!["hello ", "world"], "no holdback without stop strings");
        assert_eq!(s.finish.as_deref(), Some("stop"));
    }

    fn req(extra: &str) -> ChatCompletionRequest {
        serde_json::from_str(&format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#)).unwrap()
    }

    #[test]
    fn unsupported_params_are_named_or_refused_unless_off() {
        // The "off" values are accepted silently.
        for ok in [
            "",
            r#","n":1"#,
            r#","top_k":0"#,
            r#","top_k":-1"#,
            r#","presence_penalty":0"#,
            r#","frequency_penalty":0.0"#,
            r#","repetition_penalty":1.0"#,
            r#","logit_bias":{}"#,
            r#","n":null,"top_k":null,"logit_bias":null,"presence_penalty":null"#,
        ] {
            assert_eq!(check_unsupported_params(&req(ok), true), Ok(vec![]), "{ok}");
        }
        for (bad, param) in [
            (r#","n":2"#, "n:"),
            (r#","n":0"#, "n:"),
            (r#","top_k":40"#, "top_k:"),
            (r#","presence_penalty":0.5"#, "presence_penalty:"),
            (r#","frequency_penalty":-1"#, "frequency_penalty:"),
            (r#","repetition_penalty":1.1"#, "repetition_penalty:"),
            (r#","logit_bias":{"50256":-100}"#, "logit_bias:"),
        ] {
            let e = check_unsupported_params(&req(bad), true).unwrap_err();
            assert!(e.starts_with(param), "{bad}: {e}");
            // Not strict: served, the modifier named for the warning; n is
            // always refused.
            match check_unsupported_params(&req(bad), false) {
                Ok(names) => assert_eq!(names, vec![param.trim_end_matches(':')], "{bad}"),
                Err(e) => assert!(param == "n:" && e.starts_with("n:"), "{bad}: {e}"),
            }
        }
    }

    #[test]
    fn stop_and_min_p_parse_and_reach_the_request() {
        use crate::openai::types::StopSpec;
        assert_eq!(req(r#","stop":"\n""#).stop, Some(StopSpec::One("\n".into())));
        assert_eq!(req(r#","stop":["a","b"]"#).stop, Some(StopSpec::Many(vec!["a".into(), "b".into()])));
        assert_eq!(req(r#","stop":null"#).stop, None);
        let g = build_generate_req(&req(r#","min_p":0.05"#), Vec::new(), Vec::new(), Vec::new(), DEFAULT_TOP_P);
        assert_eq!(g.min_p_rel, 0.05);
        assert_eq!(resolve_min_p(None), 0.0);
        assert_eq!(resolve_min_p(Some(f32::NAN)), 0.0);
        assert_eq!(resolve_min_p(Some(2.0)), 1.0);
        assert_eq!(resolve_min_p(Some(-1.0)), 0.0);
    }
}
