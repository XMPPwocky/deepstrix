//! The server's knobs (`v4flash_kernels::knobs`: one implementation, values
//! in atomics, live ones re-read from `V41_KNOBS_FILE` and their legacy
//! files). Each keeps the env name, default and parse it had before 10-01's
//! move here. Only the eight knobs that were live before are live: the others
//! size or choose something once, or were never tested changing under a
//! running scheduler.

use v4flash_kernels::het::mtp::MTP_BLOCK;

const MAX: u64 = u32::MAX as u64;

v4flash_kernels::knobs! {
    // ---- OpenAI API (static)
    /// `V41_API_STRICT` (`1`): a request with a sampling parameter the server
    /// does not implement (`top_k`, the penalties, `logit_bias`) is a 400.
    /// Default off: it is served without them and a warning names them (client
    /// presets send `top_k: 40` / `repetition_penalty: 1.1` on every request).
    pub static API_STRICT = Knob::flag("V41_API_STRICT", false);
    // ---- host power profile (static)
    /// `V41_POWER_SIGNAL` (default on): tell `deepstrix-powerd` when the hub is busy / idle (`power.rs`); without a
    /// daemon on `/run/deepstrix-power/sock` it does nothing.
    pub static POWER_SIGNAL = Knob::flag("V41_POWER_SIGNAL", true);
    // ---- multistream: scheduler and arena (static)
    /// `V41_MULTISTREAM` (`1|on`): the multistream scheduler.
    pub static MULTISTREAM = Knob::flag("V41_MULTISTREAM", false);
    /// `V41_MS_SLOTS` (default 8): arena slots.
    pub static MS_SLOTS = Knob::int("V41_MS_SLOTS", 8, 1, 1024);
    /// `V41_MS_CTX_ROWS`: arena rows per stream; default (`Source::Default`) =
    /// twice the model's KV maximum.
    pub static MS_CTX_ROWS = Knob::int("V41_MS_CTX_ROWS", 0, 0, MAX);
    /// `V41_MS_CHUNK_ROWS` (default 1024): prefill chunk rows while streams
    /// decode; also sizes the prefill scratch.
    pub static MS_CHUNK_ROWS = Knob::int("V41_MS_CHUNK_ROWS", 1024, 1, MAX);
    /// `V41_MS_CHUNK_ROWS_IDLE` (default 1024): prefill chunk rows with no
    /// stream decoding.
    pub static MS_CHUNK_ROWS_IDLE = Knob::int("V41_MS_CHUNK_ROWS_IDLE", 1024, 1, MAX);
    /// `V41_MS_PREFILL_JOBS` (default 2): prefill jobs in flight.
    pub static MS_PREFILL_JOBS = Knob::int("V41_MS_PREFILL_JOBS", 2, 1, 64);
    /// `V41_MS_KV_HEADROOM` (default 16384): `multistream::kv_headroom`.
    pub static MS_KV_HEADROOM = Knob::int("V41_MS_KV_HEADROOM", 16384, 0, MAX);
    /// `V41_MS_KV_GROW` (default 16384): `multistream::kv_grow_step`.
    pub static MS_KV_GROW = Knob::int("V41_MS_KV_GROW", 16384, 1, MAX);
    /// `V41_MS_KV_GROW_AT` (default 256): `multistream::kv_grow_at`.
    pub static MS_KV_GROW_AT = Knob::int("V41_MS_KV_GROW_AT", 256, 0, MAX);
    /// `V41_MS_KV_SPARE`: `multistream::kv_spare`; default (`Source::Default`)
    /// = `V41_MS_KV_GROW`.
    pub static MS_KV_SPARE = Knob::int("V41_MS_KV_SPARE", 0, 0, MAX);
    /// `V41_MS_PREFILL_BURST_MS` (default 120000): `Sched::burst_budget`.
    pub static MS_PREFILL_BURST_MS = Knob::int("V41_MS_PREFILL_BURST_MS", 120_000, 0, MAX).live();
    /// `V41_MS_PREFILL_BURST_MIN_MS` (default 10000).
    pub static MS_PREFILL_BURST_MIN_MS = Knob::int("V41_MS_PREFILL_BURST_MIN_MS", 10_000, 0, MAX).live();
    /// `V41_MS_DECODE_BURST_MS` (default 30000).
    pub static MS_DECODE_BURST_MS = Knob::int("V41_MS_DECODE_BURST_MS", 30_000, 0, MAX).live();
    /// `V41_MS_DECODE_BURST_MIN_MS` (default 3000).
    pub static MS_DECODE_BURST_MIN_MS = Knob::int("V41_MS_DECODE_BURST_MIN_MS", 3_000, 0, MAX).live();
    /// `V41_MS_BURST_SCALE` (`1`): scale the bursts by load.
    pub static MS_BURST_SCALE = Knob::flag("V41_MS_BURST_SCALE", false).live();
    /// `V41_MS_PREEMPT` (default off; LIVE): preempt the decode phase for FRESH prefill work -- a capped INTERRUPT
    /// charged to neither burst (docs/v41/MS_PREFILL_PREEMPT_DESIGN.md), plus fresh-first job selection.
    pub static MS_PREEMPT = Knob::flag("V41_MS_PREEMPT", false).live();
    /// `V41_MS_PREEMPT_FRESH_MS` (default 20000; LIVE): a prefill job is FRESH until it has had this much prefill
    /// service (wall time of its own units, finish/replay included).
    pub static MS_PREEMPT_FRESH_MS = Knob::int("V41_MS_PREEMPT_FRESH_MS", 20_000, 0, MAX).live();
    /// `V41_MS_PREEMPT_GAP_MS` (default 2000; LIVE): decode time between the end of one interrupt and the next
    /// preemption (the anti-starvation floor for live streams).
    pub static MS_PREEMPT_GAP_MS = Knob::int("V41_MS_PREEMPT_GAP_MS", 2_000, 0, MAX).live();
    /// `V41_MS_PREEMPT_MAX_MS` (default 10000; LIVE): an interrupt ends after this long (at the next point where no
    /// window / group holds the prefill); remaining fresh work preempts again after the gap.
    pub static MS_PREEMPT_MAX_MS = Knob::int("V41_MS_PREEMPT_MAX_MS", 10_000, 0, MAX).live();
    /// `V41_MS_AGING_S` (default 60): queue aging.
    pub static MS_AGING_S = Knob::int("V41_MS_AGING_S", 60, 0, MAX);
    /// `V41_MS_STARVE_S` (default 600): queue starvation bound.
    pub static MS_STARVE_S = Knob::int("V41_MS_STARVE_S", 600, 0, MAX);
    /// `V41_MS_CHECKPOINT_EVERY` (default 32768; `0` = no periodic checkpoints):
    /// prefill checkpoint stride.
    pub static MS_CHECKPOINT_EVERY = Knob::int("V41_MS_CHECKPOINT_EVERY", 32768, 0, MAX);
    /// `V41_MS_CHECKPOINT_MIN_ROWS` (default 4096).
    pub static MS_CHECKPOINT_MIN_ROWS = Knob::int("V41_MS_CHECKPOINT_MIN_ROWS", 4096, 0, MAX);
    /// `V41_MS_FINISH_GROUP` (default on): `multistream::finish_group`.
    pub static MS_FINISH_GROUP = Knob::flag("V41_MS_FINISH_GROUP", true);
    /// `V41_MS_ENGRAM_AHEAD` (default on): the Engram look-ahead gather.
    pub static MS_ENGRAM_AHEAD = Knob::flag("V41_MS_ENGRAM_AHEAD", true);
    /// `V41_B1_HOT_REFRESH` (default 500): ticks between box-1 hot-set refreshes.
    pub static B1_HOT_REFRESH = Knob::int("V41_B1_HOT_REFRESH", 500, 1, MAX);
    /// `V41_MS_PROFILE` (`1`; live since 2026-10-10): per-stage GPU timing (`ms.stage`), on the
    /// steps `V41_MS_PROFILE_SAMPLE` picks.
    pub static MS_PROFILE = Knob::flag("V41_MS_PROFILE", false).live();
    /// `V41_MS_PROFILE_EVERY` (default 20): PROFILED steps per `ms.stage` rollup.
    pub static MS_PROFILE_EVERY = Knob::int("V41_MS_PROFILE_EVERY", 20, 1, MAX);
    /// `V41_MS_PROFILE_SAMPLE` (default 20, 1 = every step as before; live): profile one decode step
    /// in N. A profiled step records ~32 HIP timing events per dGPU lane-layer (every `dgpu.*` stage
    /// scope, plus the iGPU's) and the `lh.*` host timers -- on the critical path of every lane-layer
    /// (owner 10-10: the dGPU is always on it) -- so sampling keeps `ms.stage` at ~1/N of the cost.
    /// With N = 20 a rollup covers 20 x 20 = 400 steps. Tier B (`V41_EVTRACE_DEV`) offloads every
    /// step's buffers and profiles every step regardless.
    pub static MS_PROFILE_SAMPLE = Knob::int("V41_MS_PROFILE_SAMPLE", 20, 1, MAX).live();

    // ---- multistream: decode step drivers (static)
    /// `V41_MS_PIPELINE` (default on; `0` = one lane always).
    pub static MS_PIPELINE = Knob::flag("V41_MS_PIPELINE", true);
    /// `V41_MS_STAGGER`: `0` lockstep (default), `1` staggered, `2` ready-first.
    pub static MS_STAGGER = Knob::choice("V41_MS_STAGGER", 0, &[&["0", "off"], &["1", "on"], &["2", "ready-first"]]);
    /// `V41_MS_LANES` (default 2): `3` = three lanes from `V41_MS_LANES3_MIN_ROWS`.
    pub static MS_LANES = Knob::int("V41_MS_LANES", 2, 1, 3);
    /// `V41_MS_LANES3_MIN_ROWS` (default 6).
    pub static MS_LANES3_MIN_ROWS = Knob::int("V41_MS_LANES3_MIN_ROWS", 6, 3, MAX);

    // ---- multistream: LIVE (the 10-01 `_FILE` knobs; their files still work)
    /// `V41_MS_HEAD_CANDS`: `1` (default) candidates, `0` full rows, `check` both.
    pub static MS_HEAD_CANDS = Knob::choice("V41_MS_HEAD_CANDS", 0, &[&["1", "on"], &["0", "off"], &["check"]]).legacy("V41_MS_HEAD_CANDS_FILE");
    /// `V41_MS_SPEC_LANES` (default on): `multistream::spec_lanes_on`.
    pub static MS_SPEC_LANES = Knob::flag("V41_MS_SPEC_LANES", true).legacy("V41_MS_SPEC_LANES_FILE");
    /// `V41_MS_PIPELINE_MIN_ROWS` (default 6, >= 2): `multistream::pipeline_min_rows`.
    pub static MS_PIPELINE_MIN_ROWS = Knob::int("V41_MS_PIPELINE_MIN_ROWS", 6, 2, 64).legacy("V41_MS_PIPELINE_MIN_ROWS_FILE");
    /// `V41_MS_LANES_LEARNED` (default off): `multistream::lanes_learned`.
    pub static MS_LANES_LEARNED = Knob::flag("V41_MS_LANES_LEARNED", false).legacy("V41_MS_LANES_LEARNED_FILE");
    /// `V41_MS_ENGRAM_THREADS` (default 32, 1..=512): `multistream::engram_threads`.
    pub static MS_ENGRAM_THREADS = Knob::int("V41_MS_ENGRAM_THREADS", 32, 1, 512).legacy("V41_MS_ENGRAM_THREADS_FILE");
    /// `V41_ENGRAM_HEDGE_MS` (default 0 = off; LIVE, read per decode-step gather): a decode step's Engram row misses not
    /// read from the primary (E100) within this many ms are re-read from the mirror copy (`V41_EXPERT_MIRROR_DIR`, same
    /// shards, header-checked) and the first answer is used -- bit-identical rows (`EngramTable::gather_hedged`).
    /// Suggested 15 (normal p99 4.9 ms). Prefill gathers are never hedged.
    pub static ENGRAM_HEDGE_MS = Knob::int("V41_ENGRAM_HEDGE_MS", 0, 0, 10_000).live();

    // ---- live perfetto traces (multistream `LiveTrace`)
    /// `V41_PERFETTO_STEPS` (live, default 0): set it to N > 0 -- a new value,
    /// or 0 then N again -- and the scheduler writes a perfetto trace of the
    /// next N decode steps (and the prefill units between them) to
    /// `V41_PERFETTO_DIR`, then detaches. Device stages of both GPUs, box-1
    /// paging, the remote-expert round trips and box 2's paging as reported
    /// over the wire, and every knob. Ignored while `V41_PERFETTO_OUT` holds a
    /// trace open. A traced step reads a little long: each re-anchors the
    /// device clocks (four stream syncs, one may wait on in-flight box-1
    /// prefetch copies).
    pub static PERFETTO_STEPS = Knob::int("V41_PERFETTO_STEPS", 0, 0, 1_000_000).live();
    /// `V41_PERFETTO_KERNELS` (live, default off): also each kernel (`k.*`
    /// sub-stages). Several x the events: a full pool (16384 per device)
    /// fails the step, so keep N small with it.
    pub static PERFETTO_KERNELS = Knob::flag("V41_PERFETTO_KERNELS", false).live();
    /// `V41_PERFETTO_DIR` (default `~/traces`): where live traces go.
    pub static PERFETTO_DIR = Knob::text("V41_PERFETTO_DIR");

    // ---- DSpark on the arena (static)
    /// `V41_MS_DSPARK` (`accept|1|on`): `ms_dspark::enabled`.
    pub static MS_DSPARK = Knob::choice("V41_MS_DSPARK", 0, &[&["0", "off"], &["accept", "1", "on"]]);
    /// `V41_MS_DSPARK_RING`: `all` (default) or `solo`: `ms_dspark::ring_all`.
    pub static MS_DSPARK_RING = Knob::choice("V41_MS_DSPARK_RING", 0, &[&["all"], &["solo"]]);
    /// `V41_MS_DSPARK_DRAFTS`: `sampled` (default) or `argmax`.
    pub static MS_DSPARK_DRAFTS = Knob::choice("V41_MS_DSPARK_DRAFTS", 0, &[&["sampled"], &["argmax"]]);
    /// `V41_MS_DSPARK_RING_ASYNC` (default on).
    pub static MS_DSPARK_RING_ASYNC = Knob::flag("V41_MS_DSPARK_RING_ASYNC", true);
    /// `V41_MS_DSPARK_FILL` (default on): rows a ring did not take (the
    /// prefill's seed, steps of more live streams than may draft) are held and
    /// filled in when the stream drafts (`ms_dspark::Backlog`, KNOWN_BUGS #57);
    /// off = the seed is written at once and unwritten rows are dropped.
    pub static MS_DSPARK_FILL = Knob::flag("V41_MS_DSPARK_FILL", true);
    /// `V41_LONG_PREFILL_TOKENS` (default 16384; LIVE since 10-14, read once per prefill job when it starts,
    /// `multistream::long_job`): a prefill job of MORE tokens than this is LONG -- it flags its box-2 requests
    /// `REQ_FLAG_LONG_JOB` (box 2's phase keeps the job's experts: `knobs::prefill_budget_long` there) and builds the
    /// frozen encoder expert split (`build_prefill_split`, with `V41_PREFILL_SPLIT`), which also turns
    /// `V41_PREFILL_COLD_B1=short` off for the job; 0 = never.
    pub static LONG_PREFILL_TOKENS = Knob::int("V41_LONG_PREFILL_TOKENS", 16384, 0, u32::MAX as u64).live();
    /// `V41_MS_DSPARK_MIN_GAIN` (default 1.0): the stage-1 back-off bar.
    pub static MS_DSPARK_MIN_GAIN = Knob::real("V41_MS_DSPARK_MIN_GAIN", 1.0, 0.0, 1e9);
    /// `V41_MS_DSPARK_EXPLORE` (default 1/32): `ms_dspark::explore_p`.
    pub static MS_DSPARK_EXPLORE = Knob::real("V41_MS_DSPARK_EXPLORE", 1.0 / 32.0, 0.0, 1.0);
    /// `V41_MS_DSPARK_EXPLORE_SEED` (a u64; unset = entropy).
    pub static MS_DSPARK_EXPLORE_SEED = Knob::text("V41_MS_DSPARK_EXPLORE_SEED");
    /// `V41_MS_DSPARK_COST_SHAPE`: `cells` (default) or `line`.
    pub static MS_DSPARK_COST_SHAPE = Knob::choice("V41_MS_DSPARK_COST_SHAPE", 0, &[&["cells"], &["line"]]);
    /// `V41_MS_DSPARK_COST`: the one-lane ladder (ms of 1, 2, ... rows).
    pub static MS_DSPARK_COST = Knob::text("V41_MS_DSPARK_COST");
    /// `V41_MS_DSPARK_COST2`: the two-lane ladder.
    pub static MS_DSPARK_COST2 = Knob::text("V41_MS_DSPARK_COST2");
    /// `V41_MS_DSPARK_DRAFT_MS` (default 20): the draft's starting estimate.
    pub static MS_DSPARK_DRAFT_MS = Knob::real("V41_MS_DSPARK_DRAFT_MS", 20.0, 0.0, 1e9);
    /// `V41_MS_DSPARK_COST_LIVE` (default on; `0` = the static ladder).
    pub static MS_DSPARK_COST_LIVE = Knob::flag("V41_MS_DSPARK_COST_LIVE", true);
    /// `V41_MS_DSPARK_COST_MEMORY` (default 500 lone steps).
    pub static MS_DSPARK_COST_MEMORY = Knob::real("V41_MS_DSPARK_COST_MEMORY", 500.0, 10.0, 1e12);
    /// `V41_MS_LANES_MEMORY` (default 1000 plain multi-stream steps).
    pub static MS_LANES_MEMORY = Knob::real("V41_MS_LANES_MEMORY", 1000.0, 10.0, 1e12);
    /// `V41_MS_DSPARK_K`: verify exactly this many drafts (unset = the policy).
    pub static MS_DSPARK_K = Knob::text("V41_MS_DSPARK_K");
    /// `V41_MS_DSPARK_KMAX` (default the block size).
    pub static MS_DSPARK_KMAX = Knob::int("V41_MS_DSPARK_KMAX", MTP_BLOCK as u64, 0, MTP_BLOCK as u64);
    /// `V41_MS_DSPARK_STREAMS` (live, default 2 since 2026-10-06, at most 2): every
    /// live stream may draft while at most this many are live
    /// (docs/v41/MS_DSPARK_STREAMS_DESIGN.md 2.1; production A/B 2026-10-06: slower
    /// stream 1.033x, aggregate +22.6%); 1 = a lone stream only.
    pub static MS_DSPARK_STREAMS = Knob::int("V41_MS_DSPARK_STREAMS", 2, 1, 2).live();

    // ---- prompt snapshots (multistream)
    /// `V41_SNAPSHOT_SAVE_ASYNC` (default off; LIVE, read at each prefill's end): the post-replay snapshot of a prompt
    /// leaves the TTFT path. The device reads stay where `snapshot::save` ran (`snapshot::capture`, host memory, before
    /// the request is admitted and its scratch state reused); the key hash, the files and the meta go to a background
    /// writer (a private `.tmp-` dir), and the engine thread commits + indexes the snapshot at its next tick (waits for
    /// it before a snapshot lookup, when idle and at shutdown). Mid-prefill checkpoints stay synchronous.
    pub static SNAPSHOT_SAVE_ASYNC = Knob::flag("V41_SNAPSHOT_SAVE_ASYNC", false).live();
    /// `V41_SNAPSHOT_ASYNC_MAX_MB` (default 256; LIVE): host memory the async saves may hold (captured, not yet
    /// written); a save that would exceed it runs synchronously as before (box 1's RAM / page cache stay unsqueezed).
    pub static SNAPSHOT_ASYNC_MAX_MB = Knob::int("V41_SNAPSHOT_ASYNC_MAX_MB", 256, 0, 1 << 20).live();
    /// `V41_SNAPSHOT_ASYNC_MAX_IMAGE_MB` (default 128; LIVE): a snapshot whose captured image is larger (a long prompt)
    /// is saved synchronously, as before.
    pub static SNAPSHOT_ASYNC_MAX_IMAGE_MB = Knob::int("V41_SNAPSHOT_ASYNC_MAX_IMAGE_MB", 128, 0, 1 << 20).live();
    /// `V41_SNAPSHOT_KEEP_CHAIN` (default 2; `0` = off, plain LRU as before; LIVE, read at each snapshot insert): how
    /// many snapshots of one conversation's chain (a snapshot and the one its prefill restored, and so on back) stay
    /// out of the superseded set. Older links, and a finished job's mid-prefill checkpoints, are evicted FIRST when the
    /// store is over its cap, ahead of the global LRU; nothing is deleted while the store is under its cap. 2 keeps
    /// the tip and the turn before it (an edited or regenerated last message restores from that one).
    pub static SNAPSHOT_KEEP_CHAIN = Knob::int("V41_SNAPSHOT_KEEP_CHAIN", 2, 0, 1 << 20).live();
    /// `V41_SNAPSHOT_SUPERSEDED_GRACE_S` (default 7200; LIVE, read at each eviction pass): a superseded snapshot is
    /// evicted ahead of the global LRU only once it has been idle this long; until then it is an ordinary LRU entry.
    /// 0 = at once (the 12-16 behaviour, which deleted the checkpoints and older turns a diverged prompt would have
    /// restored from within seconds of their being written).
    pub static SNAPSHOT_SUPERSEDED_GRACE_S = Knob::int("V41_SNAPSHOT_SUPERSEDED_GRACE_S", 7200, 0, 1 << 30).live();

    // ---- embed phase (docs/v41/EMBED_PHASE_DESIGN.md; static unless marked)
    /// `V41_EMBED_PHASE_TOKENS` (default 16384): max tokens in one embed
    /// phase. Sizes the dGPU loan.
    pub static EMBED_PHASE_TOKENS = Knob::int("V41_EMBED_PHASE_TOKENS", 16384, 64, 1 << 20);
    /// `V41_EMBED_SUB_ROWS` (default 1024): rows per sub-batch. Sizes the loan.
    pub static EMBED_SUB_ROWS = Knob::int("V41_EMBED_SUB_ROWS", 1024, 16, 65_535);
    /// `V41_EMBED_MAX_INPUT_TOKENS` (default 8192): tokens per input (EOS
    /// included); at most the phase's tokens.
    pub static EMBED_MAX_INPUT_TOKENS = Knob::int("V41_EMBED_MAX_INPUT_TOKENS", 8192, 2, 1 << 20);
    /// `V41_EMBED_MAX_REQUEST_TOKENS` (default 262144): tokens per request.
    pub static EMBED_MAX_REQUEST_TOKENS = Knob::int("V41_EMBED_MAX_REQUEST_TOKENS", 262_144, 2, MAX);
    /// `V41_EMBED_QUEUE_TOKENS` (default 1048576 = 64 full phases): queued
    /// tokens before a 503 (an empty queue always takes one request).
    pub static EMBED_QUEUE_TOKENS = Knob::int("V41_EMBED_QUEUE_TOKENS", 1 << 20, 1, MAX);
    /// `V41_EMBED_MAX_SHARE` (live, default 50): percent of wall time embed
    /// phases may take while the LLM has work (100 = no gap).
    pub static EMBED_MAX_SHARE = Knob::int("V41_EMBED_MAX_SHARE", 50, 1, 100).live();
    /// `V41_TOOL_CALL_STREAM` (live, default on): on a streamed completion,
    /// send a tool call as it is generated -- id and name when the call
    /// opens, string arguments as they arrive, other arguments as each one
    /// closes. Off: each call goes out whole when it closes. Read once per
    /// request.
    pub static TOOL_CALL_STREAM = Knob::flag("V41_TOOL_CALL_STREAM", true).live();
    /// `V41_EMBED_KEEP_HOST` (live, default on): keep the embed phase's two
    /// pinned host buffers (2 x ~102 MiB of host RAM, no device memory, no
    /// expert slots) between phases instead of allocating them per phase.
    /// Off: the pair is freed at the end of the next phase.
    pub static EMBED_KEEP_HOST = Knob::flag("V41_EMBED_KEEP_HOST", true).live();
    /// `V41_EMBED_VERIFY` (live, default on): read every returned loan chunk
    /// back and compare it with the image's hash.
    pub static EMBED_VERIFY = Knob::flag("V41_EMBED_VERIFY", true).live();
    /// `V41_EMBED_LOAN_IMAGE` (default `$HOME/.cache/deepstrix/embed-loan.img`):
    /// where the loaned dGPU bytes are copied at startup; a `:`-separated list
    /// puts one copy on each drive and returns read all of them in parallel.
    pub static EMBED_LOAN_IMAGE = Knob::text("V41_EMBED_LOAN_IMAGE");
    /// `V41_EMBED_GGUF_REPLICAS` (`:`-separated): identical copies of
    /// `--embed-gguf` on other drives; the layer stream reads all of them.
    pub static EMBED_GGUF_REPLICAS = Knob::text("V41_EMBED_GGUF_REPLICAS");
    /// `V41_EMBED_READERS` (default 32): O_DIRECT reader threads per span.
    /// MEASURED 2026-10-05 (embed_read_bench, 3.86 GB, YMTC + E100): 8 -> 5.27,
    /// 16 -> 5.66, 32 -> 6.47, 48 -> 6.26 GB/s (buffered x4: 1.65).
    pub static EMBED_READERS = Knob::int("V41_EMBED_READERS", 32, 1, 256);
    /// `V41_EMBED_FAULT_LAYER` (gates only, live; default off): every embed phase's
    /// forward fails after this layer (design §10, gate E6).
    pub static EMBED_FAULT_LAYER = Knob::int("V41_EMBED_FAULT_LAYER", MAX, 0, MAX).live();
}

#[cfg(test)]
mod tests {
    use super::*;
    use v4flash_kernels::knobs::{Kind, Knob};

    #[test]
    fn the_table_is_sane_and_only_the_legacy_file_knobs_are_live() {
        let all: Vec<&Knob> = ALL.iter().chain(v4flash_kernels::knobs::ALL.iter()).copied().collect();
        let mut names = std::collections::HashSet::new();
        for k in &all {
            assert!(k.name.starts_with("V41_"), "{}", k.name);
            assert!(names.insert(k.name), "{} declared twice", k.name);
            assert!(k.live || k.legacy.is_none(), "{}: a legacy _FILE knob is live", k.name);
            if let Some(f) = k.legacy {
                assert!(f.ends_with("_FILE"), "{f}");
            }
            assert!(!(k.live && matches!(k.kind, Kind::Text)), "{}: text knobs are static", k.name);
        }
        // Live: the eight 10-01 `_FILE` knobs, the live-trace trigger, Tier
        // B's device timing (its kill switch), the box-2 partial upload and the
        // layer-major group prefetch and the speculating-streams count (A/B'd
        // per turn), the embed phase's share and return verification (read
        // between phases), the arena graph keys with their canary and
        // taint-probe gate hook (read once per arena step), and the
        // predicted-miss prefetch knobs with the speculative budget, the margin
        // filter, the abort bars and the nursery-prior mark (A/B'd per turn;
        // read once per decode step into `het::lookahead::Cfg`), the cache
        // prior's protect count (an uncaptured kernel scalar), and the hot
        // split's placement knobs (read at each hot-set refresh; the holder
        // switch, the replicated leg and its cost model per route), and the dGPU
        // fusion switches G1 / G2 / G3 / G4 / G6 (read per decode lane-layer; default off) and G3's kernel
        // choice (read per G3 launch; default the round-1 kernel), and (10-14) the range-pass late reads (read per
        // prefill range pass), the async snapshot save and its memory cap (read per prefill finish), and the long-job
        // threshold (read once per prefill job), and (10-17) the deferred shared expert (sampled once per
        // ready-first decode step).
        let mut live: Vec<&str> = all.iter().filter(|k| k.live).map(|k| k.name).collect();
        live.sort();
        assert_eq!(live, [
            "V41_ATTN_G3", "V41_ATTN_G3_KERNEL",
            "V41_B1_HOT_B2HEAD", "V41_B1_HOT_HOLDER", "V41_B1_HOT_IL_HYST", "V41_B1_HOT_IL_PER_LAYER", "V41_B1_HOT_KEEP_PREFILL",
            "V41_B1_HOT_LEG_IG0", "V41_B1_HOT_LEG_IG_B", "V41_B1_HOT_LEG_IG_D", "V41_B1_HOT_LEG_IG_N", "V41_B1_HOT_LEG_LINK_ADD_US",
            "V41_B1_HOT_LEG_OPEN_MS", "V41_B1_HOT_LEG_S0_US", "V41_B1_HOT_LEG_SB_US", "V41_B1_HOT_LEG_SD_US",
            "V41_B1_HOT_MAX_CHANGE", "V41_B1_HOT_MOVES", "V41_B1_HOT_POLICY", "V41_B1_HOT_PREWARM_STEP", "V41_B1_HOT_REP",
            "V41_B1_HOT_REP_HYST", "V41_B1_HOT_REP_LEG", "V41_B1_HOT_TARGET", "V41_B1_HOT_TOL", "V41_B1_MIRROR_FRAC", "V41_B1_PROTECT_OWNED", "V41_B1_REWARM_AFTER_PREFILL",
            "V41_B2_MISS_PREFETCH", "V41_B2_MISS_PREFETCH_CAP", "V41_B2_MISS_PREFETCH_MARGIN", "V41_B2_MISS_PREFETCH_MAX_PER_LL_X10",
            "V41_B2_MISS_PREFETCH_MAX_WORDS_STEP", "V41_B2_MISS_PREFETCH_RANK", "V41_B2_NURSERY_PRIOR", "V41_B2_PIN_PREFILL_BAND",
            "V41_B2_SOFT_HINT", "V41_B2_SOFT_MAP", "V41_B2_SOFT_PRIOR", "V41_B2_SPEC_BUDGET", "V41_DGPU_COMBINE3", "V41_DGPU_ENGRAM_ASYNC", "V41_DGPU_G1_FUSED", "V41_DGPU_G4_SHARED", "V41_DGPU_G6_BOUNDARY", "V41_DGPU_QKV_FRONT", "V41_DGPU_ROUTER_X2", "V41_DGPU_SX_DEFER", "V41_DGPU_ZC_MULTI_SPEC", "V41_DGPU_ZC_PUSH",
            "V41_EMBED_FAULT_LAYER", "V41_EMBED_KEEP_HOST", "V41_EMBED_MAX_SHARE", "V41_EMBED_VERIFY", "V41_ENGRAM_HEDGE_MS", "V41_EVTRACE_DEV", "V41_EXPERT_HEDGE_MS", "V41_LM_ENGRAM_ASYNC", "V41_LM_LAYER_OUTER", "V41_LM_PREFETCH", "V41_LM_PREFETCH_AHEAD", "V41_LM_PREFETCH_LAST_ONLY", "V41_LM_PREFETCH_PER_REQ", "V41_LM_PREFILL", "V41_LM_QUANTUM_LAYERS", "V41_LM_SEED_ASYNC", "V41_LM_STAGE_KEEP", "V41_LONG_PREFILL_TOKENS",
            "V41_MOE_WMMA_F16", "V41_MS_BURST_SCALE", "V41_MS_CTX_CHECK", "V41_MS_DECODE_BURST_MIN_MS", "V41_MS_DECODE_BURST_MS", "V41_MS_DSPARK_STREAMS", "V41_MS_ENGRAM_THREADS", "V41_MS_GRAPHS", "V41_MS_GRAPH_KEYS", "V41_MS_HEAD_CANDS", "V41_MS_LANES_LEARNED",
            "V41_MS_PIPELINE_MIN_ROWS", "V41_MS_PREEMPT", "V41_MS_PREEMPT_FRESH_MS", "V41_MS_PREEMPT_GAP_MS", "V41_MS_PREEMPT_MAX_MS", "V41_MS_PREFILL_BURST_MIN_MS", "V41_MS_PREFILL_BURST_MS", "V41_MS_PROFILE", "V41_MS_PROFILE_SAMPLE", "V41_MS_SPEC_LANES", "V41_MS_TAINT_PROBE", "V41_MTP_DEVICE_MARKOV", "V41_MTP_MHC_FAST", "V41_MTP_ROUTER_BATCHED", "V41_PERFETTO_KERNELS", "V41_PERFETTO_STEPS", "V41_PREFILL_B1_FILLER", "V41_PREFILL_COLD_ASYNC", "V41_PREFILL_COLD_ASYNC_RANGE", "V41_PREFILL_COLD_B1", "V41_PREFILL_COLD_B1_FRAC", "V41_PREFILL_COLD_B1_MAX", "V41_PREFILL_COLD_FORCE_LATE", "V41_PREFILL_COLD_LATE_MAX_LAYER", "V41_PREFILL_COLD_LATE_SKIP", "V41_PREFILL_PIN_INFLIGHT", "V41_PREFILL_SPLIT", "V41_PREFILL_SPLIT_PRIOR",
            "V41_REMOTE_PARTIAL_ASYNC", "V41_SNAPSHOT_ASYNC_MAX_IMAGE_MB", "V41_SNAPSHOT_ASYNC_MAX_MB", "V41_SNAPSHOT_KEEP_CHAIN", "V41_SNAPSHOT_SAVE_ASYNC", "V41_SNAPSHOT_SUPERSEDED_GRACE_S", "V41_SUB_ADMIT_FRAC", "V41_SUB_ADMIT_SECOND", "V41_SUB_ADMIT_WEIGHT", "V41_SUB_DEFER_ACCEPTED", "V41_SUB_LAMBDA", "V41_SUB_PROTECT", "V41_TOOL_CALL_STREAM",
        ]);
        // The parses these knobs had before.
        let p = |k: &Knob, s: &str| k.kind.parse(s);
        assert_eq!(p(&MS_DSPARK, "accept"), Some(1));
        assert_eq!(p(&MS_DSPARK, "on"), Some(1));
        assert_eq!(p(&MS_HEAD_CANDS, "check"), Some(2));
        assert_eq!(p(&MS_HEAD_CANDS, "0"), Some(1));
        assert_eq!(p(&MS_STAGGER, "2"), Some(2));
        assert_eq!(p(&MS_PIPELINE_MIN_ROWS, "1"), Some(2), "never below 2");
        assert_eq!(p(&MS_ENGRAM_THREADS, "9999"), Some(512));
        assert_eq!(p(&MS_DSPARK_RING, "solo"), Some(1));
        assert_eq!(p(&MS_CHECKPOINT_EVERY, "0"), Some(0), "0 = periodic checkpoints off");
    }
}
