//! The knob classification and the knob hash (design 4.4).
//!
//! Every file header records the effective numerics generation: the code
//! constant [`super::KV_NUMERICS_GEN`] AND a hash over the values of every env
//! knob that can change prefill numerics. A knob flipped only in the launch env
//! changes no commit, so the constant alone would hide it (R5-1).
//!
//! The classification below covers EVERY string literal of a knob name
//! (`V41_*`, `DEEPSTRIX_*`, `VIT_*`) in the kernels, core, vision and server
//! crates, not only `std::env::var` calls: reads hide in wrappers whose key is a
//! variable (`env_f` / `env_u` in `expert_pager.rs`, `env_usize` in
//! `multistream.rs`). [`tests::knob_literals_are_classified`] fails on any
//! literal not listed here and on any listed name that no longer occurs.
//!
//! **The rule.** A knob is `N` iff it can change the bits of anything the
//! prefill stores (compressed rows, index keys, accumulators, the encoder and
//! decoder windows, the DSpark ring seeded at finish) by changing either
//! - WHAT is computed: a kernel arm, precision, fusion, or the batch / lane /
//!   chunk geometry a kernel picks its arm by (E3); Engram; the vision tower;
//! - or WHICH device computes a prefill row: box-1 ownership and residency
//!   (the hot set, box-1 pool geometry, catch-all, partition, box-1 prefetch
//!   admission), because box-1 residency decides what goes to box 2.
//!
//! Box-2 residency, prefetch and IO pacing (`V41_B2_PIN_*`, `V41_LM_PREFETCH`,
//! `V41_LOOKAHEAD_PREFETCH`, readahead, read threads) are `P`: box 2 computes
//! whatever the hub's split assigns it, whatever is resident there, so they
//! change only WHEN bytes arrive. Decode-only knobs, scheduling, logging,
//! paths and pure IO are `P`. When in doubt, `N`: over-inclusion only adds a
//! generation pair to the headers, under-inclusion hides drift.
//!
//! **The hash covers only knobs that are SET** (name, length, value, sorted
//! by name), so adding a knob to this table changes nobody's hash until
//! someone sets it.
//!
//! **Known gaps (M2).** The hash is taken from the launch env at open; two
//! kinds of knobs escape it:
//! - knobs re-read at run time: `V41_MS_LM_FILE` re-reads its file every 2 s
//!   per job, and `V41_B2_KNOBS` is the PATH of box 2's runtime knob file
//!   (merge, fast_chain, coalesce), hashed as a path, not as values;
//! - knobs read by the box-2 daemon itself (`V41_B2_MERGE`,
//!   `V41_B2_FAST_CHAIN`, ...), hashed from the hub's environment, which need
//!   not be box 2's.
//!
//! - (12-16) LIVE knobs set through the hub's knob file
//!   (`/dev/shm/deepstrix-knobs.txt`): most numerics knobs in production are
//!   set there, not in the launch env, and can change between two jobs.
//!
//! One premise above no longer holds in production (12-16): with
//! `V41_PREFILL_COLD_B1` on, a pick that is cold on box 2 is computed on box 1,
//! so box-2 RESIDENCY decides which device computes a prefill row. Box-2
//! residency is state, not a knob: no hash can cover it. The exactness gates
//! must therefore treat a resume as bitwise only in a configuration that does
//! not depend on residency (design decision 6), and M0 must measure the
//! residency null with `V41_PREFILL_COLD_B1` as deployed.
//!
//! M2 closes the three knob gaps: a job hashes the values it resolved (with
//! [`knob_hash_with`]) and passes them per write (`ChunkWriteReq::knob_hash`,
//! `TailWriteReq::knob_hash`), and box 2 reports its own (e.g. in HELLO).
//!
//! The initial classification (2026-10-01) read each literal's use sites; the
//! reasons are one line each. The 2026-12-15 pass (169 literals after the
//! rebase) read the typed registries' doc comments (`knobs.rs` in the server
//! and kernels crates, box 2's table in `remote_experts.rs`) and, where a
//! "decode" knob is read in `forward_prefill.rs`, its gate: one gated on
//! `RowLayout::Arena` / `cap_ok` / the ready-first driver is `P`, one gated
//! only on the row count is `N` (short prefill lanes take it).

/// Can this knob change prefill numerics?
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Numerics,
    Plain,
}

use Class::{Numerics as N, Plain as P};

/// `(name, class, why)`, sorted by name.
pub const KNOBS: &[(&str, Class, &str)] = &[
    ("DEEPSTRIX_ALLOW_IMAGE_DIRS", P, "image path allow-list for requests; no compute effect"),
    ("DEEPSTRIX_ATTN_LEGACY_STRIDE", N, "rollback of prefill attention-scores stride/scratch layout (doubt: cheap N)"),
    ("DEEPSTRIX_BIAS_VL_FILE", N, "router bias_vl sidecar for image rows; weights file outside namespace fingerprint"),
    ("DEEPSTRIX_COMP_GATHER", N, "compressor pooling gather vs serial loop on the prefill path"),
    ("DEEPSTRIX_COMP_GEMM", N, "compressor kv/score projection WMMA GEMM (not bit-exact) vs matvec"),
    ("DEEPSTRIX_COMP_TILED", N, "compressor projection batch-tiled matvec pair vs plain matvec"),
    ("DEEPSTRIX_DUMP_DIR", P, "test/fixture only (tests/)"),
    ("DEEPSTRIX_DUMP_RESIDUAL_DIR", P, "residual dump dir; observe only"),
    ("DEEPSTRIX_DUMP_SUBTENSOR_DIR", P, "subtensor dump dir; observe only (adds syncs, disables arena graphs)"),
    ("DEEPSTRIX_DUMP_SUBTENSOR_LAYER", P, "subtensor dump layer (legacy name); observe only"),
    ("DEEPSTRIX_DUMP_SUBTENSOR_LAYERS", P, "subtensor dump layer list; observe only"),
    ("DEEPSTRIX_EXPERT_LOAD_PROFILE", P, "load-time read/copy timing; observe only"),
    ("DEEPSTRIX_EXPERT_READ_THREADS", P, "expert load read threads; IO only, same bytes"),
    ("DEEPSTRIX_EXPERT_STATS", P, "single-token path expert pick stats; observe only"),
    ("DEEPSTRIX_EXPERT_TRACE", P, "single-token path expert pick trace; observe only"),
    ("DEEPSTRIX_F32_SCORES", N, "attention scores in f32 instead of f16 (prefill batched attention kernels)"),
    ("DEEPSTRIX_FAST_EXPERT_LOAD", P, "expert load mechanism; IO only, same bytes"),
    ("DEEPSTRIX_FAST_LOAD", P, "weight load mechanism; byte-identity tested (fast_load_bytes_match)"),
    ("DEEPSTRIX_GFX_TARGETS", P, "compile-time; changes need a code/build change"),
    ("DEEPSTRIX_GGUF", P, "test/fixture only (tests/)"),
    ("DEEPSTRIX_GTT_NODE", P, "test/fixture only (tests/)"),
    ("DEEPSTRIX_HANG_DEADLINE_MS", P, "server hang watchdog timing"),
    ("DEEPSTRIX_HEARTBEAT_TOKENS", P, "heartbeat log interval"),
    ("DEEPSTRIX_HF_THREADS", P, "HF safetensors reader threads; IO only"),
    ("DEEPSTRIX_IQ2S_BLOB_DIR", P, "test/fixture only (tests/)"),
    ("DEEPSTRIX_IQ2S_KW_MAX_CHUNK", P, "compile-time; changes need a code/build change"),
    ("DEEPSTRIX_IQ3S_BLOB", P, "test-only blob path (cfg(test) in iq3_s_ref.rs)"),
    ("DEEPSTRIX_IQ3S_BLOB_DIR", P, "test/fixture only (tests/)"),
    ("DEEPSTRIX_IQ3S_KW_MAX_CHUNK", P, "compile-time; changes need a code/build change"),
    ("DEEPSTRIX_KERNEL_CFLAGS", P, "compile-time; changes need a code/build change"),
    ("DEEPSTRIX_MMPROJ", P, "vision tower weights path; tower fingerprint is in the namespace"),
    ("DEEPSTRIX_PREFILL_PROFILE", P, "prefill stage profiling; observe only (serialises lanes, timing)"),
    ("DEEPSTRIX_SEL_STATS", P, "router selection stats; observe only"),
    ("DEEPSTRIX_SNAPSHOT_KEEP_PER_SESSION", P, "snapshot-store retention"),
    ("DEEPSTRIX_SNAPSHOT_REUSE", P, "snapshot-store reuse on/off"),
    ("DEEPSTRIX_SUBSTITUTE_RESIDUAL", N, "debug residual substitution alters computation (forward_token path; cheap N)"),
    ("DEEPSTRIX_TOKEN_PROFILE", P, "per-token HIP event profiling; observe only"),
    ("DEEPSTRIX_TRACE_TOKENS", P, "token trace logging"),
    ("DEEPSTRIX_VISION_DEVICE", P, "test/fixture only (tests/)"),
    ("V41_", P, "log-filter prefix literal, not a knob"),
    ("V41_ALLOW_MISSING_FLOORS", P, "test/fixture only (tests/)"),
    ("V41_API_STRICT", P, "API: 400 on unimplemented sampling params; request handling only"),
    ("V41_ATTN_COMP_CAP", N, "debug clamp of compressed attention rows (forward_layer path; cheap N)"),
    ("V41_ATTN_DEC_FUSED", N, "fused attention kernel for lanes <= 16 rows; short prefill lanes take it"),
    ("V41_ATTN_DEC_SCORE", N, "attention score kernel for lanes <= 16 rows (short prefill lanes)"),
    ("V41_ATTN_DEC_SCORE_BLK128", N, "attention score kernel variant for lanes <= 16 rows (short prefill lanes)"),
    ("V41_ATTN_G3", N, "fused G3 attention launch; gated by rows (<= 16, dec_fuse), not Arena, so short prefill lanes take it (claimed bit-identical)"),
    ("V41_ATTN_G3_KERNEL", N, "which kernel runs a G3 launch (g3 / W1 / W2 / W4); reachable from short prefill lanes (claimed same bytes)"),
    ("V41_ATTN_META_FILL", P, "attention metadata upload via kernel args; device bytes identical"),
    ("V41_ATTRIBUTES_RAW", P, "test/fixture only (tests/)"),
    ("V41_B1_HOT", N, "box-1 hot-set ownership on/off vs hash split; changes MoE box split"),
    ("V41_B1_HOT_", P, "knob-name prefix literal in tests/, not a knob"),
    ("V41_B1_HOT_B2HEAD", N, "interleave: box 2's head share per layer; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_HOLDER", P, "holder routing applies to Arena (decode) rows only (holder_rows in the pick loop)"),
    ("V41_B1_HOT_HYST", N, "box-1 hot-set hysteresis; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_IL_HYST", N, "interleave region hysteresis; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_IL_PER_LAYER", N, "interleave box-1 ids per layer; also sizes the long-job split's cold head"),
    ("V41_B1_HOT_KEEP_PREFILL", P, "box-2 prefill band release order (KEEP set); box-2 residency only"),
    ("V41_B1_HOT_LEG_IG0", P, "replicated-pick leg cost model; rep_route is Arena (decode) rows only"),
    ("V41_B1_HOT_LEG_IG_B", P, "replicated-pick leg cost model; rep_route is Arena (decode) rows only"),
    ("V41_B1_HOT_LEG_IG_D", P, "replicated-pick leg cost model; rep_route is Arena (decode) rows only"),
    ("V41_B1_HOT_LEG_IG_N", P, "replicated-pick leg cost model; rep_route is Arena (decode) rows only"),
    ("V41_B1_HOT_LEG_LINK_ADD_US", P, "replicated-pick leg cost model; rep_route is Arena (decode) rows only"),
    ("V41_B1_HOT_LEG_OPEN_MS", P, "replicated-pick leg cost model; rep_route is Arena (decode) rows only"),
    ("V41_B1_HOT_LEG_S0_US", P, "replicated-pick leg cost model; rep_route is Arena (decode) rows only"),
    ("V41_B1_HOT_LEG_SB_US", P, "replicated-pick leg cost model; rep_route is Arena (decode) rows only"),
    ("V41_B1_HOT_LEG_SD_US", P, "replicated-pick leg cost model; rep_route is Arena (decode) rows only"),
    ("V41_B1_HOT_MASS", N, "box-1 hot-set mass cap; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_MAX_CHANGE", N, "box-1 hot-set churn cap; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_MIN_PICKS", N, "box-1 hot-set warm threshold; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_MOVES", N, "interleave newcomers per refresh; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_PER_LAYER", N, "box-1 hot-set size; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_POLICY", N, "hot-set policy top vs interleave; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_PREWARM_STEP", N, "box-1 background reads of newcomers / rewarm per decode step; box-1 residency (doubt: N)"),
    ("V41_B1_HOT_REFRESH", N, "box-1 hot-set refresh period; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_REP", N, "replicated ids per layer; prefill keeps a replicated id on box 1 (ownership)"),
    ("V41_B1_HOT_REP_HYST", N, "replicated-set hysteresis; set membership decides box in prefill"),
    ("V41_B1_HOT_REP_LEG", P, "leg of a replicated pick; rep_route is Arena (decode) rows only, prefill keeps box 1"),
    ("V41_B1_HOT_SLACK", N, "box-1 hot-set size slack; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_TARGET", N, "interleave box-1 mass target; ownership decides box1/box2 MoE split"),
    ("V41_B1_HOT_TOL", N, "interleave balance tolerance; ownership decides box1/box2 MoE split"),
    ("V41_B1_MIRROR_FRAC", P, "hub share of striped expert reads sent to the mirror drive; IO only, same bytes"),
    ("V41_B1_PAGE_MISSES", N, "box 1 pages its partition misses itself instead of handing them to box 2"),
    ("V41_B1_PREFETCH", N, "box-1 misses go to box 2 by residency in the prefill pick loop"),
    ("V41_B1_PREFETCH_ADMIT", N, "box-1 residency fill rate; residency decides box under B1_PREFETCH"),
    ("V41_B1_PREFETCH_MIN_TOUCH", N, "box-1 residency admission gate; residency decides box under B1_PREFETCH"),
    ("V41_B1_PROTECT_OWNED", N, "prefill misses skip owned box-1 slots and the long-job split reserves headroom (residency + split)"),
    ("V41_B1_REWARM_AFTER_PREFILL", N, "box-1 background rewarm of owned experts after a prefill burst; box-1 residency (doubt: N)"),
    ("V41_B2_ASSERT_NO_SURPRISE", P, "pin-ledger assertion (panic); no compute effect"),
    ("V41_B2_ASSERT_PINNED", P, "box-2 pin assertion (panic); no compute effect"),
    ("V41_B2_COALESCE", N, "box-2 coalesced expert read; documented corruption history (cheap N)"),
    ("V41_B2_COALESCE_CHECK", P, "byte-compare of coalesced reads; logs only"),
    ("V41_B2_DBG", P, "box-2 debug logging"),
    ("V41_B2_DECODE_BUSY_POLL_US", P, "socket busy-poll timing"),
    ("V41_B2_DECODE_DOWN", N, "box-2 batched pass runs decode down kernel per token (diagnostic arm)"),
    ("V41_B2_EARLY_PAGE", P, "box-2 early paging of queued requests; residency/timing only"),
    ("V41_B2_ENCODER_VICTIMS_FIRST", P, "box-2 eviction order; residency only"),
    ("V41_B2_EVTRACE_DEV", P, "box-2 Tier B device trace records; observe only"),
    ("V41_B2_FAST_CHAIN", N, "box-2 short MoE chain for b <= 16 (claimed bit-identical; compute variant)"),
    ("V41_B2_GLOBAL_POOL", P, "box-2 pool eviction scope; residency only"),
    ("V41_B2_GPU_REPACK", P, "box-2 MXFP4 byte repack on GPU vs CPU; byte permutation, same bytes"),
    ("V41_B2_HITS_FIRST", N, "box-2 two-pass hits-first MoE (claimed bit-identical; compute variant)"),
    ("V41_B2_KNOBS", N, "path of box-2 runtime knobs file that can flip merge/fast_chain/coalesce"),
    ("V41_B2_LAND_MAX_PER_POLL", P, "box-2 landing pace of completed background reads; residency timing only"),
    ("V41_B2_LAND_POLL", P, "box-2 lands background reads in the GPU-drain poll; residency timing only"),
    ("V41_B2_LAND_TWO_PHASE", P, "box-2 reads down roles between batched_pass_gateup and _down (the same two halves batched_pass runs)"),
    ("V41_B2_LIKELY_GATEUP_ONLY", P, "box-2 hint reads fetch gate/up roles first; IO only"),
    ("V41_B2_LIKELY_PAUSE_FOR_CERTAIN", P, "box-2 hint read chunks pause for certain reads; IO pacing"),
    ("V41_B2_MERGE", N, "box-2 merges two lanes into one MoE pass; row count picks WMMA arms"),
    ("V41_B2_MERGE_WAIT_US", N, "merge partner wait; decides whether passes merge (row-count arms)"),
    ("V41_B2_MISS_PAR", P, "box-2 concurrent miss reads; IO only"),
    ("V41_B2_MISS_PREFETCH", P, "decode-step predicted-miss hints to box 2 (look-ahead router is Arena rows only)"),
    ("V41_B2_MISS_PREFETCH_CAP", P, "decode-step hint words cap; box-2 prefetch only"),
    ("V41_B2_MISS_PREFETCH_MARGIN", P, "decode-step hint margin filter; box-2 prefetch only"),
    ("V41_B2_MISS_PREFETCH_MAX_PER_LL_X10", P, "decode-step hint abort bar; box-2 prefetch only"),
    ("V41_B2_MISS_PREFETCH_MAX_WORDS_STEP", P, "decode-step hint abort bar; box-2 prefetch only"),
    ("V41_B2_MISS_PREFETCH_RANK", P, "decode-step hint rank cut; box-2 prefetch only"),
    ("V41_B2_MODE_EVICT", P, "box-2 mode-aware eviction; residency only"),
    ("V41_B2_NURSERY", P, "box-2 nursery slots for hinted reads; box-2 residency only"),
    ("V41_B2_NURSERY_LANES", P, "box-2 nursery recycle rule; box-2 residency only"),
    ("V41_B2_NURSERY_PRIOR", P, "marks hinted words incoming for the decode cache prior; decode steps only"),
    ("V41_B2_ODIRECT", P, "box-2 O_DIRECT reads; IO only, same bytes"),
    ("V41_B2_PARK", P, "box-2 serves queued requests while one pages; scheduling only"),
    ("V41_B2_PARK_LOG", P, "box-2 park logging"),
    ("V41_B2_PIN", P, "box-2 pin ledger on/off; residency only"),
    ("V41_B2_PIN_DECAY_STEPS", P, "box-2 pin ledger decay; residency only"),
    ("V41_B2_PIN_HEADROOM", P, "box-2 pin headroom; residency only"),
    ("V41_B2_PIN_PREFILL_BAND", P, "box-2 pin prefill band; residency only"),
    ("V41_B2_PIN_PREFILL_BAND_FILE", P, "box-2 pin prefill band (file); residency only"),
    ("V41_B2_PIN_RESERVE", P, "box-2 unpinnable reserve; residency only"),
    ("V41_B2_PIN_RESTORE", P, "box-2 pin restore; residency only"),
    ("V41_B2_PIN_RESTORE_PER_REQ", P, "box-2 pin restore rate; residency only"),
    ("V41_B2_PIN_WANTS", P, "box-2 pin ranking input; residency only"),
    ("V41_B2_POOL_FLOOR", P, "box-2 per-layer pool floor; residency only (bit-identical measured)"),
    ("V41_B2_PREFETCH_PAR", P, "box-2 prefetch readers; IO only"),
    ("V41_B2_PREFETCH_RESERVE", P, "box-2 prefetch reader reserve; IO only"),
    ("V41_B2_PREFETCH_SETS", P, "box-2 prefetch staging sets; IO only"),
    ("V41_B2_PREFILL_BUDGET", P, "box-2 decode victims per prefill phase; residency only"),
    ("V41_B2_PREFILL_BUDGET_LAST", P, "box-2 decode victims for last-unit prefill requests; box-2 residency only"),
    ("V41_B2_PREFILL_BUDGET_LONG", P, "box-2 decode victims for a long job's phase; box-2 residency only"),
    ("V41_B2_PREFILL_ROUTE", P, "box-2 drive routing for prefill reads; IO only"),
    ("V41_B2_PREFILL_STAGE", P, "box-2 prefill staging band size; residency only"),
    ("V41_B2_READAHEAD_PAR", P, "box-2 readahead readers; IO only"),
    ("V41_B2_READAHEAD_PAUSE", P, "box-2 readahead chunks pause for demand reads; IO pacing"),
    ("V41_B2_READAHEAD_QUEUE", P, "box-2 readahead queue bound; IO only"),
    ("V41_B2_READAHEAD_SETS", P, "box-2 readahead staging sets; IO only"),
    ("V41_B2_RESTORE", P, "box-2 restore of evicted decode experts; residency only"),
    ("V41_B2_ROLE_STRIPES", P, "box-2 per-role read striping; IO only, same bytes"),
    ("V41_B2_ROUTE", P, "box-2 drive routing (split/urgency); IO only"),
    ("V41_B2_SCAN_CLASS", P, "box-2 two-class LRU; residency only"),
    ("V41_B2_SOFT_HINT", P, "look-ahead hint filter treats soft-held as resident; decode hints only"),
    ("V41_B2_SOFT_MAP", N, "box 2 reports its soft-held map; feeds the soft bit V41_B2_SOFT_PRIOR reads (doubt: N)"),
    ("V41_B2_SOFT_PRIOR", N, "nonres_for_miss treats soft-held as resident: changes which prefill picks are COLD under V41_PREFILL_COLD_B1"),
    ("V41_B2_SPEC_BUDGET", P, "decode-step budget of speculative words to box 2; prefetch / restore pacing"),
    ("V41_B2_SPEC_CHUNK_KB", P, "box-2 background read chunking; IO only"),
    ("V41_BATCH_BUSY_POLL_US", P, "socket busy-poll timing"),
    ("V41_BENCH_LAYER", P, "test/fixture only (tests/)"),
    ("V41_CANDIDATE_POOL", N, "hierarchical candidate pool changes attention selection (prefill and decode)"),
    ("V41_CAND_THRESH_ILP", N, "candidate threshold kernel variant for small batches (prefill tails)"),
    ("V41_CED", N, "CED encoder/decoder split changes which layers prefill computes"),
    ("V41_COMP_POSITIONAL", N, "=1 overrides compressor n_comp_after with the positional formula"),
    ("V41_COMP_POS_DBG", P, "compressor positional-count mismatch logging"),
    ("V41_COMP_ROLLBACK", P, "compressor speculative rollback (DSpark verify, decode only)"),
    ("V41_DECODE_BUSY_POLL_US", P, "socket busy-poll timing"),
    ("V41_DECODE_LOGITS_DUMP", P, "decode logits dump; observe only"),
    ("V41_DECODE_PRESUBMIT", P, "single-token decode shared-expert reorder (forward_layer)"),
    ("V41_DEC_FUSE", N, "fused launch chains for lanes <= 16 rows (short prefill lanes)"),
    ("V41_DEC_SKIP_DEAD", N, "skips launches judged dead on the batched path (any b; cheap N)"),
    ("V41_DGPU_COMBINE3", N, "folds the + shared add into the FFN combine for dec_fuse lanes; no Arena gate (claimed bit-identical)"),
    ("V41_DGPU_ENGRAM_ASYNC", P, "decode-arena Engram rows via pinned staging + async copy; same bytes"),
    ("V41_DGPU_G1_DBG", P, "G1 router block debug; G1 runs on Arena (decode) rows only"),
    ("V41_DGPU_G1_FUSED", P, "fused decode router block; g1_on requires RowLayout::Arena"),
    ("V41_DGPU_G1_NPF", P, "G1 kernel tuning; G1 runs on Arena (decode) rows only"),
    ("V41_DGPU_G1_TS", P, "G1 timestamp buffer (bench); G1 runs on Arena (decode) rows only"),
    ("V41_DGPU_G1_VARIANT", P, "G1 kernel family; G1 runs on Arena (decode) rows only"),
    ("V41_DGPU_G4_SHARED", P, "fused shared-expert quantize + late mixes; needs ffn_mix_late, which needs cap_ok (arena)"),
    ("V41_DGPU_G4_TS", P, "G4 timestamp buffer (bench); G4 is arena (decode) only"),
    ("V41_DGPU_G6_BOUNDARY", P, "fused decode layer boundary; only when the ready-first decode driver sets g6_allow"),
    ("V41_DGPU_G6_DBG", P, "G6 debug; G6 is ready-first decode only"),
    ("V41_DGPU_G6_MR", P, "G6 kernel tuning; G6 is ready-first decode only"),
    ("V41_DGPU_G6_TS", P, "G6 timestamp buffer (bench); G6 is ready-first decode only"),
    ("V41_DGPU_QKV_FRONT", N, "fused q/kv front at rows 1..=8 on the direct path; its arena-None branch is prefill (claimed bit-identical)"),
    ("V41_DGPU_QKV_FRONT_GRID", N, "work-group count of the QKV front launch A, which short prefill lanes can take (doubt: N)"),
    ("V41_DGPU_ROUTER_X2", P, "router + look-ahead matvec in one launch; look_next exists for Arena rows only"),
    ("V41_DGPU_SX_DEFER", P, "defers the shared expert's enqueue in the ready-first decode driver; prefill never defers"),
    ("V41_DGPU_ZC_MULTI_SPEC", P, "zero-copy push also on multi-spec decode steps; copy mechanism, same bytes"),
    ("V41_DGPU_ZC_PUSH", P, "iGPU takes picks / weights / xq from the pinned pack instead of peer pushes; same bytes"),
    ("V41_DSPARK", P, "legacy DSpark enable (drafting/verify, decode)"),
    ("V41_DSPARK_CONF_MIN", P, "legacy DSpark K policy (decode)"),
    ("V41_DSPARK_DEBUG_MOE", P, "drafter MoE debug; drafting only"),
    ("V41_DSPARK_DENSE_RING", P, "legacy decode-time ring writes"),
    ("V41_DSPARK_DRAFT_TIMING", P, "drafter timing"),
    ("V41_DSPARK_FORCE_N0", P, "legacy DSpark accept debug (decode output only)"),
    ("V41_DSPARK_K", P, "legacy DSpark draft length (decode)"),
    ("V41_DSPARK_LAYER_TIMING", P, "drafter layer timing (mode 2 syncs; timing only)"),
    ("V41_DSPARK_NO_ATTN", P, "drafter ablation; drafts only, ring rows unaffected"),
    ("V41_DSPARK_NO_ROUTED", P, "drafter ablation; drafts only, ring rows unaffected"),
    ("V41_DSPARK_RING_FAST", P, "legacy decode-time batched ring writes"),
    ("V41_DSPARK_SEED_RING", P, "legacy path ring seeding on/off (legacy ring is not stored)"),
    ("V41_DSPARK_STEP_TIMING", P, "legacy DSpark step timing"),
    ("V41_DUMP_CACHES", P, "test/fixture only (tests/)"),
    ("V41_DUMP_FIRST_LOGITS", P, "first logits dump; observe only"),
    ("V41_DUMP_VERIFY_DIST", P, "verify distribution dump; observe only"),
    ("V41_EMBED_FAULT_LAYER", P, "embed phase gate hook (embedding model forward only)"),
    ("V41_EMBED_GGUF_REPLICAS", P, "embed model replica paths; IO only"),
    ("V41_EMBED_KEEP_HOST", P, "embed phase host buffers kept between phases; allocation only"),
    ("V41_EMBED_LOAN_IMAGE", P, "embed dGPU loan image path"),
    ("V41_EMBED_MAX_INPUT_TOKENS", P, "embed API limit"),
    ("V41_EMBED_MAX_REQUEST_TOKENS", P, "embed API limit"),
    ("V41_EMBED_MAX_SHARE", P, "embed phase wall-time share; scheduling"),
    ("V41_EMBED_PHASE_TOKENS", P, "embed phase size / loan sizing (embedding model, not the LLM prefill)"),
    ("V41_EMBED_QUEUE_TOKENS", P, "embed queue bound"),
    ("V41_EMBED_READERS", P, "embed loan reader threads; IO only"),
    ("V41_EMBED_SUB_ROWS", P, "embed sub-batch rows (embedding model, not the LLM prefill)"),
    ("V41_EMBED_VERIFY", P, "embed loan return hash check; observe only"),
    ("V41_ENGRAM_CHUNK128", N, "Engram wkv prefill pass rows 128 vs 64 (designed bit-identical; listed in 4.4)"),
    ("V41_ENGRAM_DIR", P, "Engram tables path; Engram identity is in the namespace"),
    ("V41_ENGRAM_GEMV", N, "Engram wkv prefill projection on Q8 GEMV fallback"),
    ("V41_ENGRAM_HEDGE_MS", P, "decode-step Engram gather hedged read from the mirror; same rows, prefill never hedged"),
    ("V41_ENGRAM_I8X", N, "Engram prefill GEMM kernel variant"),
    ("V41_EVTRACE_DEV", P, "Tier B device timing offload; observe only"),
    ("V41_EVTRACE_DEV_BUFS", P, "Tier B event buffers per pool; observe only"),
    ("V41_EVTRACE_DIR", P, "trace output dir only"),
    ("V41_EVTRACE_KEEP", P, "trace retention"),
    ("V41_EVTRACE_MAX_MB", P, "trace size cap"),
    ("V41_EVTRACE_RING_DIR", P, "trace ring dir"),
    ("V41_EVTRACE_RING_KEEP_MB", P, "trace ring retention"),
    ("V41_EVTRACE_RING_MB", P, "trace ring size"),
    ("V41_EVTRACE_SYS_GPU", P, "trace GPU sensor sampling on/off"),
    ("V41_EVTRACE_SYS_MS", P, "trace system sampling period"),
    ("V41_EXEC_MODE", P, "test/fixture only (tests/)"),
    ("V41_EXIT_GRACE_S", P, "shutdown grace period"),
    ("V41_EXPERT_HEDGE_MS", P, "expert weight read hedged from the mirror copy; IO only, same bytes"),
    ("V41_EXPERT_MIRROR_DIR", P, "expert mirror drive dir; IO only, same bytes"),
    ("V41_EXPERT_MIRROR_FRAC", P, "expert read split across drives; IO only"),
    ("V41_EXPERT_MIRROR_LAYOUT", P, "striped mirror read path for expert planes; IO only, same bytes"),
    ("V41_EXPERT_ODIRECT", P, "expert reads O_DIRECT; IO only"),
    ("V41_EXPERT_PREAD_THREADS", P, "expert pread threads; IO only"),
    ("V41_F16X_256", N, "q_b / wo_a prefill GEMM tile variant"),
    ("V41_F16X_DB_BN64", N, "kv / q_a prefill GEMM tile variant"),
    ("V41_F16_MV_Z16", N, "f16 matvec z16 kernel variant (indexer q, compressor, replay router)"),
    ("V41_FIXTURE_EXPERTS", P, "test/fixture only (tests/)"),
    ("V41_FIXTURE_GGUF", P, "test/fixture only (tests/)"),
    ("V41_GEMV_BPACK", N, "Q8 GEMV b-packed kernel for b <= 16 (prefill tails, replay)"),
    ("V41_GEMV_BPACK_Z16", N, "Q8 GEMV z16 kernel for 16 < b <= 64 (replay lanes)"),
    ("V41_GEMV_TB", N, "Q8 GEMV compile-time-batch twin (small lanes incl. prefill tails)"),
    ("V41_GRID_PAD", N, "padded grids on replay-size launches (claimed bit-identical; cheap N)"),
    ("V41_GROUP_AUDIT", P, "het-split builder audit; observe only"),
    ("V41_GROUP_AUDIT_VERBOSE", P, "audit logging"),
    ("V41_HF_BENCH", P, "test/fixture only (tests/)"),
    ("V41_HF_DIR", P, "test/fixture only (tests/)"),
    ("V41_IDX_BLOCK_ROWS_MAX", N, "caps batched indexer rows per block (multi-block path; selection claimed unchanged)"),
    ("V41_IDX_GATHER_B128", N, "indexer gather kernel variant"),
    ("V41_IDX_SCORE_QREG", N, "indexer score kernel variant"),
    ("V41_IDX_TOPK_HYBRID", N, "indexer top-k kernel variant"),
    ("V41_INDEXER_DBG", P, "indexer debug logging"),
    ("V41_INDEXER_DUMP", P, "indexer dump; observe only"),
    ("V41_INDEXER_FORCE", N, "forces the indexer path in prefill attention"),
    ("V41_INDEX_K", N, "index keys on/off changes stored E2M1 keys and attention selection"),
    ("V41_ISOLATED", P, "test/fixture only (tests/)"),
    ("V41_KNOBS_FILE", N, "path of the live knob file, which can set every LIVE numerics knob at run time (hashed as a path)"),
    ("V41_KV_BENCH_DIR", P, "kvstore M1 bench scratch dir (test only)"),
    ("V41_KV_F16_ROUNDTRIP", N, "restores f16 roundtrip node on the KV write path (claimed no-op)"),
    ("V41_KV_STORE", P, "KV prefix store mode off|shadow|on; store behaviour, not prefill math"),
    ("V41_KV_STORE_CAP_GIB", P, "KV prefix store global cap"),
    ("V41_KV_STORE_PURGE_BUILD", P, "explicit purge of stored files by build, knob hash or generation"),
    ("V41_KV_WRITE_QUEUE_MB", P, "KV store write FIFO bound"),
    ("V41_KV_WRITE_WAIT_MS", P, "KV store backpressure wait per scheduler tick"),
    ("V41_LAYER", P, "test/fixture only (tests/)"),
    ("V41_LAYER_HOST_TIMING", P, "host timing counters"),
    ("V41_LAYER_MAJOR", P, "test/fixture only (tests/)"),
    ("V41_LAYER_MAJOR_BF16RES", P, "test/fixture only (tests/)"),
    ("V41_LAYER_MAJOR_RESEED", P, "test/fixture only (tests/)"),
    ("V41_LAYER_MAJOR_VERBOSE", P, "test/fixture only (tests/)"),
    ("V41_LAYER_MISS_HIST", P, "per-layer miss histogram logging"),
    ("V41_LM_ENGRAM_ASYNC", P, "layer-outer Engram rows via pinned staging + async copy; same bytes, same stream order"),
    ("V41_LM_LAYER_OUTER", N, "layer-outer vs group-major driver of a layer-major prefill window"),
    ("V41_LM_PREFETCH", P, "layer-major box-2 prefetch words; residency only"),
    ("V41_LM_PREFETCH_AHEAD", P, "rolling box-2 prefetch depth in a layer-outer window; box-2 residency only"),
    ("V41_LM_PREFETCH_LAST_ONLY", P, "rolling box-2 prefetch in the last window only; box-2 residency only"),
    ("V41_LM_PREFETCH_PER_REQ", P, "layer-major box-2 prefetch pacing; residency only"),
    ("V41_LM_PREFILL", N, "layer-major prefill driver (designed bit-identical; GPU-gated)"),
    ("V41_LM_QUANTUM_LAYERS", N, "layers per layer-outer pass; pass cuts bound the late-read joins and let decode move residency (doubt: N)"),
    ("V41_LM_ROWS", N, "layer-major window rows (window/sub-chunk planning)"),
    ("V41_LM_SEED_ASYNC", P, "layer-0 seed rows via pinned staging + async copy; same bytes"),
    ("V41_LM_STAGE_KEEP", P, "keeps pinned window staging between jobs; host allocation only"),
    ("V41_LOCAL_CLAIM_MAX", P, "single-token decode local claim cap (forward_layer)"),
    ("V41_LOCAL_PICKS", P, "single-token decode local picks override (forward_layer)"),
    ("V41_LONG_PREFILL_TOKENS", N, "long-job threshold: builds the frozen encoder expert split and turns COLD_B1=short off for the job"),
    ("V41_LOOKAHEAD_DEPTH", P, "look-ahead prefetch hint depth; hints only"),
    ("V41_LOOKAHEAD_PREFETCH", P, "look-ahead routing prefetch (arena rows); hints only"),
    ("V41_LOOKAHEAD_TOPK", P, "look-ahead prefetch hint rank cut; hints only"),
    ("V41_MASK_DBG", P, "remote submit mask logging"),
    ("V41_MAX_TOKENS", P, "test/fixture only (tests/)"),
    ("V41_MHC_ARENA_FUSED", N, "fused mHC mix kernels (b <= 8 pre-attn, b <= 64 pre-ffn)"),
    ("V41_MHC_FAST", N, "one-launch mHC sub-block kernels on small lanes"),
    ("V41_MHC_FFN_LATE", N, "V41_MHC_* family per design 4.4 (arena-gated reorder; cheap N)"),
    ("V41_MHC_GEMM_NARROW", N, "prefill mHC pre-mix GEMM narrow kernel (f16.rs)"),
    ("V41_MHC_NARROW", N, "mHC pre-mix narrow f32 matvec vs WMMA GEMM threshold"),
    ("V41_MHC_PRE_SCALED", N, "decode-exact mHC mix for b <= 8 vs batched form"),
    ("V41_MHC_SPLIT", N, "V41_MHC_* family per design 4.4 (single-token side-stream mixes)"),
    ("V41_MISS_HIST", P, "pager miss histogram; observe only"),
    ("V41_MISS_HIST_EVERY", P, "miss histogram log interval"),
    ("V41_MODEL", P, "test/fixture only (tests/, cfg(test))"),
    ("V41_MODEL_DIR", P, "test/fixture only (tests/)"),
    ("V41_MOE_DOWN_DN2", N, "MoE down small-b kernel variant (rows <= 8)"),
    ("V41_MOE_DOWN_DN3", N, "MoE down decode kernel dn3 for rows <= 8, by rows not Arena (short prefill lanes; claimed bit-identical)"),
    ("V41_MOE_PAIR_DEC", N, "MoE gate+up decode-regime kernel for rows <= 8, by rows not Arena (claimed bit-identical)"),
    ("V41_MOE_PAIR_DEC_DYN", N, "pair decode kernel unit order (ticket vs stride); kernel variant (claimed same bits)"),
    ("V41_MOE_PAIR_DEC_WAVES", N, "pair decode kernel waves per work-group; kernel geometry (cheap N)"),
    ("V41_MOE_PAIR_DEC_WGS", N, "pair decode kernel grid size; kernel geometry (cheap N)"),
    ("V41_MOE_WI_DEVCOUNT", N, "MoE work-item count on device, upper-bound grid (kernel launch variant)"),
    ("V41_MOE_WMMA_DOWN", N, "MoE down int8-WMMA arm at >= 128 rows (not bit-exact)"),
    ("V41_MOE_WMMA_F16", N, "f16-WMMA instead of int8-WMMA MoE arm at prefill row counts (not bit-exact)"),
    ("V41_MOE_WMMA_GATEUP", N, "MoE gate/up int8-WMMA arm at >= 256 rows (not bit-exact)"),
    ("V41_MS_AGING_S", P, "scheduler aging"),
    ("V41_MS_BURST_SCALE", P, "scheduler burst scaling"),
    ("V41_MS_CHECKPOINT_EVERY", N, "mid-prefill checkpoint resets decoder ring counters and lending (doubt)"),
    ("V41_MS_CHECKPOINT_MIN_ROWS", P, "cancel-path checkpoint threshold; cancelled job does not continue"),
    ("V41_MS_CHUNK_ROWS", N, "prefill chunk size (busy); chunk partition changes kernel arms"),
    ("V41_MS_CHUNK_ROWS_IDLE", N, "prefill chunk size (idle); chunk partition changes kernel arms"),
    ("V41_MS_CTX_CARRIER", P, "arena context entry rides the mHC launch; needs an arena ctx (decode)"),
    ("V41_MS_CTX_CHECK", P, "arena stage-graph canary twins; arena (decode) graphs only"),
    ("V41_MS_CTX_ROWS", P, "arena context capacity; allocation only"),
    ("V41_MS_DECODE_BURST_MIN_MS", P, "scheduler decode burst"),
    ("V41_MS_DECODE_BURST_MS", P, "scheduler decode burst"),
    ("V41_MS_DSPARK", P, "DSpark enable; ring bits keyed by drafter fingerprint, prefill unchanged"),
    ("V41_MS_DSPARK_COST", P, "DSpark K policy cost ladder"),
    ("V41_MS_DSPARK_COST2", P, "DSpark K policy cost ladder"),
    ("V41_MS_DSPARK_COST_LIVE", P, "DSpark K policy live fit"),
    ("V41_MS_DSPARK_COST_MEMORY", P, "DSpark K policy fit memory"),
    ("V41_MS_DSPARK_COST_SHAPE", P, "DSpark K policy cost shape"),
    ("V41_MS_DSPARK_DRAFTS", P, "DSpark draft sampling mode"),
    ("V41_MS_DSPARK_DRAFT_MS", P, "DSpark draft cost"),
    ("V41_MS_DSPARK_EXPLORE", P, "DSpark K exploration"),
    ("V41_MS_DSPARK_EXPLORE_SEED", P, "DSpark K exploration seed"),
    ("V41_MS_DSPARK_FILL", N, "prefill's ring seed held in a backlog vs written at once at finish (doubt: N)"),
    ("V41_MS_DSPARK_K", P, "DSpark draft length"),
    ("V41_MS_DSPARK_KMAX", P, "DSpark max draft length"),
    ("V41_MS_DSPARK_MIN_GAIN", P, "DSpark draft-or-not gate"),
    ("V41_MS_DSPARK_RING", P, "which decode rows enter the ring (seed is unconditional)"),
    ("V41_MS_DSPARK_RING_ASYNC", N, "ring writes without sync incl. prefill seed (race-sensitive; cheap N)"),
    ("V41_MS_DSPARK_STREAMS", P, "how many live streams may draft; decode"),
    ("V41_MS_ENGRAM_AHEAD", P, "host Engram look-ahead gather; IO only"),
    ("V41_MS_ENGRAM_THREADS", P, "host Engram gather threads; IO only"),
    ("V41_MS_ENGRAM_THREADS_FILE", P, "host Engram gather threads (file); IO only"),
    ("V41_MS_FINISH_GROUP", P, "scheduler: finish layer-major group before decode burst"),
    ("V41_MS_GRAPHS", P, "arena (decode) per-stage HIP graphs only (cap_ok)"),
    ("V41_MS_GRAPH_KEYS", P, "arena stage-graph key scheme; arena (decode) graphs only"),
    ("V41_MS_GRAPH_RESERVE_MB", P, "graph cache memory reserve; allocation only"),
    ("V41_MS_HEAD_CANDS", P, "sampling head candidates (logits to token)"),
    ("V41_MS_HEAD_CANDS_FILE", P, "sampling head candidates (file)"),
    ("V41_MS_KV_GROW", P, "arena KV growth step; allocation only"),
    ("V41_MS_KV_GROW_AT", P, "arena KV growth policy; allocation only"),
    ("V41_MS_KV_HEADROOM", P, "arena KV reservation headroom; allocation only"),
    ("V41_MS_KV_SPARE", P, "arena KV spare; allocation only"),
    ("V41_MS_LANES", P, "decode step lane count"),
    ("V41_MS_LANES3_MIN_ROWS", P, "decode step three-lane threshold"),
    ("V41_MS_LANES_LEARNED", P, "decode step learned lane count"),
    ("V41_MS_LANES_LEARNED_FILE", P, "decode step learned lane count (file)"),
    ("V41_MS_LANES_MEMORY", P, "decode lane-policy fit memory"),
    ("V41_MS_LANE_C_ROWS", P, "decode third-lane scratch rows"),
    ("V41_MS_LM_FILE", N, "runtime layer-major on/off for new prefill jobs"),
    ("V41_MS_MHC_SPLIT", P, "arena (decode) mHC side stream only (cap_ok)"),
    ("V41_MS_PIPELINE", P, "decode step two-lane pipelining"),
    ("V41_MS_PIPELINE_MIN_ROWS", P, "decode step two-lane threshold / K pricing"),
    ("V41_MS_PIPELINE_MIN_ROWS_FILE", P, "decode step two-lane threshold (file)"),
    ("V41_MS_PREEMPT", P, "scheduler: decode preempted for fresh prefill; phase timing, chunk sizes unchanged"),
    ("V41_MS_PREEMPT_FRESH_MS", P, "scheduler preemption freshness bound"),
    ("V41_MS_PREEMPT_GAP_MS", P, "scheduler preemption gap"),
    ("V41_MS_PREEMPT_MAX_MS", P, "scheduler preemption interrupt cap"),
    ("V41_MS_PREFILL_BURST_MIN_MS", P, "scheduler prefill burst"),
    ("V41_MS_PREFILL_BURST_MS", P, "scheduler prefill burst"),
    ("V41_MS_PREFILL_JOBS", P, "concurrent prefill scratch states; scheduling only"),
    ("V41_MS_PROFILE", P, "multistream profiling"),
    ("V41_MS_PROFILE_EVERY", P, "multistream profiling interval"),
    ("V41_MS_PROFILE_SAMPLE", P, "multistream profiling sample rate"),
    ("V41_MS_SLOTS", P, "arena slot count; allocation only"),
    ("V41_MS_SPEC_LANES", P, "decode spec verify lanes"),
    ("V41_MS_SPEC_LANES_FILE", P, "decode spec verify lanes (file)"),
    ("V41_MS_STAGGER", P, "decode step lane driver"),
    ("V41_MS_STARVE_S", P, "scheduler starvation guard"),
    ("V41_MS_TAINT_PROBE", P, "arena stage-graph taint gate hook (capture path, decode)"),
    ("V41_MTP_DEVICE_MARKOV", P, "drafter exit markov loop on device; drafts only"),
    ("V41_MTP_EXPERT_STATS", P, "drafter expert stats; observe only"),
    ("V41_MTP_GRAPH", P, "drafter forward graph replay; drafting only"),
    ("V41_MTP_KV_QUANT", N, "drafter ring KV quantizer; changes seeded ring bytes"),
    ("V41_MTP_MHC_FAST", P, "drafter layer mHC sub-block as one launch (MtpCtx::layer); drafts only, not the ring write"),
    ("V41_MTP_MOE_GROUPED", P, "drafter grouped MoE; drafting only"),
    ("V41_MTP_ROUTER_BATCHED", P, "drafter router batched launches (MtpCtx::moe); drafts only"),
    ("V41_MULTISTREAM", N, "selects multistream vs legacy prefill driver (chunking/lanes differ)"),
    ("V41_MXFP4_PAIR_WARPS", N, "MXFP4 pair kernel WG geometry; 1-row passes may run it (cheap N)"),
    ("V41_ORACLE_BINS", P, "test/fixture only (tests/)"),
    ("V41_PAGED_EXPERTS", N, "paged vs fully resident experts changes MoE path and box split"),
    ("V41_PAGER", P, "test/fixture only (tests/)"),
    ("V41_PAGER_BATCH_MISS", P, "single-token decode batched misses; IO only"),
    ("V41_PAGER_COALESCE", N, "box-1 coalesced expert read; same class as B2 corruption (cheap N)"),
    ("V41_PAGER_COALESCE_CHECK", P, "byte-compare of coalesced reads; logs only"),
    ("V41_PAGER_DBG", P, "pager debug logging"),
    ("V41_PAGER_DECODE_FRAC", N, "box-1 pool split sets hot-set capacity (ownership, MoE box split)"),
    ("V41_PAGER_GPU_REPACK", N, "box-1 MXFP4 byte repack on GPU vs CPU: same bytes, but it gates the late-read path, so it moves which box computes a cold prefill pick"),
    ("V41_PAGER_MISS_PAR", P, "box-1 concurrent miss reads; IO only"),
    ("V41_PAGER_MISS_THREADS", P, "box-1 miss read threads; IO only"),
    ("V41_PAGER_NOGRAPH", P, "single-token decode pager staging (forward_layer)"),
    ("V41_PAGER_NO_DENSE", N, "no dense prefill window: the box-1 LRU region is the whole pool (pool geometry)"),
    ("V41_PAGER_POOL_GB", N, "box-1 pool size sets hot-set capacity (ownership, MoE box split)"),
    ("V41_PAGER_READ_BATCH", P, "box-1 read batch staging; IO only"),
    ("V41_PAGER_READ_THREADS", P, "box-1 read threads; IO only"),
    ("V41_PAGER_RESIDENT", P, "single-token decode residency debug logging"),
    ("V41_PAGER_SLOTS", N, "box-1 pool slots set hot-set capacity (ownership, MoE box split)"),
    ("V41_PAGER_STRIDE", N, "box-1 window stride sets decode LRU / hot-set capacity"),
    ("V41_PAGER_SYNC_AFTER_ENSURE", N, "device drain after paging; race-sensitive MoE weights (cheap N)"),
    ("V41_PAGER_SYNC_IGPU", N, "iGPU drain before eviction; =0 risks wrong expert weights"),
    ("V41_PAGER_UNION", N, "union vs dense prefill paging; box-1 residency decides box (cheap N)"),
    ("V41_PAGER_WINDOWS", N, "box-1 dense windows set decode LRU / hot-set capacity"),
    ("V41_PARTITION_BOX1_SHARE", N, "T2 hash partition share decides which box computes each expert"),
    ("V41_PERFETTO_DIR", P, "perfetto live trace dir"),
    ("V41_PERFETTO_KERNELS", P, "perfetto per-kernel events; observe only"),
    ("V41_PERFETTO_OUT", P, "perfetto trace output; observe only"),
    ("V41_PERFETTO_STEPS", P, "perfetto live trace trigger; observe only"),
    ("V41_PICK_TRACE", P, "router pick trace; observe only"),
    ("V41_POWER_SIGNAL", P, "busy / idle signal to the power daemon"),
    ("V41_PREFILL_B1_FILLER", N, "box-1 hash filler ceiling in the long-job expert split (which box computes)"),
    ("V41_PREFILL_B2_USABLE", P, "box-2 usable-slot estimate used only in the job-start log line"),
    ("V41_PREFILL_CAPTURE_MOE", P, "gate capture of iGPU MoE outputs; observe only"),
    ("V41_PREFILL_COLD_ASYNC", N, "cold picks computed by a late iGPU MoE pass in layer-outer windows (f32 re-association)"),
    ("V41_PREFILL_COLD_ASYNC_RANGE", N, "the same late MoE pass in chunked encoder passes and CED replay"),
    ("V41_PREFILL_COLD_B1", N, "cold box-2-home prefill picks are computed on box 1 (which box computes)"),
    ("V41_PREFILL_COLD_B1_FRAC", N, "share of a request's cold picks moved to box 1"),
    ("V41_PREFILL_COLD_B1_MAX", N, "cap of a request's cold picks moved to box 1"),
    ("V41_PREFILL_COLD_FORCE_LATE", N, "gate: box-1-home picks forced through the late pass (f32 re-association)"),
    ("V41_PREFILL_COLD_LATE_DEBUG", P, "late-join L2 norm logging (adds a sync); observe only"),
    ("V41_PREFILL_COLD_LATE_MAX_LAYER", N, "late-read budget per layer; over budget stays box 2's (which box computes)"),
    ("V41_PREFILL_COLD_LATE_SKIP", N, "gate negative control: drops the late MoE contribution"),
    ("V41_PREFILL_COLD_READERS", N, "late reader threads; 0 turns the late path off (start_late_reader)"),
    ("V41_PREFILL_COLD_STAGES", N, "late stage sets; 0 (default) turns the late path off, the count bounds late reads taken"),
    ("V41_PREFILL_F16_REPLIES", N, "box-2 prefill MoE partials returned as f16 (not bit-exact)"),
    ("V41_PREFILL_F32_MATVEC", N, "f32 matvec vs f16 WMMA projection arm by lane size"),
    ("V41_PREFILL_LANE_DEBUG", P, "prefill lane split logging"),
    ("V41_PREFILL_LANE_ROWS", N, "rows per prefill lane (512..1024): lane / chunk geometry"),
    ("V41_PREFILL_LOAN_HEADROOM_MB", P, "prefill VRAM loan pool headroom; allocation placement only"),
    ("V41_PREFILL_LOAN_POOL_MB", P, "prefill VRAM loan pool cap; allocation placement only"),
    ("V41_PREFILL_LOGITS_DUMP", P, "prefill logits dump; observe only"),
    ("V41_PREFILL_PIN_INFLIGHT", N, "pins in-flight box-1 slots (victim choice) and gates the late MoE pass"),
    ("V41_PREFILL_PRESUBMIT", N, "defers prefill shared expert past remote submit (unmeasured on KLD)"),
    ("V41_PREFILL_READAHEAD", P, "page-cache readahead hints; IO only"),
    ("V41_PREFILL_READAHEAD_DEPTH", P, "page-cache readahead hint depth; IO only"),
    ("V41_PREFILL_SCAN_SLOTS", N, "bounds prefill misses in box-1 pool; residency decides box (cheap N)"),
    ("V41_PREFILL_SINGLE_LANE_MAX", N, "single-lane vs two-lane prefill cut changes lane sizes"),
    ("V41_PREFILL_SPLIT", N, "frozen encoder-layer expert split of a long job (which box computes)"),
    ("V41_PREFILL_SPLIT_PRIOR", N, "ranks the long-job split by persisted pick counts instead of hash order"),
    ("V41_PREFILL_UNIFIED_POOL", N, "prefill on sparse LRU residency vs dense windows (MoE path)"),
    ("V41_PREFILL_VRAM_LOAN", N, "prefill on its own loaned lane set; floors the chunk rows (loan_chunk_floor)"),
    ("V41_PROBE_DUMP", P, "probe dump path; observe only"),
    ("V41_PROBE_FPRINT", P, "legacy verify probe fingerprints; observe only"),
    ("V41_PROBE_SRC", P, "probe dump layers; observe only"),
    ("V41_PROFILE_KERNEL_STAGES", P, "kernel stage profiling; observe only"),
    ("V41_PUSH_XQ", N, "iGPU uses dGPU-quantised Q8_K activations (cross-device; GPU-test only)"),
    ("V41_Q8_QUANT_GRID_PAD", N, "Q8 activation quantize grid pad (claimed bit-identical; cheap N)"),
    ("V41_Q8_QUANT_WAVE", N, "Q8 activation quantize wave kernel (all-NaN block differs)"),
    ("V41_RB_PACK", P, "router readback via pack kernel vs async copies; same bytes"),
    ("V41_RB_PACK_MAX_ROWS", P, "router readback pack row cap; copy mechanism, same bytes"),
    ("V41_REMOTE_ADDR", N, "box 2 present or not: two-box MoE split vs local-only"),
    ("V41_REMOTE_BATCHED_B1", N, "box-2 batched vs decode chain for a 1-row submit (different sum order)"),
    ("V41_REMOTE_BATCHED_MULTI", N, "box-2 batched vs decode chain for b 2..4 (different sum order)"),
    ("V41_REMOTE_BUSY_POLL_US", P, "socket busy-poll timing"),
    ("V41_REMOTE_DBG", P, "remote debug logging"),
    ("V41_REMOTE_NOMASK", N, "debug mask override alters remote picks (forward_layer path; cheap N)"),
    ("V41_REMOTE_PARTIAL_ASYNC", P, "box-2 partial upload via pinned staging + async copy; same bytes"),
    ("V41_REMOTE_QUICKACK", P, "socket quickack"),
    ("V41_REMOTE_SPLIT", N, "two-box split mode for prefill MoE (exclude/add partial)"),
    ("V41_REMOTE_SPLIT_DECODE", P, "single-token decode remote split mode (forward_layer)"),
    ("V41_REPLAY_F16X", N, "CED replay q_b/wo projections f16x WMMA vs dp4a (not bit-exact)"),
    ("V41_REPLAY_OFFLOAD", N, "CED replay decoder MoE computed wholly on box 2"),
    ("V41_REQUIRE_FIXTURES", P, "test/fixture only (cfg(test))"),
    ("V41_RESET_ZERO", N, "zero-fills KV and compressor caches at reset (debug that alters state)"),
    ("V41_RMS_FAST", N, "RMS norm kernel variant (n = 512/1280/5120, prefill included)"),
    ("V41_ROUTER_ALTS", N, "router top-k emits alternates (kernel variant; picks claimed identical)"),
    ("V41_ROUTER_MV_H20", N, "router matvec kernel variant (replay/small b)"),
    ("V41_ROUTER_WMMA", N, "router logits WMMA vs fp32 matvec by batch size"),
    ("V41_ROUTE_PROBE", P, "route probe dump; observe only"),
    ("V41_SHARED_FUSED", N, "fused shared-expert kernel for lanes <= 5 rows (short prefill lanes)"),
    ("V41_SINGLE_LANE_AB", N, "sets the prefill single-lane threshold at runtime (A/B)"),
    ("V41_SLACK_PROBE", P, "drafter slack timing probe"),
    ("V41_SMALL_B_CATCHALL_AB", N, "sets the small-B catch-all threshold at runtime (A/B)"),
    ("V41_SMALL_B_CATCHALL_DET", N, "small-B catch-all hands every pick to box 2"),
    ("V41_SMALL_B_CATCHALL_HALF", N, "small-B catch-all layer half (box split)"),
    ("V41_SMALL_B_CATCHALL_MAX", N, "small-B catch-all threshold (box split for small lanes)"),
    ("V41_SMALL_B_DENSE_DP4A", N, "dp4a GEMV vs WMMA for small-b dense projections"),
    ("V41_SMALL_B_DENSE_MAX", N, "dp4a/WMMA crossover for small-b dense projections"),
    ("V41_SNAPSHOT_ASYNC_MAX_IMAGE_MB", P, "async snapshot save size bound"),
    ("V41_SNAPSHOT_ASYNC_MAX_MB", P, "async snapshot save memory cap"),
    ("V41_SNAPSHOT_KEEP_CHAIN", P, "old snapshot store: chain links kept out of the superseded set; eviction order only"),
    ("V41_SNAPSHOT_SAVE_ASYNC", P, "prompt snapshot written off the TTFT path; same captured bytes"),
    ("V41_SNAPSHOT_SUPERSEDED_GRACE_S", P, "old snapshot store: idle time before a superseded snapshot is evicted first; eviction order only"),
    ("V41_SPARSE_REMAP_SYNC", N, "sync against shared remap race (wrong expert weights)"),
    ("V41_SPARSE_VERIFY_RESIDENCY", N, "=0 reverts sparse residency path (MoE path, residency box split)"),
    ("V41_SUB", P, "substitution / cache prior mode: decode (Arena) rows only (design E2)"),
    ("V41_SUB_ADMIT", P, "miss substitution admissions: decode (Arena) rows only"),
    ("V41_SUB_ADMIT_FRAC", P, "cache-prior admission gate bar: decode (Arena) rows only"),
    ("V41_SUB_ADMIT_GATE", P, "miss substitution: decode (Arena) rows only"),
    ("V41_SUB_ADMIT_SECOND", P, "cache-prior admission second chance: decode (Arena) rows only"),
    ("V41_SUB_ADMIT_WEIGHT", P, "cache-prior admission by routing weight: decode (Arena) rows only"),
    ("V41_SUB_DEFER_ACCEPTED", P, "defers a speculative block's admissions / pin wants / hot picks to its accept; decode only"),
    ("V41_SUB_DRY", P, "miss substitution dry run: decode (Arena) rows only"),
    ("V41_SUB_INCOMING", P, "miss substitution: decode (Arena) rows only"),
    ("V41_SUB_LAMBDA", P, "cache prior lambda: decode (Arena) rows only"),
    ("V41_SUB_LAMBDA_FILE", P, "cache prior lambda (file): decode (Arena) rows only"),
    ("V41_SUB_MAX_W", P, "miss substitution: decode (Arena) rows only"),
    ("V41_SUB_MIN_RANK", P, "miss substitution: decode (Arena) rows only"),
    ("V41_SUB_PENDING", P, "miss substitution: decode (Arena) rows only"),
    ("V41_SUB_PROTECT", P, "miss substitution: decode (Arena) rows only"),
    ("V41_SWA_MIXED", N, "ratio-0 layers on batched WMMA mixed attention vs attention_swa_batched"),
    ("V41_T2_CATCHALL", N, "catch-all: box-1 misses to box 2; =2 constant split (box split)"),
    ("V41_T2_PARTITION", N, "T2 partition decides which box computes each expert"),
    ("V41_TOKENIZER_JSON", P, "test/fixture only (tests/)"),
    ("V41_TOOL_CALL_STREAM", P, "API: streamed tool-call deltas"),
    ("V41_TOPK_SELECT_ILP", N, "indexer top-k select kernel variant"),
    ("V41_TOPK_WFRED", N, "router top-k kernel variant for small b (prefill tails)"),
    ("V41_VERIFY_BATCHED", P, "legacy verify probe mode (decode)"),
    ("V41_VERIFY_DECODE_ATTN", N, "decode attention chain per row for b <= 16 (short prefill lanes)"),
    ("V41_VERIFY_DECODE_MOE", N, "decode MoE kernels for b <= 16 (short prefill lanes)"),
    ("V41_VERIFY_DECODE_PATH", P, "legacy verify probe path (decode)"),
    ("V41_VERIFY_PROBE", P, "legacy verify probe (decode, rolled back)"),
    ("V41_VICTIM_CACHE", N, "box-1 decode LRU fill policy; residency decides box (cheap N)"),
    ("V41_WINDOW_DBG", P, "SWA window debug logging"),
    ("V41_XCHECK_POISON", N, "debug poison row in legacy verify probe alters computation (cheap N)"),
    ("V41_XCHECK_ROWS", P, "legacy verify cross-check probe (decode)"),
    ("VIT_GEMM", N, "vision tower WMMA vs scalar GEMM changes image-row tower outputs"),
    ("VIT_PROFILE", P, "vision tower profiling"),
];

/// The knob hash over the numerics knobs that `get` reports as set, in name
/// order: le32(len) ‖ name ‖ le32(len) ‖ value each. Unset knobs contribute
/// nothing, so a newly classified knob changes no hash until it is set. A
/// knob set to its default and an unset knob hash differently: that only
/// over-separates (a new pair, no cold start).
pub fn knob_hash_with(get: impl Fn(&str) -> Option<String>) -> [u8; 16] {
    let mut h = blake3::Hasher::new_derive_key("deepstrix kvstore v1 knob hash");
    // KNOBS is sorted by name (table_is_sorted_and_unique).
    for (name, class, _) in KNOBS {
        if *class != N {
            continue;
        }
        let Some(v) = get(name) else { continue };
        h.update(&(name.len() as u32).to_le_bytes());
        h.update(name.as_bytes());
        h.update(&(v.len() as u32).to_le_bytes());
        h.update(v.as_bytes());
    }
    let mut out = [0u8; 16];
    out.copy_from_slice(&h.finalize().as_bytes()[..16]);
    out
}

/// The knob hash of this process's environment.
pub fn knob_hash_from_env() -> [u8; 16] {
    knob_hash_with(|k| std::env::var(k).ok())
}

/// The numerics knobs that are set, for the `kv.gen_new` log line.
pub fn numerics_knobs_set() -> Vec<(&'static str, String)> {
    KNOBS
        .iter()
        .filter(|(_, c, _)| *c == N)
        .filter_map(|(n, _, _)| std::env::var(n).ok().map(|v| (*n, v)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Path, PathBuf};

    const PREFIXES: [&[u8]; 3] = [b"V41_", b"DEEPSTRIX_", b"VIT_"];
    const SCANNED: [&str; 4] = ["crates/v4flash-kernels", "crates/v4flash-core", "crates/v4flash-vision", "crates/deepstrix-server"];

    /// Every `"NAME"` literal whose whole content is a knob-shaped name.
    fn literals(src: &[u8]) -> Vec<String> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < src.len() {
            if src[i] == b'"' {
                let rest = &src[i + 1..];
                if PREFIXES.iter().any(|p| rest.starts_with(p)) {
                    let n = rest.iter().take_while(|b| b.is_ascii_alphanumeric() || **b == b'_').count();
                    if rest.get(n) == Some(&b'"') {
                        out.push(String::from_utf8_lossy(&rest[..n]).into_owned());
                        i += n + 2;
                        continue;
                    }
                }
            }
            i += 1;
        }
        out
    }

    fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                if !name.starts_with("target") && !name.starts_with('.') {
                    rust_files(&p, out);
                }
            } else if name.ends_with(".rs") {
                out.push(p);
            }
        }
    }

    #[test]
    fn literal_scanner() {
        let src = br#"let a = env("V41_FOO"); b("DEEPSTRIX_X_Y2") "V41_" "V41_not a knob" "VIT_GEMM"x "V41_A=1""#;
        assert_eq!(literals(src), vec!["V41_FOO", "DEEPSTRIX_X_Y2", "V41_", "VIT_GEMM"]);
    }

    #[test]
    fn table_is_sorted_and_unique() {
        for w in KNOBS.windows(2) {
            assert!(w[0].0 < w[1].0, "KNOBS not sorted/unique at {} / {}", w[0].0, w[1].0);
        }
    }

    /// G5 / 4.4: every knob-name literal in the scanned crates is classified,
    /// and every classified name still occurs.
    #[test]
    fn knob_literals_are_classified() {
        let ws = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let this = Path::new(file!()).file_name().unwrap();
        let mut found: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for c in SCANNED {
            let mut files = Vec::new();
            rust_files(&ws.join(c), &mut files);
            assert!(!files.is_empty(), "no sources under {c}");
            for f in files {
                // The table itself names every knob.
                if f.file_name() == Some(this) && f.parent().is_some_and(|p| p.ends_with("kvstore")) {
                    continue;
                }
                let src = std::fs::read(&f).unwrap();
                for lit in literals(&src) {
                    let rel = f.strip_prefix(ws).unwrap_or(&f).display().to_string();
                    found.entry(lit).or_default().insert(rel);
                }
            }
        }
        let table: BTreeSet<&str> = KNOBS.iter().map(|k| k.0).collect();
        let missing: Vec<String> = found
            .iter()
            .filter(|(n, _)| !table.contains(n.as_str()))
            .map(|(n, f)| format!("{n} (in {})", f.iter().cloned().collect::<Vec<_>>().join(", ")))
            .collect();
        assert!(
            missing.is_empty(),
            "knob literals not classified in kvstore/knobs.rs (N if they can change prefill numerics, \
             else P; see the module doc):\n  {}",
            missing.join("\n  ")
        );
        let stale: Vec<&str> = table.iter().filter(|n| !found.contains_key(**n)).copied().collect();
        assert!(stale.is_empty(), "classified knobs that no longer occur anywhere (remove them): {stale:?}");
    }

    #[test]
    fn knob_hash_tracks_numerics_values_only() {
        let base = knob_hash_with(|_| None);
        let n_knob = KNOBS.iter().find(|k| k.1 == N).unwrap().0;
        let p_knob = KNOBS.iter().find(|k| k.1 == P).unwrap().0;
        assert_ne!(base, knob_hash_with(|k| (k == n_knob).then(|| "1".into())));
        assert_ne!(
            knob_hash_with(|k| (k == n_knob).then(|| "1".into())),
            knob_hash_with(|k| (k == n_knob).then(|| "2".into()))
        );
        assert_eq!(base, knob_hash_with(|k| (k == p_knob).then(|| "1".into())), "a plain knob is not hashed");
        // The empty string is a value, distinct from unset.
        assert_ne!(base, knob_hash_with(|k| (k == n_knob).then(String::new)));
        // Unset knobs contribute nothing: the hash of an empty env is the
        // empty hash, whatever the table holds.
        let empty = blake3::Hasher::new_derive_key("deepstrix kvstore v1 knob hash").finalize();
        assert_eq!(base[..], empty.as_bytes()[..16], "unset knobs must not enter the hash");
        // Two set knobs: order-independent of the env, fixed by name.
        let two = |a: &str, b: &str| {
            let (a, b) = (a.to_string(), b.to_string());
            knob_hash_with(move |k| match k {
                "V41_PREFILL_F32_MATVEC" => Some(a.clone()),
                "V41_MS_CHUNK_ROWS" => Some(b.clone()),
                _ => None,
            })
        };
        assert_ne!(two("1", "512"), two("512", "1"), "values are bound to their names");
        for name in ["V41_PREFILL_F32_MATVEC", "V41_MS_CHUNK_ROWS", "VIT_GEMM", "V41_T2_CATCHALL", "V41_MHC_GEMM_NARROW"] {
            assert_eq!(KNOBS.iter().find(|k| k.0 == name).map(|k| k.1), Some(N), "{name} must be numerics (4.4)");
        }
    }
}
