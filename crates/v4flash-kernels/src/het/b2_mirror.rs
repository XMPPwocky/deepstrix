//! Box 1's mirror of box 2's expert pool, and the route-time miss substitution
//! built on it (docs/v41/BOX2_MISS_SUBSTITUTION.md).
//!
//! Every box-2 reply to a request carrying `proto::REQ_FLAG_RESID` appends box
//! 2's residency map for that request's layer. `update` overwrites this
//! layer's row, so the mirror corrects itself and is never more than one
//! request per layer stale. There's no delta stream to reorder or drop.
//!
//! Requests sent but not yet answered are overlaid as PENDING
//! (`note_submitted`): the picks a lane just asked box 2 for will be resident
//! by the time the other lane's request for the same layer is served, so the
//! other lane must neither avoid them (it would pay the quality cost of a
//! swap for a read box 2 is making anyway) nor count them as misses. `update`
//! clears the layer's pending row: under the lockstep and round-robin lane
//! drivers a layer's replies are consumed (`wait`) only after both lanes have
//! routed it, and the next route of that layer is the next step. (The
//! ready-first driver can consume one lane's reply before the other lane
//! routes; the map it brings then shows the read done, so the overlay is
//! merely not needed.) `V41_SUB_PENDING=0` turns the overlay off. Do that when box
//! 2 PARKs (`knobs::park`): there it serves the other lane while this lane's
//! read is parked, so an expert "being read" is NOT free for the other lane,
//! and swapping it away is what lets that lane skip the wait. Known leftovers:
//! a submit that fails after `note_submitted` leaves its bits until the
//! layer's next reply, and the map just after a prefill chunk includes its
//! scan admissions (which box 2 evicts first). Both err toward "resident": a
//! read box 2 makes anyway, never wrong output.
//!
//! `V41_SUB` (default 0):
//! * 0 = off: no flag on the wire, no mirror, bit-identical to before.
//! * 1 = DRY RUN: mirror kept, the substitution is planned and counted
//!   (`take_sub_stats`) but NOT applied. Output is unchanged.
//! * 2 = ON: a decode row's box-2 pick that the mirror says box 2 does not hold
//!   is replaced by that row's best-ranked unused alternative (router
//!   `V41_ROUTER_ALTS`) held by either box. The row is renormalized exactly
//!   (ref.Gate).
//!
//! * 3 = CACHE-PRIOR (Skliar et al. 2024, arXiv 2412.00099): no host-side
//!   rewrite. The router itself adds `lambda * Delta_layer` to the selection
//!   score of every expert held by the box that computes it (box 2's mirror,
//!   box 1's pager), keeps the original top `V41_SUB_PROTECT` (default 2)
//!   picks, and renormalizes the weights over the final set. `Delta_layer` is
//!   a running average of each token's selection-score range (max - min), so
//!   one knob, `V41_SUB_LAMBDA`, is a per-layer gap gate: a missing pick is
//!   displaced only by a held expert within lambda * Delta of it. Displaced
//!   box-2 experts are admitted in the background as in mode 2.
//!
//! Swapped-away box-2 experts are still READ, just not on the critical path
//! (`V41_SUB_ADMIT`, default on; modes 2 and 3): the hub queues `layer << 16 |
//! e` as a box-2 PREFETCH word on the same request
//! (`remote_experts::push_prefetch_words`). Box 2's background readers fetch
//! it (yielding to demand misses) and admit it at that layer's next `ensure`,
//! so the mirror shows it resident soon after and the swap rate falls back to
//! the first-touch miss rate. Without it, a swapped expert is never read,
//! never admitted, and swapped again on every later pick (measured live: 3-5x
//! the swaps).
//!
//! INCOMING (`V41_SUB_INCOMING`, default 2 decode steps; 0 = off). Box 2's map
//! counts only LANDED slots, and the reply that follows an admission leaves
//! before its read lands, so at the layer's next route the mirror still says
//! "missing": an expert the router picks again on the next token was swapped
//! away again, for a read already under way (measured live 2026-09-25: 3.9% of
//! swapped-away experts are re-picked on the next token, 71% of those were
//! swapped again, ~2.8% of all swaps). `note_incoming` marks each admission
//! actually queued, and the mark counts as resident from the NEXT decode step
//! (`begin_step`, called first by every arena decode driver) for N steps. Not
//! in the same step: the other lane may route this layer after the mark --
//! under the ready-first driver even after this lane's reply is consumed --
//! and must not ride on a read queued a moment ago. The word leaves on this
//! lane's next submit, at the latest the first one of the next step, and box 2
//! handles a request's words before its picks. Any prefill pass ends every
//! mark (`expire_incoming`): a chunk churns box 2's pool. If
//! the read has not landed when a request needs it, box 2 promotes it and
//! waits (`ensure`'s in-flight wait): at most one read, already queued, never a
//! second. A mark is NOT cleared when a reply shows the expert held: under
//! PARK an older map can be consumed after a newer one. The price of a stale
//! mark is bounded by the window: an eviction inside it, or a word box 2
//! dropped (its speculative queue drops words when at most 2x the reserve of
//! staging sets is free, and it ignores them without a prefetch reader), costs
//! one demand read, and under mode 3 may steer a row onto that expert. Marked
//! experts are acceptable substitutes (mode 2) and are boosted by the prior
//! (mode 3), like any resident expert.
//!
//! PINNING (`V41_B2_PIN=1`, default off; 2026-09-26): the hub is never
//! surprised. Without it "held" is box 2's landed map as of the layer's last
//! reply, and box 2 evicts ~20 experts between two replies of a layer: half of
//! decode's box-2 paging was on picks the mirror called held (measured
//! 2026-09-26), which the substitution never gets to avoid. With it:
//! * every request carries `proto::REQ_FLAG_PIN`; box 2 PINS what it reports
//!   (a reply's map is then its pinned set for the layer, never merely
//!   resident) and never evicts a pinned expert (`remote_experts`, the block
//!   above `PinBook`, has box 2's side and the no-deadlock budget);
//! * the hub RELEASES its coldest held experts (decayed, rank-weighted counts
//!   of the ROUTER's decode picks, `V41_B2_PIN_WANTS`)
//!   once box 2's pinned count nears its budget: `begin_step` clears them here
//!   at once and queues `layer << 16 | e` RELEASE words that ride on the next
//!   requests (`REQ_FLAG_RELEASE`). No request is routed-but-unsent at
//!   `begin_step`, so no pick can be routed as held and served released;
//! * box 2 applies release words in wire order and echoes how many it has
//!   applied (`epoch`); `update_pinned` masks every release queued after that
//!   epoch out of the map, so a map built before a release cannot bring the
//!   expert back. Hence `held ⊆ pinned ⊆ resident` at every submit;
//! * the reply also carries the pass's PAGED bits, and `check_surprises`
//!   counts `held at submit & paged` (must be 0): ERROR log, rate-limited,
//!   and a panic under `V41_B2_ASSERT_NO_SURPRISE=1`;
//! * a PREFILL phase gets a band of unpinned slots (`V41_B2_PIN_PREFILL_BAND`):
//!   entering it releases the coldest pins down to `budget - band`, and the
//!   next DECODE phase sends them back as admission words (`V41_B2_PIN_RESTORE`);
//! * negotiation: until a reply shows `RESP_FLAG_PIN` no release word is sent;
//!   a reply to a pin request without it (an older daemon) turns pinning off
//!   for the connection and the mirror works as before. A (re)connect resets
//!   the mirror (`on_connect`); box 2 drops a connection's pins with it.
//! `V41_SUB=0` + `V41_B2_PIN=1` keeps the mirror (maps are requested) but
//! routes exactly as without it: pinning only changes which slot box 2 evicts.
//! Knobs: `V41_B2_PIN_HEADROOM` (default 256 slots below box 2's budget before
//! releasing, down to twice that), `V41_B2_PIN_DECAY_STEPS` (default 256: pick
//! counts halve), `V41_B2_PIN_WANTS` (default on: rank by the router's picks,
//! not the prior's), `V41_B2_ASSERT_NO_SURPRISE`.
//!
//! Which picks may be swapped (modes 1-2):
//! * `V41_SUB_MIN_RANK` (1..=6, default 6): only picks at this rank or lower
//!   (6 = the 6th pick only).
//! * `V41_SUB_MAX_W` (unset = no cap): a swap is allowed only if the missing
//!   pick's weight AND the substitute's renormalized weight are both <= this
//!   (weights sum to 1.5). The local damage of a swap is about
//!   `w x ||E_sub - E_miss||`, so this caps the MASS moved whatever the rank:
//!   in a flat row every rank can qualify, in a peaked row only the small tail.
//!   ~0.2 is the 90th percentile of the 6th pick's weight in the golden data.

use crate::config::{N_EXPERT, N_LAYER};
use crate::router_topk::ROUTER_MAX_ALT;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

const WORDS: usize = (N_EXPERT as usize).div_ceil(64);
const LAYERS: usize = N_LAYER as usize;
const NE: usize = N_EXPERT as usize;
const MAX_ALT: usize = ROUTER_MAX_ALT as usize;

static BITS: [[AtomicU64; WORDS]; LAYERS] = [const { [const { AtomicU64::new(0) }; WORDS] }; LAYERS];
static PENDING: [[AtomicU64; WORDS]; LAYERS] = [const { [const { AtomicU64::new(0) }; WORDS] }; LAYERS];
static SEEN: [AtomicBool; LAYERS] = [const { AtomicBool::new(false) }; LAYERS];
/// Decode steps begun (`begin_step`): the INCOMING overlay's clock.
static STEP: AtomicU32 = AtomicU32::new(0);
/// Per (layer, expert): the `STEP` from which a queued admission counts as
/// resident (module doc, INCOMING); 0 = no mark.
static INCOMING: [[AtomicU32; NE]; LAYERS] = [const { [const { AtomicU32::new(0) }; NE] }; LAYERS];
/// NURSERY bits (docs/v41/B2_PREDICTED_MISS_PREFETCH_DESIGN.md 3.2): box 2's
/// nursery entries per its last `RESP_FLAG_NURSERY` block for the layer (a
/// reply replaces its own layer's row and adds the other layers' entries it
/// carried). For the hint filter's dedup and `lh2_nursery_covered` ONLY --
/// never `held`: the cache prior stays hint-blind (I2), and a nursery entry
/// is not pinned, so it must not count as held.
static NURSERY: [[AtomicU64; WORDS]; LAYERS] = [const { [const { AtomicU64::new(0) }; WORDS] }; LAYERS];
/// SOFT-HELD bits (`proto::RESP_FLAG_SOFT`): per the layer's last reply, the
/// experts landed in a main slot but NOT pinned (served without a read right
/// now, evictable any time). Replaced at the layer's next reply -- no epoch
/// masking (`apply_map`'s release rules are for pins); a soft entry evicted
/// between the reply and the pick shows up as a paged reply of a mirror-soft
/// expert (`lh2_paged_mirror_soft`). Consumers only under `V41_B2_SOFT_PRIOR`
/// (`resident()`) / `V41_B2_SOFT_HINT` (the look-ahead filter).
static SOFT: [[AtomicU64; WORDS]; LAYERS] = [const { [const { AtomicU64::new(0) }; WORDS] }; LAYERS];
/// Does box 2 understand `REQ_FLAG_LIKELY`? 0 unknown (no LIKELY-flagged
/// reply yet), 1 yes (a reply carried `RESP_FLAG_NURSERY`), 2 no (a reply
/// to a LIKELY-flagged request did not). The hub puts hint words on the wire
/// only at 1 (`lookahead::Mode::wire`); an echoed request bit proves nothing
/// (review round 2, finding 5).
static NURSERY_SUPPORT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `V41_SUB`: 0 off, 1 dry run, 2 host planner, 3 cache-prior.
pub fn mode() -> u32 {
    static M: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        let m = std::env::var("V41_SUB").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0).min(3);
        if m == 3 {
            eprintln!(
            "b2 mirror: V41_SUB=3 CACHE-PRIOR{}, lambda {}, protect top {}",
            if dry() { " (DRY RUN: counted, not applied)" } else { "" },
            lambda(),
            protect()
        );
        } else if m > 0 {
            eprintln!(
                "b2 mirror: V41_SUB={m} ({}), min rank {}, max weight {}",
                if m == 1 { "dry run" } else { "SUBSTITUTING" },
                min_rank(),
                max_w().map_or("none".to_string(), |w| format!("{w}")),
            );
            if super::forward_prefill::router_alts() == 0 {
                eprintln!("b2 mirror: WARNING V41_SUB={m} but V41_ROUTER_ALTS=0: there are no alternatives, nothing will be substituted");
            }
        }
        m
    });
    *M
}

/// Ask box 2 for residency maps (`proto::REQ_FLAG_RESID`)? Pinning needs them
/// too, with or without a substitution mode.
pub fn wanted() -> bool {
    mode() > 0 || pin_wanted()
}

/// `V41_SUB_MIN_RANK`, 1-based: the highest-weight rank eligible for
/// substitution (6 = only the 6th pick).
pub fn min_rank() -> usize {
    static R: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        std::env::var("V41_SUB_MIN_RANK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(6).clamp(1, 6)
    });
    *R
}

/// `V41_SUB_LAMBDA` (mode 3; default 0.1, clamped to [0, 1]): the cache-prior
/// strength, as a fraction of the layer's running selection-score range.
/// A LIVE knob (`crate::knobs::SUB_LAMBDA`; `V41_SUB_LAMBDA_FILE=<path>` still
/// works), so lambda can be swept without a restart (every hub restart cools
/// box 1's pool).
pub fn lambda() -> f32 {
    crate::knobs::SUB_LAMBDA.f64() as f32
}

/// `V41_SUB_DRY=1` (mode 3): compute the cache-prior's selection but route
/// with the PLAIN picks; the would-be swaps are counted (`sub.*`) and traced
/// (`c` lines). Numerics unchanged. Use it to sweep lambda to a swap rate.
pub fn dry() -> bool {
    static D: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| matches!(std::env::var("V41_SUB_DRY").as_deref(), Ok("1") | Ok("on")));
    *D
}

/// `V41_SUB_PROTECT` (mode 3; default 2; live): the original top picks the
/// prior may never displace (the paper's J; 2 for fine-grained MoEs).
pub fn protect() -> u32 {
    crate::knobs::SUB_PROTECT.get() as u32
}

/// Running per-layer average of the selection-score range (`Delta_layer`),
/// as f32 bits; 0 = not observed yet.
static DELTA_BITS: [std::sync::atomic::AtomicU32; LAYERS] = [const { std::sync::atomic::AtomicU32::new(0) }; LAYERS];

/// Fold one call's per-row ranges into the layer's running average
/// (exponential, alpha 0.05 per lane-layer call; the first call seeds it).
pub fn observe_range(layer: i32, ranges: &[f32]) {
    let l = layer as usize;
    if l >= LAYERS || ranges.is_empty() {
        return;
    }
    let kept: Vec<f32> = ranges.iter().copied().filter(|r| r.is_finite() && *r > 0.0).collect();
    if kept.is_empty() {
        return;
    }
    let mean = kept.iter().sum::<f32>() / kept.len() as f32;
    let old = f32::from_bits(DELTA_BITS[l].load(Ordering::Relaxed));
    let new = if old > 0.0 { old + 0.05 * (mean - old) } else { mean };
    DELTA_BITS[l].store(new.to_bits(), Ordering::Relaxed);
}

/// `Delta_layer`, once observed.
pub fn delta(layer: i32) -> Option<f32> {
    let l = layer as usize;
    if l >= LAYERS {
        return None;
    }
    let d = f32::from_bits(DELTA_BITS[l].load(Ordering::Relaxed));
    (d > 0.0).then_some(d)
}

/// `V41_SUB_PENDING` (default on): overlay picks of sent, unanswered requests
/// as resident (module doc; turn off under box-2 PARK).
pub fn pending_on() -> bool {
    static P: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("V41_SUB_PENDING").as_deref() != Ok("0"));
    *P
}

/// `V41_SUB_ADMIT` (default on): queue swapped-away box-2 experts as box-2
/// prefetch words so they are read in the background (module doc).
pub fn admit_on() -> bool {
    static A: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("V41_SUB_ADMIT").as_deref() != Ok("0"));
    *A
}

/// `V41_SUB_MAX_W`: cap on the weight moved by a swap (see the module doc).
pub fn max_w() -> Option<f32> {
    static W: std::sync::LazyLock<Option<f32>> = std::sync::LazyLock::new(|| {
        std::env::var("V41_SUB_MAX_W").ok().and_then(|v| v.parse::<f32>().ok()).filter(|w| *w > 0.0)
    });
    *W
}

/// `V41_SUB_INCOMING` (default 2; 0 = off): for how many decode steps a
/// queued background admission counts as resident (module doc, INCOMING).
pub fn incoming_steps() -> u32 {
    static N: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        std::env::var("V41_SUB_INCOMING").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(2)
    });
    *N
}

/// A decode step begins: advance the INCOMING clock. Every arena decode
/// driver calls this first; a path that never does leaves marks inactive.
/// Pinning releases happen here too (module doc: nothing is routed but
/// unsent at this point).
pub fn begin_step() {
    STEP.fetch_add(1, Ordering::Relaxed);
    pin_begin_step();
    if pin_active() && (super::expert_pager::hot_set::take_keep_dirty() | KEEP_REFILL.swap(false, Ordering::Relaxed)) {
        keep_fill();
    }
}

/// A reconnect: re-queue the KEEP pins at the first decode step with pins on
/// (`pin_apply_words` ignores grants before that).
static KEEP_REFILL: AtomicBool = AtomicBool::new(false);
/// KEEP words queued in all (`keep_fill`).
static KEEP_QUEUED_TOT: AtomicU64 = AtomicU64::new(0);

/// HOT SPLIT (docs/v41/HOT_SPLIT_DESIGN.md 4): queue a pin word for every KEEP
/// id the mirror does not show held and that is not already on the restore
/// queue, on the restore queue (decode requests only, after every queued
/// release, paced per request; a resident expert is pinned without a read).
/// Called at a refresh that changed the KEEP set and after a reconnect;
/// decode entry re-pins through `take_restore_keep`. Returns the count.
pub fn keep_fill() -> usize {
    let list = super::expert_pager::hot_set::keep_list();
    if list.is_empty() {
        return 0;
    }
    let queued: std::collections::HashSet<u32> = super::remote_experts::restore_words_snapshot().into_iter().collect();
    let words: Vec<u32> = list
        .into_iter()
        .filter(|&(l, e)| !held(l, e))
        .map(|(l, e)| (l << 16) | e)
        .filter(|w| !queued.contains(w))
        .collect();
    let n = super::remote_experts::push_restore_words(&words);
    KEEP_QUEUED_TOT.fetch_add(n as u64, Ordering::Relaxed);
    n
}

/// KEEP words queued since the start.
pub fn keep_queued_total() -> u64 {
    KEEP_QUEUED_TOT.load(Ordering::Relaxed)
}

/// Box 2's pin budget from its last pin reply (`None` before one).
pub fn pin_budget() -> Option<u32> {
    LEDGER.lock().unwrap_or_else(|p| p.into_inner()).est_pinned().map(|(_, b)| b)
}

/// The step clock's value now (the tag on predicted-miss hint words,
/// `het::lookahead`).
pub fn step() -> u32 {
    STEP.load(Ordering::Relaxed)
}

/// A prefill-shaped pass begins (every prefill entry calls this after
/// switching the link to batch phase): end every live mark. A chunk pulls ~100
/// experts per layer through box 2's pool, so what was on its way before it is
/// likely evicted after. `+ N + 1`: a mark made at step s (`from = s + 1`) is
/// then at least N steps old.
pub fn expire_incoming() {
    STEP.fetch_add(incoming_steps() + 1, Ordering::Relaxed);
    // A prefill chunk churns box 2's pool: the SOFT rows are stale too.
    clear_soft();
}

/// Forget every layer's SOFT row (the decode -> prefill switch beside the
/// hint-queue clear, and every prefill chunk via `expire_incoming`): during a
/// prefill phase the band is released and prefill evicts freely, so a row
/// would describe the pre-prefill pool at the first decode step after it --
/// where `V41_B2_SOFT_PRIOR` would call evicted experts resident.
pub fn clear_soft() {
    for row in SOFT.iter() {
        for slot in row {
            slot.store(0, Ordering::Relaxed);
        }
    }
}

/// Admissions `(layer << 16) | e` were just queued for box 2: count them as
/// resident from the next decode step (module doc, INCOMING).
pub fn note_incoming(words: &[u32]) {
    if incoming_steps() == 0 {
        return;
    }
    let from = STEP.load(Ordering::Relaxed).wrapping_add(1).max(1);
    for &w in words {
        let (l, e) = ((w >> 16) as usize, (w & 0xffff) as usize);
        if l < LAYERS && e < NE {
            INCOMING[l][e].store(from, Ordering::Relaxed);
        }
    }
}

/// Is `(l, e)`'s admission mark inside its window?
fn incoming(l: usize, e: usize) -> bool {
    let n = incoming_steps();
    let from = INCOMING[l][e].load(Ordering::Relaxed);
    n > 0 && from != 0 && STEP.load(Ordering::Relaxed).wrapping_sub(from) < n
}

/// Overwrite `layer`'s row from a reply's residency map
/// (`proto::RESID_WORDS` u32s, bit e = expert e), and drop its pending row.
/// INCOMING marks are left alone (module doc).
pub fn update(layer: u32, words: &[u32]) {
    let l = layer as usize;
    if l >= LAYERS {
        return;
    }
    for (i, slot) in BITS[l].iter().enumerate() {
        let lo = words.get(2 * i).copied().unwrap_or(0) as u64;
        let hi = words.get(2 * i + 1).copied().unwrap_or(0) as u64;
        slot.store(lo | (hi << 32), Ordering::Relaxed);
        PENDING[l][i].store(0, Ordering::Relaxed);
    }
    SEEN[l].store(true, Ordering::Release);
}

/// A request for `layer` with these picks (`NO_PICK` / out of range ignored)
/// was just sent to box 2: overlay them as pending until the layer's next
/// reply.
pub fn note_submitted(layer: u32, sel: &[i32]) {
    let l = layer as usize;
    if l >= LAYERS {
        return;
    }
    for &e in sel {
        if (0..N_EXPERT as i32).contains(&e) {
            PENDING[l][(e / 64) as usize].fetch_or(1u64 << (e % 64), Ordering::Relaxed);
        }
    }
}

/// Will box 2 serve `(layer, e)` without a new read? Its last reply for `layer`
/// says it holds `e`, or a request already sent will bring it in (PENDING), or
/// a background read of it is already queued (INCOMING). `None` until box 2
/// has reported `layer` at all.
pub fn resident(layer: i32, e: u32) -> Option<bool> {
    lookup(layer, e).map(|r| r.held || (r.pending && pending_on()) || r.incoming || (r.soft && soft_prior()))
}

/// `V41_B2_SOFT_MAP` (default on): ask box 2 for the SOFT-HELD map.
pub fn soft_map() -> bool {
    crate::knobs::B2_SOFT_MAP.on()
}

/// `V41_B2_SOFT_PRIOR` (default off): the cache prior, the planner and
/// `n_pred_miss` treat a soft-held expert as resident (no swap, no
/// predicted miss). The A/B of interest: fewer swaps (`sub.picks_swapped`,
/// `sub.predicted_miss`) against surprises on evicted soft picks
/// (`lh2_paged_mirror_soft`, `box2.paged`).
pub fn soft_prior() -> bool {
    crate::knobs::B2_SOFT_PRIOR.on()
}

/// `V41_B2_SOFT_HINT` (default off): the look-ahead filter treats a soft-held
/// expert as resident (no hint).
pub fn soft_hint() -> bool {
    crate::knobs::B2_SOFT_HINT.on()
}

/// The `n_pred_miss` predicate on a `lookup` (the hub's "box 2 would have to
/// read it"): not held, not pending, not incoming, and -- under
/// `V41_B2_SOFT_PRIOR` -- not soft-held.
pub fn nonres_for_miss(r: &Residency) -> bool {
    !r.held && !r.pending && !r.incoming && !(r.soft && soft_prior())
}

/// The look-ahead filter's predicate: as `nonres_for_miss`, with
/// `V41_B2_SOFT_HINT` gating the soft term instead.
pub fn nonres_for_hint(r: &Residency) -> bool {
    !r.held && !r.pending && !r.incoming && !(r.soft && soft_hint())
}

/// Is `(layer, e)` soft-held per the layer's last reply?
pub fn soft(layer: i32, e: u32) -> bool {
    let l = layer as usize;
    if l >= LAYERS || e >= N_EXPERT {
        return false;
    }
    (SOFT[l][(e / 64) as usize].load(Ordering::Relaxed) >> (e % 64)) & 1 == 1
}

/// A reply for `layer` carried a SOFT map (`RESID_WORDS` u32s, bit e): the
/// layer's row is REPLACED (the previous map expires).
pub fn update_soft(layer: u32, words: &[u32]) {
    let l = layer as usize;
    if l >= LAYERS {
        return;
    }
    let mut row = [0u64; WORDS];
    for (i, &w) in words.iter().enumerate().take(RESID_WORDS) {
        row[i / 2] |= u64::from(w) << (32 * (i % 2));
    }
    for (i, slot) in SOFT[l].iter().enumerate() {
        slot.store(row[i], Ordering::Relaxed);
    }
}

/// Box 1's view of one box-2 expert, the sources kept apart (for the trace).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Residency {
    /// Held per box 2's last reply for the layer.
    pub held: bool,
    /// In a sent, unanswered request (`note_submitted`), whether or not
    /// `V41_SUB_PENDING` counts it.
    pub pending: bool,
    /// A queued background admission inside its step window
    /// (`note_incoming`; false when `V41_SUB_INCOMING=0`).
    pub incoming: bool,
    /// A box-2 NURSERY entry per its last block (`update_nursery`): a hint
    /// that has landed and is not promoted yet. NOT residency for the prior
    /// (`resident()` ignores it): the filter's dedup only.
    pub nursery: bool,
    /// SOFT-HELD per the layer's last reply (`update_soft`): landed, not
    /// pinned. Residency for the prior only under `V41_B2_SOFT_PRIOR`, for the
    /// look-ahead filter only under `V41_B2_SOFT_HINT`.
    pub soft: bool,
}

/// `(layer, e)`'s residency sources; `None` until box 2 has reported `layer`.
pub fn lookup(layer: i32, e: u32) -> Option<Residency> {
    let l = layer as usize;
    if l >= LAYERS || e >= N_EXPERT || !SEEN[l].load(Ordering::Acquire) {
        return None;
    }
    let (w, b) = ((e / 64) as usize, e % 64);
    Some(Residency {
        held: (BITS[l][w].load(Ordering::Relaxed) >> b) & 1 == 1,
        pending: (PENDING[l][w].load(Ordering::Relaxed) >> b) & 1 == 1,
        incoming: incoming(l, e as usize),
        nursery: (NURSERY[l][w].load(Ordering::Relaxed) >> b) & 1 == 1,
        soft: (SOFT[l][w].load(Ordering::Relaxed) >> b) & 1 == 1,
    })
}

// ---- the nursery (design 3.2) ----

/// Is `(layer, e)` a box-2 nursery entry per its last block? (`lookup`'s
/// `nursery`, without the SEEN requirement: the block may precede the layer's
/// first residency map.)
pub fn nursery(layer: i32, e: u32) -> bool {
    let l = layer as usize;
    if l >= LAYERS || e >= N_EXPERT {
        return false;
    }
    (NURSERY[l][(e / 64) as usize].load(Ordering::Relaxed) >> (e % 64)) & 1 == 1
}

/// A reply for `layer` carried a NURSERY block (`proto::response_nursery`,
/// `(layer << 16) | expert` words, any layer): the reply layer's row is
/// REPLACED (box 2 lists all of that layer's entries first), the other
/// layers' entries are added (their own rows are replaced by their own
/// replies, every step).
pub fn update_nursery(layer: u32, words: &[u32]) {
    let l = layer as usize;
    if l >= LAYERS {
        return;
    }
    let mut row = [0u64; WORDS];
    let mut other: Vec<(usize, u64)> = Vec::new();
    for &w in words {
        let (wl, we) = ((w >> 16) as usize, (w & 0xFFFF) as usize);
        if wl >= LAYERS || we >= NE {
            continue;
        }
        if wl == l {
            row[we / 64] |= 1u64 << (we % 64);
        } else {
            other.push((wl * WORDS + we / 64, 1u64 << (we % 64)));
        }
    }
    for (i, slot) in NURSERY[l].iter().enumerate() {
        slot.store(row[i], Ordering::Relaxed);
    }
    for (i, m) in other {
        NURSERY[i / WORDS][i % WORDS].fetch_or(m, Ordering::Relaxed);
    }
}

/// Does box 2 answer `REQ_FLAG_LIKELY` with `RESP_FLAG_NURSERY`? (The hub
/// sends hint words only then.)
pub fn nursery_supported() -> bool {
    NURSERY_SUPPORT.load(Ordering::Relaxed) == 1
}

/// A reply to a LIKELY-flagged request did (`supported`) or did not carry a
/// NURSERY block: detection, and loss, each logged once per transition.
pub fn nursery_reply_seen(supported: bool) {
    let to = if supported { 1 } else { 2 };
    let was = NURSERY_SUPPORT.swap(to, Ordering::Relaxed);
    if was != to {
        if supported {
            eprintln!("b2 mirror: box 2 answers REQ_FLAG_LIKELY with a NURSERY block: predicted-miss hints go on the wire (V41_B2_MISS_PREFETCH k1/k2)");
        } else if was == 1 {
            eprintln!("b2 mirror: WARNING box 2 stopped answering REQ_FLAG_LIKELY with a NURSERY block (nursery=0 or an older expertd): hints stay off the wire (dry)");
        } else {
            eprintln!("b2 mirror: box 2 does not support the nursery (older expertd or nursery=0): V41_B2_MISS_PREFETCH k1/k2 behave as dry");
        }
    }
}

/// Tests: forget what box 2 answered.
pub fn reset_nursery_support() {
    NURSERY_SUPPORT.store(0, Ordering::Relaxed);
}

// ---- pinning (module doc, PINNING) ----

use super::remote_experts::proto::{PIN_DECODE_MAX_ROWS, RESID_WORDS, REQ_FLAG_PIN};

/// `V41_B2_PIN` (0 = unread, 1 = off, 2 = on); `set_pin_wanted` overrides.
static PIN_KNOB: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `V41_B2_PIN=1`: ask box 2 to pin what it reports (default off).
pub fn pin_wanted() -> bool {
    match PIN_KNOB.load(Ordering::Relaxed) {
        0 => {
            let on = matches!(std::env::var("V41_B2_PIN").as_deref(), Ok("1") | Ok("on"));
            if on {
                eprintln!(
                    "b2 mirror: V41_B2_PIN=1 PINNING (headroom {}, decay every {} steps, rank by {}, prefill band {} slots (box 2 must not stage: V41_B2_PREFILL_STAGE=0), restore {}, admission gate {}{})",
                    pin_headroom(),
                    pin_decay_steps(),
                    if pin_wants() { "the router's picks (V41_B2_PIN_WANTS)" } else { "the picks sent (V41_B2_PIN_WANTS=0)" },
                    pin_prefill_band(),
                    if pin_restore() { "on" } else { "off" },
                    match (admit_gate_on(), pin_wants()) {
                        (false, _) => "off",
                        (true, true) => "on (V41_SUB_ADMIT_GATE)",
                        (true, false) => "INERT (needs V41_B2_PIN_WANTS)",
                    },
                    if assert_no_surprise() { ", V41_B2_ASSERT_NO_SURPRISE" } else { "" }
                );
            }
            let _ = PIN_KNOB.compare_exchange(0, if on { 2 } else { 1 }, Ordering::Relaxed, Ordering::Relaxed);
            PIN_KNOB.load(Ordering::Relaxed) == 2
        }
        k => k == 2,
    }
}

/// Override `V41_B2_PIN` (tests; takes effect at the next connect).
pub fn set_pin_wanted(on: bool) {
    PIN_KNOB.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// `V41_B2_PIN_HEADROOM` (default 256): release once box 2's pinned count
/// (net of releases in flight) exceeds `budget - headroom`, down to
/// `budget - 2 * headroom`.
pub fn pin_headroom() -> u32 {
    static H: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        std::env::var("V41_B2_PIN_HEADROOM").ok().and_then(|v| v.parse().ok()).unwrap_or(256)
    });
    *H
}

/// `V41_B2_PIN_DECAY_STEPS` (default 256; 0 = never): the decode pick counts
/// that rank experts for release halve every this many steps.
pub fn pin_decay_steps() -> u32 {
    static D: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        std::env::var("V41_B2_PIN_DECAY_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(256)
    });
    *D
}

/// `V41_B2_PIN_WANTS` (default ON; `0` = the 2026-09-27 counting and release
/// order; the prefill band, `V41_B2_PIN_PREFILL_BAND`, is separate: set it to 0
/// too for the 09-27 pin behaviour as a whole):
/// rank held experts for release by the ROUTER's own decode picks (in its rank
/// order), not by the picks sent after the cache prior, and break count ties by
/// the last want (the longest-unwanted goes first) instead of by (layer, id).
/// Counting the sent picks let the held set earn its own credit: a held expert
/// the prior boosted into a row was counted, the pick it displaced was not. So
/// a displaced expert admitted in the background (`V41_SUB_ADMIT`) arrived with
/// a count of ~0, tied for coldest, and went at the next release: box 2 paid
/// the read, released it unused, and the prior swapped it away on its next
/// want. Box 1's hot set ranks by the router's picks for the same reason
/// (`forward_prefill`, "rank the hot set by the ROUTER's picks"). The wants
/// are masked to box 2's partition (`wants_for_box2`): an expert box 1 owns
/// must not earn box-2 pin credit from box 1's demand. And held experts box 2
/// no longer owns (a hot-set promotion moved them) are released first.
pub fn pin_wants() -> bool {
    static W: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("V41_B2_PIN_WANTS").as_deref() != Ok("0"));
    *W
}

/// `V41_B2_PIN_PREFILL_BAND` (default 2048 slots; 0 = off): when the multistream
/// scheduler enters a PREFILL phase, release the coldest pins until box 2's
/// pinned estimate is at most `budget - BAND` (`pin_enter_prefill`), so prefill
/// has a band of unpinned slots to keep its per-layer unions in across chunks.
/// Measured 2026-09-27: prefill confined to a small band of box 2's pool is ~3x
/// slower (in-phase ~160-180 tok/s vs 500-600), whether the band is the pinned
/// pool's leftovers (~560-880 slots) or the 384-slot staging band
/// (`V41_B2_PREFILL_STAGE`); unpinned, a prefill phase grows to ~2700 slots
/// (591 prefill-class at its start + 2136 decode experts displaced, medians).
/// Decode does not run during a prefill phase, so nothing it needs is lost
/// until the restore. Box 2 must run WITHOUT staging (`V41_B2_PREFILL_STAGE=0`
/// or a pre-staging build): a staging band confines prefill whatever is
/// released. A LIVE knob (`crate::knobs::B2_PIN_PREFILL_BAND`;
/// `V41_B2_PIN_PREFILL_BAND_FILE=<path>` still works), read at every prefill
/// entry, so the band can be swept live.
pub fn pin_prefill_band() -> u32 {
    crate::knobs::B2_PIN_PREFILL_BAND.get() as u32
}

/// `V41_B2_PIN_RESTORE` (default on; `0` = off): when the next DECODE phase
/// starts, send the experts released for the prefill band back to box 2 as
/// admission words, hottest first (`pin_enter_decode`). One still resident is
/// pinned again at its layer's next reply, with no read; one prefill evicted is
/// read in the background (speculative: box 2 drops it when its read sets are
/// busy, and decode then pages it as before). This is the phase-displacement
/// "restore the delta" (2026-09-27: ~22% of decode's critical-path box-2 reads
/// after a prefill phase re-read what the phase displaced).
pub fn pin_restore() -> bool {
    static R: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("V41_B2_PIN_RESTORE").as_deref() != Ok("0"));
    *R
}

/// `V41_B2_PIN_RESTORE_PER_REQ` (default 16): most restore words one request
/// carries, after its admission / look-ahead words (`remote_experts::submit_inner`).
/// A decode step sends ~80 requests, so a ~2000-word restore takes ~2 steps,
/// and box 2's read sets stay free for the cache prior's admissions.
pub fn pin_restore_per_request() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        std::env::var("V41_B2_PIN_RESTORE_PER_REQ").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
    });
    *N
}

/// Most release words planned at one prefill entry.
const PIN_PREFILL_RELEASE_MAX: usize = 4096;

/// `V41_B2_ASSERT_NO_SURPRISE=1`: a surprise panics (verification runs).
/// Default: counted and logged. A surprise costs a few ms of box-2 paging; a
/// panic costs an outage for every agent on the server.
pub fn assert_no_surprise() -> bool {
    static A: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| matches!(std::env::var("V41_B2_ASSERT_NO_SURPRISE").as_deref(), Ok("1") | Ok("on")));
    *A
}

/// Most release words planned per step.
const PIN_RELEASE_MAX_PER_STEP: usize = 512;

/// Connection's pin state: 0 off (knob off), 1 asked (no reply yet), 2 on
/// (box 2 answered with a pin block), 3 unsupported (it answered without).
static PIN_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

static LEDGER: std::sync::LazyLock<std::sync::Mutex<PinLedger>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(PinLedger::new()));

static N_SURPRISES: AtomicU64 = AtomicU64::new(0);
static N_HELD_PICKS: AtomicU64 = AtomicU64::new(0);
static N_RELEASED: AtomicU64 = AtomicU64::new(0);
static N_RELEASED_UNUSED: AtomicU64 = AtomicU64::new(0);
/// Cumulative (never drained): for tests and the surprise log.
static TOT_SURPRISES: AtomicU64 = AtomicU64::new(0);
static TOT_HELD_PICKS: AtomicU64 = AtomicU64::new(0);
static TOT_RELEASED: AtomicU64 = AtomicU64::new(0);

/// Is release index `idx` later than box 2's `epoch` (wrapping)?
#[inline]
fn after(idx: u32, epoch: u32) -> bool {
    (idx.wrapping_sub(epoch) as i32) > 0
}

/// The hub's side of the pin contract: which box-2 experts it may treat as
/// HELD, the releases it has queued (and their wire indices), and the decayed
/// decode pick counts that choose what to release. Pure bookkeeping; the
/// process-wide instance is `LEDGER`, whose held rows are mirrored into `BITS`.
#[derive(Clone, Debug)]
pub struct PinLedger {
    /// Per `layer * NE + e`: index of the last release word queued for it (0
    /// = never).
    rel_idx: Vec<u32>,
    /// Release words queued so far (the last one's index; wrapping, skips 0).
    rel_sent: u32,
    /// Queued, not yet on the wire.
    queue: std::collections::VecDeque<u32>,
    /// Per layer, `WORDS` u64s: HELD.
    held: Vec<u64>,
    /// Per `layer * NE + e`: decode picks, WEIGHTED BY RANK (a rank-1 pick
    /// adds `N_EXPERT_USED`, a rank-6 pick adds 1), halved every `decay_steps`
    /// steps. The ROUTER's picks and ranks with `by_wants`, else the picks sent
    /// (see `pin_wants`). The reads box 2 still pays are the PROTECTED-rank
    /// picks the cache prior may not swap, so an expert that wins at rank 1-2
    /// outranks one wanted only at swappable ranks (2026-09-27: blocked picks
    /// were 4-6 of ~5 reads per 3-row step); a displaced want still counts.
    counts: Vec<u32>,
    steps: u32,
    /// `(epoch, pinned, budget)` of the reply with the newest epoch.
    last: Option<(u32, u32, u32)>,
    /// `pin_wants()` at creation: count the router's picks and break count
    /// ties by `last_want`. Off = the 2026-09-27 ledger exactly.
    by_wants: bool,
    /// Per `layer * NE + e`: `steps + 1` at the last want (0 = never).
    last_want: Vec<u32>,
    /// Per `layer * NE + e`: `steps + 1` when a background admission was last
    /// queued (`note_admits`); 0 = none since the last release.
    admitted: Vec<u32>,
    /// Per `layer * NE + e`: `steps + 1` when a request last SENT it to box 2
    /// (any shape; `note_sent`). A release with `admitted != 0 && last_sent <
    /// admitted` let go of an admission no request used since it was queued
    /// (a send in the same step counts as a use: the other lane's).
    last_sent: Vec<u32>,
    /// Such releases since the last `take_released_unused`.
    released_unused: u32,
    /// Words released when the current (or last) prefill phase started,
    /// awaiting the restore at the next decode phase (`take_restore`).
    prefill_released: Vec<u32>,
    /// Admission watermark (`admit_passes`): the highest count the last
    /// releasing decode step let go (experts box 2 lost excluded). It holds
    /// between releases (they fire in bursts of >= `headroom`), halves with the
    /// counts, and is 0 only with real room (the estimate at or below `budget -
    /// 2 * headroom` and nothing released: after a prefill band, a restore, a
    /// reconnect). A newcomer that cannot reach it is the next thing released.
    watermark: u32,
    /// Per `layer * NE + e`: `steps + 1` when the admission gate last REFUSED
    /// it (`admission_decide`); 0 = never, or admitted since. Second chance
    /// (`V41_SUB_ADMIT_SECOND`) and the repeat-refusal count read it.
    refused: Vec<u32>,
}

/// What `PinLedger::admission_decide` did with a displaced want.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    /// Its count, this want included, reaches the bar (or the gate is inert).
    Count,
    /// Below the bar, admitted for its routing weight (`V41_SUB_ADMIT_WEIGHT`).
    Weight,
    /// Below the bar, admitted because an EARLIER step refused it within the
    /// window (`V41_SUB_ADMIT_SECOND`).
    Second,
    /// Refused. `first` = the first refusal of this expert in this step;
    /// `repeat` = an earlier step within the window refused it too.
    Refused { first: bool, repeat: bool },
}

/// The repeat-refusal window (steps) the trace counts with when
/// `V41_SUB_ADMIT_SECOND` is 0.
pub const GATE_REPEAT_WINDOW: u32 = 64;

impl Default for PinLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl PinLedger {
    pub fn new() -> Self {
        Self {
            rel_idx: vec![0; LAYERS * NE],
            rel_sent: 0,
            queue: Default::default(),
            held: vec![0; LAYERS * WORDS],
            counts: vec![0; LAYERS * NE],
            steps: 0,
            last: None,
            by_wants: pin_wants(),
            last_want: vec![0; LAYERS * NE],
            admitted: vec![0; LAYERS * NE],
            last_sent: vec![0; LAYERS * NE],
            released_unused: 0,
            prefill_released: Vec::new(),
            watermark: 0,
            refused: vec![0; LAYERS * NE],
        }
    }

    /// A pin-mode reply's map for `layer` (box 2's PINNED set when it had
    /// applied `epoch` release words): the layer's held row is the map minus
    /// every expert released after that epoch. Returns the row.
    pub fn apply_map(&mut self, layer: u32, words: &[u32], epoch: u32) -> [u64; WORDS] {
        let mut row = [0u64; WORDS];
        let l = layer as usize;
        if l >= LAYERS {
            return row;
        }
        for (i, r) in row.iter_mut().enumerate() {
            let lo = words.get(2 * i).copied().unwrap_or(0) as u64;
            let hi = words.get(2 * i + 1).copied().unwrap_or(0) as u64;
            let mut m = lo | (hi << 32);
            let mut bits = m;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let e = i * 64 + b;
                if e >= NE || {
                    let idx = self.rel_idx[l * NE + e];
                    idx != 0 && after(idx, epoch)
                } {
                    m &= !(1u64 << b);
                }
            }
            *r = m;
        }
        self.held[l * WORDS..(l + 1) * WORDS].copy_from_slice(&row);
        row
    }

    /// Box 2's pin counters from a reply; the newest epoch wins.
    pub fn note_reply(&mut self, epoch: u32, pinned: u32, budget: u32) {
        if self.last.is_none_or(|(e, _, _)| !after(e, epoch)) {
            self.last = Some((epoch, pinned, budget));
        }
    }

    /// `(box 2's pinned count net of the releases it has not applied yet,
    /// its budget)`; `None` before any pin reply.
    pub fn est_pinned(&self) -> Option<(u32, u32)> {
        let (epoch, pinned, budget) = self.last?;
        let in_flight = if after(self.rel_sent, epoch) { self.rel_sent.wrapping_sub(epoch) } else { 0 };
        Some((pinned.saturating_sub(in_flight), budget))
    }

    pub fn held(&self, layer: u32, e: u32) -> bool {
        let (l, e) = (layer as usize, e as usize);
        l < LAYERS && e < NE && (self.held[l * WORDS + e / 64] >> (e % 64)) & 1 == 1
    }

    /// A decode pick sent to box 2 (ranks it for release), weight 1.
    pub fn note_pick(&mut self, layer: u32, e: u32) {
        self.note_pick_w(layer, e, 1);
    }

    /// A decode pick with a rank weight (`N_EXPERT_USED - rank`, rank 0-based).
    pub fn note_pick_w(&mut self, layer: u32, e: u32, w: u32) {
        let (l, e) = (layer as usize, e as usize);
        if l < LAYERS && e < NE {
            let c = &mut self.counts[l * NE + e];
            *c = c.saturating_add(w);
        }
    }

    /// The router wanted `(layer, e)`: stamp its recency.
    pub fn note_wanted(&mut self, layer: u32, e: u32) {
        let (l, e) = (layer as usize, e as usize);
        if l < LAYERS && e < NE {
            // +1 so that 0 keeps meaning "never".
            self.last_want[l * NE + e] = self.steps.wrapping_add(1);
        }
    }

    /// A request sent these picks to box 2 (any shape): stamp `last_sent`.
    pub fn note_sent(&mut self, layer: u32, sent: &[i32]) {
        let l = layer as usize;
        if l >= LAYERS {
            return;
        }
        let now = self.steps.wrapping_add(1);
        for &e in sent {
            if (0..N_EXPERT as i32).contains(&e) {
                self.last_sent[l * NE + e as usize] = now;
            }
        }
    }

    /// One decode-shaped request's picks, for the release ranking. `sent`: the
    /// picks sent to box 2 (`[b, nu]`, `NO_PICK` where box 1 computes).
    /// `wants`: the ROUTER's own picks for the same rows (`[b, nu]`, its rank
    /// order, masked to box 2's partition: `wants_for_box2`), when the caller
    /// has them; under a cache prior or a mode-2 substitution they differ from
    /// `sent`. With `by_wants` the counts come from `wants` (else `sent`);
    /// without, from `sent` (the 2026-09-27 ledger). Recency follows `wants`
    /// (else `sent`) in both modes. A `wants` of another shape is a wiring bug:
    /// it asserts in debug builds and is ignored in release.
    pub fn note_decode_picks(&mut self, layer: u32, sent: &[i32], wants: Option<&[i32]>) {
        let nu = crate::config::N_EXPERT_USED;
        debug_assert!(wants.is_none_or(|w| w.len() == sent.len()), "pin wants {:?} vs sent {}", wants.map(<[i32]>::len), sent.len());
        let wants = wants.filter(|w| w.len() == sent.len());
        let router = wants.unwrap_or(sent);
        let ranked = if self.by_wants { router } else { sent };
        for (i, &e) in ranked.iter().enumerate() {
            if (0..N_EXPERT as i32).contains(&e) {
                self.note_pick_w(layer, e as u32, (nu - i % nu) as u32);
            }
        }
        for &e in router {
            if (0..N_EXPERT as i32).contains(&e) {
                self.note_wanted(layer, e as u32);
            }
        }
    }

    /// A background admission of `(layer, e)` was queued: if it is released
    /// before the router wants it again, the read was paid for nothing.
    pub fn note_admitted(&mut self, layer: u32, e: u32) {
        let (l, e) = (layer as usize, e as usize);
        if l < LAYERS && e < NE {
            self.admitted[l * NE + e] = self.steps.wrapping_add(1);
        }
    }

    /// Releases of admitted-but-unwanted experts since the last call.
    pub fn take_released_unused(&mut self) -> u32 {
        std::mem::take(&mut self.released_unused)
    }

    /// A PREFILL phase starts: release the coldest pins until the pinned
    /// estimate is at most `budget - band` (at most `max`), and remember them
    /// for the restore. Returns the words (none before any pin reply). The
    /// ranking is `step_ranked`'s: with `V41_B2_PIN_WANTS=0` that is plain
    /// `(count, layer, e)`, so uncredited prefill pins go first only as count-0
    /// ties.
    pub fn release_for_prefill(&mut self, band: u32, max: usize, stale: impl Fn(u32, u32) -> bool) -> Vec<u32> {
        self.release_for_prefill_keep(band, max, stale, |_, _| false, false)
    }

    /// `release_for_prefill` with box 2's KEEP set (docs/v41/HOT_SPLIT_DESIGN.md
    /// 4): KEEP pins go last, or never with `skip_keep` (`V41_B1_HOT_KEEP_PREFILL`).
    pub fn release_for_prefill_keep(&mut self, band: u32, max: usize, stale: impl Fn(u32, u32) -> bool, keep: impl Fn(u32, u32) -> bool, skip_keep: bool) -> Vec<u32> {
        let Some((est, budget)) = self.est_pinned() else { return Vec::new() };
        let target = budget.saturating_sub(band);
        if est <= target {
            return Vec::new();
        }
        let words = self.release_coldest_ex(((est - target) as usize).min(max), stale, keep, skip_keep).0;
        self.prefill_released.extend_from_slice(&words);
        words
    }

    /// A DECODE phase starts: the experts released for the last prefill that
    /// the router has wanted (`last_want`: not a pin box 2 made on a short
    /// prefill request, nor one only the cache prior's boost kept), are not
    /// held again, and box 2 still owns (not `stale`), hottest first (count,
    /// then recency), as admission words. Clears the list.
    pub fn take_restore(&mut self, stale: impl Fn(u32, u32) -> bool) -> Vec<u32> {
        self.take_restore_keep(stale, |_, _| false)
    }

    /// `take_restore` with box 2's KEEP set (design 4): a released KEEP id is
    /// restored regardless of `last_want` and `stale`, ahead of the rest.
    pub fn take_restore_keep(&mut self, stale: impl Fn(u32, u32) -> bool, keep: impl Fn(u32, u32) -> bool) -> Vec<u32> {
        let mut words = std::mem::take(&mut self.prefill_released);
        words.retain(|&w| {
            let (l, e) = (w >> 16, w & 0xFFFF);
            (l as usize) < LAYERS
                && (e as usize) < NE
                && !self.held(l, e)
                && (keep(l, e) || (self.last_want[l as usize * NE + e as usize] != 0 && !stale(l, e)))
        });
        words.sort_by_key(|&w| {
            let (l, e) = (w >> 16, w & 0xFFFF);
            let k = l as usize * NE + e as usize;
            (!keep(l, e), std::cmp::Reverse(self.counts[k]), std::cmp::Reverse(self.last_want[k]), w)
        });
        words.dedup();
        words
    }

    /// One decode step: decay the pick counts, and if box 2 is within
    /// `headroom` of its budget, RELEASE the coldest held experts (at most
    /// `max`) down to `budget - 2 * headroom`: each is not held from now on,
    /// gets the next release index, and its word is queued. Returns the words.
    /// Count ties go to the longest-unwanted with `by_wants`, else to the
    /// lowest `(layer, e)`.
    pub fn step(&mut self, headroom: u32, decay_steps: u32, max: usize) -> Vec<u32> {
        self.step_ranked(headroom, decay_steps, max, |_, _| false)
    }

    /// `step`, where (with `by_wants` only) a held expert `stale(layer, e)`
    /// -- box 2 no longer owns it -- ranks below every other one.
    pub fn step_ranked(&mut self, headroom: u32, decay_steps: u32, max: usize, stale: impl Fn(u32, u32) -> bool) -> Vec<u32> {
        self.step_ranked_keep(headroom, decay_steps, max, stale, |_, _| false)
    }

    /// `step_ranked` that never releases a KEEP pin (design 4).
    pub fn step_ranked_keep(&mut self, headroom: u32, decay_steps: u32, max: usize, stale: impl Fn(u32, u32) -> bool, keep: impl Fn(u32, u32) -> bool) -> Vec<u32> {
        self.steps = self.steps.wrapping_add(1);
        if decay_steps > 0 && self.steps % decay_steps == 0 {
            for c in self.counts.iter_mut() {
                *c /= 2;
            }
            self.watermark /= 2;
        }
        let Some((est, budget)) = self.est_pinned() else {
            self.watermark = 0;
            return Vec::new();
        };
        if est <= budget.saturating_sub(headroom) {
            // Strictly below the release target: right after a release the
            // estimate sits exactly on it, which is not room.
            if est < budget.saturating_sub(2 * headroom) {
                self.watermark = 0;
            }
            return Vec::new();
        }
        let want = (est - budget.saturating_sub(2 * headroom)) as usize;
        let (words, watermark) = self.release_coldest_ex(want.min(max), stale, keep, true);
        // A sweep of only stale experts says nothing about the pressure.
        if let Some(w) = watermark {
            self.watermark = w;
        }
        words
    }

    /// TinyLFU-style admission (`admit_passes`): would a displaced want of
    /// `(layer, e)` at rank weight `weight` outlast the next release, i.e.
    /// reach the watermark with this want counted? (At a tie the newcomer, the
    /// most recently wanted, survives: recency breaks count ties.) Only with
    /// `by_wants`: without it a displaced want never earns a count, and the gate
    /// would refuse it for good.
    pub fn admission_passes(&self, layer: u32, e: u32, weight: u32) -> bool {
        let (l, e) = (layer as usize, e as usize);
        !self.by_wants || l >= LAYERS || e >= NE || self.counts[l * NE + e].saturating_add(weight) >= self.watermark
    }

    /// `admission_passes` with the three live openings, and the refusal stamp:
    /// * `frac` (`V41_SUB_ADMIT_FRAC`, 0..=1): the bar is `ceil(watermark *
    ///   frac)`; 1 = the watermark, 0 = everything passes;
    /// * `w_min` (`V41_SUB_ADMIT_WEIGHT`; 0 = off): a displaced want whose
    ///   routing weight `est_w` is at least `w_min` is admitted below the bar: a
    ///   swap there moves the most of the row's output. `est_w` is the caller's
    ///   estimate on the scale of the row's final weights (they sum to 1);
    /// * `second` (`V41_SUB_ADMIT_SECOND`, steps; 0 = off): a want refused in an
    ///   EARLIER step at most `second` steps ago is admitted below the bar. The
    ///   other rows and the other lane of ONE step are not a second want.
    /// An admission below the bar is still the coldest thing box 2 holds: the
    /// next release lets it go unless its count has grown by then.
    pub fn admission_decide(&mut self, layer: u32, e: u32, weight: u32, est_w: f32, frac: f64, w_min: f64, second: u32) -> Admission {
        let (l, e) = (layer as usize, e as usize);
        if !self.by_wants || l >= LAYERS || e >= NE {
            return Admission::Count;
        }
        let k = l * NE + e;
        let bar = (self.watermark as f64 * frac.clamp(0.0, 1.0)).ceil() as u32;
        if self.counts[k].saturating_add(weight) >= bar {
            self.refused[k] = 0;
            return Admission::Count;
        }
        if w_min > 0.0 {
            assert!((0.0..=1.0 + 1e-3).contains(&est_w), "admission weight estimate {est_w} is not a routing weight");
            if est_w as f64 >= w_min {
                self.refused[k] = 0;
                return Admission::Weight;
            }
        }
        let now = self.steps.wrapping_add(1);
        let prev = self.refused[k];
        let window = if second > 0 { second } else { GATE_REPEAT_WINDOW };
        let repeat = prev != 0 && prev != now && now.wrapping_sub(prev) <= window;
        if second > 0 && repeat {
            self.refused[k] = 0;
            return Admission::Second;
        }
        self.refused[k] = now;
        Admission::Refused { first: prev != now, repeat }
    }

    /// The admission watermark (trace).
    pub fn watermark(&self) -> u32 {
        self.watermark
    }

    /// RELEASE the `n` coldest held experts (all, if fewer are held), ranked
    /// as in `step_ranked`: each is not held from now on, gets the next release
    /// index, and its word is queued. Returns the words.
    pub fn release_coldest(&mut self, n: usize, stale: impl Fn(u32, u32) -> bool) -> Vec<u32> {
        self.release_coldest_ex(n, stale, |_, _| false, false).0
    }

    /// `release_coldest`, also returning the highest count released among
    /// experts box 2 still owns (the admission watermark; `None` if none went).
    /// KEEP pins (design 4) are tier 2 (after every other pin), or not
    /// candidates at all with `skip_keep`; with an empty KEEP set the order is
    /// exactly the old one.
    fn release_coldest_ex(&mut self, n: usize, stale: impl Fn(u32, u32) -> bool, keep: impl Fn(u32, u32) -> bool, skip_keep: bool) -> (Vec<u32>, Option<u32>) {
        // `(tier, count, recency, key)`; tier and recency are constant without
        // `by_wants`, so the order is exactly the old `(count, key)` one.
        let mut cand: Vec<(u32, u32, u32, u32)> = Vec::new();
        for (wi, &w) in self.held.iter().enumerate() {
            let mut bits = w;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let (l, e) = (wi / WORDS, (wi % WORDS) * 64 + b);
                let k = l * NE + e;
                if keep(l as u32, e as u32) {
                    if !skip_keep {
                        cand.push((2, self.counts[k], self.last_want[k], k as u32));
                    }
                    continue;
                }
                if self.by_wants {
                    let tier = u32::from(!stale(l as u32, e as u32));
                    cand.push((tier, self.counts[k], self.last_want[k], k as u32));
                } else {
                    cand.push((1, self.counts[k], 0, k as u32));
                }
            }
        }
        let n = n.min(cand.len());
        if n == 0 {
            return (Vec::new(), None);
        }
        if n < cand.len() {
            cand.select_nth_unstable(n - 1);
        }
        let mut out = Vec::with_capacity(n);
        let mut watermark: Option<u32> = None;
        for &(tier, count, _, k) in &cand[..n] {
            if tier == 1 {
                watermark = Some(watermark.map_or(count, |w| w.max(count)));
            }
            let (l, e) = (k as usize / NE, k as usize % NE);
            let adm = std::mem::take(&mut self.admitted[k as usize]);
            if adm != 0 && self.last_sent[k as usize] < adm {
                self.released_unused += 1;
            }
            self.held[l * WORDS + e / 64] &= !(1u64 << (e % 64));
            // Skips 0 (= never released): after 2^32 words the indices run one
            // ahead of box 2's epoch, which only masks a release one word
            // longer -- the safe direction.
            self.rel_sent = self.rel_sent.wrapping_add(1);
            if self.rel_sent == 0 {
                self.rel_sent = 1;
            }
            self.rel_idx[k as usize] = self.rel_sent;
            let w = ((l as u32) << 16) | e as u32;
            self.queue.push_back(w);
            out.push(w);
        }
        (out, watermark)
    }

    /// Up to `max` queued release words, in queue (= index) order.
    pub fn take_words(&mut self, max: usize) -> Vec<u32> {
        let n = self.queue.len().min(max);
        self.queue.drain(..n).collect()
    }

    pub fn queued(&self) -> usize {
        self.queue.len()
    }
}

/// `held & paged`, counted: the hub's surprises for one reply.
pub fn surprise_count(held: &[u32; RESID_WORDS], paged: &[u32; RESID_WORDS]) -> u32 {
    held.iter().zip(paged).map(|(h, p)| (h & p).count_ones()).sum()
}

/// A (re)connect: the new connection has no pins and no maps yet. Resets the
/// mirror (held, pending, seen) and the pin ledger; asks for pins again if the
/// knob is on.
pub fn on_connect() {
    // Restore words for the old connection's pins mean nothing to the new one.
    let _ = super::remote_experts::take_restore_words(usize::MAX);
    let mut g = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
    *g = PinLedger::new();
    for l in 0..LAYERS {
        SEEN[l].store(false, Ordering::Release);
        for i in 0..WORDS {
            BITS[l][i].store(0, Ordering::Relaxed);
            PENDING[l][i].store(0, Ordering::Relaxed);
            NURSERY[l][i].store(0, Ordering::Relaxed);
            SOFT[l][i].store(0, Ordering::Relaxed);
        }
    }
    PIN_MODE.store(if pin_wanted() { 1 } else { 0 }, Ordering::Relaxed);
    KEEP_REFILL.store(true, Ordering::Relaxed);
    // The new daemon may or may not have a nursery: probe again.
    NURSERY_SUPPORT.store(0, Ordering::Relaxed);
}

/// `REQ_FLAG_PIN` while pinning is asked for or on.
pub fn pin_request_flag() -> u32 {
    match PIN_MODE.load(Ordering::Relaxed) {
        1 | 2 => REQ_FLAG_PIN,
        _ => 0,
    }
}

/// Box 2 answered a pin request with a pin block: release words may be sent.
pub fn pin_active() -> bool {
    PIN_MODE.load(Ordering::Relaxed) == 2
}

/// A reply to a pin request did (`supported`) or did not carry a pin block.
pub fn pin_reply_seen(supported: bool) {
    let to = if supported { 2 } else { 3 };
    if PIN_MODE.compare_exchange(1, to, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        if supported {
            eprintln!("b2 mirror: box 2 pins what it reports: the mirror's held set is exact");
        } else {
            eprintln!("b2 mirror: WARNING box 2 does not support pinning (older expertd): V41_B2_PIN falls back to the plain mirror");
        }
    }
}

/// A pin-mode reply: overwrite `layer`'s row with the pinned map minus the
/// releases box 2 had not applied (`epoch`), drop its pending row.
pub fn update_pinned(layer: u32, words: &[u32], epoch: u32, pinned: u32, budget: u32) {
    let l = layer as usize;
    if l >= LAYERS {
        return;
    }
    // BITS are written under the ledger lock, so a map and a release can
    // never interleave between the ledger and the mirror.
    let mut g = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
    g.note_reply(epoch, pinned, budget);
    let row = g.apply_map(layer, words, epoch);
    for (i, slot) in BITS[l].iter().enumerate() {
        slot.store(row[i], Ordering::Relaxed);
        PENDING[l][i].store(0, Ordering::Relaxed);
    }
    SEEN[l].store(true, Ordering::Release);
}

/// At submit (pin mode): which of the sent picks `sel` the mirror HOLDS, as
/// `RESID_WORDS` bits, and how many distinct ones. `b <= 16` requests also
/// count picks for release ranking: the router's own `wants` (same `[b, nu]`
/// shape, its rank order) when the caller has them, else `sel`
/// (`PinLedger::note_decode_picks`).
pub fn pin_note_submit(layer: u32, sel: &[i32], wants: Option<&[i32]>, decode_shaped: bool) -> ([u32; RESID_WORDS], u32) {
    let mut held = [0u32; RESID_WORDS];
    let l = layer as usize;
    if l >= LAYERS {
        return (held, 0);
    }
    for &e in sel {
        if (0..N_EXPERT as i32).contains(&e) && (BITS[l][e as usize / 64].load(Ordering::Relaxed) >> (e % 64)) & 1 == 1 {
            held[e as usize / 32] |= 1 << (e % 32);
        }
    }
    if let Ok(mut g) = LEDGER.lock() {
        g.note_sent(layer, sel);
        // Under `V41_SUB_DEFER_ACCEPTED` a speculative block's wants wait for
        // its accept (`defer_flush`); what was SENT is noted now regardless.
        if decode_shaped && !defer_wants(layer, sel, wants) {
            g.note_decode_picks(layer, sel, wants);
        }
    }
    let n: u32 = held.iter().map(|w| w.count_ones()).sum();
    N_HELD_PICKS.fetch_add(u64::from(n), Ordering::Relaxed);
    TOT_HELD_PICKS.fetch_add(u64::from(n), Ordering::Relaxed);
    (held, n)
}

/// Up to `max` queued release words for the next request (pin mode on).
pub fn take_release_words(max: usize) -> Vec<u32> {
    if !pin_active() {
        return Vec::new();
    }
    match LEDGER.lock() {
        Ok(mut g) if g.queued() > 0 => g.take_words(max),
        _ => Vec::new(),
    }
}

/// `begin_step`'s pin maintenance: decay and plan releases, clearing the
/// released experts from the mirror at once.
fn pin_begin_step() {
    if !pin_active() {
        return;
    }
    let mut g = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
    let partition = super::expert_pager::t2_partition();
    let words = g.step_ranked_keep(
        pin_headroom(),
        pin_decay_steps(),
        PIN_RELEASE_MAX_PER_STEP,
        |l, e| partition && super::expert_pager::hot_set::box2_stale(l as i32, e),
        |l, e| super::expert_pager::hot_set::keep(l as i32, e),
    );
    for &w in &words {
        let (l, e) = ((w >> 16) as usize, (w & 0xFFFF) as usize);
        BITS[l][e / 64].fetch_and(!(1u64 << (e % 64)), Ordering::Relaxed);
    }
    let unused = g.take_released_unused();
    drop(g);
    N_RELEASED.fetch_add(words.len() as u64, Ordering::Relaxed);
    TOT_RELEASED.fetch_add(words.len() as u64, Ordering::Relaxed);
    N_RELEASED_UNUSED.fetch_add(u64::from(unused), Ordering::Relaxed);
}

/// Box 2 no longer owns `(layer, e)`: the T2 partition moved it to box 1
/// (and box 2 need not keep it, nor still serve it while it moves:
/// `hot_set::box2_stale`).
fn box2_lost(layer: u32, e: u32) -> bool {
    super::expert_pager::t2_partition() && super::expert_pager::hot_set::box2_stale(layer as i32, e)
}

fn keep_pred(layer: u32, e: u32) -> bool {
    super::expert_pager::hot_set::keep(layer as i32, e)
}

/// Release pins down to `budget - band`, clearing them from the mirror at
/// once. Not counted in the per-step `N_RELEASED` (the phase records carry
/// it); `TOT_RELEASED` counts every release, and `N_RELEASED_UNUSED` (the
/// next `hub_step`) counts these too.
fn band_release(g: &mut PinLedger, band: u32) -> usize {
    let words = g.release_for_prefill_keep(band, PIN_PREFILL_RELEASE_MAX, box2_lost, keep_pred, crate::knobs::B1_HOT_KEEP_PREFILL.on());
    for &w in &words {
        let (l, e) = ((w >> 16) as usize, (w & 0xFFFF) as usize);
        BITS[l][e / 64].fetch_and(!(1u64 << (e % 64)), Ordering::Relaxed);
    }
    let unused = g.take_released_unused();
    TOT_RELEASED.fetch_add(words.len() as u64, Ordering::Relaxed);
    N_RELEASED_UNUSED.fetch_add(u64::from(unused), Ordering::Relaxed);
    words.len()
}

/// Band releases by `pin_prefill_tick` since the last `take_band_reopened`.
static N_BAND_REOPENED: AtomicU64 = AtomicU64::new(0);

/// The multistream scheduler enters a PREFILL phase: open the prefill band
/// (`pin_prefill_band`) by releasing the coldest pins; the words ride on the
/// prefill's first requests. Restore words still waiting from the last decode
/// phase go back on the ledger's list (they are restored at the next one).
/// Returns the number released. No-op unless pinning is active.
pub fn pin_enter_prefill() -> usize {
    let band = pin_prefill_band();
    if !pin_active() || band == 0 {
        return 0;
    }
    let left = super::remote_experts::take_restore_words(usize::MAX);
    let mut g = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
    g.prefill_released.extend(left);
    band_release(&mut g, band)
}

/// Every prefill tick (chunk): reopen the band. Box 2 pins what a request of
/// <= 16 rows picks, prefill chunks included (a prompt's tail, a short
/// suffix), and nothing else releases during a prefill phase; those pins have
/// no decode credit, so they are the first to go. Returns the number released.
pub fn pin_prefill_tick() -> usize {
    let band = pin_prefill_band();
    if !pin_active() || band == 0 {
        return 0;
    }
    let mut g = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
    let n = band_release(&mut g, band);
    N_BAND_REOPENED.fetch_add(n as u64, Ordering::Relaxed);
    n
}

/// Band releases made by `pin_prefill_tick` since the last call.
pub fn take_band_reopened() -> usize {
    N_BAND_REOPENED.swap(0, Ordering::Relaxed) as usize
}

/// The multistream scheduler enters a DECODE phase: queue the restore of what
/// the band released (`pin_restore`), less what box 2 no longer owns, on the
/// low-priority restore queue (`remote_experts::push_restore_words`). Returns
/// the number queued.
pub fn pin_enter_decode() -> usize {
    let words = LEDGER.lock().map(|mut g| g.take_restore_keep(box2_lost, keep_pred)).unwrap_or_default();
    if words.is_empty() || !pin_active() || !pin_restore() {
        return 0;
    }
    let n = super::remote_experts::push_restore_words(&words);
    if n < words.len() {
        tracing::warn!(queued = n, dropped = words.len() - n, "b2 pin: restore queue full, the coldest restores dropped");
    }
    n
}

/// A lane-layer that sends box 2 nothing (every pick box 1's after the cache
/// prior) still WANTED what the prior displaced from box 2: count it (no send).
/// `rows` / `decode`: as `pin_note_submit`'s decode-shaped rule.
pub fn pin_note_idle(layer: u32, wants: &[i32], rows: usize, decode: bool) {
    if wants.is_empty() || !decode || rows as u32 > PIN_DECODE_MAX_ROWS || pin_request_flag() == 0 {
        return;
    }
    if let Ok(mut g) = LEDGER.lock() {
        let none = vec![super::remote_experts::NO_PICK; wants.len()];
        g.note_decode_picks(layer, &none, Some(wants));
    }
}

/// Release words queued and not yet taken by a request.
pub fn releases_queued() -> usize {
    LEDGER.lock().unwrap_or_else(|p| p.into_inner()).queued()
}

/// The end-to-end check on a pin-mode reply: sent picks the mirror held at
/// submit (`held`) that box 2 had to page or wait for anyway (`paged`).
/// Must be 0. Counted; ERROR-logged (the first 20, then at most every 10 s);
/// a panic under `V41_B2_ASSERT_NO_SURPRISE=1`. Returns the count.
pub fn check_surprises(layer: u32, seq: u32, held: &[u32; RESID_WORDS], paged: &[u32; RESID_WORDS]) -> u32 {
    let n = surprise_count(held, paged);
    if n == 0 {
        return 0;
    }
    N_SURPRISES.fetch_add(u64::from(n), Ordering::Relaxed);
    let tot = TOT_SURPRISES.fetch_add(u64::from(n), Ordering::Relaxed) + u64::from(n);
    let ids: Vec<usize> = (0..NE).filter(|&e| (held[e / 32] & paged[e / 32]) >> (e % 32) & 1 == 1).collect();
    static LAST_LOG: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let log = tot <= 20
        || LAST_LOG.lock().map(|g| g.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(10))).unwrap_or(false);
    if log {
        if let Ok(mut g) = LAST_LOG.lock() {
            *g = Some(std::time::Instant::now());
        }
        tracing::error!(
            layer, seq, n, total = tot, experts = ?ids,
            "b2 pin SURPRISE: box 2 paged experts the hub mirror held (the pin invariant is broken)"
        );
    }
    if assert_no_surprise() {
        panic!("b2 pin SURPRISE (V41_B2_ASSERT_NO_SURPRISE): L{layer} seq {seq}: held experts {ids:?} were paged by box 2");
    }
    n
}

/// `(surprises, held picks sent, release words queued by decode steps (the
/// prefill band's are in the `hub_phase` records), box 2's pinned count
/// net of releases in flight, its budget, releases of background-admitted
/// experts no request sent to box 2 after the admission was queued)` since the
/// last call; `None` unless pinning is on. The last approximates box-2 reads
/// paid for nothing (an admission box 2 dropped counts too, if it was ever
/// pinned); `sub_admits_queued` is only a rough denominator (it counts each
/// lane's duplicates, and admissions while pinning was not yet active).
pub fn take_pin_stats() -> Option<[f64; 6]> {
    if !pin_wanted() {
        return None;
    }
    let (est, budget) = LEDGER
        .lock()
        .ok()
        .and_then(|g| g.est_pinned())
        .map_or((f64::NAN, f64::NAN), |(p, b)| (f64::from(p), f64::from(b)));
    Some([
        N_SURPRISES.swap(0, Ordering::Relaxed) as f64,
        N_HELD_PICKS.swap(0, Ordering::Relaxed) as f64,
        N_RELEASED.swap(0, Ordering::Relaxed) as f64,
        est,
        budget,
        N_RELEASED_UNUSED.swap(0, Ordering::Relaxed) as f64,
    ])
}

/// Cumulative `(surprises, held picks sent, release words queued)` (tests).
pub fn pin_totals() -> (u64, u64, u64) {
    (
        TOT_SURPRISES.load(Ordering::Relaxed),
        TOT_HELD_PICKS.load(Ordering::Relaxed),
        TOT_RELEASED.load(Ordering::Relaxed),
    )
}

/// Is `(layer, e)` HELD by the mirror (pin mode: pinned on box 2)?
pub fn held(layer: u32, e: u32) -> bool {
    let l = layer as usize;
    l < LAYERS && e < N_EXPERT && (BITS[l][(e / 64) as usize].load(Ordering::Relaxed) >> (e % 64)) & 1 == 1
}

// ---- per-step counters (drained by the multistream profile) ----

static N_PREDICTED: AtomicU64 = AtomicU64::new(0);
static N_AVOIDED: AtomicU64 = AtomicU64::new(0);
static N_SLOTS: AtomicU64 = AtomicU64::new(0);
static N_BLOCKED: AtomicU64 = AtomicU64::new(0);
static N_FAILED: AtomicU64 = AtomicU64::new(0);
static N_ADMITS: AtomicU64 = AtomicU64::new(0);
static N_INCOMING: AtomicU64 = AtomicU64::new(0);

/// `V41_SUB_ADMIT_GATE=1` (default off): TinyLFU-style admission for the
/// background admissions of displaced box-2 wants (`V41_SUB_ADMIT`), in pin
/// mode. Admit only an expert whose decayed want count, this want included,
/// beats the ledger's watermark (`PinLedger::admission_passes`). Otherwise it
/// would be pinned and then released as the coldest before any use: measured
/// 2026-09-30, 73% of pin-mode step releases were such unused admissions,
/// each a box-2 read. Gated wants stay swapped, and are admitted once their
/// count grows. With room (no release pressure) the watermark is 0 and
/// everything is admitted.
pub fn admit_gate_on() -> bool {
    static G: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| matches!(std::env::var("V41_SUB_ADMIT_GATE").as_deref(), Ok("1") | Ok("on")));
    *G
}

static N_ADMIT_GATED: AtomicU64 = AtomicU64::new(0);

/// Admit a displaced box-2 want of `(layer, e)` at rank weight `weight`
/// (`N_EXPERT_USED - rank`)? True unless the gate is on, pinning is active,
/// and it would not outlast the last release. Counts refusals. `est_w` = the
/// displaced pick's routing weight (`V41_SUB_ADMIT_WEIGHT`).
pub fn admit_passes(layer: u32, e: u32, weight: u32, est_w: f32) -> bool {
    if !admit_gate_on() || !pin_active() {
        return true;
    }
    let d = LEDGER.lock().unwrap_or_else(|p| p.into_inner()).admission_decide(
        layer,
        e,
        weight,
        est_w,
        crate::knobs::SUB_ADMIT_FRAC.f64(),
        crate::knobs::SUB_ADMIT_WEIGHT.f64(),
        crate::knobs::SUB_ADMIT_SECOND.get() as u32,
    );
    match d {
        Admission::Count => true,
        Admission::Weight => {
            N_ADMIT_WEIGHT.fetch_add(1, Ordering::Relaxed);
            true
        }
        Admission::Second => {
            N_ADMIT_SECOND.fetch_add(1, Ordering::Relaxed);
            true
        }
        Admission::Refused { first, repeat } => {
            N_ADMIT_GATED.fetch_add(1, Ordering::Relaxed);
            N_GATED_DISTINCT.fetch_add(first as u64, Ordering::Relaxed);
            N_GATED_REPEAT.fetch_add(repeat as u64, Ordering::Relaxed);
            false
        }
    }
}

static N_ADMIT_WEIGHT: AtomicU64 = AtomicU64::new(0);
static N_ADMIT_SECOND: AtomicU64 = AtomicU64::new(0);
static N_GATED_DISTINCT: AtomicU64 = AtomicU64::new(0);
static N_GATED_REPEAT: AtomicU64 = AtomicU64::new(0);

/// Since the last call: `(distinct experts refused per step, summed; of those,
/// refused in an earlier step within the window too; admissions below the bar
/// by weight; by second chance)`, and the watermark now.
pub fn take_admit_gate_stats() -> (u64, u64, u64, u64, u32) {
    let bar = if admit_gate_on() && pin_active() { LEDGER.lock().unwrap_or_else(|p| p.into_inner()).watermark() } else { 0 };
    (
        N_GATED_DISTINCT.swap(0, Ordering::Relaxed),
        N_GATED_REPEAT.swap(0, Ordering::Relaxed),
        N_ADMIT_WEIGHT.swap(0, Ordering::Relaxed),
        N_ADMIT_SECOND.swap(0, Ordering::Relaxed),
        bar,
    )
}

/// Admission CANDIDATES the gate refused since the last call: one per (row,
/// displaced pick), so an expert displaced in several rows or both lanes counts
/// more than once (unlike `sub_admits_queued`, roughly distinct per lane-layer).
pub fn take_admit_gated() -> u64 {
    N_ADMIT_GATED.swap(0, Ordering::Relaxed)
}

/// The router's picks `router` (`[b, nu]`) with every expert box 2 does not
/// own replaced by `NO_PICK`, positions kept (the ledger's rank weights come
/// from them): the pin ledger's `wants`. Box 1's own experts must not earn
/// box-2 pin credit.
pub fn wants_for_box2(router: &[i32], is_box2: impl Fn(u32) -> bool) -> Vec<i32> {
    router
        .iter()
        .map(|&e| if (0..N_EXPERT as i32).contains(&e) && is_box2(e as u32) { e } else { super::remote_experts::NO_PICK })
        .collect()
}

// ---------------------------------------------------------------------------
// DEFERRED, ON-PATH ONLY (`V41_SUB_DEFER_ACCEPTED`, live, default off;
// 2026-10-04). A speculative block routes every verify row before its accept
// is known, and the rejected tail -- 24% of verified rows, MEASURED 10-04 --
// fed three things as if its tokens had happened: box-2 admissions of its
// displaced picks (40% of pin releases were admissions nothing used, 3.3 per
// step), the pin ledger's want counts, and box 1's hot-set counts. With the
// knob on, a speculative step RECORDS those per row position (`defer_*`) and
// the scheduler flushes only the positions it kept (`defer_flush`), wants and
// hot picks first, then the admissions (whose gate reads the counts). A plain
// step is unchanged. Admissions are only consumed at a layer's NEXT `ensure`
// (the next step), so holding them to the step's end costs no lead.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Deferred {
    /// `(row position, layer, expert, rank weight, routing weight)`: a displaced box-2 want.
    admits: Vec<(i32, u32, u32, u32, f32)>,
    /// `(row position, layer, expert)`: a router pick for box 1's hot set.
    hot: Vec<(i32, u32, u32)>,
    /// `(row position, layer, the row's sent picks, the router's own)`, `[nu]`.
    wants: Vec<(i32, u32, Vec<i32>, Option<Vec<i32>>)>,
}

static DEFER_ON: AtomicBool = AtomicBool::new(false);
static DEFER: std::sync::Mutex<Deferred> = std::sync::Mutex::new(Deferred { admits: Vec::new(), hot: Vec::new(), wants: Vec::new() });
static DEFER_KEPT: AtomicU64 = AtomicU64::new(0);
static DEFER_DROPPED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The positions of the rows of the lane-layer being routed
    /// (`pre_moe_route`), for `pin_note_submit`'s deferred wants (same thread).
    static ROW_POS: std::cell::RefCell<Vec<i32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `V41_SUB_DEFER_ACCEPTED` (live, default off): see the block above.
pub fn defer_accepted() -> bool {
    crate::knobs::SUB_DEFER_ACCEPTED.on()
}

/// Start of every decode step: `on` = this step is a speculative block that
/// defers (the caller checks `defer_accepted`). Drops whatever an earlier step
/// recorded and never flushed (an error between its forward and its accept).
pub fn defer_step(on: bool) {
    let mut d = DEFER.lock().unwrap_or_else(|p| p.into_inner());
    d.admits.clear();
    d.hot.clear();
    d.wants.clear();
    DEFER_ON.store(on, Ordering::Relaxed);
}

/// This step records instead of applying.
#[inline]
pub fn defer_on() -> bool {
    DEFER_ON.load(Ordering::Relaxed)
}

pub fn defer_admit(pos: i32, layer: u32, e: u32, rank_w: u32, est_w: f32) {
    DEFER.lock().unwrap_or_else(|p| p.into_inner()).admits.push((pos, layer, e, rank_w, est_w));
}

pub fn defer_hot(pos: i32, layer: u32, e: u32) {
    DEFER.lock().unwrap_or_else(|p| p.into_inner()).hot.push((pos, layer, e));
}

/// `pre_moe_route`: the lane's row positions for this lane-layer (`&[]` to clear).
pub fn set_row_positions(pos: &[i32]) {
    ROW_POS.with(|r| {
        let mut r = r.borrow_mut();
        r.clear();
        r.extend_from_slice(pos);
    });
}

/// `pin_note_submit`'s decode wants under deferral: recorded per row (by the
/// lane's row positions) when deferring and the shape matches; false = apply
/// them now as before.
fn defer_wants(layer: u32, sent: &[i32], wants: Option<&[i32]>) -> bool {
    let nu = crate::config::N_EXPERT_USED;
    if !defer_on() || sent.len() % nu != 0 {
        return false;
    }
    ROW_POS.with(|r| {
        let pos = r.borrow();
        let rows = sent.len() / nu;
        if pos.len() != rows || wants.is_some_and(|w| w.len() != sent.len()) {
            return false;
        }
        let mut d = DEFER.lock().unwrap_or_else(|p| p.into_inner());
        for (i, &p) in pos.iter().enumerate() {
            d.wants.push((p, layer, sent[i * nu..(i + 1) * nu].to_vec(), wants.map(|w| w[i * nu..(i + 1) * nu].to_vec())));
        }
        true
    })
}

/// Split the recorded entries by whether their row position is in `[lo, hi)`.
fn defer_take(lo: i32, hi: i32) -> (Deferred, u64) {
    let mut d = DEFER.lock().unwrap_or_else(|p| p.into_inner());
    DEFER_ON.store(false, Ordering::Relaxed);
    let taken = std::mem::take(&mut *d);
    drop(d);
    let on = |p: i32| p >= lo && p < hi;
    let n_all = (taken.admits.len() + taken.hot.len() + taken.wants.len()) as u64;
    let kept = Deferred {
        admits: taken.admits.into_iter().filter(|x| on(x.0)).collect(),
        hot: taken.hot.into_iter().filter(|x| on(x.0)).collect(),
        wants: taken.wants.into_iter().filter(|x| on(x.0)).collect(),
    };
    let n_kept = (kept.admits.len() + kept.hot.len() + kept.wants.len()) as u64;
    (kept, n_all - n_kept)
}

/// After a speculative block's accept: apply what the rows at positions
/// `[lo, hi)` (the rows the stream KEPT) recorded, drop the rest. Wants and
/// hot picks first, then the admissions through the gate, deduplicated.
pub fn defer_flush(lo: i32, hi: i32) {
    let (kept, dropped) = defer_take(lo, hi);
    DEFER_DROPPED.fetch_add(dropped, Ordering::Relaxed);
    DEFER_KEPT.fetch_add((kept.admits.len() + kept.hot.len() + kept.wants.len()) as u64, Ordering::Relaxed);
    if !kept.wants.is_empty() {
        let mut g = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
        for (_, layer, sent, wants) in &kept.wants {
            g.note_decode_picks(*layer, sent, wants.as_deref());
        }
    }
    for &(_, layer, e) in &kept.hot {
        super::expert_pager::hot_set::note_pick(layer as usize, e);
    }
    let mut words: Vec<u32> = Vec::new();
    for &(_, layer, e, rank_w, est_w) in &kept.admits {
        let w = (layer << 16) | e;
        if !words.contains(&w) && resident(layer as i32, e) == Some(false) && admit_passes(layer, e, rank_w, est_w) {
            words.push(w);
        }
    }
    if !words.is_empty() && super::remote_experts::push_prefetch_words(&words) {
        note_incoming(&words);
        note_admits(&words);
    }
}

/// `(kept, dropped)` deferred entries since the last call (profile).
pub fn take_defer_stats() -> (u64, u64) {
    (DEFER_KEPT.swap(0, Ordering::Relaxed), DEFER_DROPPED.swap(0, Ordering::Relaxed))
}

/// Background admissions queued (`V41_SUB_ADMIT`, words `layer << 16 | e`),
/// for the profile and, in pin mode, the ledger's admitted-unused marks.
pub fn note_admits(words: &[u32]) {
    N_ADMITS.fetch_add(words.len() as u64, Ordering::Relaxed);
    if pin_active() && !words.is_empty() {
        let mut g = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
        for &w in words {
            g.note_admitted(w >> 16, w & 0xFFFF);
        }
    }
}

/// Count one lane-layer's distinct box-2 picks (`is_box2`) that box 2's last
/// reply calls missing (and no counted PENDING covers) but a queued admission
/// does (INCOMING). Each would otherwise be a predicted miss, but not every
/// one would have been swapped (protected ranks, no held alternative within
/// reach), so this is an UPPER BOUND on the swaps the overlay prevented. Pass
/// the ROUTER's picks.
pub fn note_incoming_covered(layer: i32, picks: &[i32], is_box2: impl Fn(u32) -> bool) {
    if incoming_steps() == 0 {
        return;
    }
    let mut seen: Vec<i32> = Vec::new();
    for &e in picks {
        if !(0..N_EXPERT as i32).contains(&e) || seen.contains(&e) {
            continue;
        }
        seen.push(e);
        if let Some(r) = lookup(layer, e as u32) {
            if is_box2(e as u32) && !r.held && !(r.pending && pending_on()) && r.incoming {
                N_INCOMING.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// `(predicted box-2 misses, reads avoided, picks substituted, misses left
/// alone, planner failures, background admissions queued, picks covered by
/// INCOMING)` since the last call. Failures should be 0 (see
/// `SubOutcome::failed`). The first, second, fourth and last count distinct
/// experts per lane-layer; box 2 counts a miss once per (possibly merged)
/// pass, so compare with `box2.misses_x1e6` as an upper bound. In dry-run mode
/// "avoided" and "substituted" are what WOULD have happened.
pub fn take_sub_stats() -> (u64, u64, u64, u64, u64, u64, u64) {
    (
        N_PREDICTED.swap(0, Ordering::Relaxed),
        N_AVOIDED.swap(0, Ordering::Relaxed),
        N_SLOTS.swap(0, Ordering::Relaxed),
        N_BLOCKED.swap(0, Ordering::Relaxed),
        N_FAILED.swap(0, Ordering::Relaxed),
        N_ADMITS.swap(0, Ordering::Relaxed),
        N_INCOMING.swap(0, Ordering::Relaxed),
    )
}

pub fn record(o: &SubOutcome) {
    N_PREDICTED.fetch_add(o.predicted as u64, Ordering::Relaxed);
    N_AVOIDED.fetch_add(o.avoided as u64, Ordering::Relaxed);
    N_SLOTS.fetch_add(o.slots as u64, Ordering::Relaxed);
    N_BLOCKED.fetch_add(o.blocked as u64, Ordering::Relaxed);
    N_FAILED.fetch_add(o.failed as u64, Ordering::Relaxed);
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SubOutcome {
    /// Distinct experts predicted to miss on box 2.
    pub predicted: u32,
    /// ... of which substituted in every row that picked them (read avoided).
    pub avoided: u32,
    /// Pick slots rewritten.
    pub slots: u32,
    /// ... predicted misses left alone: some row picked them above `min_rank`,
    /// or had no alternative that is held and within the weight cap.
    pub blocked: u32,
    /// Slots the APPLY pass could not swap although the plan said it could.
    /// Must be 0: the apply pass repeats the fixpoint's last plan exactly. If
    /// it ever is not, the row is still consistent (unswapped, sums to the
    /// scale), but another row may have swapped the same expert for nothing.
    pub failed: u32,
}

/// Which picks may be swapped, and for what.
#[derive(Debug, Clone, Copy)]
pub struct SubRules {
    /// 1-based: picks at a rank < this (heavier) are never swapped.
    pub min_rank: usize,
    /// Cap on both the missing pick's weight and the substitute's
    /// renormalized weight.
    pub max_w: Option<f32>,
    /// The weights' sum (1.5).
    pub scale: f32,
}

impl SubRules {
    pub fn from_env(scale: f32) -> Self {
        Self { min_rank: min_rank(), max_w: max_w(), scale }
    }
}

/// Plan (and apply) substitutions over a batch of rows.
///
/// * `sel` / `ew`: `[b, nu]` picks in rank order and their weights, rewritten
///   in place.
/// * `alts` / `alt_w`: `[b, na]` alternatives in rank order, with weights on
///   `ew`'s ORIGINAL scale (router `alt_w`: prob / top-`nu` prob sum x scale).
/// * `predicted_miss(e)`: will this pick make box 2 read from disk?
/// * `acceptable(a)`: is alternative `a` served without a read (resident on
///   whichever box computes it)?
///
/// A missing expert is substituted only if EVERY row that picked it can be;
/// otherwise box 2 reads it anyway and substituting the other rows would cost
/// quality for no time. That is found by planning every row, blocking each
/// expert some row cannot swap, and re-planning until nothing new is blocked
/// (a blocked expert frees the alternatives it had taken). Each swap
/// renormalizes its row exactly: with the row's weights on the current sum's
/// scale, swapping slot k for an alternative whose current-scale weight is
/// `wa` divides every weight by `c = 1 - ew[k]/scale + wa/scale` and gives the
/// substitute `wa / c`.
#[allow(clippy::too_many_arguments)]
pub fn substitute(
    sel: &mut [i32],
    ew: &mut [f32],
    alts: &[i32],
    alt_w: &[f32],
    nu: usize,
    na: usize,
    rules: SubRules,
    predicted_miss: impl Fn(i32) -> bool,
    acceptable: impl Fn(i32) -> bool,
) -> SubOutcome {
    let mut out = SubOutcome::default();
    let na = na.min(MAX_ALT);
    if nu == 0 || na == 0 || sel.is_empty() {
        return out;
    }
    let b = sel.len() / nu;
    debug_assert_eq!(ew.len(), sel.len());
    debug_assert!(alts.len() >= b * na && alt_w.len() >= b * na);

    // Distinct predicted misses.
    let mut missing: Vec<i32> = Vec::new();
    for &e in sel.iter() {
        if e >= 0 && !missing.contains(&e) && predicted_miss(e) {
            missing.push(e);
        }
    }
    out.predicted = missing.len() as u32;
    if missing.is_empty() {
        return out;
    }

    // Plan one row in place (on `row`/`w`), skipping blocked experts; returns
    // the swaps made and marks in `failed` every missing expert this row could
    // not swap.
    let plan_row = |row: &mut [i32], w: &mut [f32], r: usize, blocked: &[bool], failed: &mut [bool]| -> u32 {
        let mut taken = [false; MAX_ALT];
        let mut c_cum = 1.0f32; // this row's current sum / the router's original
        let mut swaps = 0u32;
        for k in 0..nu {
            let Some(mi) = missing.iter().position(|&m| m == row[k]) else { continue };
            if blocked[mi] {
                continue;
            }
            if k + 1 < rules.min_rank {
                failed[mi] = true;
                continue;
            }
            let pick = (0..na).find_map(|j| {
                let a = alts[r * na + j];
                if a < 0 || taken[j] || row.contains(&a) || !acceptable(a) {
                    return None;
                }
                let wa = alt_w[r * na + j] / c_cum;
                let c = (1.0 - w[k] / rules.scale + wa / rules.scale).max(1e-6);
                if let Some(cap) = rules.max_w {
                    if w[k] > cap || wa / c > cap {
                        return None;
                    }
                }
                Some((j, wa, c))
            });
            match pick {
                Some((j, wa, c)) => {
                    taken[j] = true;
                    for x in w.iter_mut() {
                        *x /= c;
                    }
                    w[k] = wa / c;
                    row[k] = alts[r * na + j];
                    c_cum *= c;
                    swaps += 1;
                }
                None => failed[mi] = true,
            }
        }
        swaps
    };

    // Block up front what fails regardless of competition for alternatives: a
    // row that picked the expert above `min_rank`, or a row with no held
    // alternative at all. Otherwise such an expert could take a row's only
    // alternative in the first round, fail another expert on contention, and be
    // blocked itself too late to free it (the blocked set only grows).
    let mut blocked = vec![false; missing.len()];
    for r in 0..b {
        let row = &sel[r * nu..(r + 1) * nu];
        for (k, &e) in row.iter().enumerate() {
            let Some(mi) = missing.iter().position(|&m| m == e) else { continue };
            let any_alt = (0..na).any(|j| {
                let a = alts[r * na + j];
                a >= 0 && !row.contains(&a) && acceptable(a)
            });
            if k + 1 < rules.min_rank || !any_alt {
                blocked[mi] = true;
            }
        }
    }
    // Fixpoint over what remains (contention, the weight cap), on scratch
    // copies.
    loop {
        let mut failed = vec![false; missing.len()];
        for r in 0..b {
            let mut row = sel[r * nu..(r + 1) * nu].to_vec();
            let mut w = ew[r * nu..(r + 1) * nu].to_vec();
            plan_row(&mut row, &mut w, r, &blocked, &mut failed);
        }
        let mut grew = false;
        for (bl, f) in blocked.iter_mut().zip(&failed) {
            if *f && !*bl {
                *bl = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    // Apply: the same deterministic plan, now with nothing left to fail.
    let mut failed = vec![false; missing.len()];
    for r in 0..b {
        let (row, w) = (&mut sel[r * nu..(r + 1) * nu], &mut ew[r * nu..(r + 1) * nu]);
        out.slots += plan_row(row, w, r, &blocked, &mut failed);
    }
    out.failed = failed.iter().filter(|&&f| f).count() as u32;
    debug_assert_eq!(out.failed, 0, "the fixpoint left a failing swap");
    out.blocked = blocked.iter().filter(|&&x| x).count() as u32;
    out.avoided = out.predicted - out.blocked;
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// `STATICS` (below) for a test in another module (lookahead's wire gating).
    pub(crate) fn statics_guard() -> std::sync::MutexGuard<'static, ()> {
        STATICS.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The SOFT-HELD map: a reply replaces its layer's row (the previous map
    /// expires), `lookup().soft` reports it, and it is residency for
    /// `resident()` / `nonres_for_miss` only under `V41_B2_SOFT_PRIOR`, for
    /// `nonres_for_hint` only under `V41_B2_SOFT_HINT`; `on_connect` forgets it.
    #[test]
    fn soft_map_replaces_the_row_and_consumers_are_knobbed() {
        let _statics = statics_guard();
        use crate::knobs::{B2_SOFT_HINT, B2_SOFT_PRIOR};
        // Layers 36-37 are this test's alone (the statics are process-wide and
        // the pin tests run beside this one: never `on_connect` here).
        const L: u32 = 36;
        assert!(B2_SOFT_PRIOR.set("0") && B2_SOFT_HINT.set("0"));
        let mut words = [0u32; RESID_WORDS];
        words[0] = 1 << 5;
        words[1] = 1 << 8; // expert 40
        words[11] = 1 << 31; // expert 383
        update_soft(L, &words);
        assert!(soft(L as i32, 5) && soft(L as i32, 40) && soft(L as i32, 383) && !soft(L as i32, 6) && !soft(L as i32 + 1, 5));
        assert!(!soft(99, 5) && !soft(L as i32, 9999));
        update(L, &[0; RESID_WORDS]);
        let r = lookup(L as i32, 5).unwrap();
        assert!(r.soft && !r.held && !r.pending && !r.incoming);
        // Consumers off: soft is not residency for anyone.
        assert_eq!(resident(L as i32, 5), Some(false));
        assert!(nonres_for_miss(&r) && nonres_for_hint(&r));
        // The prior knob: resident for the prior / miss count, not for the filter.
        assert!(B2_SOFT_PRIOR.set("1"));
        assert_eq!(resident(L as i32, 5), Some(true));
        assert!(!nonres_for_miss(&r) && nonres_for_hint(&r));
        assert!(B2_SOFT_PRIOR.set("0"));
        // The hint knob: the filter only.
        assert!(B2_SOFT_HINT.set("1"));
        assert_eq!(resident(L as i32, 5), Some(false));
        assert!(nonres_for_miss(&r) && !nonres_for_hint(&r));
        assert!(B2_SOFT_HINT.set("0"));
        // The next reply replaces the row (the previous map expires).
        update_soft(L, &[0; RESID_WORDS]);
        assert!(!soft(L as i32, 5) && !lookup(L as i32, 5).unwrap().soft);
        // Staleness across a prefill phase: the switch (`clear_soft`) and every
        // chunk (`expire_incoming`) forget EVERY layer's row.
        update_soft(L, &words);
        update_soft(L + 1, &words);
        clear_soft();
        assert!(!soft(L as i32, 5) && !soft(L as i32 + 1, 383));
        update_soft(L, &words);
        expire_incoming();
        assert!(!soft(L as i32, 5) && !lookup(L as i32, 5).unwrap().soft);
        assert!(B2_SOFT_PRIOR.set("1"));
        assert_eq!(resident(L as i32, 5), Some(false), "an evicted-by-prefill expert is not resident after the switch");
        assert!(B2_SOFT_PRIOR.set("0"));
    }

    /// The NURSERY bits (design 3.2): a block replaces its reply layer's row
    /// and adds other layers' entries; they are dedup state, never `held`;
    /// the capability flips once per transition and `on_connect` forgets it.
    #[test]
    fn nursery_bits_replace_the_reply_layers_row() {
        let _statics = statics_guard();
        // Layers 38-39 are this test's alone (never `on_connect` here: the
        // statics are process-wide and the pin tests run beside this one).
        let (a, b) = (38u32, 39u32);
        let w = |l: u32, e: u32| (l << 16) | e;
        update_nursery(a, &[w(a, 1), w(a, 70), w(b, 3)]);
        assert!(nursery(a as i32, 1) && nursery(a as i32, 70) && nursery(b as i32, 3) && !nursery(a as i32, 2));
        update(a, &[0; RESID_WORDS]);
        let r = lookup(a as i32, 1).unwrap();
        assert!(r.nursery && !r.held && !r.pending && !r.incoming);
        assert_eq!(resident(a as i32, 1), Some(false), "a nursery entry is NOT resident for the prior (I2)");
        // The next reply for layer a lists only 70: 1 left the nursery (promoted or recycled).
        update_nursery(a, &[w(a, 70), w(b, 3)]);
        assert!(!nursery(a as i32, 1) && nursery(a as i32, 70) && nursery(b as i32, 3));
        // Layer b's own reply replaces ITS row; layer a's is untouched.
        update_nursery(b, &[]);
        assert!(!nursery(b as i32, 3) && nursery(a as i32, 70));
        update_nursery(b, &[w(40, 1), w(b, 400), w(b, 2)]);
        assert!(nursery(b as i32, 2) && !nursery(b as i32, 3), "out-of-range words are skipped");
        // Capability: unknown -> yes -> no -> yes (this static is the test's own).
        reset_nursery_support();
        assert!(!nursery_supported());
        nursery_reply_seen(true);
        assert!(nursery_supported());
        nursery_reply_seen(false);
        assert!(!nursery_supported());
        nursery_reply_seen(true);
        assert!(nursery_supported());
        reset_nursery_support();
        update_nursery(a, &[]);
        update_nursery(b, &[]);
        assert!(!nursery(a as i32, 70));
    }

    /// The mirror's rows, marks, the pin ledger, the NURSERY / SOFT rows and
    /// the nursery capability are process-wide statics (`on_connect` wipes
    /// them all): tests that touch them run one at a time. NOT re-entrant.
    pub(crate) static STATICS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const S: f32 = 1.5;
    const R6: SubRules = SubRules { min_rank: 6, max_w: None, scale: S };

    /// Weights like the router's: probs / sum * scale.
    fn weights(p: &[f32]) -> Vec<f32> {
        let s: f32 = p.iter().sum();
        p.iter().map(|x| x / s * S).collect()
    }

    #[test]
    fn swaps_the_6th_and_renormalizes_exactly() {
        let probs = [0.9f32, 0.8, 0.7, 0.6, 0.5, 0.4];
        let sum: f32 = probs.iter().sum();
        let mut sel = vec![10, 11, 12, 13, 14, 15];
        let mut ew = weights(&probs);
        // Alternative 20 has prob 0.39; alt_w is on the ORIGINAL sum's scale.
        let alts = vec![20, 21];
        let alt_w = vec![0.39 / sum * S, 0.38 / sum * S];
        let o = substitute(&mut sel, &mut ew, &alts, &alt_w, 6, 2, R6, |e| e == 15, |_| true);
        assert_eq!(o, SubOutcome { predicted: 1, avoided: 1, slots: 1, blocked: 0, failed: 0 });
        assert_eq!(sel, vec![10, 11, 12, 13, 14, 20]);
        let want = weights(&[0.9, 0.8, 0.7, 0.6, 0.5, 0.39]);
        for (g, w) in ew.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "{ew:?} vs {want:?}");
        }
    }

    #[test]
    fn two_swaps_in_one_row_stay_exact() {
        let probs = [0.9f32, 0.8, 0.7, 0.6, 0.5, 0.4];
        let sum: f32 = probs.iter().sum();
        let mut sel = vec![10, 11, 12, 13, 14, 15];
        let mut ew = weights(&probs);
        let alts = vec![20, 21, 22];
        let alt_w: Vec<f32> = [0.39f32, 0.30, 0.2].iter().map(|p| p / sum * S).collect();
        let r5 = SubRules { min_rank: 5, ..R6 };
        let o = substitute(&mut sel, &mut ew, &alts, &alt_w, 6, 3, r5, |e| e == 14 || e == 15, |_| true);
        assert_eq!(o.slots, 2);
        assert_eq!(sel, vec![10, 11, 12, 13, 20, 21]);
        let want = weights(&[0.9, 0.8, 0.7, 0.6, 0.39, 0.30]);
        for (g, w) in ew.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "{ew:?} vs {want:?}");
        }
    }

    #[test]
    fn min_rank_protects_heavier_picks_everywhere() {
        // Expert 15 is rank 6 in row 0 but rank 1 in row 1: row 1 must read
        // it, so row 0 keeps it too.
        let mut sel = vec![10, 11, 12, 13, 14, 15, 15, 1, 2, 3, 4, 5];
        let mut ew = vec![0.25; 12];
        let alts = vec![20, 21, 22, 23];
        let alt_w = vec![0.1; 4];
        let before = (sel.clone(), ew.clone());
        let o = substitute(&mut sel, &mut ew, &alts, &alt_w, 6, 2, R6, |e| e == 15, |_| true);
        assert_eq!(o, SubOutcome { predicted: 1, avoided: 0, slots: 0, blocked: 1, failed: 0 });
        assert_eq!((sel, ew), before);
    }

    #[test]
    fn all_rows_or_none() {
        // Both rows pick 15 at rank 6; row 1 has no acceptable alternative.
        let mut sel = vec![10, 11, 12, 13, 14, 15, 1, 2, 3, 4, 5, 15];
        let mut ew = vec![0.25; 12];
        let alts = vec![20, 21, 30, 31];
        let alt_w = vec![0.1; 4];
        let before = sel.clone();
        let o = substitute(&mut sel, &mut ew, &alts, &alt_w, 6, 2, R6, |e| e == 15, |a| a < 30);
        assert_eq!(o.blocked, 1);
        assert_eq!(o.slots, 0);
        assert_eq!(sel, before);
    }

    #[test]
    fn a_blocked_expert_frees_its_alternative() {
        // Row 0 misses Y=14 (rank 5) and X=15 (rank 6) with ONE usable
        // alternative. Row 1 picks Y at rank 1, so Y is blocked; X must then get
        // the alternative Y would have taken.
        let mut sel = vec![10, 11, 12, 13, 14, 15, 14, 1, 2, 3, 4, 5];
        let mut ew = vec![0.25; 12];
        let alts = vec![20, 21, 30, 31];
        let alt_w = vec![0.1; 4];
        let r5 = SubRules { min_rank: 5, ..R6 };
        let o = substitute(&mut sel, &mut ew, &alts, &alt_w, 6, 2, r5, |e| e == 14 || e == 15, |a| a == 20);
        assert_eq!((o.predicted, o.avoided, o.blocked, o.slots), (2, 1, 1, 1));
        assert_eq!(&sel[..6], &[10, 11, 12, 13, 14, 20]);
    }

    #[test]
    fn max_w_caps_the_mass_moved_at_any_rank() {
        // Flat row: every pick 0.25. Heavy row: rank 1 is 0.6. With the cap at
        // 0.3 and min_rank 1, the flat row's rank-1 miss swaps; the heavy row's
        // does not.
        let any = SubRules { min_rank: 1, max_w: Some(0.3), scale: S };
        let mut flat = vec![15, 11, 12, 13, 14, 16];
        let mut w_flat = vec![0.25f32; 6];
        let o = substitute(&mut flat, &mut w_flat, &[20], &[0.24], 6, 1, any, |e| e == 15, |_| true);
        assert_eq!(o.slots, 1);
        assert_eq!(flat[0], 20);

        let mut heavy = vec![15, 11, 12, 13, 14, 16];
        let mut w_heavy = vec![0.6f32, 0.3, 0.2, 0.15, 0.15, 0.1];
        let o = substitute(&mut heavy, &mut w_heavy, &[20], &[0.09], 6, 1, any, |e| e == 15, |_| true);
        assert_eq!((o.slots, o.blocked), (0, 1));
        assert_eq!(heavy[0], 15);

        // The SUBSTITUTE's renormalized weight is capped too.
        let mut s = vec![10, 11, 12, 13, 14, 15];
        let mut w = vec![0.4f32, 0.3, 0.3, 0.2, 0.2, 0.1];
        let o = substitute(&mut s, &mut w, &[20], &[0.5], 6, 1, SubRules { min_rank: 6, max_w: Some(0.3), scale: S }, |e| e == 15, |_| true);
        assert_eq!(o.slots, 0, "a weak pick replaced by a heavy substitute moves too much mass");
    }

    #[test]
    fn skips_unacceptable_and_duplicate_alternatives() {
        // 1st alt not resident, 2nd already a pick in the row, 3rd is used.
        let mut sel = vec![10, 11, 12, 13, 14, 15];
        let mut ew = vec![0.25; 6];
        let alts = vec![20, 11, 22];
        let alt_w = vec![0.1, 0.1, 0.1];
        let o = substitute(&mut sel, &mut ew, &alts, &alt_w, 6, 3, R6, |e| e == 15, |a| a != 20);
        assert_eq!(o.slots, 1);
        assert_eq!(sel[5], 22);
    }

    #[test]
    fn a_missing_alternative_is_never_chosen() {
        let mut sel = vec![10, 11, 12, 13, 14, 15];
        let mut ew = vec![0.25; 6];
        let alts = vec![20, 21];
        let alt_w = vec![0.1, 0.1];
        let miss = |e: i32| e == 15 || e == 20;
        let o = substitute(&mut sel, &mut ew, &alts, &alt_w, 6, 2, R6, miss, |a| !miss(a));
        assert_eq!(sel[5], 21);
        assert_eq!(o.predicted, 1, "20 is not a pick, so it is not a predicted miss");
    }

    #[test]
    fn nothing_missing_is_a_no_op() {
        let mut sel = vec![10, 11, 12, 13, 14, 15];
        let mut ew = vec![0.25; 6];
        let before = (sel.clone(), ew.clone());
        let o = substitute(&mut sel, &mut ew, &[20, 21], &[0.1, 0.1], 6, 2, R6, |_| false, |_| true);
        assert_eq!(o, SubOutcome::default());
        assert_eq!((sel, ew), before);
    }

    /// Randomized batches (fixed seed): the apply pass never fails, every
    /// swapped row still sums to the scale, no row ends up with a duplicate
    /// pick, and every swapped-in expert was acceptable. Runs the invariant
    /// the release-mode `debug_assert` cannot.
    #[test]
    fn randomized_plans_apply_cleanly() {
        let mut s = 0x2545f4914f6cdd1du64;
        let mut rnd = move |n: u32| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % n as u64) as u32
        };
        let (nu, na) = (6usize, 4usize);
        let (mut total_slots, mut multi_row_swaps) = (0u32, 0u32);
        for trial in 0..3000 {
            let b = 1 + rnd(6) as usize;
            let pool = 16 + rnd(24) as i32; // small id space => collisions
            let mut sel = Vec::with_capacity(b * nu);
            let mut alts = Vec::with_capacity(b * na);
            let mut ew = Vec::with_capacity(b * nu);
            let mut alt_w = Vec::with_capacity(b * na);
            let mut probs: Vec<std::collections::HashMap<i32, f32>> = Vec::with_capacity(b);
            for _ in 0..b {
                // 6 + 4 distinct ids per row, in rank order.
                let mut ids: Vec<i32> = Vec::new();
                while ids.len() < nu + na {
                    let e = rnd(pool as u32) as i32;
                    if !ids.contains(&e) {
                        ids.push(e);
                    }
                }
                let mut p: Vec<f32> = (0..nu + na).map(|_| 0.05 + rnd(1000) as f32 / 1000.0).collect();
                p.sort_by(|a, b| b.partial_cmp(a).unwrap());
                let sum: f32 = p[..nu].iter().sum();
                probs.push(ids.iter().copied().zip(p.iter().copied()).collect());
                sel.extend_from_slice(&ids[..nu]);
                alts.extend_from_slice(&ids[nu..]);
                ew.extend(p[..nu].iter().map(|x| x / sum * S));
                alt_w.extend(p[nu..].iter().map(|x| x / sum * S));
            }
            let miss_mask: u64 = ((rnd(u32::MAX) as u64) << 32) | rnd(u32::MAX) as u64;
            let ok_mask: u64 = ((rnd(u32::MAX) as u64) << 32) | rnd(u32::MAX) as u64;
            let miss = |e: i32| (miss_mask >> (e % 64)) & 1 == 1;
            let acceptable = |a: i32| !miss(a) && (ok_mask >> (a % 64)) & 1 == 1;
            let rules = SubRules {
                min_rank: 1 + rnd(6) as usize,
                max_w: if rnd(2) == 0 { None } else { Some(0.1 + rnd(30) as f32 / 100.0) },
                scale: S,
            };
            let before = sel.clone();
            let o = substitute(&mut sel, &mut ew, &alts, &alt_w, nu, na, rules, miss, acceptable);
            assert_eq!(o.failed, 0, "trial {trial}: {o:?}");
            total_slots += o.slots;
            // Accounting: the predicted misses no longer picked anywhere are
            // exactly the avoided reads.
            let mut missing: Vec<i32> = before.iter().copied().filter(|&e| miss(e)).collect();
            missing.sort();
            missing.dedup();
            let gone = missing.iter().filter(|e| !sel.contains(e)).count() as u32;
            assert_eq!(gone, o.avoided, "trial {trial}: {o:?}");
            let mut rows_swapped = 0;
            for r in 0..b {
                let row = &sel[r * nu..(r + 1) * nu];
                let sum: f32 = ew[r * nu..(r + 1) * nu].iter().sum();
                assert!((sum - S).abs() < 1e-3, "trial {trial} row {r}: weights sum {sum}");
                // Exact against ref.Gate over the FINAL chosen set.
                let p_sum: f32 = row.iter().map(|e| probs[r][e]).sum();
                for k in 0..nu {
                    let want = probs[r][&row[k]] / p_sum * S;
                    assert!((ew[r * nu + k] - want).abs() < 1e-5, "trial {trial} row {r} slot {k}: {} vs ref.Gate {want}", ew[r * nu + k]);
                }
                if row != &before[r * nu..(r + 1) * nu] {
                    rows_swapped += 1;
                }
                for k in 0..nu {
                    assert!(!row[k + 1..].contains(&row[k]), "trial {trial} row {r}: duplicate pick");
                    if row[k] != before[r * nu + k] {
                        assert!(acceptable(row[k]), "trial {trial}: swapped in a non-acceptable expert");
                        assert!(k + 1 >= rules.min_rank, "trial {trial}: swapped above min_rank");
                        if let Some(cap) = rules.max_w {
                            // The cap holds at swap time. A later swap in the
                            // same row divides everything by its `c` again, which
                            // can lift an earlier substitute a little.
                            let p_before: f32 = before[r * nu..(r + 1) * nu].iter().map(|e| probs[r][e]).sum();
                            assert!(probs[r][&before[r * nu + k]] / p_before * S <= cap + 1e-4 || !miss(before[r * nu + k]), "trial {trial}: swapped a pick heavier than the cap");
                            assert!(ew[r * nu + k] <= cap * 1.25, "trial {trial}: substitute far above the cap: {}", ew[r * nu + k]);
                        }
                    }
                }
            }
            if rows_swapped > 1 {
                multi_row_swaps += 1;
            }
            // All-rows rule: an expert still picked anywhere was not swapped away
            // anywhere else.
            for (i, &e) in before.iter().enumerate() {
                if sel[i] != e {
                    assert!(!sel.contains(&e), "trial {trial}: {e} swapped in one row, kept in another");
                }
            }
        }
        // Not vacuous: a planner that never swaps would fail here.
        assert!(total_slots > 1000, "only {total_slots} swaps in 3000 trials");
        assert!(multi_row_swaps > 300, "only {multi_row_swaps} trials swapped in several rows");
    }

    /// Cache-prior Delta: the first call seeds it, later calls move it by 5%
    /// of the gap; non-finite and non-positive ranges are ignored.
    #[test]
    fn delta_running_average() {
        let l = (LAYERS - 2) as i32;
        assert_eq!(delta(l), None);
        observe_range(l, &[]);
        observe_range(l, &[f32::NAN, 0.0]);
        assert_eq!(delta(l), None, "no valid range yet");
        observe_range(l, &[2.0, 4.0]);
        assert_eq!(delta(l), Some(3.0));
        observe_range(l, &[5.0]);
        assert!((delta(l).unwrap() - 3.1).abs() < 1e-6);
    }

    /// The mirror is process-global; each mirror test uses a layer no other
    /// test touches.
    #[test]
    fn mirror_update_pending_and_lookup() {
        let _g = STATICS.lock().unwrap_or_else(|p| p.into_inner());
        let l = (LAYERS - 1) as u32;
        assert_eq!(resident(l as i32, 3), None, "unseen layer is unknown");
        let mut w = vec![0u32; (N_EXPERT as usize).div_ceil(32)];
        w[0] = 1 << 3;
        w[(N_EXPERT as usize).div_ceil(32) - 1] = 1 << 31; // the last expert
        update(l, &w);
        assert_eq!(resident(l as i32, 3), Some(true));
        assert_eq!(resident(l as i32, 4), Some(false));
        assert_eq!(resident(l as i32, N_EXPERT - 1), Some(true));
        assert_eq!(resident(l as i32, N_EXPERT), None, "out of range");
        // A request already sent for this layer brings 4 in.
        note_submitted(l, &[4, -1, 9999]);
        assert_eq!(resident(l as i32, 4), Some(true));
        assert_eq!(
            lookup(l as i32, 4),
            Some(Residency { held: false, pending: true, incoming: false, nursery: false, soft: false }),
            "pending, not held"
        );
        // The next reply is authoritative again.
        update(l, &w);
        assert_eq!(resident(l as i32, 4), Some(false));
    }

    /// INCOMING: a queued admission counts as resident from the NEXT decode
    /// step, for `incoming_steps()` steps, whatever replies arrive meanwhile.
    /// Own layer; the only test that advances the step clock.
    #[test]
    fn incoming_window_and_count() {
        let _g = STATICS.lock().unwrap_or_else(|p| p.into_inner());
        let l = (LAYERS - 3) as u32;
        let n = incoming_steps();
        assert!(n >= 1, "test assumes V41_SUB_INCOMING is on (default 2)");
        let empty = vec![0u32; NE.div_ceil(32)];
        update(l, &empty);
        // Out-of-range words are ignored.
        note_incoming(&[(l << 16) | 7, (LAYERS as u32) << 16, (l << 16) | 9999]);
        assert_eq!(resident(l as i32, 7), Some(false), "not in the step that queued it");
        update(l, &empty);
        assert_eq!(resident(l as i32, 7), Some(false), "a reply in the same step does not activate it");
        for k in 0..n {
            begin_step();
            assert_eq!(resident(l as i32, 7), Some(true), "inside the window, step {k}");
            assert!(lookup(l as i32, 7).is_some_and(|r| r.incoming && !r.held));
        }
        begin_step();
        assert_eq!(resident(l as i32, 7), Some(false), "expired after {n} steps");

        // A reply showing it held does not clear the mark: an OLDER map
        // consumed after it (PARK) must not make it a miss again.
        note_incoming(&[(l << 16) | 8]);
        begin_step();
        let mut w = empty.clone();
        w[0] = 1 << 8;
        update(l, &w);
        assert_eq!(lookup(l as i32, 8), Some(Residency { held: true, pending: false, incoming: true, nursery: false, soft: false }));
        update(l, &empty);
        assert_eq!(resident(l as i32, 8), Some(true), "still covered by its mark");
        // A prefill pass ends it at once.
        expire_incoming();
        assert_eq!(resident(l as i32, 8), Some(false), "expired by prefill");

        // Covered picks: distinct, box 2's only, in-window marks only.
        note_incoming(&[(l << 16) | 10]);
        begin_step();
        let _ = take_sub_stats();
        note_incoming_covered(l as i32, &[10, 10, 11, -1, 9999], |_| true);
        assert_eq!(take_sub_stats().6, 1);
        note_incoming_covered(l as i32, &[10], |_| false);
        assert_eq!(take_sub_stats().6, 0, "box-1 picks are not counted");
    }

    fn map(ids: &[u32]) -> Vec<u32> {
        let mut w = vec![0u32; RESID_WORDS];
        for &e in ids {
            w[e as usize / 32] |= 1 << (e % 32);
        }
        w
    }

    /// PinLedger: releases pick the coldest held experts, clear them at once
    /// and get wire indices; a map built before a release (older epoch)
    /// cannot bring the expert back, one built after it can; the pinned
    /// estimate nets out releases in flight; words leave in index order.
    #[test]
    fn pin_ledger_masks_releases_after_epoch() {
        let mut g = PinLedger::new();
        assert_eq!(g.step(1, 0, 512), Vec::<u32>::new(), "no reply yet: no releases");
        g.apply_map(2, &map(&[3, 5, 7]), 0);
        assert!(g.held(2, 3) && g.held(2, 5) && g.held(2, 7) && !g.held(2, 4));
        g.note_reply(0, 3, 3);
        for _ in 0..5 {
            g.note_pick(2, 5);
        }
        g.note_pick(2, 7);
        // est 3 > budget 3 - headroom 1: release down to 3 - 2 = 1, coldest
        // first (3 has no picks, then 7).
        let words = g.step(1, 0, 512);
        let mut sorted = words.clone();
        sorted.sort();
        assert_eq!(sorted, vec![(2 << 16) | 3, (2 << 16) | 7]);
        assert!(!g.held(2, 3) && g.held(2, 5) && !g.held(2, 7));
        assert_eq!(g.est_pinned(), Some((1, 3)), "3 pinned minus 2 releases in flight");
        assert_eq!(g.step(1, 0, 512), Vec::<u32>::new(), "at target: nothing more");
        // A stale map (epoch 0: box 2 applied neither release) must not
        // resurrect them.
        g.apply_map(2, &map(&[3, 5, 7]), 0);
        assert!(!g.held(2, 3) && g.held(2, 5) && !g.held(2, 7));
        // Box 2 applied the first release (epoch 1), and the expert released
        // FIRST was re-pinned since: held again; the second is still masked.
        let first = words[0] & 0xFFFF;
        let second = words[1] & 0xFFFF;
        g.apply_map(2, &map(&[first, second, 5]), 1);
        assert!(g.held(2, first) && g.held(2, 5) && !g.held(2, second));
        g.note_reply(1, 2, 3);
        assert_eq!(g.est_pinned(), Some((1, 3)), "one release still in flight");
        // An older reply never replaces the newest epoch's counters.
        g.note_reply(0, 3, 3);
        assert_eq!(g.est_pinned(), Some((1, 3)));
        assert_eq!(g.take_words(1), vec![words[0]]);
        assert_eq!(g.take_words(10), vec![words[1]]);
        assert!(g.take_words(10).is_empty());
        // Decay halves the counts.
        let mut d = PinLedger::new();
        d.note_pick(1, 1);
        d.note_pick(1, 1);
        let _ = d.step(0, 1, 0);
        assert_eq!(d.counts[NE + 1], 1);
        // Surprises are `held & paged`.
        let mut h = [0u32; RESID_WORDS];
        let mut p = [0u32; RESID_WORDS];
        h[0] = 0b1110;
        p[0] = 0b0111;
        p[11] = 1;
        assert_eq!(surprise_count(&h, &p), 2);
    }

    /// The hub's REAL pin glue, end to end on the statics (the randomized
    /// protocol test in `remote_experts` drives a bare `PinLedger`): connect
    /// -> negotiation -> a pin reply holds -> `begin_step` releases the
    /// coldest, clearing the mirror's BITS at once -> the words leave in
    /// index order, 128 per request -> a stale map (old epoch) cannot bring a
    /// released expert back, a later one can -> the surprise check counts
    /// `held & paged` and the per-step stats drain -> an older daemon (no pin
    /// block) turns pinning off for the connection.
    #[test]
    fn pin_statics_end_to_end() {
        let _g = STATICS.lock().unwrap_or_else(|p| p.into_inner());
        let l = (LAYERS - 2) as u32;
        set_pin_wanted(true);
        on_connect();
        assert_eq!(pin_request_flag(), REQ_FLAG_PIN, "asked from the first request");
        assert!(!pin_active() && take_release_words(8).is_empty(), "no words before box 2 answers");
        // Box 2 answers with a pin block: 300 experts of the layer pinned,
        // 745 of 1000 overall (above budget - headroom 256: a release is due).
        let all: Vec<u32> = (0..300).collect();
        update_pinned(l, &map(&all), 0, 745, 1000);
        pin_reply_seen(true);
        assert!(pin_active() && pin_request_flag() == REQ_FLAG_PIN);
        let (h, n) = pin_note_submit(l, &[3, 5, 301, -1], None, true);
        assert_eq!(n, 2);
        assert!(h[0] & (1 << 3) != 0 && h[0] & (1 << 5) != 0 && h[9] & (1 << (301 % 32)) == 0);
        assert!(held(l, 7) && !held(l, 301));
        // 3, 5, 7 are hot; everything else in the layer is cold.
        for _ in 0..4 {
            let _ = pin_note_submit(l, &[3, 5, 7], None, true);
        }
        let _ = take_pin_stats();
        // Background admissions of 0 (cold: released below, never wanted
        // again = a read paid for nothing) and 3 (hot: kept).
        note_admits(&[l << 16, (l << 16) | 3]);
        // A step: release the 257 coldest (745 - (1000 - 512)) at once.
        begin_step();
        let mut words = Vec::new();
        for want in [128usize, 128, 1, 0] {
            let w = take_release_words(128);
            assert_eq!(w.len(), want);
            words.extend(w);
        }
        assert_eq!(words.len(), 257);
        let released: Vec<u32> = words.iter().map(|w| w & 0xFFFF).collect();
        assert!(words.iter().all(|w| w >> 16 == l));
        assert!(!released.iter().any(|e| [3, 5, 7].contains(e)), "the hot ones stay");
        for e in 0..300u32 {
            assert_eq!(held(l, e), !released.contains(&e), "BITS cleared at release for e{e}");
            assert_eq!(pin_note_submit(l, &[e as i32], None, false).1, u32::from(!released.contains(&e)));
        }
        let st = take_pin_stats().unwrap();
        assert_eq!((st[2], st[3], st[4]), (257.0, 488.0, 1000.0), "released, est pinned net of in-flight, budget");
        assert!(released.contains(&0) && !released.contains(&3));
        assert_eq!(st[5], 1.0, "one admitted expert released before any later want");
        // Nothing more to release now that the estimate is at target.
        begin_step();
        assert!(take_release_words(128).is_empty());
        // A map built before box 2 applied the releases (epoch 0) must not
        // resurrect them; one built after all 257 (epoch 257) does.
        update_pinned(l, &map(&all), 0, 745, 1000);
        assert!(!held(l, released[0]) && held(l, 3));
        update_pinned(l, &map(&all), 257, 745, 1000);
        assert!(held(l, released[0]) && held(l, released[256]) && held(l, 3));
        // Surprise: held-at-submit 3 paged anyway (with 301, which was not held).
        let (h, _) = pin_note_submit(l, &[3, 301], None, true);
        let mut paged = [0u32; RESID_WORDS];
        paged[0] = 1 << 3;
        paged[301 / 32] = 1 << (301 % 32);
        assert_eq!(check_surprises(l, 42, &h, &paged), 1);
        let st = take_pin_stats().unwrap();
        assert_eq!(st[0], 1.0, "one surprise drained");
        assert_eq!(take_pin_stats().unwrap()[0], 0.0);
        // Reconnect: everything forgotten; an older daemon turns pinning off.
        on_connect();
        assert!(!held(l, 3) && !pin_active() && take_release_words(8).is_empty());
        pin_reply_seen(false);
        assert!(!pin_active() && pin_request_flag() == 0, "fell back to the plain mirror");
        set_pin_wanted(false);
        on_connect();
        assert_eq!(pin_request_flag(), 0);
    }

    /// Rank-weighted ranking: an expert picked once at rank 1 outranks one
    /// picked three times at rank 6, so a release takes the latter first.
    #[test]
    fn pin_release_prefers_rank1_winners() {
        let nu = crate::config::N_EXPERT_USED as u32;
        let mut g = PinLedger::new();
        g.apply_map(4, &map(&[1, 2, 3]), 0);
        g.note_reply(0, 3, 3);
        g.note_pick_w(4, 1, nu); // one rank-1 pick
        for _ in 0..3 {
            g.note_pick_w(4, 2, 1); // three rank-6 picks
        }
        // est 3 > 3 - 1: release down to 3 - 2 = 1 -> the two coldest: 3 (0) and 2 (3).
        let mut w = g.step(1, 0, 512);
        w.sort();
        assert_eq!(w, vec![(4 << 16) | 2, (4 << 16) | 3]);
        assert!(g.held(4, 1) && !g.held(4, 2) && !g.held(4, 3));
        // `pin_note_submit` applies the weights from the row position.
        let _guard = STATICS.lock().unwrap_or_else(|p| p.into_inner());
        let mut l = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
        *l = PinLedger::new();
        drop(l);
        let nu_us = crate::config::N_EXPERT_USED;
        let mut sel = vec![-1i32; nu_us];
        sel[0] = 7;
        sel[nu_us - 1] = 8;
        let _ = pin_note_submit(5, &sel, None, true);
        let l = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!((l.counts[5 * NE + 7], l.counts[5 * NE + 8]), (nu, 1));
    }

    /// `V41_B2_PIN_WANTS`: the ranking counts the ROUTER's picks at the
    /// router's ranks. A pick only the prior put in a row earns nothing and the
    /// pick it displaced is credited; off, the sent picks count exactly as
    /// before. Without router picks (or with a mis-shaped slice) the sent
    /// picks count either way.
    #[test]
    fn pin_ledger_counts_router_wants() {
        let nu = crate::config::N_EXPERT_USED;
        // One row: the router wanted 10.. in rank order; the prior replaced
        // its rank-3 pick (12) with a held 40, in the same slot.
        let wants: Vec<i32> = (10..10 + nu as i32).collect();
        let mut sent = wants.clone();
        sent[2] = 40;
        let mut on = PinLedger::new();
        on.by_wants = true;
        on.note_decode_picks(3, &sent, Some(&wants));
        assert_eq!(on.counts[3 * NE + 12], (nu - 2) as u32, "the displaced want is credited at its rank");
        assert_eq!(on.counts[3 * NE + 40], 0, "a pick only the prior made earns nothing");
        assert_eq!(on.counts[3 * NE + 10], nu as u32);
        let mut off = PinLedger::new();
        off.by_wants = false;
        off.note_decode_picks(3, &sent, Some(&wants));
        assert_eq!((off.counts[3 * NE + 40], off.counts[3 * NE + 12]), ((nu - 2) as u32, 0), "off: the sent picks");
        let mut none = PinLedger::new();
        none.by_wants = true;
        none.note_decode_picks(3, &sent, None);
        // A mis-shaped `wants` asserts in debug builds and falls back to the
        // sent picks in release.
        let short = if cfg!(debug_assertions) { None } else { Some(&wants[..nu - 1]) };
        none.note_decode_picks(3, &sent, short);
        assert_eq!((none.counts[3 * NE + 40], none.counts[3 * NE + 12]), (2 * (nu - 2) as u32, 0));
        // Recency follows the router's picks in both modes.
        assert!(on.last_want[3 * NE + 12] != 0 && off.last_want[3 * NE + 12] != 0);
        assert_eq!((on.last_want[3 * NE + 40], off.last_want[3 * NE + 40]), (0, 0));
    }

    /// Count ties go to the longest-unwanted with `by_wants` (never-wanted
    /// first), to the lowest `(layer, e)` without.
    #[test]
    fn pin_release_ties_go_to_the_longest_unwanted() {
        for by_wants in [true, false] {
            let mut g = PinLedger::new();
            g.by_wants = by_wants;
            g.apply_map(1, &map(&[4, 5, 6]), 0);
            g.note_reply(0, 3, 3);
            g.steps = 10;
            g.note_wanted(1, 6);
            g.steps = 20;
            g.note_wanted(1, 4);
            // All counts 0; est 3 > 3 - 1: release down to 3 - 2 = 1.
            let mut w = g.step(1, 0, 512);
            w.sort();
            let kept = if by_wants { 4 } else { 6 };
            let gone: Vec<u32> = [4, 5, 6].into_iter().filter(|&e| e != kept).map(|e| (1 << 16) | e).collect();
            assert_eq!(w, gone, "by_wants {by_wants}");
            assert!(g.held(1, kept));
        }
    }

    /// The bug `V41_B2_PIN_WANTS` fixes, on a bare ledger in production order
    /// (admission queued at route time, then the submit notes the picks): the
    /// prior displaces a want for 3 and box 2 admits it; a stale held 9 was
    /// never wanted. Off, 3 has no count, loses the (layer, e) tie and is
    /// released unused. On, its displaced want keeps it, and 9 goes.
    #[test]
    fn pin_admitted_displaced_want_survives() {
        let nu = crate::config::N_EXPERT_USED;
        let mut wants: Vec<i32> = (0..nu as i32).map(|i| 20 + i).collect();
        wants[nu - 1] = 3; // the router's rank-6 pick
        let mut sent = wants.clone();
        sent[nu - 1] = 21 + nu as i32; // the prior's held substitute
        for by_wants in [true, false] {
            let mut g = PinLedger::new();
            g.by_wants = by_wants;
            g.note_admitted(2, 3);
            g.note_sent(2, &sent);
            g.note_decode_picks(2, &sent, Some(&wants));
            // Box 2 lands and pins 3; 9 is stale. Over budget by one.
            g.apply_map(2, &map(&[3, 9]), 0);
            g.note_reply(0, 2, 2);
            let w = g.step(1, 0, 1);
            if by_wants {
                assert_eq!(w, vec![(2 << 16) | 9]);
                assert_eq!(g.take_released_unused(), 0);
            } else {
                assert_eq!(w, vec![(2 << 16) | 3], "the old ledger releases the fresh admission first");
                assert_eq!(g.take_released_unused(), 1);
                assert_eq!(g.take_released_unused(), 0, "drained");
            }
        }
    }

    /// `released_unused` counts a release of an admitted expert that no
    /// request sent to box 2 since the admission was queued. A send in the
    /// same step (the other lane's, before or after it) is a use; a send in an
    /// earlier step is not; a later want the prior displaced again is not.
    #[test]
    fn pin_released_unused_means_never_sent_since_admission() {
        // (when box 2 was sent the expert, relative to the admission's step)
        for (sent_at, unused) in [(None, 1u32), (Some(0i32), 0), (Some(-1), 1), (Some(1), 0)] {
            let mut g = PinLedger::new();
            if sent_at == Some(-1) {
                g.steps = 9;
                g.note_sent(0, &[5]);
            }
            g.steps = 10;
            if sent_at == Some(0) {
                g.note_sent(0, &[5]);
            }
            g.note_admitted(0, 5);
            g.note_wanted(0, 5);
            if sent_at == Some(1) {
                g.steps = 11;
                g.note_sent(0, &[5]);
            }
            g.apply_map(0, &map(&[5]), 0);
            g.note_reply(0, 1, 1);
            assert_eq!(g.step(1, 0, 512), vec![5], "{sent_at:?}");
            assert_eq!(g.take_released_unused(), unused, "{sent_at:?}");
        }
    }

    /// The wants keep their positions (rank weights) with box 1's experts,
    /// invalid ids and out-of-range ids masked out.
    #[test]
    fn wants_for_box2_masks_box1_experts() {
        let w = wants_for_box2(&[7, 300, -1, 12, 384, 250], |e| e >= 200);
        assert_eq!(w, vec![-1, 300, -1, -1, -1, 250]);
    }

    /// With `by_wants`, a held expert box 2 no longer owns is released first,
    /// even when it is the hottest; without, the closure is ignored.
    #[test]
    fn pin_release_takes_experts_box2_no_longer_owns_first() {
        for by_wants in [true, false] {
            let mut g = PinLedger::new();
            g.by_wants = by_wants;
            g.apply_map(3, &map(&[1, 2, 3]), 0);
            g.note_reply(0, 3, 3);
            g.note_pick_w(3, 2, 50);
            // est 3 > 3 - 1: release down to 3 - 2 = 1.
            let mut w = g.step_ranked(1, 0, 512, |l, e| l == 3 && e == 2);
            w.sort();
            let gone: &[u32] = if by_wants { &[1, 2] } else { &[1, 3] };
            assert_eq!(w, gone.iter().map(|&e| (3 << 16) | e).collect::<Vec<_>>(), "by_wants {by_wants}");
        }
    }

    /// Rank weights come from each row's own positions.
    #[test]
    fn pin_ledger_weights_wants_per_row() {
        let nu = crate::config::N_EXPERT_USED;
        let mut wants = vec![-1i32; 2 * nu];
        wants[0] = 40; // row 0, rank 1
        wants[nu + 1] = 41; // row 1, rank 2
        wants[2 * nu - 1] = 40; // row 1, rank 6
        let mut g = PinLedger::new();
        g.by_wants = true;
        g.note_decode_picks(6, &vec![-1i32; 2 * nu], Some(&wants));
        assert_eq!(g.counts[6 * NE + 40], nu as u32 + 1);
        assert_eq!(g.counts[6 * NE + 41], (nu - 1) as u32);
    }

    /// The real glue: `pin_note_submit` counts the wants it is handed and
    /// stamps what it sends.
    #[test]
    fn pin_note_submit_forwards_wants() {
        let _g = STATICS.lock().unwrap_or_else(|p| p.into_inner());
        {
            let mut l = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
            *l = PinLedger::new();
            l.by_wants = true;
        }
        let nu = crate::config::N_EXPERT_USED;
        let mut sent = vec![-1i32; nu];
        sent[0] = 50;
        let mut wants = vec![-1i32; nu];
        wants[0] = 60;
        let _ = pin_note_submit(7, &sent, Some(&wants), true);
        let mut l = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!((l.counts[7 * NE + 60], l.counts[7 * NE + 50]), (nu as u32, 0));
        assert!(l.last_sent[7 * NE + 50] != 0 && l.last_sent[7 * NE + 60] == 0);
        *l = PinLedger::new();
    }

    /// `V41_B2_PIN_WANTS=0` is the 2026-09-27 ledger exactly: random maps,
    /// replies, submits (with and without wants), admissions and steps drive a
    /// knob-off ledger and a verbatim copy of the old counting and `step`; the
    /// release words (in order) and the old state agree after every operation.
    #[test]
    fn pin_ledger_knob_off_is_the_0927_ledger() {
        fn old_note(g: &mut PinLedger, layer: u32, sel: &[i32]) {
            let nu = crate::config::N_EXPERT_USED;
            for (i, &e) in sel.iter().enumerate() {
                if (0..N_EXPERT as i32).contains(&e) {
                    g.note_pick_w(layer, e as u32, (nu - i % nu) as u32);
                }
            }
        }
        fn old_step(g: &mut PinLedger, headroom: u32, decay_steps: u32, max: usize) -> Vec<u32> {
            g.steps = g.steps.wrapping_add(1);
            if decay_steps > 0 && g.steps % decay_steps == 0 {
                for c in g.counts.iter_mut() {
                    *c /= 2;
                }
            }
            let Some((est, budget)) = g.est_pinned() else { return Vec::new() };
            if est <= budget.saturating_sub(headroom) {
                return Vec::new();
            }
            let want = (est - budget.saturating_sub(2 * headroom)) as usize;
            let mut cand: Vec<(u32, u32)> = Vec::new();
            for (wi, &w) in g.held.iter().enumerate() {
                let mut bits = w;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let (l, e) = (wi / WORDS, (wi % WORDS) * 64 + b);
                    cand.push((g.counts[l * NE + e], (l * NE + e) as u32));
                }
            }
            let n = want.min(max).min(cand.len());
            if n == 0 {
                return Vec::new();
            }
            if n < cand.len() {
                cand.select_nth_unstable(n - 1);
            }
            let mut out = Vec::with_capacity(n);
            for &(_, k) in &cand[..n] {
                let (l, e) = (k as usize / NE, k as usize % NE);
                g.held[l * WORDS + e / 64] &= !(1u64 << (e % 64));
                g.rel_sent = g.rel_sent.wrapping_add(1);
                if g.rel_sent == 0 {
                    g.rel_sent = 1;
                }
                g.rel_idx[k as usize] = g.rel_sent;
                let w = ((l as u32) << 16) | e as u32;
                g.queue.push_back(w);
                out.push(w);
            }
            out
        }
        struct Rng(u64);
        impl Rng {
            fn next(&mut self, n: u64) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0 % n.max(1)
            }
        }
        let nu = crate::config::N_EXPERT_USED;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut releases = 0usize;
        for trial in 0..100 {
            let (mut new, mut old) = (PinLedger::new(), PinLedger::new());
            new.by_wants = false;
            let layers = 1 + rng.next(3);
            let mut epoch = 0u32;
            for op in 0..200 {
                match rng.next(10) {
                    0 | 1 => {
                        let l = rng.next(layers) as u32;
                        let ids: Vec<u32> = (0..rng.next(48)).map(|_| rng.next(64) as u32).collect();
                        assert_eq!(new.apply_map(l, &map(&ids), epoch), old.apply_map(l, &map(&ids), epoch));
                    }
                    2 => {
                        epoch = epoch.wrapping_add(rng.next(3) as u32);
                        let (pinned, budget) = (rng.next(120) as u32, 40 + rng.next(80) as u32);
                        new.note_reply(epoch, pinned, budget);
                        old.note_reply(epoch, pinned, budget);
                    }
                    3..=6 => {
                        let l = rng.next(layers) as u32;
                        let n = (1 + rng.next(3) as usize) * nu;
                        let sent: Vec<i32> = (0..n).map(|_| if rng.next(4) == 0 { -1 } else { rng.next(64) as i32 }).collect();
                        let wants: Vec<i32> = (0..n).map(|_| if rng.next(4) == 0 { -1 } else { rng.next(64) as i32 }).collect();
                        new.note_sent(l, &sent);
                        new.note_decode_picks(l, &sent, (rng.next(2) == 0).then_some(&wants[..]));
                        old_note(&mut old, l, &sent);
                    }
                    7 => new.note_admitted(rng.next(layers) as u32, rng.next(64) as u32),
                    _ => {
                        let (h, d, m) = (rng.next(20) as u32, rng.next(4) as u32, 1 + rng.next(64) as usize);
                        let a = new.step_ranked(h, d, m, |_, e| e % 2 == 0);
                        let b = old_step(&mut old, h, d, m);
                        releases += a.len();
                        assert_eq!(a, b, "trial {trial} op {op}");
                    }
                }
                assert!(new.held == old.held && new.counts == old.counts && new.rel_idx == old.rel_idx, "trial {trial} op {op}");
                assert_eq!((new.rel_sent, new.steps, new.last, &new.queue), (old.rel_sent, old.steps, old.last, &old.queue));
            }
        }
        assert!(releases > 1000, "not vacuous: {releases} releases");
    }

    /// Prefill band: entering a prefill phase releases the coldest pins down to
    /// `budget - band` (capped by `max`, a no-op at the target); the restore
    /// returns the released experts not held again, hottest first, once.
    #[test]
    fn pin_prefill_band_release_and_restore() {
        let ids: Vec<u32> = (0..10).collect();
        let mut g = PinLedger::new();
        g.apply_map(1, &map(&ids), 0);
        g.note_reply(0, 10, 10);
        for e in 0..10u32 {
            g.note_pick_w(1, e, e);
            g.note_wanted(1, e);
        }
        let mut w = g.release_for_prefill(4, 4096, |_, _| false);
        w.sort();
        assert_eq!(w, (0..4).map(|e| (1 << 16) | e).collect::<Vec<_>>(), "the 4 coldest");
        assert!((0..4).all(|e| !g.held(1, e)) && (4..10).all(|e| g.held(1, e)));
        assert_eq!(g.est_pinned(), Some((6, 10)), "10 pinned minus 4 in flight = budget - band");
        assert!(g.release_for_prefill(4, 4096, |_, _| false).is_empty(), "at the target");
        let mut h = PinLedger::new();
        h.apply_map(1, &map(&ids), 0);
        h.note_reply(0, 10, 10);
        assert_eq!(h.release_for_prefill(8, 3, |_, _| false).len(), 3, "capped by max");
        // Box 2 applied all 4 releases and re-pinned 2 during the phase; box 1
        // took 1 over (stale): neither is restored.
        g.apply_map(1, &map(&[2, 4, 5, 6, 7, 8, 9]), 4);
        assert_eq!(g.take_restore(|l, e| l == 1 && e == 1), vec![(1 << 16) | 3, (1 << 16) | 0], "hottest first; re-held and stale skipped");
        assert!(g.take_restore(|_, _| false).is_empty(), "taken once");
    }

    /// HOT SPLIT KEEP tier (docs/v41/HOT_SPLIT_DESIGN.md 4): headroom never
    /// releases a KEEP pin; the prefill band releases KEEP last (or skips it);
    /// the restore takes KEEP first regardless of wants and staleness; an empty
    /// KEEP predicate is the old ledger.
    #[test]
    fn pin_keep_tier() {
        let ids: Vec<u32> = (0..10).collect();
        let setup = || {
            let mut g = PinLedger::new();
            g.apply_map(1, &map(&ids), 0);
            g.note_reply(0, 10, 10);
            for e in 0..10u32 {
                g.note_pick_w(1, e, e);
                g.note_wanted(1, e);
            }
            g
        };
        // The coldest three are KEEP.
        let keep = |l: u32, e: u32| l == 1 && e < 3;
        let w1 = |w: Vec<u32>| {
            let mut v: Vec<u32> = w.iter().map(|&w| w & 0xFFFF).collect();
            v.sort();
            v
        };
        // Headroom: est 10 > 10 - 1 -> down to 8: the two coldest NON-KEEP.
        let mut g = setup();
        assert_eq!(w1(g.step_ranked_keep(1, 0, 512, |_, _| false, keep)), vec![3, 4]);
        let mut o = setup();
        assert_eq!(w1(o.step_ranked_keep(1, 0, 512, |_, _| false, |_, _| false)), w1(setup().step_ranked(1, 0, 512, |_, _| false)), "no KEEP = the old order");
        // Band to target 1 (9 releases wanted): KEEP skipped -> only the 7 others.
        let mut h = setup();
        assert_eq!(w1(h.release_for_prefill_keep(9, 4096, |_, _| false, keep, true)), (3..10).collect::<Vec<_>>());
        assert!((0..3).all(|e| h.held(1, e)));
        // KEEP last: the 7 others, then the two coldest KEEP.
        let mut k = setup();
        assert_eq!(w1(k.release_for_prefill_keep(9, 4096, |_, _| false, keep, false)), vec![0, 1, 3, 4, 5, 6, 7, 8, 9]);
        // Restore with everything stale: only KEEP comes back, hottest first.
        assert_eq!(k.take_restore_keep(|_, _| true, keep), vec![(1 << 16) | 1, 1 << 16]);
    }

    /// Box 2 pins what a <= 16-row prefill request picks (no decode credit on
    /// the hub): the next band reopen releases those first and remembers them.
    #[test]
    fn pin_band_reopen_releases_uncredited_pins_first() {
        let mut g = PinLedger::new();
        let ids: Vec<u32> = (0..10).collect();
        g.apply_map(1, &map(&ids), 0);
        g.note_reply(0, 10, 10);
        for e in 0..10u32 {
            g.note_pick_w(1, e, 1 + e);
            g.note_wanted(1, e);
        }
        assert_eq!(g.release_for_prefill(4, 4096, |_, _| false).len(), 4);
        // Box 2 applied the 4 releases, then pinned prefill picks 20 and 21.
        g.apply_map(1, &map(&[4, 5, 6, 7, 8, 9, 20, 21]), 4);
        g.note_reply(4, 8, 10);
        let mut w = g.release_for_prefill(4, 4096, |_, _| false);
        w.sort();
        assert_eq!(w, vec![(1 << 16) | 20, (1 << 16) | 21], "the uncredited prefill pins go first");
        assert_eq!(g.prefill_released.len(), 6, "both releases are remembered");
        assert_eq!(g.take_restore(|_, _| false).len(), 4, "but only what the router wanted is restored");
    }

    /// The phase hooks on the statics: entering prefill releases (the words
    /// ride on the next requests, the mirror drops them at once); entering
    /// decode queues exactly those words as box-2 admission words, once.
    /// Assumes the default band (2048) and restore on.
    #[test]
    fn pin_phase_hooks_end_to_end() {
        let _g = STATICS.lock().unwrap_or_else(|p| p.into_inner());
        if ["V41_B2_PIN_PREFILL_BAND", "V41_B2_PIN_PREFILL_BAND_FILE", "V41_B2_PIN_RESTORE"].iter().any(|k| std::env::var(k).is_ok()) {
            eprintln!("pin_phase_hooks_end_to_end: skipped (a band / restore knob is set in the environment)");
            return;
        }
        let l = (LAYERS - 3) as u32;
        set_pin_wanted(true);
        on_connect();
        assert_eq!(pin_enter_prefill(), 0, "not active before box 2 answers");
        let all: Vec<u32> = (0..100).collect();
        update_pinned(l, &map(&all), 0, 3000, 5000);
        pin_reply_seen(true);
        {
            // Decode wanted the layer's experts at some point.
            let mut g = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
            for e in 0..100 {
                g.note_wanted(l, e);
            }
        }
        let _ = crate::het::remote_experts::take_restore_words(usize::MAX);
        let _ = take_band_reopened();
        // est 3000 > 5000 - 2048 = 2952: 48 released.
        assert_eq!(pin_enter_prefill(), 48);
        assert_eq!(pin_prefill_tick(), 0, "the band is open");
        assert!(releases_queued() == 48);
        let words = take_release_words(4096);
        assert_eq!((words.len(), releases_queued()), (48, 0));
        assert!(words.iter().all(|&w| w >> 16 == l && !held(l, w & 0xFFFF)));
        // Box 2 applied them, then pinned 10 prefill picks (<= 16 rows): the
        // next tick reopens the band.
        let more: Vec<u32> = (0..100).filter(|e| !words.iter().any(|&w| w & 0xFFFF == *e)).chain(200..210).collect();
        update_pinned(l, &map(&more), 48, 2962, 5000);
        assert_eq!(pin_prefill_tick(), 10);
        assert_eq!(take_band_reopened(), 10);
        assert_eq!(take_release_words(4096).len(), 10);
        // Decode: the 48 the router wanted go back on the low-priority restore
        // queue, once (the 10 prefill-only pins do not).
        assert_eq!(pin_enter_decode(), 48);
        assert_eq!(crate::het::remote_experts::take_prefetch_words(1 << 20), Vec::<u32>::new(), "not on the admission queue");
        let mut rs = crate::het::remote_experts::take_restore_words(usize::MAX);
        rs.sort_unstable();
        let mut want = words.clone();
        want.sort_unstable();
        assert_eq!(rs, want);
        assert_eq!(pin_enter_decode(), 0, "restored once");
        // A reconnect drops restore words still waiting.
        assert_eq!(crate::het::remote_experts::push_restore_words(&[1, 2, 3]), 3);
        on_connect();
        assert!(crate::het::remote_experts::take_restore_words(usize::MAX).is_empty());
        set_pin_wanted(false);
        on_connect();
        assert_eq!(pin_enter_prefill(), 0, "pinning off");
    }

    /// A lane-layer that sends box 2 nothing still counts its box-2 wants
    /// (decode rows of <= 16 only, pinning asked for or on).
    #[test]
    fn pin_note_idle_counts_displaced_wants() {
        let _g = STATICS.lock().unwrap_or_else(|p| p.into_inner());
        let nu = crate::config::N_EXPERT_USED;
        let mut wants = vec![-1i32; nu];
        wants[2] = 77;
        set_pin_wanted(true);
        on_connect();
        {
            let mut l = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
            l.by_wants = true;
        }
        pin_note_idle(9, &wants, 1, true);
        pin_note_idle(9, &wants, 1, false);
        pin_note_idle(9, &wants, 17, true);
        {
            let l = LEDGER.lock().unwrap_or_else(|p| p.into_inner());
            assert_eq!(l.counts[9 * NE + 77], (nu - 2) as u32, "counted once: decode rows <= 16 only");
            assert_eq!(l.last_sent[9 * NE + 77], 0, "nothing was sent");
        }
        set_pin_wanted(false);
        on_connect();
        pin_note_idle(9, &wants, 1, true);
        assert_eq!(LEDGER.lock().unwrap_or_else(|p| p.into_inner()).counts[9 * NE + 77], 0, "pinning off");
    }

    /// The restore queue keeps order and refuses past its cap.
    #[test]
    fn restore_queue_caps_and_keeps_order() {
        use crate::het::remote_experts::{push_restore_words, take_restore_words, RESTORE_WORDS_MAX};
        let _g = STATICS.lock().unwrap_or_else(|p| p.into_inner());
        let _ = take_restore_words(usize::MAX);
        let words: Vec<u32> = (0..RESTORE_WORDS_MAX as u32 + 10).collect();
        assert_eq!(push_restore_words(&words), RESTORE_WORDS_MAX);
        assert_eq!(push_restore_words(&[1, 2]), 0, "full");
        assert_eq!(take_restore_words(3), vec![0, 1, 2]);
        assert_eq!(take_restore_words(usize::MAX).len(), RESTORE_WORDS_MAX - 3);
    }

    /// TinyLFU watermark: a step that releases under pressure sets it to the
    /// hottest count it released (a stale expert box 2 lost does not count);
    /// a step with room resets it to 0. A newcomer passes only if its count,
    /// this want included, beats it.
    #[test]
    fn admission_watermark_follows_release_pressure() {
        let mut g = PinLedger::new();
        g.by_wants = true;
        g.apply_map(1, &map(&[1, 2, 3, 4]), 0);
        g.note_reply(0, 4, 4);
        g.note_pick_w(1, 1, 2);
        g.note_pick_w(1, 2, 5);
        g.note_pick_w(1, 3, 90);
        g.note_pick_w(1, 4, 90);
        assert_eq!(g.watermark, 0);
        // est 4 > 4 - 1: release down to 4 - 2 = 2 -> the two coldest: 1 (2), 2 (5).
        let mut w = g.step_ranked(1, 0, 512, |_, _| false);
        w.sort();
        assert_eq!(w, vec![(1 << 16) | 1, (1 << 16) | 2]);
        assert_eq!(g.watermark, 5);
        assert!(!g.admission_passes(1, 9, 4), "4 cannot reach 5");
        assert!(g.admission_passes(1, 9, 5), "a tie survives: the newcomer is the freshest");
        g.note_pick_w(1, 9, 2);
        assert!(g.admission_passes(1, 9, 3), "its own count counts");
        // A stale release is not pressure information.
        let mut h = PinLedger::new();
        h.by_wants = true;
        h.apply_map(1, &map(&[1, 2]), 0);
        h.note_reply(0, 2, 2);
        h.note_pick_w(1, 1, 80);
        h.note_pick_w(1, 2, 7);
        h.watermark = 33;
        assert_eq!(h.step_ranked(1, 0, 1, |_, e| e == 1), vec![(1 << 16) | 1]);
        assert_eq!(h.watermark, 33, "only a stale expert went: the watermark is kept");
        // Right after the release est sits exactly on the target (2 = 4 - 2*1):
        // not room, the watermark is kept.
        let _ = g.step_ranked(1, 0, 512, |_, _| false);
        assert_eq!(g.watermark, 5, "est exactly at the release target: kept");
        // Box 2 applied the releases and one more pin went: est 1 < 2 -> room.
        g.apply_map(1, &map(&[3]), 2);
        g.note_reply(2, 1, 4);
        let _ = g.step_ranked(1, 0, 512, |_, _| false);
        assert_eq!(g.watermark, 0, "real room");
        assert!(g.admission_passes(1, 20, 1));
        // Without by_wants the gate is inert (a displaced want never earns a count).
        g.watermark = 50;
        g.by_wants = false;
        assert!(g.admission_passes(1, 20, 1));
    }

    /// `admission_decide`: at frac 1 with both openings off it is
    /// `admission_passes`; frac scales the bar; the weight opening admits a
    /// heavy want below the bar; second chance admits a want an EARLIER
    /// step refused inside the window, never a second row of the same step.
    #[test]
    fn admission_decide_openings() {
        let mk = || {
            let mut g = PinLedger::new();
            g.by_wants = true;
            g.watermark = 40;
            g
        };
        // Defaults == admission_passes, for every weight and a few counts.
        for c in [0u32, 10, 34, 36, 39, 40, 90] {
            for w in 1..=6u32 {
                let mut g = mk();
                g.counts[NE + 9] = c;
                let pass = g.admission_passes(1, 9, w);
                assert_eq!(matches!(g.admission_decide(1, 9, w, 0.9, 1.0, 0.0, 0), Admission::Count), pass, "count {c} weight {w}");
            }
        }
        // frac: bar = ceil(40 * 0.25) = 10; 0 opens the gate.
        let mut g = mk();
        g.counts[NE + 9] = 8;
        assert_eq!(g.admission_decide(1, 9, 1, 0.0, 0.25, 0.0, 0), Admission::Refused { first: true, repeat: false });
        assert_eq!(g.admission_decide(1, 9, 2, 0.0, 0.25, 0.0, 0), Admission::Count);
        assert_eq!(mk().admission_decide(1, 9, 1, 0.0, 0.0, 0.0, 0), Admission::Count);
        // weight: at or above the threshold.
        assert_eq!(mk().admission_decide(1, 9, 1, 0.20, 1.0, 0.20, 0), Admission::Weight);
        assert_eq!(mk().admission_decide(1, 9, 4, 0.19, 1.0, 0.20, 0), Admission::Refused { first: true, repeat: false });
        // second chance, window 8 steps.
        let mut g = mk();
        assert_eq!(g.admission_decide(1, 9, 1, 0.0, 1.0, 0.0, 8), Admission::Refused { first: true, repeat: false });
        assert_eq!(g.admission_decide(1, 9, 1, 0.0, 1.0, 0.0, 8), Admission::Refused { first: false, repeat: false }, "same step: not a second want");
        g.steps += 8;
        assert_eq!(g.admission_decide(1, 9, 1, 0.0, 1.0, 0.0, 8), Admission::Second);
        assert_eq!(g.admission_decide(1, 9, 1, 0.0, 1.0, 0.0, 8), Admission::Refused { first: true, repeat: false }, "the stamp was cleared");
        g.steps += 9;
        assert_eq!(g.admission_decide(1, 9, 1, 0.0, 1.0, 0.0, 8), Admission::Refused { first: true, repeat: false }, "outside the window");
        // Off: the repeat is only counted (trace window).
        let mut g = mk();
        let _ = g.admission_decide(1, 9, 1, 0.0, 1.0, 0.0, 0);
        g.steps += GATE_REPEAT_WINDOW;
        assert_eq!(g.admission_decide(1, 9, 1, 0.0, 1.0, 0.0, 0), Admission::Refused { first: true, repeat: true });
        // Inert without by_wants.
        let mut g = mk();
        g.by_wants = false;
        assert_eq!(g.admission_decide(1, 9, 1, 0.0, 1.0, 0.0, 0), Admission::Count);
    }

    /// The watermark holds on the steps between releases (est between the
    /// release target and the trigger) and halves with the counts.
    #[test]
    fn admission_watermark_holds_between_releases_and_decays() {
        let mut g = PinLedger::new();
        g.by_wants = true;
        let ids: Vec<u32> = (0..10).collect();
        g.apply_map(1, &map(&ids), 0);
        g.note_reply(0, 10, 10);
        for e in 0..10u32 {
            g.note_pick_w(1, e, 10 * (e + 1));
        }
        // headroom 2: est 10 > 8 -> release down to 6: the 4 coldest (counts 10..40).
        assert_eq!(g.step_ranked(2, 0, 512, |_, _| false).len(), 4);
        assert_eq!(g.watermark, 40);
        // Box 2 applied them and pinned one more: est 7, between 6 and 8 -> no release, watermark kept.
        g.apply_map(1, &map(&[4, 5, 6, 7, 8, 9, 20]), 4);
        g.note_reply(4, 7, 10);
        assert!(g.step_ranked(2, 0, 512, |_, _| false).is_empty());
        assert_eq!(g.watermark, 40, "held between releases");
        assert!(!g.admission_passes(1, 30, 6));
        // A decay tick halves it with the counts (decay every 3 steps: this is step 3).
        assert!(g.step_ranked(2, 3, 512, |_, _| false).is_empty());
        assert_eq!(g.watermark, 20);
    }

    /// Release indices wrap without ever becoming 0 (= never released), and
    /// the epoch comparison is wrapping.
    #[test]
    fn pin_ledger_index_wraps() {
        assert!(after(5, 4) && !after(4, 4) && !after(3, 4));
        assert!(after(2, u32::MAX - 1), "wrapped index is later");
        let mut g = PinLedger::new();
        g.rel_sent = u32::MAX - 1;
        g.apply_map(0, &map(&[1, 2, 3]), 0);
        g.note_reply(u32::MAX - 1, 3, 3);
        let w = g.step(1, 0, 512);
        assert_eq!(w.len(), 2);
        assert!(g.rel_idx.iter().all(|&i| i == 0 || i == u32::MAX || i == 1), "{:?}", g.rel_idx.iter().filter(|&&i| i != 0).collect::<Vec<_>>());
        // A map at the pre-wrap epoch masks both; at epoch 1 neither.
        g.apply_map(0, &map(&[1, 2, 3]), u32::MAX - 1);
        assert_eq!((1..4).filter(|&e| g.held(0, e)).count(), 1);
        g.apply_map(0, &map(&[1, 2, 3]), 1);
        assert_eq!((1..4).filter(|&e| g.held(0, e)).count(), 3);
    }

    /// `V41_SUB_DEFER_ACCEPTED`: a speculative step's recorded admissions, hot
    /// picks and wants survive only for the rows at the KEPT positions; wants
    /// split per row by the lane's row positions; a shape mismatch, or a step
    /// that does not defer, applies at once (records nothing). Row positions
    /// are thread-local, so other tests' submits never record.
    #[test]
    fn deferred_entries_keep_only_the_kept_rows() {
        let nu = crate::config::N_EXPERT_USED;
        defer_step(true);
        // Lane A holds the block's rows at positions 100-101, lane B 102-103.
        let sent: Vec<i32> = (0..2 * nu as i32).collect();
        set_row_positions(&[100, 101]);
        assert!(defer_wants(5, &sent, None));
        set_row_positions(&[102, 103]);
        assert!(defer_wants(5, &sent, Some(&sent)));
        assert!(!defer_wants(5, &sent[..nu], None), "rows vs positions mismatch: applied now");
        for p in 100..104 {
            defer_admit(p, 5, 7 + p as u32, 6, 0.0);
            defer_hot(p, 5, 9);
        }
        set_row_positions(&[]);
        // The block kept row 0 and one accepted draft: positions 100-101.
        let (kept, dropped) = defer_take(100, 102);
        assert!(!defer_on(), "taking ends the recording");
        assert_eq!(kept.wants.iter().map(|w| w.0).collect::<Vec<_>>(), vec![100, 101]);
        assert_eq!(kept.wants[1].2, sent[nu..].to_vec(), "row 1's own picks");
        assert!(kept.wants.iter().all(|w| w.3.is_none()));
        assert_eq!(kept.admits.iter().map(|a| (a.0, a.2)).collect::<Vec<_>>(), vec![(100, 107), (101, 108)]);
        assert_eq!(kept.hot.len(), 2);
        assert_eq!(dropped, 6, "rows 102-103: two wants, two admissions, two hot picks");
        // A step that does not defer records nothing.
        defer_step(false);
        set_row_positions(&[1, 2]);
        assert!(!defer_wants(5, &sent, None));
        set_row_positions(&[]);
        let (none, d) = defer_take(0, i32::MAX);
        assert!(none.admits.is_empty() && none.hot.is_empty() && none.wants.is_empty() && d == 0);
    }
}
