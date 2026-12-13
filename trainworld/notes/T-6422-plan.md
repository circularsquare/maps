# T-6422 plan: a double drawn off a bundle kinks near its far end

**Mid-build call (orchestrator 13, 12-13 14:05, PLAN CHANGE from artifacts/trainworld/claude-reviews/t6422-failures.md):** blending a whole piece when both its ends are off collapses every passing loop and every double between two singles onto one line (T-6364; equal offsets blend to a constant). Rule: the whole-piece blend stays the single's (one track). On 2+ tracks with both ends off, each end gets its own stretched ramp, both shrunk by len/(la+lb) when they overlap; a whole-piece blend on 2+ tracks only when the piece's own spacing is narrower than both ends (the hourglass case T-5399 case 2 guards; the worker's rewrite of that case to the mean width stays). T-5401 and T-5399 case 1: post-edit checks use `assert_rails_kept` (T-5418b's helper for sampling bow), the 1 mm limit kept. T-6364's expectation stays as it is.

Read-only plan, written 12-13 against master 72ad2a515. Nothing was run. Paths are under `trainworld/sim/src/track/`
unless they start with `app/` or `docs/`. Cause: notes/kink-2026-12-13.md. Her 12-13 (relayed): "the single track off
a quad connecting to something else looks fine. double track looks different and kinks for some reaosn. single has no
kink." DECISIONS Track 12-13: "New track acts as if stored as single tracks: straight from its real start to its real
end".

## The two models
- **(a) Route the new piece from its real start to its real end**, so no far-end jump is owed. A piece starts and
  ends at nodes (R9), and the far node sits on the existing double's centre line, so "real start to real end" can't
  be the piece's own line: it means the tracks drift sideways along the whole piece (T-6414 L2). The kink note found
  that misses a stroke of several pieces (only the last piece drifts, its own gap) and turns her approved single's
  80 m ease into a whole-piece drift, which her 12-13 rules out. It also touches routing (`wasm/route.rs`
  `route_end_targets`) for a looks fault.
- **(b) Every new end ramp is the single's.** One place decides a ramp (lateral.rs), and records keep their shape, so
  laid track can't move. Each track of a new double gets exactly the ease a single drawn along the same line would
  get, which is what "acts as if stored as single tracks" says. **Picked: (b).**

## Simplest model and invariant
- **Invariant (I-6422):** every end ramp an edit lays, on a piece of any track count, is the single's: a smoothstep
  (zero slope at both ends, so no corner), `max(EASE_M, EASE_M x jump / EASE_JUMP_M)` long and capped at the piece,
  or the whole piece when the piece owes both ends. All tracks of one piece end share one length, taken from the
  largest jump any of them owes there, so their spacing changes monotonically and they can't pinch or cross.
- `EASE_JUMP_M` = 6 m, the biggest jump of her approved look (a single off a quad's outer track). A single moving 6 m
  or less keeps exactly today's ease (80 m, or the whole piece when both ends move). Her 12 m double gets 160 m: the
  same steepest slope as the approved single. The stretch is the orchestrator's call from her "looks very silly"; the
  6 m is a looks number with no basis beyond her approved single.
- **Laid track never moves:**
  - Stored records keep their shape (`TrackEase::shape`, R4), so every Linear 40 m ramp already laid stays.
  - While a save's ends are still being converted on load (`Network::ends_state` not `PushFree`: `world/load.rs`
    re-eases ends at :222 and :293), ramps keep the rule the save was drawn with, the old count rule. That rule moves
    into one helper beside the new one, read also by `save/decode.rs` (old records with no stored shape) and by
    `drawn.rs` `end_ramp`, whose ramps are drawn, never stored: E16's linked single (`linked_end_offs`, 1 track) and a
    lead's moved end (`Rail::moved_to`, called by `wasm/polylines.rs` `lead_ends` :220 on pieces of 2+ tracks), which
    must stay Linear 40 m to match `lead_into`'s line drawing (polylines.rs:132-147).
- **Why nothing simpler:** no stretch at all (bundles just take the single's 80 m) is one number fewer, but her 12 m
  jump then has twice the slope she approved; dropping the conversion rule would redraw bundle ramps in beta saves
  below `PUSHFREE_LEVEL` and in converted 0.4 saves.

## Changes
- **params.rs**: new `EASE_JUMP_M = 6.0` with a one-line why. `TAPER_M` stays only for `wasm/polylines.rs`
  `lead_into` (a line's lead, not a rail) and the old rule; its comment says so.
- **lateral.rs**
  - `taper_lens` becomes `ramp_lens(owes: [bool; 2], jump: [f64; 2], len)`: the I-6422 rule. Smooth always.
  - New `old_ramp(n_tracks, d, len) -> (Shape, [f64; 2])`: today's `Shape::of` plus today's `taper_lens`, the rule
    before T-6422, for conversion, decode and E16.
  - `Shape::of` goes (its rule lives in `old_ramp`); the doc comment of `Shape::Linear` says it is only read from
    saves and old ramps.
- **ends.rs** `end_eases`: per piece, a first pass works out each key's `d` as now (the single's fold kept), a second
  pass takes the piece's `owes` and largest `|d|` per end and lays every key's record with one `ramp_lens`, Smooth.
  When `self.ends_state != EndsState::PushFree`, use `old_ramp` per key as today.
- **drawn.rs** `end_ramp`: keeps its `n` argument and calls `old_ramp(n, d, len)` (Neon check 12-13: `moved_to`
  sets `Rail::ends` on 2+ track lead pieces, so `n` is not always 1).
- **wasm/crossings.rs** `drawn_added_track`: `ramp_lens` for the added single's remainder ramp (a pitch or less, so
  unchanged).
- **save/decode.rs** :1191: `old_ramp`'s shape for records saved without one.
- **docs/track-rules.md** R6: "A new track tapers between its two ends on the single's smooth ramp, else shifts
  sideways, else is refused; two off-centre ends blend over the whole piece." Check column adds the new test.
- **DECISIONS.md** Track, top: 12-13 (T-6422): new end ramps on any count are the single's smoothstep, at least
  80 m, stretched past 6 m jumps to the approved single's slope; laid ramps and saves being converted keep the old
  rule (bundles' straight 40 m). Ruled out: routing from the real start to the real end (T-6414 L2).
- **notes/kink-2026-12-13.md**: one line pointing to this plan.

## Tests
- **New, wasm/connect_tests.rs `t6422_a_double_off_a_bundle_eases_like_a_single`**, copying case 2 of the test at
  :561-626 (quad to quad, `set_route_join`) with an 8-track first piece and a double second piece, drawn from the
  8-track's lower two slots (midpoint 12 m off) to the double. It must show:
  - every record on the new piece is Smooth, and its far-end ramp is `min(piece, 160 m)` long;
  - no corner: per track, the laid offset sampled every 1 m changes slope between neighbouring steps by no more than
    a single's 6 m, 80 m ease sampled the same way, computed in the same test;
  - the double finishes on the far double's rails (R5), as case 2 checks.
- **Stop rules:**
  - `wasm/offset_tests.rs` case 1 at :692 (a single easing 2 m over `EASE_M`) and `t6233_single_between_tracks_runs_straight`
    pass untouched. If either needs an edit, the single changed: stop and report.
  - `wasm/spread_tests.rs` `t6070_old_station_ends_lose_the_push_on_load` and `save/tests.rs` :1946 pass untouched
    (conversion keeps the old rule).
- **Expected values that change with the rule** (rewrite the expectation, don't loosen it): offset_tests.rs :704 (2+
  track taper over `TAPER_M`), :1353, :1980 (offset_tests.rs:1182 is `snapshot_rails`' sampling helper, which also
  samples every stored ramp's bounds at :1187-1194, so it needs no edit); connect_tests.rs :616 and :626 (comment and message say Smooth);
  polylines_tests.rs :1188 (comment; the 5-11 m spacing window should still hold on an 80 m smoothstep);
  offset_tests.rs :2625 `t5418_keep_one_keeps_the_kept_rail` asserts every record Linear: assert the kept records'
  shapes equal those before the delete instead; spread_tests.rs :3546-3547, :3641-3643, :3718-3726 and
  offset_tests.rs :662, :690, :698 build expectations with `taper_lens`/`Shape::of`: use `ramp_lens` or `old_ramp`
  to match what the code under test lays. legacy_merge_tests.rs :303 and save/tests.rs :1803 are old-save records:
  `old_ramp`'s shape.

## Readers, from a search
- `taper_lens` (owner lateral.rs:88): drawn.rs:24; ends.rs:254; wasm/crossings.rs:496; offset_tests.rs:662, :690,
  :698; spread_tests.rs:3546, :3641, :3718-3719, :3726.
- `Shape::of` (owner lateral.rs:46): drawn.rs:24; ends.rs:256; save/decode.rs:1191; legacy_merge_tests.rs:303;
  save/tests.rs:1803; offset_tests.rs:662, :690; spread_tests.rs:3547, :3643, :3718-3719, :3726. (trace.rs:456 is
  a different `Shape`.)
- `TAPER_M` (owner params.rs:85): lateral.rs:13, :93; wasm/polylines.rs:131-135 (`lead_into`, unchanged);
  wasm/snapshot.rs:257-259 (`draw_params`); app/src/map/trackStrokes.ts:363, :369 (assigned, read nowhere);
  app/src/workers/clock.worker.ts:263; offset_tests.rs:686, :704, :1182 (sampling only), :1353, :1980;
  polylines_tests.rs:400, :419 (lead), :1188; connect_tests.rs:616; wiki/tracks.md:11 and :24 (old doubles narrowing
  into a single over `TAPER_M`: a lead, still true, no edit).
- `Rail::moved_to` (owner drawn.rs:53): wasm/polylines.rs:220 (`lead_ends`, pieces of 2+ tracks; polylines_tests.rs
  :402-428, :434-440 cover it), drawn through `end_ramp` at drawn.rs:102.
- `end_eases` (owner ends.rs:199): world/reroute.rs:396 through `end_ops`, called from reroute.rs:98 (edits),
  wasm/mend.rs:225 (mend lays new track: new rule), world/history.rs:456 (a refused ghost: new rule, so R5's ghost
  matches), world/load.rs:293 (conversion: old rule); world/load.rs:222 (conversion: old rule).
- `ends_state` (owner net.rs:1441): set by save/decode.rs:75, net/store.rs:211 (`PushFree` for new games), load.rs:231,
  :297; read load.rs:148, :198.

## What the player will see
A new double or wider track that has to move sideways to meet the track at its far end now curves in smoothly, like a
single does, with no corners: at least 80 m long, longer for bigger jumps (160 m for a 12 m jump off a big bundle's
lower tracks). Singles that move 6 m or less look exactly as before. Track already laid, and old saves, look as they
did. No new player text.

## Edit time and derived state
- Edit time ok: one more pass over a piece's owed keys inside `end_eases`; no scans.
- Derived state: none (shape and lengths are stored per record when laid).

## Deletes
- `lateral.rs` `Shape::of` and `taper_lens` (folded into `ramp_lens` and `old_ramp`).

## Production files
- trainworld/sim/src/track/params.rs#EASE_JUMP_M#TAPER_M
- trainworld/sim/src/track/lateral.rs#taper_lens#ramp_lens#old_ramp#Shape
- trainworld/sim/src/track/ends.rs#end_eases
- trainworld/sim/src/track/drawn.rs#end_ramp
- trainworld/sim/src/track/wasm/crossings.rs#drawn_added_track
- trainworld/sim/src/track/save/decode.rs (the record reader at :1191)
- tests: wasm/connect_tests.rs (new test, case 2 text), wasm/offset_tests.rs, wasm/spread_tests.rs,
  wasm/polylines_tests.rs, legacy_merge_tests.rs, save/tests.rs (expectations only, as listed)
- trainworld/docs/track-rules.md, trainworld/DECISIONS.md, trainworld/notes/kink-2026-12-13.md

## Done command, budget, builder
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Trip figures, sim" without `--full`: routes and capacity don't move (rails shift only within new
  ramps). No game run; the orchestrator may take one 8800 screenshot of her shape after landing.
- Changelog: one raw item, area track, `--fix`: a double or wider track drawn to meet track off its line curves in
  smoothly instead of jogging at the end.
- Overlap: none of the open trees in the handoff touch lateral.rs or ends.rs; check `taking` marks at launch.
- Builder: Gemini Neon. Estimate **70-90 min**: about 60 lines of code and 80 of tests and expectations, between
  T-6114's second run (54 min launch to landing, +74/-111) and T-6150 (141 min, +237/-181).

VERDICT: simplest
edit time ok
derived state: none
visible: new doubles and bundles ease in like singles, longer for big jumps; laid track and old saves unchanged
gaps: the 6 m stretch point is a looks number (her approved single), worth her eye once it is on 8800
