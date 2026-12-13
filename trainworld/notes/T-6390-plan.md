# T-6390 plan: trains turn back past the platform on through track (T-6313 L2)

**Mid-build call 2 (orchestrator 13, 12-13 14:35, PLAN CHANGE from artifacts/trainworld/claude-reviews/t6390-review.md, settled yes; her "refusals should be basically 0"):** where the walk past `shunt_m` reaches track that can't take a shunt (unbuilt, busway, tram), `far_turn_run` keeps walking to a track end and returns that distance, so a tail turn master offered on planned track stays offered instead of becoming "No room for crossovers". It still returns None at a turnout, a cut, a platform or a single-track piece, and checks `barred` and reversibility as `shunt_walk` does.

**Mid-build call (orchestrator 13, 12-13 14:20, from notes/T-6390-diag.md):** the test's expected first failure on master is a running line that turns at a track end past the fork (a free fresh reversal at a run end), so zero crossovers lie between B and the fork; that tail turn kilometres past B is the bug this task fixes. "No room for crossovers" happens only where the search reaches nothing past B to turn on. "What the player will see", Before: a long tail turn where a track end can be reached, the refusal only where none can. The worker continues with the test as it stands and adds the crossover centres to the count assertion's message (as t6323's `centres()` does).

Written 12-13 against master 2c2a5979c; line numbers and the check's fixes (notes/T-6390-check.md) updated against
151bb4b89 (T-6333 landed), then the second Neon check's four fixes (same file, section 5) folded in against master
after T-6313 L1 and T-6340 landed. Read only, nothing run. Sources: notes/T-6313-plan.md (L2), T-6313-survey.md
(causes 3, 4), T-6313.md (step 0 table, final verification), T-6253.md (line 99), T-6332/T-6333 in TASKS.md, and the code.
Paths under `trainworld/sim/src/track/`. Rows enforced: R27, R31, R61, R73, D1; one new row (below).

## Why now (P1 since 12-13)
Her ask on platform lengthening (a-2026-12-13-36, T-6410): "if it's still possible for the line to find *somewhere* to
turn back ... we shouldn't be refusing ... we can go way past the station and add a crossover ... the number of
refusals ... should be basically 0." Lengthening an end platform moves its turnback out; where something sits behind
the longer platform, a turn past it is the only crossover left, and it belongs in the one shared search (T-6410's plan).
So T-6390 lands first and T-6410 after it. The Korea evidence alone was thin: step 0 (T-6313.md "Korea day 1737
baseline") found no station with cause 3 or 4, at most one possible (5574, line 99, unclassified). What a player sees
without it: a line ending at a through station whose arrival side is blocked (another station's platform under about
23 m behind it, a single-track branch or flat crossing just behind, a ramp until T-6391) gets "No room for crossovers"
on the stop edit or a lengthen, or v0.4 turning under the D6 alert on an old save. A crossover she draws herself past
the platform already works (R27's shunt runs on any laid crossover today).

## Simplest model and invariant
- **Invariant: a turn past the platform reverses at the nearer of a track end and `shunt_m` past its crossover (R27),
  and proposer, placer and router read that one rule.** Today the proposer's far flavour (`far_cand`) needs a track end
  and returns None at any turnout or station, so on through track it is never offered (survey cause 3), though the
  router already runs exactly this turn on laid track: arrive, run on past the platform (`FRESH`), shunt `shunt_m` past
  the switch, come back (`cycle.rs` `next`, `shunt.rs`, `stubturn.rs` `shunt_in`).
- So the change is the proposer's: one helper says how far the train runs past the crossover before reversing, and
  `far_cand` and the placer both ask it. Nothing stored: crossovers are laid track, shunts are found by the router.
- **Diagonal: the far flavour's own (onto the leaving track heading out, reverse on it, come back its own way).** The
  placer's far branch already lays it; the same move on laid track is `shunt_in` (T-5348). The trailing diagonal
  (reverse on the arrival track, then cross) is equally real and equally quick, but needs a flavour flag on `Candidate`
  and a flipped placer call (about +25 min) for no change in seconds or capacity. Rejected for simplicity.
- Why nothing simpler: a fixed "crossover N m past the platform" with no shunt check lays crossovers the router can't
  turn on (a turnout inside `shunt_m`); dropping the turnout stop from `far_cand`'s walk would offer turns through
  junctions L1 already owns.

## Settled design points
- **One-way double:** no track's way changes (R31). The train crosses onto the leaving track against its way and runs
  `shunt_m` (the line's longest train plus 2 x `BARE_END_CLEAR_M`) on it, at the track's speed; R73's 40 km/h applies
  only past 450 m, which `shunt_m` reaches only behind platforms over about 400 m. Laid, it is `stub_shunt_in`'s facing
  wrong-way entry; on two-way double, plain node moves.
- **Does the turning train hold the running line? Yes, as every shunt today (T-5543).** Its shunt legs set the
  `SHUNT` bit (`throat.rs` `use_dir`), so `section_directed` makes that key a section shared both ways in capacity:
  other lines' trains on that track beyond the crossover share it with the turning trains like single track, for the
  run in and back (`service/build.rs` `build_run` cuts the window to `shunt_m`). Their routes don't change (R32). The
  worker checks whether capacity holds the whole key or the window; if the whole key, that lie goes in DECISIONS.md.

## What the player will see
1. She ends a line at a station on double track where no turnback fits before the platform (say another station's
   platform 20 m behind it) and track runs on past the station.
2. Before: the edit is refused, "No room for crossovers". After: an automatic crossover appears past the platform,
   within 450 m, nearest the platform where it fits.
3. Trains stop at the platform, run on over the crossover onto the other track, go about a train length plus 40 m
   past it, stop, reverse, and come back through the station on the other track without stopping again.
4. Where a crossover fits before the station it still goes there; old lines keep their routes; a bare-end tail turn
   keeps running to the track end (the router doesn't shunt on a piece ending at one), priced as today.
Changelog (track, `--fix`): "A line ending where no turnback fits before the station turns back past it." Ack: where
automatic crossovers can go (past the platform on through track). No new strings.

## Changes
- **shunt.rs, new `Network::far_turn_run(e, s, toward, slots, shunt_m) -> Option<f64>`:** from chainage `s` of piece `e`
  (a crossover's far end), both slots on through plain joints (`track_step` `Through::Plain`, as `far_cand` steps now,
  plus `shunt_plain_next`'s built, busway and tram tests): the metres to a track end if one comes within `shunt_m`, else
  `shunt_m` if the run holds it before a turnout, a platform node, a single-track piece or a station cut, else None.
  A station anchored mid-piece is a cut in `cuts_of(piece)` (derived.rs), not an end node, and the router's
  `shunt_plain_next` stops at `at_cut`; so the walk stops at the first cut beyond `s` in the direction `toward` on each
  piece it crosses, and returns None when that cut comes before the run is used up.
- **net/propose.rs `far_cand`:** keeps its walk to the first fit; then asks `far_turn_run` instead of walking on for a
  track end. Price: `2 x (metres to the crossover's far end + run) / v` + the S, `slow_metres` over the run's
  wrong-way stretch (zero unless over 450 m). The loop past the fit and its `stretches` list go.
- **net/propose.rs `Proposal`:** gains `shunt_m`, set where the two constructors in `cycle.rs` (`route_cycle_search`,
  `search_one`) already compute it, so the placer checks the room the price assumed.
- **wasm/turns.rs `lay_candidate`:** the far branch builds its `TurnNeed` and the `edge_recs` slot read (turns.rs:268-272)
  on the arrival entry's piece `path_edge(p)` (today `c.piece`, wrong once the crossover lies on the next piece) and
  passes `cy.shunt_m` to `lay_turn` (call at :282); `lay_turn` passes it on to `spot_on_side_ex`. Its other caller,
  `ensure_terminal_scissors` (:629), passes none. For `c.far.is_some()` the walk list at :282 (today `[Walk::Throat,
  Walk::PastMerge, Walk::PastJunction(&all)]`) is `&[Walk::Throat]` only, so the placer doesn't step past a merge or
  junction `far_cand` (`Through::Plain`) won't cross.
- **wasm/crossovers.rs `spot_on_piece_ex` / `spot_on_side_ex`:** both gain a `shunt_m: Option<f64>`. With one,
  `spot_on_piece_ex`'s `valid_in` (the one test every tried span passes) also requires `far_turn_run` from the span's far
  end to be Some. No trim of `window`: a far bound cut by `shunt_m` on this piece alone would reject spots whose run
  carries on over a plain joint onto the next piece, which `far_cand` approved. The existing shrink loop already steps
  each span from the full `AUTO_XO_V` length down to `tight`, so a shorter crossover that leaves the room is found the
  same way; the first fit is still the nearest (farther spots have less room). `spot_on_side_ex` passes it to
  `spot_on_piece_ex` and, for its parallel host spot (the `parallel_cand` local, crossovers.rs:1421-1425), keeps one
  only if `far_turn_run` from that host's far end is Some. In `lay_turn`, the scissors mate path (its `x_host` local,
  turns.rs:330-340, laid with `lay_alongside`) gets the same check when `shunt_m.is_some()`, or it can lay a mate with
  no shunt room past it.
- **The other `spot_on_piece_ex` callers pass None:** `spot_on_piece_budget` (crossovers.rs:1236, so every
  `spot_on_piece` caller) and `lay_candidate`'s mid-run branch (turns.rs:299).
- **`far_turn_run` edge cases:** a piece ending at a track end (`turn_end`) returns the full distance to that end, not
  `shunt_m` (`shunt_back`, shunt.rs:27, is None there and the router runs the piece to the end, so `shunt_m` would
  underprice it). Bare-end turns within `shunt_m` are not gated on `edge_built` (so they work on blueprint track); only
  the shunt case (`shunt_ok`, `shunt_plain_next` need `edge_built`) is.
- **Docs:** track-rules.md new row and R27's Code cell gains `shunt.rs` `far_turn_run`, `net/propose.rs` `far_cand`;
  docs/track-and-service.md "Crossovers": one sentence; DECISIONS.md (track): the diagonal choice.

Readers (`git grep` on master after T-6340):

| Thing | Readers (file:line) | Owner |
|---|---|---|
| `far_cand` (propose.rs:128) | propose.rs:118 `build_cands` | net/propose.rs |
| `Candidate::far` (propose.rs:16) | turns.rs:256, :276, :277, :281 `lay_candidate`; cycle.rs:775 `next` (far reverses free); propose.rs:208 `into_cands`; cycle_tests.rs:123 | net/propose.rs |
| `Proposal` constructors | cycle.rs:1176 in `route_cycle_search` (:1142; `shunt_m` at :1155; `route_cycle_in` :1138 is a wrapper), :1255 in `search_one` (:1242, `e` param; `shunt_m` at :1265) | net/propose.rs |
| `lay_candidate` (turns.rs:251) | turns.rs:417 `lay_input` (call unchanged) | wasm/turns.rs |
| `lay_turn` (turns.rs:323) | turns.rs:282 `lay_candidate`, :629 `ensure_terminal_scissors` | wasm/turns.rs |
| `spot_on_side_ex` (crossovers.rs:1394) | turns.rs:343 `lay_turn` | wasm/crossovers.rs |
| `spot_on_piece_ex` (crossovers.rs:1242) | crossovers.rs:1236 `spot_on_piece_budget` (None), :1418 `spot_on_side_ex`; turns.rs:299 `lay_candidate` mid-run (None) | wasm/crossovers.rs |
| mate and parallel spots (locals) | `lay_turn`'s `x_host` (turns.rs:330-340, `lay_alongside`); `spot_on_side_ex`'s `parallel_cand` (crossovers.rs:1409-1444) | wasm/turns.rs, wasm/crossovers.rs |
| station cuts (read, unchanged) | derived.rs:187 `cuts_of`, :222 `at_cut`; shunt.rs:38 `shunt_plain_next` stops there | net (derived) |
| `shunt_m` (shunt.rs:19) | cycle.rs:1155, :1265; validate.rs:402; service/build.rs:83; shunt.rs:187 | shunt.rs |
| shunt on laid track (read, unchanged) | compile.rs:1066 `shunts_from`, :1079 `shunt_ok`; stubturn.rs:327 `stub_shunt_in`; cycle.rs:708 `next`; throat.rs:42 `section_directed` | shunt.rs, stubturn.rs |

## Deletes
- `far_cand`'s walk past the first fit to a track end (its loop tail, `stretches`, the `turn_end` break): replaced by
  `far_turn_run`.

Edit time: `far_turn_run` walks at most `shunt_m` past one spot, once per far candidate (already built once per
state, cached in `Successors`); no whole-world scan, no skipped cache. It is shorter than today's walk to a far end.
Derived state: none new (`Proposal::shunt_m` lives one proposal).

## Test first (fails on master)
`wasm/turns_tests.rs#t6390_a_line_turns_back_past_the_platform`, from `scenes::straight(2, 6000.0, [(1500, "A"),
(2860, "C"), (3000, "B")])` (C's platform ends 20 m behind B's, under the 22.6 m a turnback needs: survey cause 4), then a
double branch drawn off the main at 3500 with the route tool (so no bare end lies past B: `far_cand` stops at the
turnout). `scenes::straight` doesn't call `construct_all()`, so the test calls it before `add_line` (shunts need built track).
Line A, B with automatic crossovers on. It must show: the line runs and `runs_join`; one crossover single
between B's platform end and 3500 minus `shunt_m`; the cycle reverses in a shunt past it (`net.shunts` on the return
non-empty), not at B; no legacy end. On master `add_line` leaves the line broken (no crossover fit at B): that is the
expected first failure. Stop rule: if it passes on master, the shape is wrong; stop, no test-only hooks.

Done command: `agent_cargo.py test t6390`, `test t6313`, `test t6323`, `test t6276`, `test --full`,
`node trainworld/checks/gates.mjs --change fix`. Stop rules: any other test fails (stop and ask; tests pinning a tail
turn's far-end distance may move, each named); any line running on master broken after. Budget: "Trip figures, sim"
(orchestrator's NYC figure run beside the landing).

Production files:
- trainworld/sim/src/track/shunt.rs#far_turn_run
- trainworld/sim/src/track/net/propose.rs#far_cand#Proposal
- trainworld/sim/src/track/net/cycle.rs#route_cycle_search#search_one
- trainworld/sim/src/track/wasm/turns.rs#lay_candidate#lay_turn
- trainworld/sim/src/track/wasm/crossovers.rs#spot_on_side_ex#spot_on_piece_ex#spot_on_piece_budget
- trainworld/sim/src/track/wasm/turns_tests.rs#t6390_a_line_turns_back_past_the_platform
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md

Overlap: t6336b holds net/propose.rs (whole file) and cycle.rs `search`: **starts after t6336b lands** (`far_cand`,
`Proposal`; `route_cycle_search` and `search_one` are not `search`, but sit beside it). t6283c (order_table.rs, platforms.rs
`commit_line_in`) and t6314 (corridor.rs, spread.rs): no shared function. turns.rs `lay_input`, `MidRun`,
`propose_cands`, `runs_join`: read, not edited.

Estimate: about 125 min (the cut stop adds a little, the check inside `valid_in` in place of a window trim takes a
little away), one landing (proposer and placer can't land apart: T-6323 showed a placer half alone lays what no cycle
uses). Builder: Astra (docs/orchestrator.md: Astra for all code since her 12-12), Opus review at code written.

## Track rules wording (waiting on Anita, adds an ack)
- New row after R80, none -> "A line's turnback crossover is laid past the platform, trains reversing a train length
  plus 40 m beyond it, only when none fits before the station." Code: `net/propose.rs` `far_cand`, `shunt.rs`
  `far_turn_run`, `wasm/turns.rs` `lay_candidate`, `wasm/crossovers.rs` `spot_on_side_ex`; Check: the t6390 test.
- R27, R73, D1 unchanged (R27 already allows the turn). Ack: where automatic crossovers can go.

VERDICT: simplest (one helper read by proposer and placer; the laid turn is R27's existing shunt)
now (P1): T-6410's lengthen needs it for her "basically 0" refusals, though Korea showed no such station
edit time ok (at most `shunt_m` walked per far candidate, shorter than today's walk)
derived state: none new
gaps: trailing diagonal not offered (equal seconds); capacity may hold the whole key past the crossover (worker checks)
