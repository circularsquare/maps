# T-6579 plan: passing tracks part from the line with one shape (rework task D)

**Her call, 12-15 (ask a-2026-12-15-36, DECISIONS Track):** "yes please land things with two new rules, we should just avoid
planning things that introduce rules and try to simplify where possible but it doesnt need tot block work from landing". R97
and R98 land; goal Track 8's rule count does not refuse this landing.

**Call made mid-build, 12-15 15:20 (orchestrator, answering t6579's question 1):** No to Code-cell annotations: goal Track 8 counts a rule moved out of the Rule column as still a rule, and the page must state it plainly. Use two rule rows, each one sentence of at most 30 words: R97 = passing tracks run their parting reach past each platform end, carried across plain joints, and a branch, crossover or track-count/kind change stops that side alone; a new row (next free R id) = another station's platform, an unsplittable slope or an obstruction past a crossed joint shortens both sides to the turnback/curve minimum, refusing if that doesn't fit. Old saves keeping their cut goes in the existing old-save/load row if one covers conversions, else in the new row. The landing will report the added row to Anita; that's fine. Question: "R97 gate requires one plain sentence of at most 30 words in Rule. I recommend keeping the full parting reach across plain joints in Rule, then annotating passing_stretch, station_passing_windows and the legacy path in the same row Code cell with the precise stop, shortening, clearance, refusal and load cases. Alternative is a linked note below the table. Is the same-row annotation OK?"

**Call made mid-build, 12-15 14:48 (orchestrator, answering t6579's question 1):** Yes: put the new joint fixture at 100 m for both cases (double to single, regular to high speed), keeping every assertion including the gap and the exact stop at the joint. It's your own new test's setup, not a loosened check; 30 m only meets R89's minimum-radius room, which other tests already cover. Question: "T-6579 new joint fixture at 30 m: placement succeeds with quote and rails kept but checking 10 m gap at x=1585 gives 9.98652 m, consistent with R89 minimum radius taking more room. May I set the fixture at 100 m (inside 134 m passing reach) for both double to single and regular to high speed, keeping every assertion including gap and exact stop at the joint, or retain 30 m and check only placement and endpoint there? I recommend 100 m so all spacing checks stay and the case is outside the minimum radius exception."

**Call made mid-build, 12-15 13:52 (orchestrator, answering t6579's question 2):** Yes: end the affected side at the directly reached branch or crossover node, even below base, like an automatic turnback, other side unchanged; drop the live map lookup; keep shortening the extra reach by search; keep the pre-existing direct track-count-change refusal. Held saves: a loaded old save must come out with the same routes, so the old-bit conversion keeps the prior cut walk; if differences still show after that, stop and report the lines and routes that change (never re-pin the baseline). Question: "T-6579 13:48: 30 m is inside the turnback base, so to keep both tests successful I propose ending the affected side at the directly reached branch or crossover node just like an automatic turnback even below base, with the other side unchanged. Drop the live map lookup since all crossovers are alike now, keep shortening the extra reach by search, keep the original direct track-count-change refusal. OK? Also held-saves before this latest change found many route differences on day-324. If they persist, should the old-bit conversion use the prior cut walk to preserve routes or stop and report per"

Read-only plan, 12-15, on master 3584e6e65 (T-6576 landing 1 in) plus T-6577 and T-6634 as notes/T-6577-plan.md
writes them. Paths under `trainworld/sim/src/track/` unless they start with `trainworld/`. Rework:
artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md sections 2, 3 (D); diagnosis
notes/passing-tracks-shape-2026-12-14.md; reviews t6570-code.md, t6570-code2.md, t6571-code.md. Replaces T-6570.
Nothing was run. Neon check (T-6579-check.md item 5) folded 12-15. **One landing, Astra, about 85 min. Local**:
passing.rs only, plus tests and docs.

## Model and invariant
**Passing tracks run the same reach past each platform end at every station: the longest of the turnback run
(`run_out`, R74), the stored curve's reach plus clearance, and the parting a new track 10 m out beside a platform edge
needs (`passing_parting`). That reach crosses plain joints (`passing_joint`) as if they weren't there, and the part
past the last joint crossed holds the whole parting. A junction, crossover end or track-count change inside the reach
refuses with `PassingHere`.** So the parting never bends to fit a joint, and the line's own rails are never touched: past
the station's curve no push lies where the passing tracks rejoin (fault 2 of the diagnosis can't happen).
- "Holds the whole parting" means: the part past the last joint crossed is a whole reach long, so the new track's
  ramp there gets the room it gets at a station with no joint (`ramp_lens` caps a ramp to its part). A plain joint
  inside that is crossed the same way. `passing_parting` stays as it is (0 for 4 m and unfaced stations).
- Two cases keep today's rule: a loose track end inside the reach ends the passing tracks there (nothing to part
  from); another station's platform or a slope at a cut inside the reach shortens it, whole metres, down to master's
  run (`run_out` or curve plus clearance), as `station_passing_windows` does today, else `PassingHere`. Both keep her
  12-14 "no new refusals" outside the branch and crossover exception. **Not folded: Settled 12-15 at the bottom
  refuses the platform case instead.** That would flip two T-6554 tests (Tests below) and is a refusal a player
  meets, so it waits for the orchestrator's word; the build follows whichever it confirms.
- A node station (no anchor) takes the same reach on each of its pieces, and the same shortening search as an anchor.
**Why nothing simpler works.** Stopping at the first joint is today's fault (the parting squeezed into what's left).
Running on with no rule for the last part repeats T-6571 finding 3 (a 20 m last piece bends under the least radius).
Refusing at every joint would refuse most stations; her exception names only branches and crossovers. Giving
`passing_parting` a value for every jump (the Neon check's fix) would also raise every 4 m and unfaced station's reach
from `run_out` (about 42 m) to the 80 m ease (`EASE_M`), lengthening passing tracks everywhere and pulling more
junctions into the reach; a whole reach past the last joint fixes the short last part with no new number.

## Changes
1. **passing.rs**
   - New `passing_reach(net, n, e, l)`: the one length (today's `want`: `passing_run` max spread max `passing_parting`).
   - New `passing_stretch(net, n, reach)`: from the anchor's piece both ways, across nodes where `passing_joint` holds,
     to `half + reach` from the anchor's middle, and on to a whole `reach` past the last joint crossed (a joint inside
     that is crossed the same way); a loose end stops it; any other node before the cut is `Err(PassingHere)`. Each
     piece is walked once: a piece reached from both sides (a short ring) is one entry, its spans joined where they
     overlap. Returns the windows per piece (each `snap_window`ed), as `anchor_stretch` does today.
   - `station_passing_windows`: one whole-metre search down to `base` over "windows at reach r", used by both cases
     (anchor: `passing_stretch(r)`; node station: `station_windows` per piece at r, as today). It runs only where
     `crowded` or a cut's `split_plan` fails at the full reach, now also judging splits, one clearance (0 m, T-6554's
     close-check rule). The `want > base` / `try_run(.., 1.0)` split and the node arm's own refusal go.
   - `passing_ops`: one `LoopPlan` per piece with all its spans (`LoopPlan` takes several), so a piece listed twice is
     never cut twice from stale lengths.
   - `passing_quote`: unchanged (it prices each span; after the join no two overlap; T-6554's copied-push price stays).
2. **Docs.** track-rules.md R74 code column adds `passing.rs` `passing_stretch`; a new row under it: "Passing tracks run
   the same reach past their platforms across plain joints, and a junction or crossover inside it refuses." (rule,
   `passing.rs` `passing_stretch`, the new tests). track-and-service.md passing paragraph: the cut runs "past its
   platforms by the turnback run, the curve plus clearance or the parting, whichever is longest, across plain joints";
   "a junction or end" becomes "a junction or crossover within that reach". wiki/read/station-upgrades.md, after "up to
   sixteen tracks": "Not where a junction or crossover is close past the platforms; lay your own there."

## Depends on
- T-6577 / T-6634: the station edit that adds the passing platforms is today a track-only change (`track_only_diff`:
  platforms gained on new tracks), so no re-solve runs. T-6634 replaces that test with `own_station_edit` after the
  edit; this plan assumes it still classes those platforms as track-only (its stop rule: suite equal to master). If it
  re-solves instead, "0 placed moved" needs T-6578's `spread_delta`; then this lands after T-6578.
- T-6606 (the 96 passing rows in edit_table_tests.rs): this lands after it and clears its rows held to T-6579 ("too
  close beside the platform", "made longer after", "branch near the platforms").

## Deletes
- The `want > base` branch with `try_run(want, 1.0)` and the 1.0 m clearance variant; `anchor_stretch`'s passing
  caller (`anchor_stretch` stays for loops.rs); the node arm's separate `crowded` refusal. About 30 lines out, 60 in.

## Readers (search of master 3584e6e65)
```
station_passing_windows  passing.rs:74 (owner) 49
passing_windows          passing.rs:48 (owner) 250 283
passing_run              passing.rs:23 (owner) 114 147
passing_parting          passing.rs:32 (owner) 115
passing_joint            passing.rs:166 (owner) 117 143
anchor_stretch           net/stations.rs:1543 (owner) passing.rs:90 117  loops.rs:191 229
spread_room              passing.rs:334 (owner) 282
passing_quote            passing.rs:243 (owner) wasm/upgrades.rs:132  overtake/tests.rs:512  spread_tests.rs:6301 6332 6362
passing_ops              passing.rs:281 (owner) 697 718  wasm/upgrades.rs:272  offset_tests.rs:2380  spread_tests.rs:6364
lay_old_passing / passing_batch  passing.rs:622 692 (owners)  world/load.rs:118  overtake/tests.rs:48 516
crowded (closure)        passing.rs:87 (owner, calls anchor_stretch :90) 118 148
LoopPlan::new            loops.rs:296 (owner) passing.rs:286  wasm/stations.rs:1751 (already passes several spans)
```
Owner after: the passing reach and stretch, `passing_reach` and `passing_stretch`.

## What the player will see
Add passing tracks lays the same shape at every station: a full spacing beside the whole platform, parting in the
room past it, across plain joints (with a joint close past the platforms, they run on the whole distance again
past that joint, so further than at a station with none), and the line's own rails stay where they are. Where a junction or crossover lies
closer past the platforms than that room, the button is refused with its usual message, and players can lay their own
(her 12-14 exception). Next to another station, or with a slope at the cut, it still fits in less room, as now.
Old saves with passing tracks get them laid with this shape on load. Changelog (track, fix): "Passing tracks part from
the line with the same shape at every station and no longer squeeze in beside the platform near a joint". No new text;
the wiki sentence above.

## Not asked for
- Next to another station's platform the parting still shortens to fit (today's rule, kept for "no new refusals").
  Refuse there too, so every station gets one shape? I'd keep it as is.
- Idea: T-6195 (lay the crossovers locals need) gets simpler once the reach is fixed: the crossover's place is known.

## Edit time and derived state
`passing_stretch` walks the reach (about 80-230 m) per side, plus a reach past each joint crossed, one node check per
joint, each piece once; the fallback search
is today's (about 7 steps), now with a `split_plan` per cut. Only on the button and its quote, never per edit. No
whole-world scan, no cache skipped. Derived state: none.

## Tests (wasm/offset_tests.rs beside the t6571 passing tests; fixtures: `t6571_passing_tracks_with_branch_keep_spacing_along_platform`'s
layout (`api_rich`, a double with a joint `dist` m past a 200 m platform), the diagnosis's rebuilt Paulstrasse
(tram, island, 80 m platform, plain joints 28 and 45 m past) laid with the tools; `snapshot_rails`, `assert_rails_kept`)
- **New, failing today**: tram and rail, side and island, plain joints 15, 30, 45 and 60 m past: laid; gap 4 m (10 m
  side) at every 5 m along the platform to 1 cm; every placed rail kept to 1 mm; no I5 link; the last part past a
  joint is at least a whole reach long and no new curve is under the kind's least radius (island with the joint
  60 m past is the case the Neon check named). Also two plain joints 30 and 60 m past: the cut is a reach past 60.
- **New**: Paulstrasse rebuilt: the same three asserts.
- **New**: a short ring (two pieces, the reach from both sides overlapping on the far piece): laid, each piece cut
  once, quote equals charge.
- **New**: a node station with faced platforms on a plain joint, a slope at the full reach's cut: laid at a shorter
  reach, as an anchor would be (the shared search).
- **New**: a branch (junction) 30 and 50 m past, and a crossover's end 30 m past: `PassingHere`; at 250 m past: laid
  as on a plain line.
- **New, from the T-6579 task's landing check**: island platforms used on both sides with a joint 30-37 m past: the
  line's own tracks' least speed (`track_limits`) equal to before the click. A 30 m piece a platform runs onto: no new
  track bends under its kind's least radius. If this second one still fails, it is `ramp_lens` (T-6571 finding 4): report it.
- **Changed on purpose** (her 12-14 exception): `t6571_passing_tracks_with_branch_keep_spacing_along_platform` (branch
  30 and 50 m past) now expects `PassingHere` and no change to the network.
- **Kept as written**: `t6554_passing_tracks_keep_old_rails_and_quote_equals_charge`,
  `t6554_passing_tracks_side_platform_close_neighbor_accepted`, `t6554_passing_window_half_m_from_neighbor_platform_accepted`,
  `t6276_a_line_turns_back_at_a_passing_station`, overtake/tests.rs:512's refusal, quote equals charge everywhere.
  If Settled 12-15 is confirmed, the two `neighbor` tests flip to `PassingHere` on purpose (neighbour platform inside
  the reach; the island case of the second keeps passing, its reach being `base`); otherwise kept.
- **Kept as written**: `t5578_cut_and_laid_parts_meet_at_every_end` (offset_tests.rs:2345). The Neon check said it
  panics at its `passing_ops(..).unwrap()` because its joint isn't plain; it is: two doubles differing only in spacing,
  which `passing_joint` doesn't compare, so the stretch crosses it as master's does. If it panics, stop and report.
- **Edit table** (after T-6606): the 96 passing rows: 0 placed rails moved, 0 line rails apart, 0 too close beside a
  platform, 0 loose new ends. List every refused row with what lies in its reach; any refusal not at a junction or
  crossover: stop and report.
- **Old saves**: `node trainworld/checks/held-saves.mjs`, since `lay_old_passing` uses this rule on load: no held save
  may lay passing tracks at fewer stations than master in the same run. Any fewer: stop and report the stations.
- No Berlin rows: edits on old saves are out (CLAUDE.md, her 12-14). The orchestrator's game run may count her
  save's 20 stations (16 accept today) for information.
- **Stop rule**: any other expectation change: stop and report the test, expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/held-saves.mjs
node trainworld/checks/gates.mjs --change fix
```
Budget: "Trip figures, sim"; no figure diff in the tree, no benchmarks.

## Production files
```
trainworld/sim/src/track/passing.rs#passing_reach#passing_stretch#station_passing_windows#passing_windows#passing_ops
trainworld/sim/src/track/wasm/offset_tests.rs#t6579_passing_tracks_part_past_plain_joints#t6579_paulstrasse_rebuilt#t6579_a_branch_or_crossover_close_past_refuses#t6579_the_line_keeps_its_speed#t6579_short_ring_cut_once#t6579_node_station_shortens_at_a_slope#t6571_passing_tracks_with_branch_keep_spacing_along_platform
trainworld/sim/src/track/wasm/spread_tests.rs   (only if Settled 12-15 is confirmed: the two t6554 neighbor tests)
trainworld/sim/src/track/wasm/edit_table_tests.rs   (held marks of the passing rows)
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
trainworld/wiki/read/station-upgrades.md
```

## Goals, order, estimate
- T4: passing tracks part with one shape after this; still untrue: ramps while spread (T-6534), stops across street
  tram (T-6497), platforms per track (T-6492).
- After T-6577, T-6634 and T-6606. Runs beside T-6578 and beside T-6580 (no shared function with either).
- About 85 worker min (reach and stretch with the ring join 30, shared fallback and passing_ops 15, tests 25, runs
  and held saves 15). Nearest: T-6571 121
  and T-6604 114 launch to land; the rework's estimate 75. Builder: Astra.

VERDICT: simplest

**Settled 12-15 13:48 (her words, replaces the branch/crossover refusal):** "i dont like that exception. can we get rid
of it?" Passing tracks are never refused for a branch or crossover the player built inside the reach: they stop before
it (shorten down to base), as at a neighbour platform or the station's own turnback. t6571's branch test goes back to
expecting success with shortened passing tracks and no rail moved. GOALS Track 4 is now her own list (GOALS.md).

**Settled 12-15 mid-build (orchestrator 11, from Neon's Diagnosis 2 in the tree's notes):** (a) crowded and the
shortening search keep the 1.0 m platform clearance that placement checks (platform_clear), so quote and placement read
one rule; 0.0 only at the base fallback. (b) A non-joint hit met only while extending past a crossed plain joint is
treated as blocked, so the windows shorten down to base; only a hit inside the direct reach refuses. (c) A station's
own auto-turnback crossover (net.auto_turnbacks, the game's, not the player's) never refuses passing tracks: the reach
stops before it, as at a neighbour platform. The branch/crossover refusal stays for crossovers and branches the player
built. Reason: GOALS Track 4 and her 12-14 "no new refusals"; precedence puts the player's act above the game's own
automatic choices. The three failing tests keep their expected results. For (c), "the station's own" is read from the
live placed_turnbacks map (net.auto_turnbacks only on load) in the walk quote and ops share: a crossover reached
directly from the platform counts when every diagonal there is game-placed and no other branch is present.

**Settled 12-15 (orchestrator 11, from the goals; replaces orchestrator 8's refusal call):** a passing-track station whose reach would run into another station's platform keeps today's behaviour (since 12-14): its passing tracks fit into the shorter room. No new refusal. The reach is worked out by the game, not drawn by the player, so Track 6 is not at stake; Track 4 says everything a player draws gets built unless it overlaps, runs into a platform or hits the place's limits, and her 12-14 "no new refusals". The two t6554 neighbor tests stay as they are.
