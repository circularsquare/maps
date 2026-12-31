# T-8546 plan: close it, no held line has the turn; the fix, if wanted, is one condition in the search

Read on master 1d8055fdc (12-31). Nothing was built. One count was run over the 42 held saves (below). Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`.

**Recommendation: close without code.** No running line on the held saves has the turn, and T-8498 no longer prices it
(its plan 12). If someone edits `net/steps.rs#train_steps` anyway, take the condition below along with it.

**This differs from `T-8546.md`:** that note calls the search right and the stored route wrong. The rules say the
opposite, and its fix (refusing the turn in `shunt_starts`) should not be built.

## 1. Which side the rules back: the stored route
- **R27**: "A train turns back only at a stop, a track end, ... or a train length plus 40 m past a branch." It sets how
  far past the branch, and doesn't say which track the train must leave on.
- **R121**: "Trains run against a track's direction only between a crossover, or single track, and the next station or
  place where they turn back." Coming off single track, back against the station track to its platform, is that stretch.
- So the short turn is allowed, and no new row or question is needed.
- `docs/track-and-service.md` 2205-2215 agrees: a shunt "retraces the same track" and has a clause for a return that
  passes both switches. R27's own tests pin the same-track return on both-ways track (`wasm/turns_tests.rs`:2671-2685, :2785).
- On **both-ways** track the search offers the same turn already, as an ordinary move out of the shunt (`net/steps.rs`:71).
  Only a return onto **one-way** track is refused.
- **What is drawn:** the short turn. `travelled` (`shunt.rs`:514) cuts the drawn window with `reversal`, as the timetable does.

**Where the refusal came from.** T-8370 (c20035e68, 12-30, not published: its item is still in `changelog/next.json`).
Before it, `train_steps` offered this step after a shunt, and search and stored route agreed by reading. It added
`!rev && self.track_of(q).is_none()` (`net/steps.rs`:90) for another case: a train backing past its switch, against the
track, to a crossover farther out. The bar also catches a train coming off single track, where that can't happen: `Way`
goes Over, Crossed, and Crossed may not leave by another single (`stubturn.rs`:115-127).

**Against this reading:** the comment at `stubturn.rs`:374-376 says a shunt's way back "never exits onto a facing
wrong-way leg (e.g. at a Y junction)". That is about the `shunt_out` table, is no rule row, and the search didn't hold to
it before 12-30.

**Checked in `T-8546.md`:**
- Right: the two places that disagree, and the shares of time (10.94 s of the 11.29 s; the rest is its estimate).
- Wrong: that the return exists only because the track ends beyond. The step from the single onto the station track comes
  from the walk to the platform (`stubturn.rs`:371-406, :474), whatever lies at the single's other end.
- `T-8498.md` calls the scene's track double; the test lays it with `tracks = 1`, so single, as `T-8546.md` says.

## 2. Who is affected: nobody on the held saves
Read-only script on master's built WASM: `artifacts/trainworld/scratch/t8546/count.mjs`, with `an.mjs` to sort the result.
It reads each stored route's pieces and the stretch run on each.

| | |
|---|---:|
| Saves loaded / lines with a drawn route | 42 / 1,787 |
| Reversals on their routes | 285 |
| Short turns past a branch, away from the line's own stops, that come back at least one piece on the same track | 75, on 52 lines counted once per save |
| ... of these, turn measured from the switch they leave by (120, 160, 200 or 240 m exactly) | 70 |
| ... run on along the same track after the switch they are measured from | 5 |
| ... of those 5, onto one-way track against its way: **this task's shape** | **0** |

- The 5 are one line, "Line 4" in five saves of one Helsinki game. It turns 120 m past a branch and runs back onto both-ways
  single track, so both sides already agree on it. It shows a real line using the same-track turn.
- **Round trip and trains per hour:** no stored line changes under either fix.
- **Not counted:** (a) a return onto a *different* one-way track against its way; (b) lines that would pick this turn if
  routed again. For (b), most stored routes were chosen before 12-30, while the search still offered the turn, and none
  took it. The landing's `held-saves.mjs` would show any on load.

**In the one scene that has it** (t7163's, Z's platform picked against its track), the round trip is 1,488.7 s:

| | Search | Stored route and timetable |
|---|---|---|
| Today | 1,500.0 s | 1,488.7 s |
| Search fixed (this plan) | about 1,488.7 s | unchanged |
| Stored route changed (`T-8546.md`) | 1,500.0 s | 11.3 s longer, 0.8% fewer trains per hour; more with a longer dead end |

With the second fix, a line whose track runs on beyond the station with no end in reach would have nowhere legal to turn
(`free_turn`, `compile.rs`:1688) and would stop running. That breaks goal Saves 1 and "existing routes staying put".

## 3. The smallest model, if it is built
**Invariant: after a shunt, a train may take any step R121 lets it take, except on against the track it is already
running against.** `ways_along` already works out how the run stands; the search asks it, not a second test.

- `net/steps.rs#train_steps`: the bar on stub steps after a shunt reads the resulting `Way`. It refuses only a step that
  ends in `Owes` (against the track without having come off a single). `Crossed` (off a single) is offered. A step in
  `shunt_out` stays left out there, since `ShuntOut` offers it. Reword the comment above it to say this.
- Nothing in `shunt.rs` changes: `reversal` stays the only reader of a stored turn.
- A shared "may a shunt leave this way" function, as `T-8546.md` proposes, is not needed: the stored side has nothing to refuse.

**Why nothing simpler:** dropping the bar brings back T-8370's fault (`a_shunt_ends_at_its_own_switch`). Loosening the test
builds' price check hides real errors.

**Not settled by reading:** a second switch before the station, within the shunt's length, with a station that is no stop
of the run in between. The stored turn could be measured from the farther switch. The price check in the test shows it if so.

Rule rows: 0 added, 0 removed, 0 reworded. Goals: none made less true.

## 4. Readers (grep, 12-31)
**Of the step being changed**, all through `train_steps`, so they move together:

| Reader | Use |
|---|---|
| net/cycle.rs:1049 `Pass::next` | the route search |
| net/cut_off.rs:109, :440 | the "no way" proof, through `next` |
| net/opposed.rs:183 | through `next` with `from_shunt: false`: unchanged |
| wasm/reach.rs:44 | the reach tool |

**Of `shunts_from`** (owner `compile.rs`:1661, unchanged): net/steps.rs:99, shunt.rs:406.

**Of `shunt_starts`** (owner `shunt.rs`:396, unchanged). These would all move under the other fix:

| Reader | What it feeds |
|---|---|
| shunt.rs:411 `reversal`, :464 `shunt_shape`, :476 and :482 `steps_on_at` | everything below |
| net/cycle.rs:1896 (`entry_runs`), stubturn.rs:743 | stored price |
| net/cycle.rs:1781 | waiting on unbuilt track |
| service/build.rs:171 | timetable, and what is booked from it |
| wasm/polylines.rs:1170, wasm/snapshot.rs:518 (`line_windows`) | drawing |
| net/validate.rs:743, :1034, :1136; compile.rs:1689; invariants.rs:158 | whether a stored line is legal |
| vias.rs:100; wasm/route_search.rs:368 | waypoints; turns in route comparison |
| passing.rs:99, :160, :692; ring.rs:320; net/detour.rs:99; wasm/detour.rs:22; wasm/lines.rs:560 | lengths: passing tracks, loops, detours |

## Deletes
Nothing: no model is replaced.

## What the player will see
Nothing on today's lines. If you pick the platform trains reach only against its track, with single track beyond the station,
the line is routed by the short turn it is drawn with. With no track end in reach, picking it should find a route where the
search has none past that station today (by reading, not run).

**Not asked for:** none. No strings, no changelog item.

**Edit time:** ok. No new scan or search; one more step offered at such a switch. **Derived state:** none.

**Stops and waypoints:** both use the same search step, so nothing differs between them.

## 5. Order
After **t8498** (it has uncommitted changes in `wasm/stubturn_tests.rs` and `docs/track-and-service.md`). t8494b and t8355
don't touch `net/steps.rs`; t8494b changes `stubturn.rs`, which this only reads.

## Production files
- `trainworld/sim/src/track/net/steps.rs#train_steps`
- `trainworld/sim/src/track/wasm/stubturn_tests.rs#t5415_stub_turn_arrival_side#a_shunt_comes_back_off_single_track` (second one new, called from the first)

## Done
- **Test** (no new `#[test]`, so the count of unnamed tests doesn't rise): the track of
  `t7163_stop_click_reports_new_reversal_tier` (`wasm/stop_edit_tests.rs`:1499), line A, B, Z with Z set to the platform
  trains reach against its track. It must show that the search finds the route with the turn a shunt's length past the
  switch, and that the test builds' own price check passes. On master the same scene must fail that check; if it doesn't in
  2 runs, stop and report the shape needed. Then the same with the single track carried on far beyond Z: a route is found.
- `a_shunt_ends_at_its_own_switch` and `the_router_and_the_line_check_agree` keep their expected results.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5415`, then `test --full` (it can move routes). The landing
  runs `held-saves.mjs`: expect no changed route.

**Estimate:** about 40 minutes, a guess from the size (one condition, one test case); `landings.jsonl` holds no durations.
**Builder:** Gemini Neon.

VERDICT: simplest (closing is simpler still, and is the recommendation)
