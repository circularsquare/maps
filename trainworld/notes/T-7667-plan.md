# T-7667 plan: the Passing tracks button lays nothing where a branch is too close to join

One landing, T-7667 alone. By reading master 02e54d131, 2026-12-24 (T-7618, T-7726, T-7672 and T-7742 are in); nothing was run. Rust paths are under `trainworld/sim/src/track/`. Budget row: "Trip figures, sim", plus 1 screenshot.
T-7659 (loose outer tracks already there) is split off into notes/T-7659-plan.md. It caused four of the check's gaps, changes rule R82, and helps 7 stations on one save. This plan needs none of it.

## The rule
**The new tracks may stop at a junction only where they have room to bend onto the line before it. A walk that can't stop so is no walk, so nothing is laid.** R97 already says this ("... and join the line there"), so no rule row changes.
Room: 25 m for a track 4 m out, 39 m for one 10 m out (side platforms), on regular track; 21 and 33 m on tram track. Bare track ends stay as they are: there is no line to join.
Why refuse: joining the branch, running past it or laying one side only each leaves a track some trains can't use. Moving the branch moves placed track (Track goal 1).
Why nothing simpler: `meet_across` alone could refuse, but the price is worked out before the cut, so the button would show a price and then refuse. A trial edit for every price was dropped by T-3972 (45 ms a station, 200 at worst). The walk already holds the room, so one test in it answers for both price and edit.

## What the player sees

| Station | Now | After |
|---|---|---|
| Branch too close | Laid, loose there, no train can use it | Nothing laid. Grey button, hover "Passing tracks can't be laid at this station." |
| Same, but a crossover or joint before the branch leaves room for a shorter track | Laid, loose | Laid shorter, joined |
| Crossover with another platform close behind it, no room before it | Laid, loose | Grey button, as above |
| Every other station | | Same track, same price, same button |
| Tracks already laid loose | | Stay as they are |

## Steps
1. **One test** (`addtrack.rs`), new `Network::bend_fits(d, slot, room)`: whether the track in `slot` has `min_ramp_len` for the sideways gap to the track beside it (difference of `slot_off_m`; a new track copies its neighbour's bends, so the gap is the same all along). `meet_across` uses it in place of its own ramp lines.
2. **The walk** (`station_stretch`). It may stop at junction `j` only when `may_stop` is true. That covers all three ways out: the full reach ending at `j` (a cut can't lie within 7 m of it, so the window snaps to it), the early return where nothing carries on, and `last_plain`. False at the first two means `break`: `best_windows` then looks for the longest shorter reach that works, then the last good stop, else the button is refused. False at the third leaves the earlier `last_plain`.
   - One piece or none across `j` (`ports_at`, crossovers counted): true, as now.
   - Else lay the walk so far with `add_tracks_on` (each piece once, no tight check) and ask `bend_fits` of each new track on the last piece.
   - Room is `available.min(covered - platform)`, which the walk already has: back to the platform's edge, the last planned junction or the piece's end, whichever is nearest.
3. **The edit** (`meet_across`) returns a `Result`. No room is `PassingHere`, except for old saves (`free`), which skip the join as now. `loose_new` (the picture's `+`) never gets that far. After step 2 this should never fire; it keeps the edit from ever laying a loose track.
4. **The grey button.** `station_segment`, `station_stretch` and `station_add_quote` take `loose: bool`, which makes `may_stop` always true. `Network::passing_no_room(n)` (new, `passing.rs`): the station is allowed, the price is NaN, and with `loose` it isn't. So it is true only at stations that have a price today and lose it.
   - The wasm `passing_cost` gives `Infinity` where no station has a price and one has no room; NaN otherwise, as now.
   - `resolvePassingInfo`: barred when the price is there and not finite; new `noRoom` when it is `Infinity`. `upgradeCellState` is unchanged, so the Crowding panel and Build all keep leaving the station out.
   - `StationUpgrades.tsx` draws the button disabled when `noRoom`, as the housed waiting room is: name, then `issues.passingHere`.
5. **Docs.** `docs/track-and-service.md` "Passing tracks": a branch ends them only with room to join, else the last crossover or plain joint with room, else refused. `wiki/station-upgrades.md` "Passing tracks": they run on past crossovers (it still says they stop there), and can't be laid where a branch is too close to join.

## The check's gaps

| Gap | Settled |
|---|---|
| Platform strips: the price saw 4 m where the edit laid 10 m | Step 2 lays the walk with the same `add_tracks_on`, which carries the strip over joints |
| Planned junction partway along a piece | The walk already stops there with its place on the piece. `ports_at` lists the piece's two halves, so the far half counts as across even though it is the same piece. Nothing is cut to find out |
| `fed_by`, one-sided and deliberately loose tracks, built tracks joined in place | Not touched here: T-7659 |
| Test cap | No new test function. R97 has 5 of 5 named; new cases go into tests that exist |
| `held-saves.mjs` baseline | Not needed: saves load through `free` and `station_passing_state`, both unchanged. If the landing asks for it anyway, master's last result is 11 saves, 0 failures (notes/T-7618.md) |
| **Found now:** a tram test lays loose tracks beside a branch | In the table below; the earlier plan missed it |
| **Found now:** the full reach can end right at a branch without room (one-way double with side platforms: reach 37 m, needs 39) | The first way out in step 2 |
| A closed ring where both directions reach the same close branch | May refuse without need. Rare, accepted |

## Readers

| What | Read at |
|---|---|
| `station_segment`; `station_stretch`; `meet_across` | addtrack.rs:484, passing.rs:82; addtrack.rs:397; addtrack.rs:683 |
| `station_add_quote`; `station_add_ops` (a `Result` already) | passing.rs:75; passing.rs:84, wasm/crossings.rs:139 |
| `passing_quote` | wasm/upgrades.rs:156; tests offset_tests.rs:886, 1051, spread_tests.rs:2579, 2614, overtake/tests.rs:527 |
| `passing_cost` | wasm/upgrades.rs:113; tests in overtake/tests.rs, reach_tests.rs, spread_tests.rs:2838 (their NaN cases are stations not allowed, still NaN) |
| `resolvePassingInfo`, `PassingInfo` | upgradeRules.ts:22, 67, 77; read by StationUpgrades.tsx:65, CrowdingUpgrades.tsx:234-240 |

## Tests
**Changed expected results, for approval:**

| Test | Old | New |
|---|---|---|
| `wasm/offset_tests.rs` `t6571_passing_tracks_with_branch_keep_spacing_along_platform` (branch 30 m out, side platforms) | Laid, loose, state 1 | `assert_passing_refused`: no price, `PassingHere`, save unchanged. Its spacing check moves to a branch 45 m out |
| The singles drawn from the loose ends, in the same helper | On the button's tracks | On tracks laid by Add a track on each side of the station's piece, which stop loose at the branch the same way. State stays 1 |
| `wasm/spread_tests.rs` `t6570_passing_tracks_uncrossable_joints_and_fallbacks`, tram branch 10 m out | Laid, both station types | Refused, both |
| Same test, branch 30 m out | Laid, both | Island laid and joined (needs 21 m), side platforms refused (needs 33 m) |
| Same test, branch 100 m out | Laid, both | Same. Any other result that changes: stop and report |

**New cases in tests that exist:**
- `t7631_passing_tracks_join_before_a_branch_with_room`: an island station with the branch 30 m out is joined. Side platforms with a plain joint 10 m past the platform and the branch 30 m after it: no price and refused (without the carried strip there would be a price).
- `t6579_passing_tracks_end_joined_past_crossovers`: a crossover from 60 to 160 m with a branch at 170 m: the tracks end joined short of the branch, price equal to charge.
- `t7389_edits_near_blueprint_node_keep_all_track`: that same layout planned on constructed track, against its split twin.
- `app/src/game/upgradeEligibility.test.ts`: `Infinity` is `noRoom` and barred, in no bulk list; NaN is barred without `noRoom`.

**One count**, by a temporary test taken out after: on both saves in `checks/player-saves.json`, the stations where `passing_no_room` is true. In the same run, for T-7659: stations with a loose outer track at each stop of `fed_by`, and whether `bend_fits` there. Write both to notes/T-7667.md. The number is reported, the rule isn't tuned to it. The orchestrator first copies `player-big.save` and `player-typical.save` from artifacts/trainworld/perfbench/saves into the worker's scratch folder.

## Simplicity, edit time, state
- Track rules: 0 rows added, removed or reworded.
- **Edit time ok.** The walk is laid only at a stop with a switch: a few pieces, up to about 10 tries a side. The second, `loose` walk is only for a station with no price. Both run only while a station or Crowding panel is open, or on the click.
- **Derived state: none.** `Infinity` is worked out with the price each time.
- **Goals.** Track 4 (refusals): Anita was asked about that goal by name and said yes to the branch case (a-2026-12-24-6, "yes. kinda bad that trains cant use them"). Close stations: "i think its fine to refuse when stations are close together" (a-2026-12-17-70). No other goal is touched.

## Not asked for
Stations with no room for another reason (another station's platform, a slope) have no button at all today and keep none. Idea: the same grey button there too. It would also remove the `loose` switch of step 4. Only on her yes.

## Deletes

`meet_across`' own ramp lines, and the test asserts that expected loose ends. Old saves keep their own cuts, as now.

## Production files

- trainworld/sim/src/track/addtrack.rs#station_segment#station_stretch#station_add_quote#station_add_ops#meet_across#bend_fits (new)
- trainworld/sim/src/track/passing.rs#passing_quote#passing_ops#passing_no_room (new)
- trainworld/sim/src/track/wasm/upgrades.rs#passing_cost
- trainworld/sim/src/track/wasm/offset_tests.rs#check_passing_obstacle#t6571_passing_tracks_with_branch_keep_spacing_along_platform#t7631_passing_tracks_join_before_a_branch_with_room#t6579_passing_tracks_end_joined_past_crossovers
- trainworld/sim/src/track/wasm/spread_tests.rs#t6570_passing_tracks_uncrossable_joints_and_fallbacks
- trainworld/sim/src/track/wasm/addtrack_tests.rs#t7389_edits_near_blueprint_node_keep_all_track
- trainworld/app/src/game/upgradeRules.ts#PassingInfo#NO_PASSING#resolvePassingInfo
- trainworld/app/src/game/upgradeEligibility.test.ts#*
- trainworld/app/src/ui/inspector/StationUpgrades.tsx#StationUpgrades#UpgradeButton
- trainworld/docs/track-and-service.md
- trainworld/wiki/station-upgrades.md

Trees t5900, t7661 and t7691 also change `docs/track-and-service.md`; no open tree has the code files.

## Done
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/game/upgradeEligibility.test.ts`
- `node trainworld/checks/play.mjs start nyc --port <the brief's>`: a double track, a branch 20 m past a side platform station, its panel open; one screenshot of the grey button with its hover
- `node trainworld/checks/gates.mjs --change fix`

Changelog: nothing to add. The unreleased item "fixed passing tracks left unjoined next to a crossover or branch" (T-7631) becomes true with this. Strings: none new, `issues.passingHere` reused as a hover.
Estimate: 60 to 75 minutes (a guess; T-7631, the same functions, added 254 lines). Builder: Gemini Neon.

## For Anita
No track rule changes. A player sees: where a branch leaves too close to a station for passing tracks to join the line, the button is grey and says "Passing tracks can't be laid at this station." instead of laying tracks no train can use.
GOALS.md is hers. The line to offer for Track 4's list: "passing tracks have no room to join the line, because a branch or another station is too close".

VERDICT: simplest
