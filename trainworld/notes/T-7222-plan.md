# T-7222 plan: draw refusals goal Track 4 doesn't list

**Her calls, 12-20 09:35 (a-2026-12-20-20, -21, -22):** the 30 km open-water limit stays and is now on Track 4's list (GOALS.md; T-7233 closed). A branch whose junction would sit beside another station's platform stays refused ("keep the refusal"). A branch clicked in the middle of a ramp stays refused too ("keep the refusal. it's fine as is"): drop the plan's move-to-the-ramp-end change. No ghost tag, no crossover-on-ramp task ("no, no"). Build only what is left of the plan.

**Call made mid-build, 12-20 08:48 (orchestrator, to t7232):** Heads-up: tree t6565 (T-6565) also changes sim/src/track/wasm/route.rs bundle_ends and declared it at launch. Only touch bundle_ends if deleting the dead outer-parting code really needs it, and then keep that change as small as you can. You are the shorter task, so you will likely land first and t6565 rebases on you; name the bundle_ends change in your report.

Read only, against master 78925cad2. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing was built or run. Advisor not called.

## Plan check (Neon, notes/T-7222-check.md)
Both gaps are right and are folded in below; its line numbers are refreshed in Readers.
- **The walk's spot must be one `split_plan` accepts.** `split_plan_in` first snaps a cut to a piece boundary within 2 m, then refuses it within 1 m of a ramp, so 1.1 m past a ramp could snap back onto it. The snap and ramp test move into one helper both use (Changes), and a ramp reaching the node ahead puts the spot on that node.
- **A slide off a ramp with no station has no station to name or blame.** It returns no reference point, so `route_op_as` doesn't count that end as at a station (`at_station`, read by `short_end` for bridge refusals), and its 16-piece guard names the clicked piece.

## For Anita first
- **Question (goal Track 4).** Track 4: "A track you draw is refused only in these cases: ... curve too tight, slope too steep, ground track over water, not enough money." Your 11-02 call (T-1930, DECISIONS.md) refuses viaducts and cut and cover over more than 30 km of open water ("Dover Strait and Tsugaru stay refused"), and Track 4 doesn't list it. Remove the 30 km limit (bridges of any length, priced per km as now; bored tunnels already have none), or keep it and add it to Track 4's list? I'd remove it. Filed as a-2026-12-20-20; T-7233 waits for it.
- **Question (reading of Track 4).** Track 4 lists "it intersects with a platform". A branch whose junction would sit beside another station's platform (inside its length plus 5 m on a platform's own track, plus 1 m on the others) stays refused. I count that as this case and give it that case's message, "A platform blocks this track." The other choice is to move the branch on past that whole station. I'd keep the refusal. Filed as a-2026-12-20-21.
- **Differs from "built where you click".** A branch clicked on a ramp starts where the ramp ends, in the way you draw, up to the ramp's length away (about 200 m a level, 400 m on high-speed track). A junction can't sit on a slope in the game. The ghost shows the moved start before you click. In a-2026-12-20-21 as a Track 5 question.

## The four refusals
| Refusal | Raised in | Verdict |
|---|---|---|
| `BranchNoRoom` | wasm/draw.rs `branch_end`, after the slide past a platform (`locate_or_stop` stops at a junction, at a station's node, or in another station's clearance) | Junction part goes: the branch starts at that junction, as a click on it does. The rest is Track 4's platform case, raised as `TrackPlatformBlock`. This landing |
| `SplitRamp` | wasm/draw.rs `on_ramp_end` (route ends), wasm/route.rs `drawn_tail_merge`, wasm/draw.rs `part_route` | Goes: the junction moves along the clicked track to where the ramp ends. This landing |
| `StrokeTooShort` | wasm/draw.rs `part_route` only | No player meets it: `part_route` runs only for outer-pair parting, off since T-5255 (`route_outer_parting` false at wasm.rs:470; `set_route_outer_parting`, draw.rs:477, has no caller in app/ or any test, and with it off every pick is side by side). Goes with that dead path: T-7232 |
| `WaterTooLong` | net/validate.rs `check_edge` | Can go (the bridge is laid and priced as now), but it reverses your 11-02 call: T-7233, after a-2026-12-20-20 |

## Landings
1. **T-7222 (this plan):** where a branch's junction goes. 85-95 min, Gemini Neon.
2. **T-7232, {after:T-7222}, "Delete the unreachable outer-pair parting":** `part_route`, `PendingSplit`/`pending_splits`, `plan_flying_split` and `LinkJoin::Split` (wasm/flyover.rs), the side-by-side-false branches of wasm/route.rs `bundle_ends` and `end_target_offs` (its `parted` flag), `route_outer_parting` and its setter, the `allow_outer_parting`/`outer_parting` parameters and `paired_outer` (net/conns.rs), `Issue::StrokeTooShort` with its arms and `issues.strokeTooShort`, and the parting paragraph of docs/track-and-service.md. A refactor, nothing visible. About 40 min, Neon. Same files as landing 1, so after it.
3. **T-7233, waits on a-2026-12-20-20:** delete `WaterTooLong`, `bridged_water`, `bridged_water_through`, `bridged_water_beyond` (their only reader is the check), `WATER_SPAN_MAX`, the arms in world/history.rs `recheck_issues`, wasm/rebuild.rs `culprits`, wasm/copy.rs `named`, `issues.waterTooLong`, the "Long water" bullet of docs/track-and-service.md, the wiki water page's line and the DECISIONS.md 11-02 entry (rewritten as replaced). About 25 min. If she keeps it, no code: Track 4's list gains the case (her edit).

## Simplest model and invariant
- **Invariant:** `branch_end` puts a branch's junction at the first spot along the clicked track, from the click in the way the branch leaves, where a junction can stand: off any ramp, 5 m from a node, clear of every platform. A node met on the way is such a spot. A draw from track is then refused only where a platform covers every spot before the next station.
- **One owner.** The walk that already slides a branch past a platform (`locate_or_stop`) also steps off ramps and stops at junctions. `on_ramp_end`'s refusal becomes a second pass through that same walk. Nothing is stored, so nothing needs repair.
- **Why nothing simpler works:**
  - A junction on the ramp itself: a node has one height (in fifths of a level), and each half of a cut piece fits its height again from its corners. Cutting a ramp would re-lay its heights and move placed rails (goal Track 1). Storing each track's height profile, as its sideways offsets are stored, would allow it, but that's a save-format change of its own.
  - Keeping the junction refusal: it isn't a Track 4 case, and the junction is on the clicked track and already takes a branch when clicked directly.
  - Sliding past the next station: the branch would start beyond a whole other station.
- **Track rules: 0 rows added, 0 removed, 0 rule texts rewritten.** The move along the clicked track is the only sane reading of Track 4 and Track 5 once a junction is a node, and the platform slide it extends has no row either. R5's "clicked end" is about sideways position (its tests t6114, t6417, t6433). **R11**'s check column names the new ramp test (the gate wants a row for each new track test); its rule text stays.

## Changes
- **net/paths.rs `split_plan_in`:** its boundary snap and ramp test become one helper, `split_spot` (the chainage a cut at `s` really lands on, or `SplitPoint`), which `split_plan_in` calls unchanged in effect.
- **wasm/stroke.rs `locate_or_stop`**
  - A spot it would return as a split goes through `split_spot`; one on a ramp, or snapped onto one, moves on in the slide's way past the ramp's end (and past any piece boundary within the snap that would pull it back), and is tested again. Where the ramp reaches the node ahead, the spot is that node (`over` 0, so `Loc::Node`), never a step past it.
  - Without a pick, a node with other than two ports and no platform is the spot (`Loc::Node`), no longer an `Err`. Station nodes and bare ends behave as today. Doc comment updated.
- **wasm/draw.rs `branch_end`**
  - End::Edge arm: a click on a ramp that no station's clearance reaches slides too (the click is the target, no station excluded), so the walk and the clearance checks after it apply. That slide returns no reference point: the end is not at a station, and the branch leaves forward because the slide's way already comes from the stroke.
  - The refusal after the walk becomes `TrackPlatformBlock` naming the station in the way: the reach `hit_on_edge` found, or the station node the walk stopped at. The 16-piece guard names the clicked station, or with none `SplitPoint` on the clicked piece (a ramp-only slide stops at the first node, so no player meets it). `n` only fed the old refusal.
- **wasm/draw.rs `on_ramp_end`** goes. Where it ran (wasm/route.rs `route_op_as`, both ends) and at the end of `resolve_plain_ends`, an End::Edge still on a ramp after `back_on_bare`/`split_room` goes through `branch_end` again, and its returned pick and reference point are used as the first pass's are.
- **wasm/route.rs `drawn_tail_merge`:** its ramp refusal goes; `resolve_plain_ends` no longer returns a ramp spot.
- **wasm/draw.rs `part_route`:** its `SplitRamp` becomes `SplitPoint` (what `split_plan` returns there; T-7232 deletes the function).
- **net.rs `Issue`:** `SplitRamp` and `BranchNoRoom` go, with their arms in wasm/copy.rs `named` and wasm/rebuild.rs `culprits`.
- **app/src/game/issues.ts `TEXT`:** both entries go. Keys: `node trainworld/checks/l10n.mjs drop issues.splitRamp issues.branchNoRoom`.
- **docs/track-and-service.md** "Branching from a station": the refusal and ramp sentences become the invariant, naming `TrackPlatformBlock`. The parting paragraph's `SplitRamp` mention becomes `SplitPoint`. **docs/track-rules.md** R11 check column. **DECISIONS.md**, track: a branch clicked on a ramp starts where the ramp ends, because a junction is a node with one height.
- **Changelog:** one item, track area (`tools/changelog.py add`).

## Readers (grep, file:line), with the owner
- `locate_or_stop` (owner wasm/stroke.rs:560): wasm/draw.rs:1523.
- `branch_end` (owner wasm/draw.rs:1298): wasm/route.rs:1118, :1125; wasm/draw.rs:1213 (`resolve_plain_ends`), :1320, :1520; wasm/spread_tests.rs:1787.
- Its reference point (`from_a`/`from_b`): wasm/route.rs:1138 (`at_station`), read at :1344 (`short_end`); `leave_away`.
- `split_plan_in` (owner net/paths.rs:568): through `split_plan`/`split_plan_at`, every split; the helper changes no result.
- `on_ramp_end` (owner wasm/draw.rs:1630): wasm/route.rs:7 (use), :1120, :1133.
- `resolve_plain_ends` (owner wasm/draw.rs:1199): wasm/route.rs:697; wasm/crossings.rs:490 (wants two node ends, unaffected).
- `Issue::SplitRamp` (owner net.rs:1006): wasm/draw.rs:606, :1637; wasm/route.rs:770; wasm/rebuild.rs:940; wasm/copy.rs:85; app/src/game/issues.ts:65; key `issues.splitRamp` (en.json, every language, context.json).
- `Issue::BranchNoRoom` (owner net.rs:1038): wasm/draw.rs:1522; wasm/rebuild.rs:960; wasm/copy.rs:91; app/src/game/issues.ts:109; key `issues.branchNoRoom`.
- `Issue::TrackPlatformBlock` (owner net.rs:953, gains a raiser): net/validate.rs:189, :196; world/reroute.rs:687; world/history.rs:496; wasm/rebuild.rs:957; wasm/copy.rs:91; app/src/game/issues.ts:47; wasm/tests/platform_tests.rs:312, :314, :325. None reads it as "crossing only".
- No app code, check or test names `SplitRamp` or `BranchNoRoom` besides those (grep of app/src, checks, sim tests).

## Deletes
- wasm/draw.rs `on_ramp_end` and its import in wasm/route.rs.
- `Issue::SplitRamp`, `Issue::BranchNoRoom` and their arms (wasm/copy.rs `named`, wasm/rebuild.rs `culprits`).
- issues.ts entries `SplitRamp`, `BranchNoRoom`; keys `issues.splitRamp`, `issues.branchNoRoom` everywhere (`l10n.mjs drop`).
- The ramp refusal in wasm/route.rs `drawn_tail_merge`.

## What the player will see
A branch drawn from the middle of a ramp is now built: it starts where the ramp ends, in the way you are drawing, and the ghost shows that start before the click. A branch drawn from a platform where a junction sits just past it now starts at that junction. Both were refused before. A branch whose start would sit beside another station's platform is still refused, now with "A platform blocks this track." No other track moves.

Player text (reused or retired, nothing new):
- "Can't branch off a ramp. Use a flat stretch of track." -> gone
- "Track cannot branch off just past this platform, because a junction or another station is too close." (and its tram form) -> "A platform blocks this track." (reused, T-6945's)

## Not asked for
- Should a tag on the ghost say why its start moved ("Starts where the ramp ends")? I'd leave it out: the ghost already shows the start.
- A drawn crossover clicked on a ramp is still refused ("Too close to the end of a piece of track, or on a ramp."), the same fault in another tool and not one of the four. Move its ends off the ramp the same way, as its own task? I'd say yes.
- Idea: junctions on ramps where you click, by storing each track's height profile on the track as its offsets are. Bigger, a save-format change; then no ramp slide at all.
- Idea (consistency, no visible change): a test that lists each refusal a track draw can return beside the Track 4 case it is, so a new one with no case fails. Close checks found these by name four times (T-6534, T-6576, T-6779, T-6492).

## Edit time and derived state
- **Edit time ok.** The walk stays local: at most 16 pieces, one ramp check per spot, once per stroke end per preview, as today. No whole-world scan, no skipped cache, no whole-save work.
- **Derived state: none.**

## Production files
- trainworld/sim/src/track/net/paths.rs#split_plan_in#split_spot
- trainworld/sim/src/track/wasm/stroke.rs#locate_or_stop
- trainworld/sim/src/track/wasm/draw.rs#branch_end#on_ramp_end#resolve_plain_ends#part_route
- trainworld/sim/src/track/wasm/route.rs#route_op_as#drawn_tail_merge
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/wasm/rebuild.rs#culprits
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/i18n/ messages, sources and context.json (only through `l10n.mjs drop`)
- trainworld/sim/src/track/wasm/ramp_tests.rs#t7222_a_branch_off_a_ramp_starts_where_the_ramp_ends
- trainworld/sim/src/track/wasm/edit_table_tests.rs#Edit#branch_off_a_station
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md (R11 check column), trainworld/DECISIONS.md

## Tests, fixtures, done
- **New, wasm/ramp_tests.rs `t7222_a_branch_off_a_ramp_starts_where_the_ramp_ends`** (cited in R11): a single drawn from a free end at level 0 to one at level 1, so it has one ramp (`geom::profile_ramps` finds it, as wasm/t4112_tests.rs `t6145_a_point_on_a_ramped_curve_moves_no_rail` does). A branch clicked at the ramp's middle, no pick, heading off to one side: laid; its junction is on the clicked track at least 1 m past the ramp's end in the drawing direction, or at the ramp's end node; rails before and after match (`snapshot_rails` / `assert_rails_kept`, wasm/offset_tests.rs). The same with the ramp click as the stroke's far end.
- **wasm/edit_table_tests.rs `branch_off_a_station`:** a new edit, a branch clicked on the station's platform track with no pick, heading as `Branch` does. New rows on `Shape` layouts (2 and 4 tracks, each template, `Past::Joint(30)`): that edit twice (the second must start at the first one's junction), then `Undo` twice; and twice, then `RemoveStation`. All `Laid`; the table's own rail, I5 and line checks run on them.
- **Stop rules:** an existing test that expects a refusal and now gets a laid track, or a rail-kept assert that fails, means stop and report (trainworld/CLAUDE.md, a failing test). If the second branch in the table doesn't land on the first's junction in 2 runs, stop and report the layout.
- **Done:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
  - `node trainworld/checks/l10n.mjs drop issues.splitRamp issues.branchNoRoom`, then `node trainworld/checks/i18n.mjs`
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "Trip figures, sim" without `--full`; no NYC figure diff (draws only, no route or service change). The orchestrator may look at a ramp branch on 8800 after landing.

## Estimate
- **Similar finished work (launches.jsonl to landings.jsonl):** T-6170, a branch slid past a station's curve, 96 min (+206/-92); T-6779, a refusal deleted, 104 min (+110/-69); T-6534, 35 min (+2/-7).
- **T-7222:** about +150/-60 lines with the tests: **90-100 min, Gemini Neon** (the check's two fixes add about 5-10). T-7232 about 40 min, T-7233 about 25 min, both Neon.

VERDICT: simplest
