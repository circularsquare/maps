# T-7222 plan: a branch past a platform may start at the junction already there

Written against tw/t7227 (rebased on master 766e6ae1d). None of the files this plan edits differ on master except draw.rs, route.rs and net.rs, which T-7227 shifts. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing was built or run.

## What is left
**Little, but not nothing: one small code change (about 45-55 min) and one line for GOALS.md.** The task doesn't need splitting.

| Refusal | State |
|---|---|
| `StrokeTooShort` | Gone (T-7232) |
| `WaterTooLong` | Stays, already on Track 4's list. Her words: "keep it, this is intentional. add it to list" |
| `SplitRamp` | Stays, no code change. Her words: "keep the refusal. it's fine as is." Track 4 doesn't list it yet (question below) |
| `BranchNoRoom`, another station's platform in the way | Stays. Her words: "keep the refusal." The ask she answered counted it as Track 4's "it intersects with a platform", with the message "A platform blocks this track." |
| `BranchNoRoom`, a **junction** in the way | **Not covered by her answers and not on Track 4's list. This plan removes it** |

If the junction case is judged too rare to build, the task shrinks to the GOALS.md line, but goal Track 4 then stays untrue for it.

## For Anita first
- **Question (goal Track 4).** Track 4 says "A track you draw is refused only in these cases", and a branch on a ramp isn't one of them, though you kept that refusal on 12-20. Add this line to the list? "it would branch off a ramp". The build doesn't wait for this, but Track 4 can't be marked achieved without it.
- **No goal gets less true.** The plan adds no refusal and removes one.
- **Nothing here differs from what she asked.** The earlier plan's move to the end of a ramp, the ghost tag and the crossover-on-ramp task are all dropped.

## Simplest model and invariant
- **Invariant:** a branch that slides clear of a platform starts at the first place on the clicked track where a click would be accepted. A junction already there is such a place. Only a platform stops the slide.
- **When a player meets the refusal today:** only when the click names no single track.
  - One case is clicking the marker of a station in the middle of a piece. `joinPoint` looks only at pieces that end at the node, so it finds none.
  - The other is double or wider track zoomed out until its rails are under 1 px apart (`railHit`'s `same`).
  - With a track named, `locate_or_stop` already accepts the junction or follows that track through it.
- **The change makes both kinds of click agree.** One walk (`locate_or_stop`) stays the only owner, with no new stage and nothing stored.
- **Why nothing simpler works:**
  - Rewording the message leaves a refusal Track 4 doesn't list.
  - Sending a track from the app for station clicks would invent a pick the player didn't make, and the zoomed-out case would remain.
- **Track rules: 0 rows added, 0 removed, 0 reworded.** Starting at a junction is the plain reading of rows already there. The test goes into `branch_off_a_station`, which R91 already cites.

## Changes
- **wasm/stroke.rs `locate_or_stop`**, for a walk with no named track, at a node without a platform:
  - Three or more ports: the answer is that node (`Loc::Node`), even if the clearance reaches a little past it. No step beyond it, because there the way on is ambiguous.
  - One port: `Loc::Loose`, as the named-track walk already answers.
  - Two ports: walks on, as now.
  - `Err` is then only a station's node or the 16-piece guard. Update its doc comment.
- **wasm/draw.rs `branch_end`**, the match after the walk:
  - The arm that turns an `Err` at a bare end into a node goes, since `Loc::Loose` covers it.
  - The remaining refusals become `TrackPlatformBlock`, naming the station in the way: the one `hit_on_edge` returns, or the station node the walk stopped at. The 16-piece guard names the clicked station and never passes `u32::MAX` on.
- **net.rs `Issue`:** `BranchNoRoom` goes, with its arms in wasm/copy.rs `named` and wasm/rebuild.rs `culprits`.
- **app/src/game/issues.ts `TEXT`:** the `BranchNoRoom` entry goes, and its key through `l10n.mjs drop`.
- **docs/track-and-service.md**, "Branching from a station": the "Refused where a junction..." sentence says instead that the branch starts at a junction it meets, and is refused only where another station's platform is in the way (`TrackPlatformBlock`) or on a ramp.
- **Changelog:** one item, track area, `--fix`.

## The old check's findings
- **2 m snap near a ramp's end:** no longer applies, because nothing moves off ramps.
- **A slide with no station to name:** no longer applies, because every slide now starts from a station. Its warning about `u32::MAX` still does, and is in Changes.
- **Line numbers:** refreshed below.

## Readers (grep on tw/t7227), with the owner
- `locate_or_stop` (owner wasm/stroke.rs:560): wasm/draw.rs:1489 only.
- `branch_end` (owner wasm/draw.rs:1264): wasm/draw.rs:1179, :1286, :1486; wasm/route.rs:1100, :1107; wasm/spread_tests.rs:1986. `net/edit.rs:430` is an unrelated function of the same name.
- `resolve_plain_ends` (owner wasm/draw.rs:1165) drops any refusal with `.ok()`: wasm/route.rs:679; wasm/crossings.rs:496. The second returns early unless both ends name a track (:490), so it can't meet the change. The first can now get a junction node where it got nothing.
- `Issue::BranchNoRoom` (owner net.rs:1060): wasm/draw.rs:1488; wasm/copy.rs:91; wasm/rebuild.rs:955; app/src/game/issues.ts:108; docs/track-and-service.md:722; key `issues.branchNoRoom` in en.json, context.json and every language's messages and sources. No check or test names it.
- `Issue::TrackPlatformBlock` (owner net.rs:974, gains a raiser): net/validate.rs:189, :196; world/history.rs:495; world/reroute.rs:699; wasm/copy.rs:91; wasm/rebuild.rs:952; app/src/game/issues.ts:45; docs/track-and-service.md:1139; wasm/tests/platform_tests.rs:312, :314, :325. All read it as "this station is in the way", which stays true.
- `Issue::SplitRamp`: untouched (wasm/draw.rs:1603, wasm/route.rs:752).

## Deletes
- `Issue::BranchNoRoom` and its arms in wasm/copy.rs `named` and wasm/rebuild.rs `culprits`.
- The bare-end `Err` arm in wasm/draw.rs `branch_end`.
- The issues.ts entry `BranchNoRoom` and the key `issues.branchNoRoom` in every language.
- No old model is kept, and saves aren't involved.

## What the player will see
Click a station and draw a branch where a junction sits just past the platform: the branch now starts at that junction, as it does if you click the junction itself. Before, it was refused. A branch that would start beside another station's platform is still refused, with different words. A branch on a ramp is refused exactly as before. No placed track moves.

Player text (nothing new):
- "Track cannot branch off just past this platform, because a junction or another station is too close." -> "A platform blocks this track." (reused)
- "Track cannot branch off just past this stop, because a junction or another stop is too close." -> "A platform blocks this track." (reused)

## Not asked for
- **A branch near a planned junction.** Built track now keeps planned junctions as marks on the piece instead of cutting it. From reading, a branch that lands under 5 m from such a mark, but not exactly on it, is refused with "Too close to the end of a piece of track, or on a ramp." (`cut_at`, wasm/draw.rs:113). Near a built junction the start slides clear instead. Should this become its own task, so planned and built junctions act the same? I'd say yes, starting with one failing test. It touches both the walk and direct clicks, so it doesn't belong in this landing.

## Edit time and derived state
- **Edit time ok.** The walk stays at 16 pieces at most, once per stroke end, and now stops sooner at a junction. No world scan, skipped cache or whole-save work.
- **Derived state: none.**

## Production files
- trainworld/sim/src/track/wasm/stroke.rs#locate_or_stop
- trainworld/sim/src/track/wasm/draw.rs#branch_end
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/wasm/rebuild.rs#culprits
- trainworld/sim/src/track/wasm/edit_table_tests.rs#Edit#branch_off_a_station
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/i18n/context.json
- trainworld/app/src/i18n/messages/en.json (this and the other languages' messages and sources only through `l10n.mjs drop`)
- trainworld/docs/track-and-service.md

**Overlap:** start after T-7227 lands. Tree t5900 also changes net.rs. T-7228 will change the tail merge in route.rs, which this plan leaves alone.

## Tests, fixture, done
- **Fixture:** wasm/edit_table_tests.rs `Shape`, outer template, 2 and 4 tracks, `Past::Fork(8)`. The platform ends 8 m before a built fork, so its 5 m clearance ends 3 m short of the fork, inside the 8 m within which the walk takes a node.
- **New rows in `branch_off_a_station`**, using a new `Edit` that clicks the station with no track named and heads past the fork to the free west side, the mirror of `fork`'s own branch at (350, -700):
  - The branch is laid and one of its ends is the fork's node. Then `Undo`, and in another row `RemoveStation`.
  - The same stroke drawn the other way, ending on the station.
  - The table's own checks cover placed rails, gaps and line breaks.
- **First run, before the fix:** the new rows must be refused with `BranchNoRoom`, and the same stroke clicked on the fork itself must be laid. If either doesn't hold in 2 runs, stop and report the shape needed.
- **Platform refusal:** no new test. The check stays and only its name changes. The worker confirms by reading that both remaining refusals name a real station.
- **Stop rule:** an existing test that expected a refusal and now gets track, or any rail-kept failure, means stop and report.
- **Done:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `node trainworld/checks/l10n.mjs drop issues.branchNoRoom`, then `node trainworld/checks/i18n.mjs`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "Trip figures, sim" without `--full`. No New York figure diff, because no route or service code changes. No game run, so no master result is needed for one.

## Closing the task
- Goal Track 4 after this: the four refusals the task names are gone, listed, or (the ramp) waiting on the question above.
- Don't ask her to mark Track 4 achieved yet. `SplitPoint` ("Too close to the end of a piece of track...") can still refuse a branch on a very short piece or near a planned junction, and no task holds that unless she says yes above.

## Estimate
- **Similar tasks, launch to landing:** T-6534 35 min (+2/-7), T-7232 44 min (+78/-332, an issue and its string deleted), T-7261 75 min (+41/-13).
- **T-7222:** about +45/-25 lines by hand, plus the dropped strings: **45-55 min, Claude Opus.**

VERDICT: simplest
