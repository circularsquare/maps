# T-8140 plan

**Call made mid-build, 12-28 12:45 (orchestrator, to t8140):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t8140-T-8140-code-written-20261228124150990846-neon.md). Finish the tests, notes and changelog.

**Call made mid-build, 12-28 13:00 (orchestrator, to t8140):** Good work; one more game run is authorized for the look that's left. Cause of the miss: the button's name carries its price, so match it with a pattern that starts with 'Build at ends', and check that the locator finds exactly one button before you hover. Use the level scene in notes/T-8140.md. See, and picture: the single Terminal hover, the Build at ends hover, and the notice after buying, all agreeing. Then report with the pictures' full paths. If this run misses for a setup reason again, hand back and say what stopped it.

**From the check (12-28, notes/T-8140-check.md, PASS WITH FIXES). These count over the text below:**
- `terminal_whys` gives a row only for a line that runs after the dry run (`ls.ok`, runs not empty), as `line_run_rows` does; a broken line has no row.
- The button keeps the station and the version it was pointed at, and asks only while both are current, so choosing another station asks nothing.
- The question stays in the "wait" class like `upgradeCost`: `clockFollowUpOrder.ts` isn't touched.
- `stationEndWhy` stays where it is; only a pure helper goes into `endWhy.ts`.
- The typecheck is `npm run check --prefix trainworld/app`, and the builder may run it. No timing run on the big save by the builder.
- If the scene doesn't show it in two runs, stop and report the shape you need.

**Anita's yes, 12-28 ("yeah sure"); it counts over the text below:** "Build at ends" gets its named rows after all, as the text below plans them: one line for each station where no crossover fits, like "Elm St: No room to fit a crossover, so trains turn back on one platform." `CrowdingUpgrades.tsx` is touched, and `terminal_whys` takes a list of stations.

**Worth doing, one landing. It needs neither T-7763 nor T-8132 first.**
- **Yes, the sim can answer with the build's own function.** `set_station_upgrade` can already run inside `TrackApi::dry`. Inside it, `service::build_line` gives the line ends the settled game will have; the stop hover already uses it that way (`polylines.rs` `rows_after`).
- **One addition to look at:** "Build at ends" in the line's crowding table also builds Terminals. Its hover would name each station with no room, as "Elm St: No room to fit a crossover, so trains turn back on one platform." Both parts are existing strings (section 4).

This is from reading master at 2c950fc0a. I ran no game, build or test.

## 1. Model
**Invariant: the hover's sentence is the end reason left by a dry run of the click itself, read by the same page function as the notice after the build.**

- **Sim, new read `TrackApi::terminal_whys(nodes, lines)`:** in `dry(true, ..)`, call `set_station_upgrade(nodes, TERMINAL, true)`. For each given line, return the line and `EndWhy::code` of its two ends from `build_line`. If the edit is refused, return nothing.
- **`dry(true)`**, because the real edit also routes broken lines again (`Apply::Edit` in `world/history.rs`).
- **Page:** `stationEndWhy` takes these reasons in place of the lines' current ones. Circles, one-way lines, and staying silent when another line there has no reason therefore work as in the notice.
- **The page sends the lines that end there**, found by the helper behind `endWhys`. The sim needs no second idea of "ends here". No such lines: no question.

**Why nothing simpler works**
- Calling `leg_has_room` before the build skips what the build lays. A crossover laid for one line or leg can change the room for the next.
- Reading today's reasons can't tell: without a Terminal the reason is "no Terminal", or "trains turn past the station".

**Track rules:** 0 rows added, 0 removed. R36 (a preview is a dry run of the real edit) covers it.

## 2. When it is asked, and the cost
- **Asked** when the pointer comes onto a Terminal button that would build, once per station and world version. Moving off and back asks nothing. After an edit, the next pointer move asks again.
- **How:** the button keeps the version it was pointed at in its own state, set on pointer enter and move. `useClockQuery` asks only while that is the current version, with `reset` on so an old answer never shows. In `UpgradeButton` these hooks go above its early returns.
- **While waiting:** the hover is as today. When the answer comes, the open hover updates by itself (`tip.ts` watches `data-tip`).
- **A click doesn't wait.** The notice still says it afterwards.
- **`askSim.ts` isn't needed.** It is for map tools, where the pointer changes what is asked. Here it is one question per button, which `useClockQuery` handles, as it does for the prices beside it.
- **Worker order:** the "preview" class in `clockFollowUpOrder.ts`, like `removal`, which is also a dry run.
- **Cost:** the click's planning and network check, plus one `build_line` per line ending there. No pricing, no rebuilding of all services, nothing saved. Finding the station's lines loops over all rail lines (`plan_terminal_scissors_ops`), as the click does.
- **Not measured.** The builder times the question once on the big save, at the station where most lines end, beside the click itself, and reports both. If it takes longer than the click, stop and report.
- **Edit time:** nothing added to an edit. **Derived state:** none beyond the panel's last answer.

## 3. Every button that builds a Terminal
Found by grepping for the `stationUpgrade` edit; there are three senders.

| Button | Where | After |
|---|---|---|
| Station panel, Terminal | `StationUpgrades.tsx` `UpgradeButton` | the sentence |
| Complex's list, each station's Terminal | `TerminalButton`, which uses `UpgradeButton` | same, no extra code |
| Line's crowding table, one station's cell | `CrowdingUpgrades.tsx`, uses `UpgradeButton` | same, no extra code |
| Line's crowding table, "Build at ends" | `UpgradeMatrixRow`, own edit | one row per station with no room, all stations asked in one question, as the click builds them in one edit |
| Complex's shared upgrades | `ComplexUpgrade` | nothing: not used for Terminals |

## 4. What the player will see
- Point at Terminal at a station where no crossover fits. The hover says "No room to fit a crossover, so trains turn back on one platform." in place of "Trains turning here use both platforms. Turning capacity goes from 15 trains per hour to 30.", which would be untrue there. The built Terminal's hover already swaps the line this way.
- Price, upkeep and "Click to build" stay. The button still works.
- Where a crossover fits, or another line there turns on both platforms, nothing changes.
- **Strings, all reused:** `endWhy.noRoom`; for "Build at ends", `tripText.labelValue` ("{label}: {value}") with the station's name.
- Other reasons after a build ("A crossover is missing", with automatic crossovers off) stay out, as in the notice.

**Not asked for:** nothing else. If the named rows on "Build at ends" are unwanted, that part drops out alone.

## 5. After T-8132
It stays true without a change. T-8132 changes the search for a spot (`spot_on_piece`), which both the crossover placer and `leg_has_room` use. This plan calls the click and has no room rule of its own. Where T-8132 finds a place, the sentence goes from hover and notice together. Either can land first; no production file is shared, since this one doesn't touch `xo_room.rs`, `crossovers.rs` or `turn_end.rs`.

## 6. Readers and owners
- `stationEndWhy`: `StationUpgrades.tsx:95` (`terminalWhy`) and `:133` (the notice). It moves to `endWhy.ts` as the one owner, so `CrowdingUpgrades.tsx` can use it too.
- `endWhys`: `endWhy.ts` and `StationUpgrades.tsx:89`. Its test for "this run ends here" becomes the shared helper.
- `EndWhy::NoRoom`: decided only in `turn_end.rs` `end_turn`. Unchanged.
- `build_line`: `service/build.rs`; the new read is one more caller.

## Deletes
Nothing is replaced. `stationEndWhy` leaves `StationUpgrades.tsx` when it moves. No save change.

**Overlap:** tw/t7999 and tw/stack20 also change `protocolEdits.ts`; one added line here.

## 7. Production files
- `trainworld/sim/src/track/wasm/upgrades.rs#terminal_whys` (new)
- `trainworld/sim/src/track/wasm/crossover_tests.rs#t5208_mid_corridor_terminus_distant_turnback_and_aggressive_short_turn`
- `trainworld/app/src/workers/protocolEdits.ts`, `trainworld/app/src/workers/clockQueries.ts` (one entry each)
- `trainworld/app/src/game/endWhy.ts#endWhys#stationEndWhy`
- `trainworld/app/src/ui/inspector/StationUpgrades.tsx#UpgradeButton#terminalWhy`
- `trainworld/app/src/ui/inspector/CrowdingUpgrades.tsx#UpgradeMatrixRow`
- `trainworld/docs/track-and-service.md`, "Why an end uses one platform": the hover says it before the build too


## 8. Tests and done
- **Rust, extending t5208 (no new test).** Its station C has no room, and it already builds a Terminal there and checks for `NoRoom`.
  - Before that build, the read gives `NoRoom` for line 2, and the save is byte for byte the same after the read.
  - After the build, the settled ends' reasons equal what the read gave.
  - The same comparison at a station where a crossover fits: no reason, before and after.
- **Commands:** `agent_cargo.py test`, `agent_cargo.py wasm`, `checks/t5495-clock-msg-table.mjs`, `checks/typecheck.mjs`. The allowlist refuses the typecheck for Gemini, so the orchestrator runs it.
- **One game run** (`play.mjs`): t5208's layout. Hover, screenshot, click, and the notice says the same sentence. Then one hover at a station with room.
- **Changelog:** one item.
- **Goals:** none less true. No new refusal; the button stays clickable.

**Estimate:** about 60 minutes. T-8116 took 148, much of it on the line stamp, which this doesn't touch. **Builder:** Gemini Neon.

VERDICT: simplest
