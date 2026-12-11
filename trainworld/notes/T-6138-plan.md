# T-6138 plan: automatic trains can come up one short

Written 12-11 against master 0dd266a5d, read-only, nothing run. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Source: notes/T-6118-diagnosis.md item 2.

## The rule a player hits
`auto_counts` -> `fleet_for` -> `clamp_auto` (world/settle.rs). `clamp_auto` lowers a headway line's count to `floor(limit x round trip / 3600)` (at least 1) whenever `headway x 1.005 >= 3600 / limit`, that is whenever the line asks for **no more** than its track's limit. Its doc and docs/track-and-service.md say "at the limit or within 0.5% of it"; the code also catches every slower headway.

Since T-2607 (11-06) a headway line runs `min(trains, round trip / headway)` trains (`running_paced`, net/service.rs): the train past what the headway needs waits at the ends, so the line's rate is its headway's whatever its count. `clamp_auto` dates from T-679 (10-19), when trains still ran back to back, and still counts them that way. So:

**A line on automatic trains runs one train short (a loop two), at a longer headway than set, when its headway is slower than its track's limit but the fewest trains for that headway, run back to back, would pass the limit:** `floor(limit x round trip / 3600) < ceil(round trip / (headway x 1.005))`. That is a band from the limit's headway up to about `round trip / floor(limit x round trip / 3600)`:
- short lines (few trains) hit it over a wide band: a 1011 s round trip under a 13.73 tph limit loses its 4th train for any headway from about 4:21 to 5:35 and runs 3 trains every 5:37 (T-6118's merge test, 21.93 tph where 22.5 was asked);
- long lines barely: 2000 s under a 4:00 limit, only 4:00 to about 4:08;
- the limit is the residual after other lines' rates (`Capacity::line_limits`), so a line sharing a busy trunk or merge is the one that meets it;
- every row and the weekends (`weekend_counts_in` uses the same `fleet_for`).
The panel predicts the same short count (`autoTrainsFor` in app/src/game/world.ts copies the condition), so it agrees with the sim and nothing looks wrong except the running headway.

## Player reports that sound like it (board/requests.json, notes/repeats.md, ARCHIVE.md; nothing names it directly)
- g183 (open), "Frequencies differ between periods for the same train count": headways look inconsistent between periods; "it did not do this before". Closest: two periods with the same headway and different round trips or limits can land one in the band and one out.
- report 1795022059-6d21d6e5 (11-18): "when adding trains or changing headways it does not work properly". Mostly buses (g093, fixed by T-3704), possibly also this.
- report 1794643454-cc3c7665 (11-14) and 1795866999-68b1a968 (11-28): limits feel too tight near capacity. Same feel (a line held below what the track takes), different cause.
- Nothing in repeats.md or ARCHIVE.md. Her 12-11 "people have reported similar sounding bugs" is the stronger evidence.

## Simplest model and invariant
**A headway line's count is lowered by its track's limit only when its headway asks for the limit or more trains an hour; a headway that asks less keeps the fewest trains it needs.**
- In `clamp_auto`: clamp only when the asked rate `3600 / headway` is at or above `limit` (to the same 1e-6 rounding the floor already uses) and within `AUTO_SLACK` above it, as T-679 decided. Below: return `want`. Far above: return `want`, as now (the panel warns, `trim_auto` drops whole waiting trains).
- Why that is enough: below the limit, `running_paced` caps the line at its headway's rate, so the extra train never reaches the track and nothing is held (`trim_auto`'s `short` stays 0).
- Why the clamp stays at the limit: a line asking exactly the limit, unclamped, runs the limit's rate, and the track reaches `FULL_RHO`, so the full-track mark and held messages fire (capacity/tests.rs `single_track_counts_never_exceed_unit_rho_after_fill`). That is the T-679 alert she asked to lose. Kept: "a typed 4:00 runs 4:07" (DECISIONS 2026-11-06).
- Nothing simpler: deleting `clamp_auto` brings back that alert. Clamping the headway run instead of the count (run at `max(headway, limit headway)`) would also fix short lines at the limit (below), but `running_trains` has no limits, and it is read by departures, timetables, `trim_auto` and `place_tph`. Too wide for this.
- Train-count lines and the averaged fallback at boundary counts like 11/12 (her 12-06, DECISIONS:195) are untouched: `clamp_auto` reads only headway lines.

## Changes
- **world/settle.rs `clamp_auto`:** the condition as above; the doc says when it binds and why a slower headway needs no clamp (T-2607's waits at the ends). **`fleet_for`:** doc line only.
- **app/src/game/world.ts `autoTrainsFor`:** the same condition, so the panel's prediction and cash check match the sim. This is a hand-synced second copy of one rule (it was one before); name it in the report for the code health review.
- **wasm/tests/fleet_tests.rs `clamp_auto_binds_only_at_the_limit`:** add the T-6118 case: a 1011 s round trip at 320 s under a 13.73 tph limit keeps 4 trains. Every existing assert there holds unchanged (checked by hand: 240/239 still clamp to 8, 2400 at 240 keeps 10, 300 at 240 gives 1, the rest are unclamped).
- **tests.rs `merge_waits_are_at_the_join`:** back to its premise: for both `flying` values, each line's HIGH `line_tph` is 3600/320 and the merge's rho is 22.5 x s / 3600. The T-6118 comment goes.
- **docs/track-and-service.md** "Headway mode", the T-679 sentence: clamped when the headway is the line's shortest or up to 0.5% shorter; a longer headway keeps the trains it needs, the time over waiting at the ends (T-2607, T-6138).

## Deletes
- tests.rs `merge_waits_are_at_the_join`: the T-6118 comment ("clamp_auto holds 3 trains") and the rho check read back from the lines' own rates, replaced by the fixed 22.5.
- `clamp_auto`'s old doc text ("at that limit or within AUTO_SLACK" over code that clamped all slower headways).
- Nothing else.

## Readers, from a search
- `clamp_auto`: world/settle.rs:205 (`fleet_for`); world.rs:38 (re-export); wasm/tests/fleet_tests.rs:22, :30-44; wasm/t1071_tests.rs:188 (uses it as its model, so it follows).
- `fleet_for`: world/settle.rs:211 (`auto_trains`, limit infinite: unaffected), :560 (`auto_counts`), :650 (`weekend_counts_in`); service/lattice.rs:531 (infinite: unaffected).
- `autoTrainsFor`: app/src/game/world.ts:445 (`restHeadwayStep`), :662 (`headwayTrains`), :722 (`headwayOfTrains`, limit 0: unaffected), :817 (`rowHeadwayTrains`), :973 (`typeRowWeekendHeadway`); app/src/ui/inspector/schedule.tsx:149, :201, :202.
- Not readers but the same "short" test (asked rate past the limit plus slack), unchanged: world.ts:661, :816; schedule.tsx:190, :227.
- Owner: `clamp_auto` is the one rule; `autoTrainsFor` is its app copy.

## What the player will see
A line on automatic trains whose headway is slower than what its track allows now runs that headway. Where it used to come up a train short, mostly short lines and lines sharing a busy trunk or merge, its train count goes up by one (a loop by two) at the next settle (load or edit), it runs the headway set instead of a longer one, and its running costs go up with the extra train. A headway at the track's limit still runs just over it (4:07 for 4:00), with no alert. No new text. One changelog item, area `scheduling --fix`: "Lines on automatic trains no longer run one train short when their track is close to full."

## Edit time
No new scan. `clamp_auto` stays O(1) per line and level inside the existing `auto_counts` loop. A settle may take one more `AUTO_ROUNDS` round where counts now rise; that's bounded by the existing cap.

## Derived state
None new. Counts are already worked out each settle from round trip, headway and limit.

## Production files
- trainworld/sim/src/track/world/settle.rs#clamp_auto#fleet_for
- trainworld/app/src/game/world.ts#autoTrainsFor
- trainworld/sim/src/track/wasm/tests/fleet_tests.rs#clamp_auto_binds_only_at_the_limit
- trainworld/sim/src/track/tests.rs#merge_waits_are_at_the_join
- trainworld/docs/track-and-service.md (Headway mode, the T-679 sentence)
- Overlap: tree t5900 edits app/src/game/world.ts (weekend functions near :285-:380 and :856), wasm/t1071_tests.rs, and docs/track-and-service.md (:1228-:1391); t6119 edits docs/track-and-service.md (:359-:376, :1626). Different places from these, so only a rebase.

## Done command, tests, fixtures
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (this moves counts and so capacity: her 12-08 rule).
- `npm run check --prefix trainworld/app`; no WASM build (the app change is TypeScript only).
- `node trainworld/checks/gates.mjs --change fix`
- Fixtures: `y_junction_with(.., headway_line)` as the merge test already uses; `four_minute_line()` (fleet_tests.rs) for the at-limit case.
- **Stop rules:**
  - `a_headway_at_the_track_limit_holds_no_train_out` and `a_part_train_is_not_marked_as_held` pass unchanged. If the first fails, its limit is a hair over 240 s and the 1e-6 rounding misses it: stop and report the printed `line_held` limit. Don't widen the tolerance or edit the test.
  - If `merge_waits_are_at_the_join` doesn't reach 3600/320 per line for `flying = true`, stop and report one printout of round_trip, line_trains, line_tph and `cap.line_limits` for both lines (the T-6118 diagnosis step 4 printout). Don't loosen the assert.
- Budget row "Trip figures, sim". The orchestrator runs the NYC figure diff at landing. T-679 found the real save had no headway lines on 10-19; if that's still true the diff shows nothing, and the merge test is the evidence.

## Odd old numbers
- `clamp_auto` itself: a T-679 rule written for back-to-back trains, left behind when T-2607 made headway lines wait at the ends.
- Still there after this, at the limit only: `floor(limit x round trip / 3600)` counts back to back, so a short line typed at exactly its limit can still run up to a train under it (worst where that product is just under a whole number). Moving the clamp to the headway run fixes it, but that touches every `running_trains` reader. Not worth a task unless a player meets it.

## Estimate
- Similar finished fixes: T-6115 (30 min from launch to landing, +10/-8 lines), T-6128 (41 min, +14/-4), both small sim rules with one test. This one is about 15 lines of code, two tests and one doc sentence, plus the `--full` suite.
- **About 40-50 min, Claude Opus.** This is sim fleet logic, not track geometry. A wrong call here would be quiet (a train count that looks plausible).

VERDICT: simplest
edit time ok
derived state: none
visible: some headway lines gain the train their headway needs; at the limit, unchanged
gaps: the app keeps a second copy of the rule (`autoTrainsFor`), named for the code health review; a short line typed exactly at its limit can still run up to a train under, which only clamping the headway run would fix
