# T-8548: an ordinary line's last stop follows the circle you press

Plan, 2026-12-31, against T-8498's code (tree t8498, 1ee499022, plus its uncommitted guard in `passed_end.rs`). Nothing was run. Everything about the code is by reading; what needs a run is marked **check**.
Rust paths are under `trainworld/sim/src/track/`.

**One thing differs from the finding.** With Exact off and no Terminal the map never offers finding 1's press today. The sim lists the last stop's other circle, but the map filters it out:
`stopMarkers.ts` `buttonsFor` shows a normal line's circles only on a side with a lit circle, and only where that side has two or more. At a two-track station a last stop is a plain dot, as Anita asked 12-30 (T-8497:
"i kinda wanna just see a normal station dot there"). So finding 1 is a fault in the sim that no player can meet yet. **Mending finding 2 alone would open it to players** (the turned stop's neighbour platform), so both go in one landing.

For the same reason, the worry that lighting the turned stop "takes away the way to move the end back" doesn't hold: with no lit circle the map shows no circles there at all, only the dot. Nothing pressable is lost.

## 1. The rule, in a player's words

**A last stop shows the same circles as any other stop. The lit one is the platform its trains stand at, on that track's own arrow. Pressing another one moves the stop to that platform, and trains go on turning there as before.**

| | Circles shown | Lit | Pressing an unlit one | Pressing the lit one |
|---|---|---|---|---|
| Exact off, no Terminal | those of the lit circle's direction, where there are two or more; else the dot | the platform trains stand at | the stop moves there and trains turn there | the stop goes off |
| Exact on, no Terminal | every platform, by the ways its track runs | the same | adds a stop (R67); where the game chose the platform, moves it as above | the stop goes off |
| Terminal | turn back signs (R93), unchanged | the platforms in its list | adds it | takes it off |

Invariant in the code: **an end's platform `p` has one circle, and one function says which side it is on (`TurnEnd::circle`). Drawing, signs and clicks all ask it, with no question about Exact.** The stop itself keeps the side its trains come in by.

Nothing simpler works. Storing the pressed side (what `click_visit` does now) means trains must come in from past the station, and that is what stops the line. Without the new lit test in `station_platforms`, a stop turned round stays unlit.

Track rules: none added, none removed. R67, R93 and R48 keep their words. Waypoints: no change, a waypoint is never a last stop.

## 2. What changes

`wasm/platforms.rs`:

1. **`TurnEnd`** gets the side its trains come in by as a field, set in `at`, and a function `circle`: at a Terminal that side, else `circle_side` with the line's own Exact setting.
2. **`TurnEnd::under`** loses `own_arrow` and both Exact gates. It takes the end on the pressed side, else the one on the other side, if `circle` of the pressed platform is the pressed side. A press that names no platform (255) goes by the end's own side, as today.
   It returns the end alone, not a pair. This is Neon's simplification.
3. **`TurnEnd::clicked`** uses the end's own side in place of the `side` parameter.
4. **`line_turn_signs`** and the filter in **`station_platforms`** ask `circle` in place of their own copies of the same choice.
5. **`station_platforms`**, one loop over platforms in place of two:
   - The loop Exact lines use also serves a normal line's side with two or more platforms. Each platform's circle is lit by `plat_pin` for that platform, which already knows the shown side. It gets `end` itself, not a second `under`: only a Terminal's end has a list.
   - A normal line's first or last stop still skips a side, but the test is now "none of this side's platforms is lit", no longer "`line_plats` has none on this side". Ordinary ends give the same rows as today.
   - Where the stop is turned round, a two-way platform isn't listed beside it: its circle is on the side trains come in by, and pressing the other one would send trains past the station (`click_visit`), which can stop the line.
     In code: on a normal line, leave out a platform whose `circle` at an end on the other side isn't this side.
   - A stop that has no platform yet lights none on a normal line, as today (`matches_plat` would light the first one).
   - The parameter `plats` goes, here and in the four callers.
6. **`plan_click`, `reach_row`**: only the new shape of `under`.

`wasm/stop_places.rs`:

7. **`end_as_clicked`**: none where line `id` already ends at that station. Else a moved stop whose route can't be laid is stored with trains coming in from past the station, and pressing the old platform again doesn't bring the line back. The guard goes here, not in `new_end`, which `least_track` and `end_turned` read too.

The app doesn't change: `buttonsFor` then shows the lit circle's side by itself.

## 3. Readers (T-8498's code, by grep)

- `TurnEnd::at`: platforms.rs:95 (`shown_side`), :182 (`under`), :408 (`line_turn_signs`), :1834, :1845 (`station_platforms`). Owner of the end's side and circle: `TurnEnd`.
- `TurnEnd::under`: platforms.rs:1210 (`reach_row`), :1611 (`plan_click`), :1863 (`station_platforms`, goes).
- `TurnEnd::clicked`: platforms.rs:413, :1624.
- `circle_side`: platforms.rs:81 (`exact_places_for_side`), :94 (`shown_side`), :184, :411, :1846. The last three go over to `circle`.
- `shown_side`: platforms.rs:233, :235 (`lights`), `wasm/lines.rs:175` (`line_visits`). Unchanged.
- `station_platforms`: platforms.rs:388, :430, :450, :1203.
- `line_plats`: platforms.rs:385, :427, :445, :1203 go. The others stay: `net/store.rs:996`, `platgoal.rs:250`, `:267`, `runs.rs:1675`, `:1683`, `save/migrate_runs.rs:479`.
- `end_as_clicked`: stop_places.rs:811 (`put_stop`) alone.
- In the app: `stopMarkers.ts` `platsFrom`, then `buttonsFor`, `wholeStop`, `guessPlat`, `circleWords`, `askPlatReach`. They read rows and need nothing.

## Deletes

- In `TurnEnd::under`: `own_arrow`, the two Exact gates and the side it returned beside the end.
- In `station_platforms`: the second loop over platforms, `plats`, and the per-platform call of `under`.
- The two copies of "at a Terminal this side, else `circle_side`" (`line_turn_signs`, `station_platforms`).

No save change, nothing to convert.

## 4. Tests

No new `#[test]`: R67 already names as many tests as a row may have. The new case is a helper called from `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`.

**New case, both findings.** `scenes::straight(4, ..)`, tracks as laid (two each way), the last station so near the tracks' end that no crossover fits past it. The player's way there: Exact on, press the last station's circle whose arrow points to town, Exact off.
Premise: the line runs, and the stop's side is the one trains come in by, against that platform's track. It must show:
- listed at that station: the two circles pointing to town and no others, the pressed one lit (today: the other two, none lit);
- the hover of the unlit one says that it can be done and moves the stop; pressing it leaves the line running, the stop there, trains still coming in the same way, that circle alone lit; undo gives the first back;
- with the unlit platform's track made two-way before the line is laid, that platform isn't listed;
- the same press with its route refused (`REFUSE_PLACES`, as in `t7864`'s helper): the line stops, the pressed circle is lit, and pressing the first circle makes it run again;
- pressing the lit circle takes the stop off.

If the premise doesn't come up in 2 runs, stop and report the scene that is needed.

**Two old tests press a platform by the side trains come in, a circle nobody draws. The press changes, the expected results stay:**

| Test | Presses now | To press |
|---|---|---|
| `plats_tests.rs` `t6543_only_turning_ends_with_extra_room`, the step before the Terminal is bought | `(side, next)` | `(1 - side, next)`: the row `line_platforms` lists for `next`. The steps at the Terminal keep `(side, next)`, which is the sign drawn there. |
| `exact_tests.rs` `a_moved_end_is_passed_each_way` | `(1 - town, place)` | `(town, place)`, the listed row |

Both are two-track stations, so on the map even the listed row is a dot. They stay as tests of the sim's rule; the new case is the one a player can make. Any other changed expected result is a stop and a question.

**Must stay as they are:** `check_end_move` (rows of an ordinary end), `t5199_...`, `t6902_...`, `t7864_a_click_changes_one_stop`, `t5416_can_equals_click_and_dry_is_clean`.

**Done**, from the repo root:
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, and the gates the brief lists.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one game picture (`play.mjs`) of the new case's station with Exact off: two circles, one lit. It also **checks** this plan's reading of `buttonsFor`.

## 5. What the player will see

At a last stop on a station with several platforms each way, where trains turn on a track that runs back toward town, the map showed only a dot. Now it shows that track's circle lit, and one for each other platform whose track runs that way only. Press one and the stop moves there and the line keeps running.
Where no crossover fits for the platform pressed, the line stops and says why, and the hover warns first, as at any stop today.

**Circles more or fewer, all of it:** in that one case (Exact off, no Terminal, two or more one-way platforms in the lit circle's direction, trains standing against the track's way) the dot becomes two or more circles. Everything else looks the same: two-track ends stay a dot, ordinary ends keep the circles they have,
two-way platforms get none extra, and Exact lines and Terminals don't change. I'd say it doesn't wait for Anita: the task's goal asks for it, and ordinary last stops on such stations already show their circles.

## 6. Not asked for

- Should a last stop show the platforms of both directions with Exact off, so that a player can move it from one direction's tracks to the other's? Today that takes Exact stops or a Terminal, before and after this task. I'd leave it: she wants last stops to look like normal stops.

## 7. T-8371

- **Shared code:** `wasm/platforms.rs` `TurnEnd` (landing 1: `takes_one_off` only; landing 2: `at`, `clicked`, `lights`, `line_turn_signs`) and `station_platforms` (landing 2), and `plats_tests.rs`. Landing 1's real work is in `runs.rs` and the route search, which T-8548 doesn't touch.
- **Don't fold T-8548 into landing 1.** They share no fault, landing 1 waits for the words of R93 and is Opus work on how a list of one is read, and this one waits for nothing after T-8498.
- **Order: T-8548 first**, then T-8371's landing 1, then landing 2. If landing 1 is ready first it can go first: the only overlap is one line and the test file.
- **Landing 2's plan then reads:** its point 1 exempts a Terminal's last stop from the skip in `station_platforms`, which now asks for a lit circle. Its point 3 still holds: at a Terminal `circle` is the side trains come in by, so the arrow isn't taken for a sign and goes through `click_visit`.

## 8. Edit time, derived state, goals

No search is added. The circle rows cost about the same: one `TurnEnd::under` per platform goes, one `TurnEnd::at` per side of a normal line's last stop comes. A press asks `TurnEnd::at` once more at most. Nothing derived is stored.
Goals: none gets less true and no refusal is added.

## Production files

- `trainworld/sim/src/track/wasm/platforms.rs#TurnEnd#at#circle#under#clicked#line_platforms#line_turn_signs#line_platforms_against#line_platform_visits#reach_buttons#reach_row#plan_click#station_platforms` (`circle` new)
- `trainworld/sim/src/track/wasm/stop_places.rs#end_as_clicked`
- `trainworld/sim/src/track/wasm/plats_tests.rs#t4773_a_click_on_another_platform_moves_the_line_s_end_to_it#t6543_only_turning_ends_with_extra_room#a_turned_end_moves_to_its_neighbour` (the last one new, a helper)
- `trainworld/sim/src/track/wasm/exact_tests.rs#a_moved_end_is_passed_each_way`
- `trainworld/docs/track-and-service.md` (the paragraph "Where a line turns back, every platform on the side its trains arrive by has a button": say the rule of section 1)
- `trainworld/docs/ui-building.md` ("Platforms at a line's end", first paragraph: circles with Exact off and no Terminal)
- `trainworld/changelog/next.json` (one raw item through `tools/changelog.py add`: "a line's last stop shows which platform its trains use on wide stations, also where they turn on a track that runs the other way")

## 9. Estimate

About 45 minutes, a guess: T-8497 and T-8278, of about the same size in these functions, have no minutes in `landings.jsonl`. **Gemini Neon**: the mend is its own and small, and all but one of 122 stop tests passed with the core of it. Starts once T-8498 is on master.

VERDICT: simplest
