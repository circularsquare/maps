# T-7751 landing 3: count first, then plan

Track lead, 12-28 night, by reading master d5cd9ee98. Nothing was run. **This is a count, not a plan: no production code changes and nothing lands.** Paths are under `trainworld/sim/src/track/`.

## Closed without landing 3 and without the promise fix (track lead, 12-28 night)

From the builder's print and three scenes (end of `T-7751-count-l3-result.md`) and the code; nothing run by me. It replaces the first two points of the next section.

- **Landing 3 isn't built.** In all three scenes on today's code a stop click has nothing left to lay. Lines from older games get their crossover at their next stop click.
- **The promise fix isn't built either.** The promise is wrong in 52 of 75 rows and the crossover goes unused in 22, but no player gets a wrong result from it, and the fix makes nothing simpler:
  - The promise is never shown or stored. `lay_input` (`wasm/turns.rs`) measures the line again after laying, takes off what doesn't save enough, and never offers a refused spot twice. `check_detour_offer` offers only what it measured on the laid track. So all 75 lines run as they would without the promise.
  - Asking about the turn's own way in and out can only happen once a trip is found. The question on any way must stay for turns on ways the search dropped (`turns_on`), so there would be two questions where there is one now, in `net/cycle.rs` and `net/propose.rs`.
  - It does nothing for the 22. Those need the placer to follow `stub_walk`'s limits too, and why they go unused isn't proven.
  - What it could save is time: one or more extra rounds when such a line's stops are edited. Not measured by itself.
  - Take it up again if a player's stop click is slow for this reason, or a player gets a crossover their trains don't use. The design is ready: walk outward from the stop over the pieces this turn's train comes in on and goes out on again, piece by piece, and stop where they part.
- **Settled 12-28: `T-7751-plan3.md`** (the line doesn't use it; `lay_input` kept it for 0.0012 s, and `spares` is right). What was asked: T4B on the big save kept a crossover its trains don't cross. `lay_used` should have taken it off (T-7892), and a player would pay for it. One print from the count's tree: for that single, what `line_crossovers` and `waits_for` say in `spares`, and the round trip with and without it.
  - `spares` calls it used, or waited for, when it isn't: that is a small fix in `spares`, with this line as its case.
  - The line does use it, or waits for it: nothing to do.
- **What was folded in and stays open:** a Terminal whose crossover doesn't fit says nothing (T-6903, Anita's own, 12-17) and T-6898, now T-8116.
- **T-8115 can go first**: nothing here touches `net/cycle.rs`.

## Decided on the count (track lead, 12-28)

Results: `T-7751-count-l3-result.md`. By reading; nothing run by me.

- **The promise comes first** (part 2 and the 58 refused rows), but not before one more print: nobody has traced why the placer finds no spot on the piece where the search saw one. Asked of the builder 12-28: each step of the walk, and which of its two tracks the promised trip runs on.
  - **The trip runs on one of the two tracks, or neither:** the promise is wrong. Plan: a spot counts only on track the trip runs both in and out on, asked by one function for the search and the placer.
    `with_cands` (`net/propose.rs`) knows the trip when it checks the turns of the one it found, so it asks there with the trip; turns on dropped ways are still asked on any way. The placer's three walks take the same condition: today only `PastJunction` looks at the trip, which by reading is how T4B got a crossover where it never runs (the print says which walk it was).
    What the player sees: no crossover laid that the line doesn't use, nothing else.
  - **The trip runs on both and the walk still stops:** the placer is wrong, and those lines gain about 70 s a round trip each. Then the plan is that condition, and this is worth more than landing 3.
  - **It gets there and there is no room:** the search asks with a different start or window; make it one question.
- **Landing 3 isn't decided by the count.** 11 of the 29 lines are from before the 0.5 beta, 18 can't be dated, and none is shown to come from a game started on today's code. So ask the code: three scenes on a line that runs, automatic crossovers on, each built the player's way, then what a stop click would still lay.
  1. A line on single track with its last stop on it; a second track is added beside it and constructed.
  2. A line whose last stop is at the end of a double; the double is drawn on past the stop and constructed.
  3. The last stop's station is moved along the double.
  Over 20 s left for a crossover in any: landing 3 is planned for that edit only. None: nothing is built, T-7751 closes with the promise fix, and T-7769 with it. The old lines get theirs at their next stop click.
- **T-8078 landing 2 is dropped**, as written below: no running line lost its route on 8 saves (396 lines). The case left (no room, or automatic crossovers off) is told in the line's panel, as any broken line is. Anita isn't asked.
- **T-7970 closes**: 80.5 G against about 77, from 173. The rest of that click is choosing runs (71.4) and the platform (43.6): T-7973 and T-7966 touch part of it, no new task.
- **No reason shown at all** for C19 L19, C19 L42 and S29 L29 (`build_joins` doesn't look at `any_room`): goes with the honest reasons folded into T-7751 (T-6898, T-6903). They get their own small task before T-7751 closes.

## Why a count

Landing 3 was to give a line the crossover a stop click would lay, after track is drawn or constructed (T-7769, the rest of T-7406). By reading, much of the reason for it may be gone:

- A stop click already lays a crossover that saves over 20 s (D1), so a line made with automatic crossovers on has one before anyone draws track past its end.
- Landing 1 gives a line the crossover when a drawing connects it. T-8078 plans the one a line needs when something is drawn across its turn. T-7960 moves a line onto a shorter way when its track is built.
- The three players behind T-7769 (12-24) were on 0.5 or before. Why the London line had no crossover was never found: kept from 0.4, no room, or the setting off (`two-way-stations-2026-12-24.md`, last part).

So first: **how many lines in real saves would still gain a crossover, and why don't they have it?**

## What to count

One throwaway tree on current master, a temporary function and prints, taken out again. Every save in `artifacts/trainworld/held-saves/saves/` and the two players' saves. Work on copies in memory; write no save. Anything over 2 cores claims them first.

**1. What a stop click would give each line.** `check_detour_offer` (`wasm/detour.rs`) already does this for one line: the round trip now, the trip the search promises with crossovers, and the trip after laying them on a sketch. Run its middle part for every rail and tram line that has a route: skip its two early tests (hops changed, `is_detour`), set no offer, and undo the sketch. Automatic crossovers on. Print a row where crossovers were laid, or were promised and refused:

`save | version the save was started on, if it says | line | running or planned | exact stops | auto crossovers in the save | seconds now | seconds promised | seconds after laying | crossovers laid | where: at an end, or partway | does the line now turn past its last stop, and how many metres past | refused: which stop`

Then the sums: lines gaining over 20 s for each crossover laid; of those, how many turn past their last stop now; how many are on saves started before 0.5; how many saves.

**2. The promise against the result.** From the same rows: every line where the trip after laying is over 20 s slower than promised. `T-8078-plan.md` section 4 has one (461.7 s promised, 515.6 s real), and its cause was never traced. For the worst two, name the part of the trip that differs.

**3. Cases by name.** Say for each what the search offers now, and if nothing, which question says no:
- C19 L19 (18.4 m free, needs 19.6), C19 L42, ifh2gg37 L7, S29 L29 (20 m free, needs 28), from `T-7960.md`. Landing 2 asks for a tight fit first, so some may be cured.
- Warsaw line 4 (day 357 and day 378 saves): its round trip is 36.0 km where 20.0 would do (`T-8078-trial.md`, on `origin/claude/exciting-mccarthy-omjkke`). In that trial, setting stops again hit the test-only check `assert_price` in both Warsaw saves and Sao Paulo, on master's code too: skip that check in the tree and say where it hits.
- world-sandbox line 4 (`T-7960.md`).

**4. Lines that Construct would stop.** On each save with something planned: construct everything, and list running lines that had a route and have none after. Once with automatic crossovers as the save has them, once with them off. For each line: what was constructed across its turn, and why no crossover came along. This is for T-8078 landing 2 (Construct asks first): I won't ask Anita before I know how often it still happens.

**5. T-7970.** `artifacts/trainworld/scratch/t7970/count.mjs` with its five clicks, on master as it is: laying, whole click, number of searches. For 60:5515:1:0 and 0:3 also what the largest three parts of the rest are. Its goal is 173 -> about 77 G for the trial build; landing 1 left the laying at 83.3 and 33.6 G.

Order: 5 and 3 first (quick), then 1 with 2, then 4. If a save takes over 5 minutes in part 1, print what is there, skip to the next and name it.

## What I do with it

- **Part 1 finds lines on saves started on 0.5 or later that gain over 20 s**: I plan landing 3 for exactly that shape, under D1 as it stands: an edit that moves a line onto new track gives it what a stop click would. Laid without asking, as a stop click does, and no new window.
- **Only old saves, or only lines whose player turned the crossovers off or took one away**: nothing is built. T-7751 closes with this table as the reason, and T-7769 with it.
- **Part 2 finds more than a stray case**: that comes first, since a wrong promise lays crossovers nobody needs.
- **Part 4 finds none**: T-8078's landing 2 is dropped as a proposal of mine, and Anita isn't asked. Some: I ask her with a real line as the example.
- **Part 5**: close T-7970, or say what is left.

Not part of this: T-6903's message for a Terminal and T-6898 (honest reasons, small, their own landing), T-7338 (until a player meets it).

Report: the tables in `notes/T-7751-count-l3-result.md`, and the sums in the report. No opinion needed on what to build.
