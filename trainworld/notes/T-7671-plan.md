# T-7671 plan: a turn on a tail track counts as the line's end, whether trains make it before or after the stop

Cause: notes/T-7671.md. By reading master on 12-24. Nothing was built or run, and Dale X's save was not looked at, so that his line is in this state is inferred.

## Rule

**The last reversal before a line's last stop is that end's own turn, as the first one after it already is.** Neither counts if trains pass another of the run's stops between the turn and the end.

What follows from it: riders disembark there, trains stand one turnaround (at the platform), and the track end gets no 15 an hour limit of its own.

## Why this rule

- **What riding on was for.** T-6537 found Anita's loops: 8 lines (62 among them) whose trains go around at an end and never reverse, and 5 with one such end. She said on 12-14, about riders there: "yep they should definitely be able to stay on past the station". T-6632 did that for trips and T-6855 for loads.
- Those trains don't reverse near the end at all, so this rule never touches them. `t6855_an_open_line_carries_riders_through_a_carry_on_end_only` and `t6537_open_oval_runs_one_lap` keep their results.
- `carries_on` (`service/build.rs` 555) asks whether trains leave the platform forward and whether a turn **after** the stop was counted as the end's. It never asks about one **before** the stop. That is the hole.
- `Network::partway` already counts such a reversal as one of the line's two ends. The rule makes the stands, riders and limits agree with it.

| Way | Lines of code | Result |
|---|---|---|
| Let riders off, change nothing else | about 4 | Trains stand a turnaround at the tail and another at the platform. The round trip grows by a turnaround minus a stop (150 s at the defaults). The track end's alert comes back once the station has a Terminal |
| **This plan** | about 25 | One turnaround. Riders, stands, limits and alert all follow from the one rule |
| Also charge route choice one turnaround | about 40 | Rejected: passing the arrival platform would become the cheaper route by one stop, so lines would start doing it by themselves |

## 1. Riders: changes

1. `net/validate.rs`: a fourth kind of end turn, `Turn::BeforeEnd`. `covered()` says yes to it (+3 lines).
2. `run_turns`, same file: takes the next run's first path entry (`goes_out`). It remembers the last `Bare` reversal after the last stop but one, and forgets it when trains pass another listed stop. At the end, if trains leave the last stop forward, that reversal becomes `BeforeEnd`. Open lines only, and not where the last stop lends its turn (`turnless`), which has its own rule (+10).
3. `net/cycle.rs` `TurnCosts::of`: `BeforeEnd` costs what `Bare` costs, so no route's price moves (+1). The router's own search is untouched.
4. Callers pass `goes_out`: `open_end_turns`, `end_turns_on`, `build_run` (works it out already at 219, needed a few lines earlier); loops pass none (+5).
5. `build_run` also returns whether it has a `BeforeEnd`; `carries_on[r]` needs it to be false for run `r` (+4). It must not be mixed into the flag for turns after a stop, which speaks for the other end.

Demand, loads, the train panel and the map read `carries_on` or `line_runs_on`, so they need no change. Nothing is saved, and the save level stays.

**What it doesn't cure:** if trains stop only at a platform set to boarding only, demand still has no way off there. Nobody rides past the end any more, but nobody travels to that station by that line either, until the player changes the platform.

Test: one, in `wasm/balloon_tests.rs` on `teardrop_tail`: a line whose run passes its last station, turns at the tail end and stops on the way back. It checks `carries_on` false, one turnaround (300 s in place of 180 adds 120 s), no limit at the tail end, and nobody aboard after the last stop. Case 4 of `t5695` (a turn after passing another stop) must stay as it is. No expected result changes.

## 2. The alert

After part 1 "Track end" alerts are left only for trains that really reverse partway, where no station stands. An upgrade can't be built there.

| | Now | New |
|---|---|---|
| Line 1 | Reversing here limits 1 to 15 trains per hour | the same |
| Line 2, trains | Try: build a terminal | Try: change the route so trains don't reverse here |
| Line 2, trams | Try: turn some trams at another stop | Try: change the route so trams don't reverse here |

- New string `capacityKinds.trackEndFix`, used in `TroubleList.tsx` 109 when `r.station` starts with `end:` (about 3 lines). The English goes in the landing's list for Anita.
- **The same fault next to it:** `TroubleList.tsx` 122 takes the nearest station for a full turn, however far it is, and `LineInspector.tsx` 136 says "A terminal lets trains turn here twice as often" at a track end. The inspector has the node: use the new string when it is no station. The list row has only a place, so count it as a track end when the nearest station is farther than its platform reaches (about 6 lines).

**The word.** In English "Terminal" is an upgrade. All 15 translations use their word for a turnback track, so "build a terminal" reads as "lay a track like the one you laid". The glossary's meaning ("sidings past the platforms") is also out of date: the upgrade lets trains turn on both platforms. Drafts that say "turnback platforms", for the translation pass to check:

| Language | Now | Use |
|---|---|---|
| Chinese, simplified / traditional | 折返线 / 折返線 | 折返站台 / 折返月台 |
| Japanese / Korean | 折り返し線 / 회차선 | 折り返しホーム / 회차 승강장 |
| Spanish / Portuguese / Catalan | Vía de retorno / Via de retorno / Via de retorn | Andenes de retorno / Plataformas de retorno / Andanes de retorn |
| French / Italian | Voie de retournement / Binario di ritorno | Quais de retournement / Banchine di ritorno |
| German / Polish | Wendegleis / Tory odstawcze | Wendebahnsteige / Perony zwrotne |
| Russian / Turkish | Оборотный путь / Dönüş rayı | Оборотные платформы / Dönüş peronları |
| Indonesian / Arabic | Jalur balik / سكة التفاف | Peron balik / أرصفة الالتفاف |

About 16 to 23 lines per language hold the word (7 languages counted), old changelogs included, which stay. It is a landing of its own, with the glossary's meaning, forms and note.

## 3. The doc sentence

`docs/track-and-service.md` 2176. Old: "Riders still disembark at each open end." New: "Riders stay on there (T-6632, T-6855). A reversal just before an end's stop, or just after it, is that end's turn, so everyone disembarks."

## 4. Do figures change

- **Yes, on one kind of line:** an open line that goes through its last station, reverses on track beyond it, and stops only on the way back, at either end. Riders no longer stay on, and the round trip gets shorter by one stop's time (30 s at the default). The limit moves from the track end to the station: 15 an hour as before, 30 with a Terminal if trains may use both platforms there.
- **No other line's rule changes.** Lines that share track with one of these may move a little. I expect few or none on the player saves, since the router avoids this route unless a platform is picked.
- **The count (a helper, later):** after `carries_on` is set in `rail_line`, print each open line and run `r` where `carries_on[r]` is true and `runs[r].ends` holds an entry with `.3` false and `.0` above `stop_idx` of the last stop but one. Take the print out again. Run it on both saves in `checks/player-saves.json` and the held saves. A line passing another stop after the turn is counted too, so look at each hit.
- `line_end_turns` can't do the count: it lists only the way out (`runs[0]`), so the line's first end is missed. For the same reason the map shows no alert for that end today.

## 5. Track rules

R28 (`TurnState`, `carries_on`), R95 and R100. **No wording changes.** R95 already says "where trains carry on without reversing", and the code comes to match it. The new test's name goes in R28's test column. One line in DECISIONS.md: route choice still charges this turn twice, on purpose.

## Order, budget, not checked

- Two landings: parts 1, 3 and 5, then part 2. Budget row "Trip figures, sim": the full Rust suite once, one figure diff at landing. Then part 2: typecheck and a screenshot.
- Not checked: how `turn_end.rs` picks the second platform at a Terminal when trains arrive from the tail; and a line that reverses both just before and just after one end, where both turns would be free (no sensible route does it).

## What the player will see

- Trains empty at the last stop also when they turn on a tail track first. The alert at the end of that tail track goes away.
- Where trains reverse partway at a track end, the alert says to change the route, and no longer asks for an upgrade that can't be built there.
- In the other languages, the Terminal upgrade no longer has the same name as a turnback track.
