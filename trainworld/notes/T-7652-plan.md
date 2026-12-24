# T-7652 plan: opening a save lets go of train spacing that no longer fits

Found with T-7651 (notes/T-7651.md). Nothing was built for this plan. Counts: `artifacts/trainworld/scratch/t7651/paces.mjs`, `paces3.mjs`, `paces4.mjs`, `hist.mjs`, run natively on the main checkout's build.

## Rule

**Lines that meet at a merge run in step only while their own headways are within 3% of each other, in a save as in play.** A line whose own headway is further off runs its own.

Exceptions: one, as in play. A line in step may drift 0.5% before it is worked out again (T-3388). Keep: without it London's lines pace each other back and forth on every edit.

## Cause

A paced line stands at its ends to keep the longest headway of its set (`line_pace`, T-2973). A save holds that pace (`LPC1`, `LWP1`). On load, `pace_merges(true)` takes it as it stands and notes the line's headway **now** as what it was paced from. When the two no longer belong together, nothing sees it: an edit compares the headway with the one just noted, finds no change, and keeps the pace. The first edit that moves a line of that merge by over 0.5% releases it, and the jump looks like that edit's doing.

How a pace gets out of step with its line, by reading: any release that changes run times or stops, since the load works the headway out by the new rules and keeps the old pace. In play a line's own change is noticed. No old build was run to prove it.

Arab Homeland, line 87: own headway 2,370 s, held at 4,450. The first edit there moves line 89 by 20 min and sets off a whole calculation.

## T-3233, and why it kept saved pacing

T-3233 (2026-11-11) made a load keep it because working it out again took London's load from 11 to 31 s: the pacing never settled there. T-3388 fixed that five days later. One reason is left: **figures shouldn't move because you opened a save.** That still holds for every pace inside the rule, so T-3233 stays for those. It gives way only where the pace breaks the rule.

## Store it, or work it out at each load?

**Store it.** Which lines are in step depends on what was edited before (the 0.5% rule), so it can't be worked out from the network alone. On the typical save, adding a train and taking it away again leaves some line in a slightly different place in 12 of 50 tries, even from a fresh start. Working it out at every load would move lines at every load:

| save | lines whose trains change, worked out again | with this plan |
|---|---|---|
| Arab Homeland | 69 | 22 |
| Osaka (t6398) | 82 | 21 |
| Vienna | 20 | 3 |
| typical | 6, one by 3.4 min | 0 |

## How many are held that way now

The limit is 3%, plus the 0.2% a pace runs over its longest line and the 0.5% it may drift, twice (once before the save, once after): 4.2%. Weekday pacing only.

| save | paces kept | outside | lines whose trains change by over 1% on opening | most a line moves |
|---|---|---|---|---|
| Arab Homeland | 105 | 10, on 9 lines | 14 (6 by over 5%) | line 89 +20.8 min |
| Osaka | 188 | 1 | 5 | +4.4 min, 2 lines over 3 |
| Asia day 633 | 3 | 2 | 0 | 0 |
| Vienna | 13 | 1 | 2 | 0.4 min |
| 13 zones | 11 | 1 | 3 | 0.8 min |
| Asia Xuzhou | 1 | 1 | 1 | 0.3 min |
| typical, Amsterdam, North America, Belgrade | 28 | 0 | 0 | 0 |
| real New York, New York day 489, Sao Paulo, Hong Kong | none kept | | | |

16 paces in 6 of 14 saves. The two "changes" columns were run with a limit of 3.7%, which also lets go of two paces on Arab Homeland (3.7% and 3.8%) and one on Osaka (4.1%); this plan keeps those, so they are upper figures. Of 11 players' Community saves also read (of 109; stopped there for time), 6 keep pacing and 2 have paces outside: 2 of 111, and 10 of 19, where 10 lines' trains would change by over 5%.

Paces the other way round (the line is too slow to run them: 12 on Arab Homeland, 3 on typical, 7 on Amsterdam) do nothing. Letting them go on typical and Amsterdam moved no line, so this plan leaves them.

**The stale night rate goes too**: every period is checked. Line 87's night goes from 0.27 to 0.46 trains an hour.

**Found after the check (T-7654's count, 2026-12-24): some paces outside the limit are ones the game has just set.** Being in step shortens a line's round trip, so its own headway drops away from the pace. On the typical save, one more train on line 15 puts line 27 in step with line 34 at 957 s; its own headway is then 892 s, so the pace is 7.3% over it, past the 4.2% limit. A save made then would open with line 27 2.9 min slower, and the next edit nearby could put it back. Such saves were not in the count above. T-7654's rule (compare headways without waits) would take away the need for this plan, so **hold this plan until T-7654 is decided**.

## Simplest model

Check the rule at the one place that takes saved paces, `pace_merges(true)`. Weekdays and weekends both go through it. No new state, no second pacing step, no save change.

## Changes

1. `pace_merges`, `adopt` branch: a count line keeps its pace only if its own headway is within the limit. Otherwise its pace is 0 and it is in a set of its own (the sets are read after the letting go, so no set is named after a line that left it). The limit is one expression over `PACE_SHARE`, `PACE_SLACK` and `PACE_HOLD`. It returns whether any was let go (today it always returns false).
2. `rebuild_service`, weekdays: `pace_merges(true)` and `settle_unpaced(false)` repeat until a pass lets nothing go. Every pass that repeats has let a pace go and none is ever added, so it ends by itself and needs no limit on rounds. The last pass notes the headways as they now are (`pace_in`), so opening the save again starts from the same place. With nothing to let go it is one pass, as today.
3. Then the departures: `place_departures` for the weekday lines that moved. `place_weekend` runs when weekday **or** weekend lines moved, with the weekend lines as its list. A line that runs its weekday departures on weekends gets the new ones from `place_weekend`'s own copying step (`share`); without that call its weekend departures would stay the old ones.
4. `note_weekend_pace`:
   - It swaps `settle_kept` with `settle_kept_rest` along with the other weekend state, as `settle_weekend_with` already does. So a weekend pace let go drops what weekends were kept by, and the weekdays' list isn't touched.
   - It writes the paces back to `line_pace_rest` only when one was let go. An empty `line_pace_rest` means "as on weekdays" and stays empty otherwise.
   - The lines let go join `stale_weekend_lines`' list, which already settles and places them. That settle alternates pacing and settling as an edit does, so weekends need no loop of their own.
5. docs/track-and-service.md "In step at a merge": "A load takes the saved pacing and its sets as they are" gets the limit. The comments that say a load keeps the pacing as it is (`Network::pace_from_save`, `LPC1` in save.rs, `TrackWorld::pace_in`) say the same.

### The check's four fixes, against the code

Read on master, 2026-12-24. All four are right; two are written a little differently from the check.

| fix | in the code | here |
|---|---|---|
| Repeat until nothing is let go | Right. `pace_merges(true)` notes each headway before the settle that moves it, so the first opening would keep older notes than the second. | Change 2. The check stops after `PACE_ROUNDS` (3); that could stop with old notes, and isn't needed since it ends by itself. |
| Weekend departures in step | Right. `rebuild_service` calls `place_weekend` only when a weekend line moved (load.rs 354-359). | Change 3. The check passes the weekday lines; that would also place anew the lines with weekends of their own, whose weekends didn't move. |
| Weekday `settle_kept`, empty `line_pace_rest` | Right, both. `pace_merges` ends with `settle_kept.retain` (settle.rs 520), and `note_weekend_pace` (851-863) swaps rates, paces and notes but not that list. An empty list reads as the weekdays' (net/service.rs 805). | Change 4. |
| Scripts in the worker's own folder, reading the save after loading | Right. The allowlist runs node only on scripts in `artifacts/trainworld/scratch/<tree>/`, and `paces4.mjs` reads the paces out of the file it was given. | Proof 4 and 5. |

`reslot` (changing the game's hours) goes through the same load path, so it gets the check too. Paces inside the rule are untouched there.

## What the player will see

Opening most saves: nothing. In a save with such a line:
- A line that ran too few trains for its count runs them. Line 87 goes from 0.8 to 1.5 trains an hour in the evening, and its running costs go up with it.
- **What gets worse:** lines that share its track can get slower. Line 89 takes 20.8 min longer in the evening. The first edit there does the same today.
- The figures kept from last time don't match the new timetable, so that first opening starts without them and trips are calculated. It happens once per affected save. An update that changes the trip code calculates them again anyway.

After that, the first edit on Arab Homeland is a small one: 2.6 min at most, so only the cities it touches are calculated.

No new text. Changelog: one item (fix, scheduling).

## What it doesn't fix

On the typical save, 7 of 50 one-train edits move line 27 by 3.4 min and set off a whole calculation. That isn't this fault: with the pacing worked out afresh it is 6 of 50. The line flips between two states. It is worth its own look, since it is the median player's save.

## Edit time

None added. At load, one comparison per paced line in a loop that already runs. More settling only when something is let go: one more round on each of the saves counted, plus the pass that finds nothing left.

## Derived state

None new. `line_pace` stays stored.

## Goals

Performance 2: edits nearer on affected saves; a load takes longer once on those. Saves 1 (every line that ran still runs): true, no line stops running. None further away.

## Production files

- trainworld/sim/src/track/world/settle.rs
- trainworld/sim/src/track/world/load.rs
- trainworld/sim/src/track/world.rs
- trainworld/sim/src/track/net.rs
- trainworld/sim/src/track/save.rs
- trainworld/sim/src/track/wasm/scope_tests.rs
- trainworld/docs/track-and-service.md

T-7651's plan shares none of these.

## Budget and proof

Row: **Trip figures, sim**: `agent_cargo.py test --full`, and `held-saves.mjs` because it touches the load. No benchmark by the builder.

It is done when:
1. A new test in scope_tests.rs, on `merge_and_apart` (two count lines in step, weekends of their own): save it with one line's pace raised by half, weekdays and weekends, and load. That line runs its own headway on both days and the other keeps its pace. It fails on master.
2. The same test saves the loaded world, loads that, and saves again: the two saves are the same to the byte, and each line that shares its weekday departures on weekends has the same ones on both days. No entry of the weekday `settle_kept` goes when only a weekend pace is let go, and a save with an empty `line_pace_rest` and nothing to let go still has it empty. The tests that hold T-3233 and T-7462 pass unchanged: a save in step loads and writes back the same bytes (spacing.rs), and two lines stay in step when an edit after a load takes one just past 3% (`t7462_weekend_pacing_holds_after_a_load`).
3. `held-saves.mjs` passes as on master: routes don't change.
4. Build the tree's WASM (`agent_cargo.py wasm`). Copy `count.mjs` and `paces4.mjs` from `artifacts/trainworld/scratch/t7651/` into the worker's own scratch folder (`artifacts/trainworld/scratch/<tree>/`) and change the copies: this plan's limit, one build key for the tree and one for master, and the paces read from `a.save()` after loading, never from the file. Then: 0 paces outside the limit on Arab Homeland; on typical, Amsterdam and North America no line differs between tree and master; and on Arab Homeland, loading what `a.save()` gave moves no line.
5. On Arab Homeland, with the same copied scripts, the benchmark's station removal right after opening moves no line by 3 min or more (counted before: 2.60).

At landing, the orchestrator's figure diff on the real New York save should be 0: it keeps no pacing.

If the test doesn't reproduce on `merge_and_apart` in 2 runs, stop and report the shape needed.

## Size

One landing, small. It can go before or after T-7651: they share no file. This one is the smaller, and it alone makes the benchmarked edit on Arab Homeland a small one: only the cities it touches are calculated, with nothing after them.
