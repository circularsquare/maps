# T-7558: old lines that run with a long detour one way

## Context

Nine lines from 0.4 saves run after converting, but one direction is over 5% longer than it was. Nothing was run for this plan: it comes from the code, the notes and trace files saved by earlier tasks.

**Recommendation:** don't write a routing rule for these nine now. They have five causes, and no one rule covers them.
- Landing 1 is a small change so the save update card names the three worst lines, which it leaves out today.
- Four traced loads then decide whether any routing fix is worth building.

## The nine, by cause

Lengths are km out/back. "None" means the save held no way back, so 0.4 ran back along the way out.

| Cause | Line | 0.4 | Now | On the card now? |
|---|---|---|---|---|
| A. No way to change tracks where trains need to | C19 L19 | 21.5/none | 21.5/85.9 | no |
| | C19 L42 | 21.3/none | 21.4/52.6 | no |
| B. Unknown, never explained | S29 L29 | 256.7/none | 260.3/646.6 | no |
| C. A stop 0.4 served one way is now served both ways | S35 L62 | 14.8/13.0 | 22.3/13.2 | yes |
| D. A stop served in only one direction sits at the end of the list | S13 L2 | 3.0/3.5 | 5.4/8.1 | no |
| | S18 L3 | 1.1/1.1 | 1.5/3.0 | no |
| E. Turns a little past the last stop | C22 L55 | 0.6/none | 0.7/1.2 | yes |
| | azqns4mi L15 | 15.8/none | 15.8/18.0 | yes |
| | 7f9muenw L20 | 10.2/none | 10.4/11.7 | yes |

**A. C19 L19 and L42 (Nagoya).**
- Trains reverse at stops 504 and 1254, where T-7530 says single track meets double.
- 0.4 let trains change tracks at any junction. 0.5 needs a join or a crossover.
- `build_joins` offers a crossover only at a node with at least three ports (`trainworld/sim/src/track/net/propose.rs:172`) that isn't a stop's node (`trainworld/sim/src/track/net/cycle.rs:1274`). Both places are stops. That is the likely reason none is offered, but it isn't confirmed.
- To the player these look broken. The fix is probably one link or crossover, but nothing tells them where.

**B. S29 L29 (Poland).**
- The old trace shows a round trip costing 29,057 s on the track as it is, and 19,576 s with three more crossovers.
- That trace printed no distances, so it doesn't show whether the cheaper trip avoids the detour. Don't read it as a found fix.

**C. S35 L62 (St Petersburg tram).** Stops 3828 and 3359 are now served both ways. `keep_leg_stops` (`trainworld/sim/src/track/save/migrate_runs.rs:193`) protects only stops on one-way track. These are probably one-sided platforms on two-way track.

**D. S13 L2 and S18 L3 (Caracas).**
- Stop 101 is served only on the way back but is first in the list. Stop 122 is served only on the way out but is last.
- The longer way out is what the save itself stored; 0.4's own load shortened it. So only the way back is a loss.

**E. The three small ones.**
- If the extra distance is all past the last stop, they turn about 240, 400 and 320 m beyond it.
- R80 allows a turnback within 450 m, and `far_end_turns` (`trainworld/sim/src/track/net/validate.rs:933`) leaves those alone. A line drawn today does the same.
- No code. Write the cause down.

**The others T-7558 mentions:**
- S35 L64's round trip got shorter (44.6 to 42.2 km), so it isn't a loss.
- S35 L59, L60, L61 and L63 aren't over 5%.
- C22 L108, L111 and L112 have the same kind of stop as cause C, so they follow its decision.

## The simplest routing rule, and why not to build it

- **Let old lines change tracks anywhere, as 0.4 did.** It would probably fix A. It deletes nothing, and it brings back something 0.5 removed on purpose.
- **Keep every stop one way that 0.4 served one way.** This fits C only. The save doesn't record it for these stops, so loading would have to work it out: one more exception beside T-7526's. For one tram line with a round trip about 26% longer, I'd leave it out.
- **Run the last try after all joins are stored.** The old trace rules this out for A and B. The best round trip costs the same before and after the later joins (5,271 s, 3,533 s and 19,576 s).

## Does T-7554 landing 1 help?

No, none of the nine. It takes only lines whose way back isn't built yet, and all nine already run with trains. If a trace shows S29 or C19 has a short way back over unbuilt track, widen that step instead of adding a rule.

## Landing 1: the card names a line whose missing return became a detour

**Rule:** where the save held no way back, compare the new way back with the saved way out, because 0.4 ran back along it. Over 5% longer counts as a longer route.

1. **Count first, before any code.** Use the survey results in `artifacts/trainworld/scratch/t7526/`. List every running line with no saved way back whose new way back is over 5% longer than its saved way out.
   - C19 L19, C19 L42 and S29 L29 must be on the list.
   - For each other line, note whether it is a real detour or just a parallel one-way street.
   - **If more than about one in five are false, stop and report.** Don't add a second threshold.
2. **Change `LineNote::longer`** (`trainworld/sim/src/track/world/load.rs:37`): the way back compares with `was.len[1].or(was.len[0])`. Update its comment. A line with no way back now stays uncompared.
3. **Change one expected test result**, approved by this plan. In `t7493_a_load_reports_longer_routes_and_big_train_losses` (`trainworld/sim/src/track/world_tests.rs:11`), a 1,000 m way out with no saved return and a 2,000 m return now goes from "not longer" to "longer". Add one case at exactly 5%, which stays "not longer".
4. **Docs:** replace "a return the save didn't hold is not compared" in `trainworld/docs/ui-panels.md:412`. Write the causes above into `trainworld/notes/old-saves-0.5.md`.

There are no new strings: it reuses "# lines take a longer route". Add one changelog item, area `track`, `--fix`.

T-7493 left missing returns out on purpose, because 0.4's return could have used other streets. The count in step 1 tests that worry.

This changes no route. It runs only on the card for a 0.4 save, so lines drawn in 0.5 can't be affected.

## Traces before any routing code

One temporary build, one load per save, then remove the probes. Reuse `t7494/trace.mjs` and `t7503/passes.mjs` from the scratch folder, and print the distance as well as the cost of every route.

**C19 (L19, L42) and S29 (L29).** At each place the train reverses, print the port count, tracks, stored joins, whether it is a stop, and each crossover refused with its reason. Then search again four ways:

| Shorter route found with | What it means |
|---|---|
| Unbuilt track allowed | Widen T-7554's step |
| Eight times the search limit | Belongs with T-7554 landing 2 |
| 0.4's free track changes only | The player adds a link; the card names the line. Close |
| Crossovers allowed at a stop's node | A new track rule for drawn lines too: separate task, not this one |
| None of these | Write that down and close |

**S35 (L62).** Print the track direction, platform side and each direction's stops for 3828 and 3359, and the route length with each kept one way.
- Build only if the condition `keep_leg_stops` already uses can be widened in one line, and it also covers C22 L108, L111 and L112.
- Otherwise write it down and close.

**S13 (L2).** Print the stop list as stored, after `migrate_runs`, after the return is filled, and after `sync_stops`.
- If our load moved 101 to the front, that is a loading fault. Fix it at that load step, and check that S18 L3 follows.
- If the save has it there already, it is the player's list. Close.

Cause E needs no traced build. `passes.mjs` on a normal load confirms where the three lines turn.

**For any later routing fix:** keep it inside the load, for saves at `LEGACY_04_LEVEL` or older. Don't change `autofill_in`, `pick_alt`, `build_joins` or `sync_stops`, because drawing a line uses them too.

## Landings and minutes

All after 0.5.1.

| Step | Minutes of one agent |
|---|---|
| Landing 1: the count, then the card | 25-40 |
| Traces and write-up, no landing | 30-45 |
| Landing 2, only if a trace points to a small fix | 30-60 |

If the traces give no small fix, T-7558 closes on its own goal: "or the cause is written down".

## Verification for landing 1

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then open C19 and S29 once each. The card must name L19, L42 and L29, and every other new row must be on the step 1 list.
- `node trainworld/checks/held-saves.mjs --landing`: no route may change.
- `node trainworld/checks/gates.mjs --change fix`
- If the three lines don't show their detour in two runs, stop and report.

## Where the notes disagree with the code or data

- **What Anita asked for.** The brief reads "yes we should build this, if the route is >5% longer" as a request to fix routes. The only match I found, in T-7493's plan, is about the card not mentioning such lines. I didn't find her original message.
- **C19's missing join.** T-7526's plan calls it "likely", and T-7530 says it was never checked. It is still unconfirmed.
- **`old-saves-0.5.md`** still files C19 L19, L42 and S29 L29 under T-7526, and counts S35 L64 as a loss.
- **S35's stops.** T-7558 says the readable ones are on two-way track, but the track at 3359 and 3828 was never read.
- **C22 L55's way back.** T-7493 gives 1.2 km, which matches the figure that counts whole pieces of track. The exact figure is about 1.05 km.

Ask Anita: When a 0.4 line still runs but one direction is now over 5% longer, is it enough that the save update card names it, or do you also want its route fixed? I'd name it on the card, and fix the route only where the cause turns out to be small. The worst is a line in Poland: 260 km out and 647 km back.

## Production files

- `trainworld/sim/src/track/world/load.rs`
- `trainworld/sim/src/track/world_tests.rs`
- `trainworld/docs/ui-panels.md`
- `trainworld/notes/old-saves-0.5.md`

VERDICT: PASS - simplest: name the detours on the card with one changed comparison, and build no routing rule unless a trace shows a small cause

## Settled (orchestrator, 12-23)

- Landing 1 goes into 0.5.1 if it is reviewed and landed by about 17:00; else right after.
- Not asked again: Anita's words of 12-22 answered a list of what the card could mention, so naming the line is what she asked for. Routes are fixed only where a trace shows a small cause.
- The check's fixes hold. The card is read by one Node script in the worker's own scratch folder on its built WASM, no browser run.
- 12-23 15:05: landing 1's rule failed its count (notes/T-7558.md). Not in 0.5.1. Next: compare with the way out only where 0.4 ran back along it.
