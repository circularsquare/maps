# T-8350: trips calculated twice after an edit and a pan

**Call made mid-build, 12-29 19:24 (orchestrator, to t8350):** Diagnosis: trainworld/notes/T-8350-diagnosis.md in the main checkout. Your code follows the plan; the new test's setup is wrong: waiting() seeds levels.fine without levels.touched, which the game's initFine() always sets, so near and left age out as left alone before refreshNow(). Seed touched with Date.now() for both, as initFine() does, in the helper, and check for yourself that this is the whole cause. No expected result changes. If older cases using waiting() then come out differently, stop and say which. Then the unit tests, gates and the typical-save game check as the plan says; if it doesn't get cores within ten minutes, report without it and list it under Left.

**Call made mid-build, 12-29 19:41 (orchestrator, to t8350):** Opus review: trainworld/notes/T-8350-review.md in the main checkout, FIX 3. Please do all three, each with its test failing first: 1. refreshComes(): while done messages are missing only endLocal counts (doneBy.size < computeN ? !!cur?.endLocal : localEdits > 0), so the trips bar can't end and start again after a whole solve. Test: a local edit, then a whole solve whose final comes before done, without calling lodCheck by hand. 2. A city the player pans to or selects once the quiet refresh has begun: flush takes a refreshFine city as part of the refresh only if it isn't looked at now, otherwise the ordinary solve goes; and during a quiet solve refineAside also runs when the city in view is still shown coarse, called from relevel even when nothing changed. Tests: pan or select after refreshNow(), before the pack opens and after dispatch, and paused with "Recalculate trips while paused" off. 3. forRefresh holds back only cities that were edited (this.edited.has(id)); lodSwitched clears edited after initFine; an entry stays while its city waits. Test: less detail switched off within the 2 minutes reopens the others at once. Accepted as it is: a player who edits every minute keeps an edited city out of view coarse until 2 minutes after the last edit. Old expected results don't change. Unit tests, typecheck, gates, then report; the game looks are our look agent's.

**Call made mid-build, 12-29 19:54 (orchestrator, to t8350):** Second Opus review: trainworld/notes/T-8350-review-2.md in the main checkout. Your three fixes hold; FIX 2, both small, no new state: 1. publishRefine: the side calculation can replace the quiet solve's finished figures of a city. Also end it when w.svc === s.svc, w covers the city fine (!coarseIn(w, id)), and the city's cluster final is in (cityVersion.get(id) === w.version) or w is over. Don't move the endFocus call out of the fshown test in publishCluster. Test: start the side calculation in a quiet solve, publish the city's cluster final, then deliver side round 0; the finished figures stay. 2. A city can stay coarse and calculating while the game is paused: the settled view only runs lodCheck, which never flushes. Have the level check end with a flush. Test: the pack opens while paused and the view settles on the city afterwards. Also correct the test name "running, select=true": that case moves the view too. Leave the rare second start of the bar as it is. Unit tests, typecheck, gates, then report.

Planned 2026-12-29, from the code on master and the log of T-8327's look (player-big.save, tree t8327). Nothing was run.

**In short.** The task's cause is wrong in two places. The second calculation is not the whole network, and it doesn't
come through T-4055. It is one city going from coarse to fine, started after the edit's trips were final. The fix is
small: an edited city nobody is looking at waits for the quiet calculation that comes 2 minutes after the edit anyway.
The bigger idea, holding every detail change during a calculation, isn't worth its risk now (option B).

## Cause

"Fine" and "coarse" are a city's levels of detail: the same model with more or fewer samples (docs/demand-runtime.md
"Levels of detail"). A city goes fine when it is in view for 2 s, selected, or edited in the last 15 minutes. Going fine
means its pack opens again, then the network is solved for it.

What the look's log says (seconds since the page opened):

| Solve | Sent | Final | What it is |
|---|---|---|---|
| v4 | 256.7 | 1598.2 | the load, whole network, about 1,340 s |
| v5 | 1712.5 | 1983.9 | the edit (Line 5 to 6 trains), 271 s, ended at its local result (`endLocal`) |
| v6 | 1986.3 | about 2121 | the same network again, about 135 s, no barrier, no local stage |

1. **Not T-4055's path.** T-4055 (`publish`, demandClientPublish.ts L386-397) puts the network in `waiting`, stamped at the
   final, and keeps `demandUpdating` on. v6 is stamped 1986.25, not 1983.87, and the bar was gone from 1984.2 to 1986.2,
   so `demandUpdating` went off. v6 came from the last line of `flush` (demandClientSolve.ts L132): a city open at
   another level than the last solve had it.
2. **Why only then.** While an edit settles, no level check runs (`editsSettling`, T-2180: the edit note must not
   compare two levels). At v5's final the note settles, `editsSettling` goes off, `demandClient.ts` L288 starts the
   check, the pack opens again (2.4 s) and v6 goes.
3. **Not the whole network.** v6 took a tenth of v4. An unchanged network with one city at a new level is solved for that
   city alone (local refine, T-1609). In the save's own costs Cairo is 10.5% of a whole solve and no other city is over
   2%, so v6 was very probably Cairo alone.
4. **The pan's part is small.** At 1984 the view was Toronto, which this save doesn't reach (no solve covers it), and a
   selected line holds no city fine. That leaves the third reason: Cairo counted as edited. `noteEdits` marks the active
   city if the edited line stops there. The active city may have been Cairo before the pan, or because of it.
   A city only passed by during the edit is already dropped today.

**Not proven**: that the city was Cairo, and that it was held as edited. It follows by ruling out the rest. The look
printed neither `coarse` of v5 and v6 nor the console lines. Step 1 settles it.

A worker restart also solves the same network again. It doesn't fit: the pool stayed at two workers, and a restarted worker
would have solved its half of the periods from nothing.

## What an opened pack changes, by stage

| Stage | Depends on which cities are open | Depends on their level |
|---|---|---|
| Which cities are solved together (clusters) | yes | no |
| A city's own trips and access | that city | that city |
| Crowding rounds and the capacity fit | every city on shared lines | slightly, by sampling noise, for all on shared lines |
| Trips between cities (market) | its own packs | no |
| Totals, lines, corridors | sums | sums |

A city no station reaches opens only for its own figures (bare). No solve covers it and none starts for it (T-149, T-325),
so panning to such a city costs nothing.

What else has the same network solved again: a city newly in view or selected, the memory budget (fine cities sent back to
coarse), "Calculate trips in less detail" switched, a city's market pack opened by selecting it, a city reached late, a
worker replaced. Outside an edit these can land during a solve, and T-4055 then keeps the final from counting as final.

## What must stay true

- T-4055: a final counts as final, is cached and is read by goals only if it covers every open pack at its level. Not touched.
- T-2180: no level change between an edit and its note. Not touched.
- T-1609: a local refine is an approximation, corrected by a whole quiet solve 2 minutes later. Kept.
- T-7621: nothing is solved again only because time passed. Kept.

## Rule

**After an edit, a city is worked out in full detail at once only if the player is looking at it or has it selected. An
edited city nobody is looking at gets it with the quiet calculation 2 minutes later.**

Why that is safe: an edit that ends at its local result always owes that quiet whole solve (`localEdits`, "The idle
refresh"). Today the city is refined at once, on frozen loads, and 2 minutes later the quiet solve replaces that
result. The first of the two is the wasted one.

Exceptions, all kept:
- No quiet solve is owed (the edit ran to a whole solve): the city goes fine at once, as today.
- The player looks at it or selects it while it waits: it goes fine at once, as today.
- Over the memory budget, or "less detail" switched: as today.
- A city the edit reaches for the first time opens fine before the edit's solve, as today.

**Figures**: no solver code changes. After the quiet solve the same cities are fine as today and the same whole solve runs. For
the 2 minutes before it, the edited city shows its coarse figures with the edit in them. Today it shows fine ones worked
out on the others' frozen loads.

**What the player sees**: the bar ends once, at the edit's final. In the look: 271 s in place of 409 s, a third less. The
city's figures move once, 2 minutes later, without the bar.

**Where it gives nothing**: the player ends up looking at a reached coarse city. It is then solved alone, as today, a
second short calculation. For Cairo that is a tenth of the network, for nearly all others under 2%. This is already "added
without solving the rest again".

## Options

| | Cost and risk | Player sees meanwhile | Verdict |
|---|---|---|---|
| **A. An edited city nobody looks at waits for the quiet solve** | about 30 lines in the level state; one more reason to wait beside T-7621's | coarse figures for that city for 2 min | **chosen** |
| B. Hold every level change while a solve runs, and drop cities only passed | touches loads, the solve of the zone in view aside (T-2605) and re-deals, where T-4055, T-4191, T-2458 and T-5142 were all bugs. Gains only where nothing holds the check already: at a load. One figure exists (T-7919: 714 to 829 s, cause guessed) | as now | not now; count it first (step 1) |
| C. The running solve takes the new city in | a worker would swap a pack between rounds that all start from one frozen total | fine figures at the end | no: high risk to the figures |
| D. The new city solved alone afterwards | already so (T-1609) | one city's calculation | nothing to build |
| E. Every level change waits for the quiet solve, the city in view too | none in solver code | coarse figures in the city being looked at for 2 min | no: a loss players would notice |
| F. The edited city goes fine before the edit's solve | the edit may lose its short local solve, and the note compares two levels (T-2180) | longer wait after the edit | no |

## Steps

**1. Orchestrator, before the build.** On the next player-big look (T-8327's repeat of the same scene will do), print
for the last two solves `version, sentAt, arrivedAt, coarse`, then `twDemand.client.levels.lodState()` and
`[...levels.edited.keys()]`, plus the console lines "T1223 levels change", "T1609 local refine of" and "demand: ... restart".
- The city that changed is in `edited` and neither in view nor selected: go on.
- It was in view or selected: stop. Rule A gains nothing there; drop the task.
- For B: pan past three reached coarse cities during the load and read whether a second solve of the same network follows, and
  how long it takes against the load. Under 10%: leave B for good.

**2. Level state (demandLodState.ts).**
- Split `heldZones` into what is looked at (view settled, selected) and what is edited. `planFine` still gets both, in the
  same order: which cities are *wanted* fine doesn't change.
- One predicate, `forRefresh(id)`: mode auto, posted coarse, wanted fine, not looked at, not reopening, and the hook
  `refreshComes()` is true. It is worked out each time, never stored.
- `lodApply` skips those cities. `openLevel` gives them coarse, so a re-deal or a worker replaced meanwhile doesn't
  open them fine in one worker, or make the last solve stale.
- `leave()` also reopens them fine and remembers which it reopened. `leaving()` stays as it is: it is a reason *for* a
  refresh, and a waiting edited city must not be one, or it would owe itself a solve.
- `lodShown` and `refineAside` ask the same predicate. Otherwise `refiningZone` names a city nothing is on its way for: the
  tag would say calculating for 2 minutes and the edit note would wait its full 60 s (T-2682).

**3. The hook (demandClientPublish.ts, demandClient.ts).** `refreshComes()`: `localEdits > 0`, or the solve in hand was told
`endLocal` and not every worker has sent `done` yet (the final can show first). Once all are in, only `localEdits` counts, so a
city can't wait for a refresh that never comes. The 30 s check picks it up.

**4. The quiet solve (demandClientSolve.ts).** `flush` goes back to `refreshNow` only when cities got coarser since
(`onlyCoarser`). It must also accept a city `leave()` itself reopened fine. Any other city gone fine meanwhile still gets an
ordinary solve, as the test of T-7621 asks.

**5. Docs, tests, changelog** as below.

## What ends the wait

| Event | Then |
|---|---|
| The quiet solve starts | reopened fine, covered by it |
| The city comes into view for 2 s, or it or a station in it is selected | fine at the next check |
| `localEdits` back to 0 (a whole solve ended) with the city still coarse | fine at the next check |
| 15 minutes since the edit | no longer wanted fine |
| Another edit | the 2 minutes start again; nothing is solved for the city alone |
| Another game loaded, "less detail" switched | the set is made afresh, as today |
| The game is paused with recalculation while paused off | waits, as the quiet solve does today |

## Together with T-8327

- **T-8327's mend, as briefed, will not fix its failing scene.** It looks for a solve known to be stale. Here nothing
  is known during v5 (levels are held, `covers` is true) or at its final. The change is decided a moment later. Rule A
  takes that case away, but a coarse city in view at the end still gives the same gap.
- What closes the gap in T-8327: keep the bar while `levels.releveling` isn't empty, and from the final until the level check
  after the edit has run. Both are facts of the level state and need no guess. Tell t8327 now.
- Shared files: demandClient.ts, demandClientPublish.ts, demandClientSolve.ts, demandKept.test.ts, docs/demand-runtime.md,
  changelog/next.json. T-8350 is built after T-8327 is on master. demandLodState.ts is T-8350's alone.

## Docs

docs/demand-runtime.md, rewritten in place:
- "Levels of detail": reason 3 (edited) gets the rule and its exceptions; "Zones in 1-3 are always fine" becomes "wanted fine".
- "The idle refresh": "Reopen waiting zones coarse" becomes both directions.

A line for DECISIONS.md (orchestrator): "An edited city nobody looks at stays coarse until the quiet solve 2 minutes later; the
refine on frozen loads in between was replaced by it anyway (T-8350)."

Changelog, one raw item: "After an edit, trips no longer calculate a second time for a city you aren't looking at." No in-game text.

## Tests

In `src/workers/demandKept.test.ts`, on the harness T-7621 left there (`waiting()`); no expected result there changes:
1. Edit ended locally, edited city coarse and not in view: the check reopens nothing, no second solve, `refiningZone` null.
2. Then the quiet solve: the city reopens fine first, one solve goes, marked refresh, with the city not in `coarse`.
3. The same city in view: it reopens at once and one ordinary solve goes.
4. No quiet solve owed: at once, as today.
5. Posted again while it waits (a re-deal): `openLevel` gives coarse and `covers` stays true.
6. `endLocal` sent, `done` not in yet, then `done` without local figures: it waits, then goes at the next check.

No new standing check. `checks/t4055-stale-final.mjs` guards the neighbouring rule: the orchestrator runs it once at the
landing. Its last recorded result on master is PASS (68,341 = 68,341).

## Commands

- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`
- Budget row "App logic": typecheck + 1 game run, no benchmarks. The run is on player-typical: one train-count edit, `twDemand.log`
  read after the final. It is only a check that ordinary edits are unchanged: that save probably has no coarse city.
- The scene itself is on player-big, too long for a builder: the orchestrator's look.

## Done when

Counted, on player-big, the look's scene (edit Line 5, pan to Cairo, then Toronto):
- Solves of the edit's network up to the quiet one: 1 (today 2). Then 1 quiet one, as today.
- Packs reopened between the edit's final and the quiet solve: 0 (today at least 1).
- Staying on Cairo instead: 2 solves, the second for Cairo alone, as today.
- After the quiet solve `lodState().fineOpen` is the same as on master, and every line's riders are within 0.5% of
  `twDemand.client.resubmit()`, the limit of t4055-stale-final. On typical: the same solve count and riders as master.

If the last point fails, the rule is wrong and it doesn't land.

**Step 1, measured 12-29** (T-8327's repeat look: player-big.save, tree t8327, idle edit of Line 5 to 6 trains, view
moved to Cairo for 2.5 s and then to Toronto; times in seconds since the page opened). v6 was sent 1917 and final 2228;
v7 was sent 2234 and final 2380. The only difference in `coarse` is "cai": coarse in v6, not in v7. `edited` is
`["cai"]`. The view was Toronto, with Line 5 selected. Console: "T1223 levels change: cai:0" and "T1609 local refine of
cai in a cluster of 96 zones: 145606 ms", no restart line. So the changed city is Cairo, edited, and neither in view nor
selected: go on. The hover said 5 s left when v6 was final and 315 s four seconds later, with about 150 s really left.

## After the check (this wins over the steps)

- **`over` in `lodApply()`** must not count an edited city that waits as fine: it counts `openLevel(id) === LOD_FINE`, or a waiting city could push others to coarse with an ordinary solve.
- **The set `leave()` remembers** is cleared on `lodReset()` and when `refreshFor` ends or `refreshNow()` dispatches, never on a second `leave()` while the same refresh is still opening packs (pause and play in the middle of it).
- A test for each: a waiting edited city beside a full budget; pause and play during the quiet refresh.
- The trip figures end where they do today: `t4055-stale-final.mjs` stays the judge, and Opus reviews this one.

## Production files

- `trainworld/app/src/workers/demandLodState.ts`
- `trainworld/app/src/workers/demandAside.ts`
- `trainworld/app/src/workers/demandClient.ts`
- `trainworld/app/src/workers/demandClientPublish.ts`
- `trainworld/app/src/workers/demandClientSolve.ts`
- `trainworld/app/src/workers/demandKept.test.ts`
- `trainworld/docs/demand-runtime.md`
- `trainworld/changelog/next.json`
