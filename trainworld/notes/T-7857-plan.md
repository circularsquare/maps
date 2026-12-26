# T-7857 plan: hovers and panels say "calculating trips…" until a line's riders are all in

**Call made mid-build, 12-25 20:10 (orchestrator, to t7857):** Good code; read by the orchestrator, no changes asked. What is missing is seeing it work. Line 3 on Anita's save never became pending because its trains didn't change (all 16), so use an edit that must change the network. Scene: a new New York sandbox game, two stations about 5 km apart, one line, constructed, trips calculated once. Then: (1) take a third stop onto the line, or change its headway from 10 to 5 minutes, and at once hover its track in the Profit view: the row 'calculating trips…' stands above the unchanged figures; screenshot. (2) Keep the pointer still until the result lands: the row goes; screenshot. (3) Undo the edit: the row comes and goes again. (4) One intercity case on artifacts/trainworld/scratch/t7858/trainsworld-asianita-day-678.save (a copy, never the original): drop the last stop of line 282 (63 stops) and record, every 0.5 s, linesPending, linesCalculating, demandCapped and the panel's label until the final. linesCalculating must outlast linesPending and end at the final, and the cap must end when linesPending does. If a stop edit there is hard to drive, use any line with two or more stops 20+ minutes apart. Cores are full, so wait for a slot, and set the wait limits longer than the solve needs (11 to 18 s on that save when the computer is quiet, several times that now). One run for 1 to 3, one for 4; if one fails twice, stop and say what the page showed. Then report with the two screenshots' full paths.

**Call made mid-build, 12-25 20:21 (orchestrator, to t7857):** The New York half is accepted. One thing is left: seeing linesCalculating outlast linesPending. Your two tries cleared both at once, which is right if that edit went straight to a whole solve with no city result first, and wrong otherwise. Settle which by reading, before any run: in the demand workers and demandClientPublish.ts, find what decides whether an edit gets a city (local) result first and which intercity riders it still owes, and say from the records in your notes whether a local result was published in those two tries. Then pick an edit that by the code must publish a local result that owes intercity riders (for example a headway change, or a stop added inside one city, on an intercity line of the same save copy) and run it once, recording every published result with its kind beside linesPending, linesCalculating, demandCapped and the label. Pass: the label stays from the local result to the final, the cap ends at the local one. If the code shows the owes flag is never set where it should be, fix that, it is this task's own fault. If no edit on that save can give a local result first, say so with the code line, and that is the end of it: no more runs. T-7858 (tree t7858) is changing which edits go straight to a whole solve; read its plan notes/T-7858-plan.md but don't touch its files. Then your final report.

**Call made mid-build, 12-25 20:52 (orchestrator, to t7857):** From the landing agent, on the orchestrator's word. T-7857's review passed (Neon, no findings). Helium found three doc sentences that still describe the old rule; they are the only thing to fix before it lands. (1) docs/demand-runtime.md, about the local result: it says the local result clears the lines' pending label and that the pending label waits for the last step, which is the local result (the lines near 528 too). (2) docs/ui-panels.md: '(each reads "calculating..." meanwhile: its cluster's local result, or the solve's end)', tied to demandCapped. (3) docs/ui-panels.md on behindDays: 'a line reading "calculating..."' and 'Lines whose local result is in count for nothing'. Make them say what is true now: the clock's cap, payments and behindDays end with linesPending at the local result; the label (linesCalculating) stays until the whole result on an intercity edit. First run node trainworld/checks/agent-tree.mjs rebase t7857: T-7858 is on master and changed demand-runtime.md, and with it a far stop added or dropped is an intercity edit too, so plan section 6's second point no longer holds. No code change, no game run and no string change. Leave the stretch hover in the line panel's stops diagram as it is, since the panel's own heading already says it. Then gates and typecheck, and report with Fate: done.

**At the top**
- Anita, 12-25: "i do wanna see the fares / profit / riders it should just also say calculating." Every row and figure stays. One row is added.
- The words stay, in panels and hovers, until an intercity edit's whole solve lands (orchestrator, 12-25; section 3).
- One small landing, app only. String, reused, so no translation: "calculating trips…" (`lineFigures.pendingNew`, the line panel's own).
- Can land before or after T-7858 (no shared files but the changelog). Nothing in it needs Anita.

## 1. Cause

After an edit the tag reads the last finished figures, or the first estimate, and says nothing. New running costs over old or missing fares
give "Fares cover 1% of costs". The line panel puts "calculating trips…" above the same figures (`PastDay` in `schedule.tsx`). The tag says
"Calculating trips" only where it has no figures at all.

## 2. The change

**Rule: a tag with riders or money per day says "calculating trips…" while any line those figures count is in `linesCalculating` (section 3).**

**Read the signal, not the panel's `pendingOf`.** `pendingOf` also says pending while the past-24-hours count (`today`) has no
riders, and `today` is only read while a panel or tab is open (`useToday`). In a hover with no panel open it would say calculating for ever. That
second part is about the 24-hour count, which no tag shows.

- `map/networkTips.ts`: new exported `withPending(rows, lines)`: puts a row above `rows`, a div of class `muted` with `pendingLabel(kind)`, when one of `lines` is
  in `linesCalculating`. Returns `rows` as they are when they already hold `trackHover.calculating`, so the tag never says it twice.
- `map/trackHover.ts`
  - `lineTip`: what follows the name of a running line, including where it has no riders row yet.
  - `trackTip`, track with lines on it: `withPending([...money, ...edgeRiders(...)], on)`, above the facts.
  - `busRows`: its rows, for bus and ferry lines.
  - `startTrackHover`'s effect reads `linesCalculating.value`, so the row goes from a tag under a resting pointer.
- `diagram/view.ts` `lineTag`: the network diagram's copy of `lineTip`; the same call.
- `map/networkTips.ts` `circleLines`: riders per day at a station. Lines are those at the circle's complex (`membersOf(complexes, c.station)`, `linesAtMap`).
  One place covers the station, ridership circle and diagram station tags.

## 3. The words last until the whole solve lands

Today a line leaves `linesPending` at its local result, though an intercity edit still owes a whole solve: 8 s plus that solve with
figures that look final and lack their intercity riders.

**Rule: a changed line is calculating until a result lands that ends its edit's solve: the local result of a city edit, the whole one of any other.**

- `game/lineFigures.ts`
  - `linesPending` stays exactly as it is, written and read at the same moments.
  - New `linesOwed`, private: lines whose local result has landed while their solve still owes the whole one.
  - New exported `linesCalculating`, a computed: both together (`linesPending` itself while nothing is owed). The one signal panels and tags read.
  - `linesSettled(ids, at, owes = false)`: with `owes`, a pending line moves to `linesOwed` and keeps its `since`; without, it leaves both. Its
    `first` goes when it leaves `linesPending`, as now. `settleAll` goes over both.
- `workers/demandClientPublish.ts` `publishCluster`: passes `!!c.local && !s.endLocal`. `endLocal` is set from the workers' plans, normally before the
  local result. If a plan comes late, the line waits for the final, which a city edit sends right after.
- `game/today.ts` `pendingOf` reads `linesCalculating`: the line panel and the Lines tab get it from there, figures unchanged.

**Must not change; all keep reading `linesPending`:**

| Reader | Why |
|---|---|
| `demandCapped` (`lineFigures.ts`) | the clock's speed cap holds no longer than today |
| `demandFeed.ts`, with `pendingFirst` | what a changed line is paid meanwhile |
| `today.ts` `ask`, `profitKnown` | which 24-hour counts are kept, and when profit shows |
| `LinesTab.tsx` `useCrowding` | asks for the crowding again at the local result |
| `StatusTag.tsx` `behindDays` | the days-behind count |
| `achievements.ts` `finalDay` | already waits for `demandUpdating` too |
| `checks/t2793-figure-dips.mjs` | its "settled" test |

`linesSettled` has one caller outside `lineFigures.ts`: `publishCluster`.

**What clears it, so it never stays up** (read in the code, not run):

| Case | Cleared by |
|---|---|
| Whole solve lands | its cluster's final, or `finalWorld` in `publish` |
| Replaced by a newer edit, in the 8 s gap or during the whole solve | the newer solve's final: `finalWorld` settles every line changed up to its network. An undo that makes it a city edit ends in a final too |
| Figures with a hole | asked again, then that final; a second hole: `keepLast` sets `finalWorld` |
| Demand fails or stops | `demandStopped` |
| Paused | a solve already sent runs on and lands. An edit held by the pause stays "calculating" until the game runs, as now |
| Another game loaded | the load branch that empties `linesPending` empties `linesOwed` |
| Nothing left to solve | `settleIdle` sets `finalWorld` |

**From the plan check (T-7857-check.md), all three go in:**
- `ui/LinesTab.tsx`: `figuresOf` runs untracked, so add `void linesCalculating.value;` beside `void demandView.value;`, or its label can stick.
- `lineFigures.ts`: `linesSettled(..., false)` takes a line out of `linesOwed` even when it is no longer in `linesPending`, and a line that enters
  `linesPending` again leaves `linesOwed`: a line is never in both.
- `networkTips.ts` `circleLines`: its parameter also takes `station`, and it reads `world.peek()` for `linesAtMap`.

## 3b. Flicker

The panel has no delay: its label shows as soon as the line changes and goes as section 3 says. An edit that needs no solve
drops it after 8 s (`NO_SOLVE_MS`). The tag reads the same signal, so it matches the panel, and a one-second solve shows the row for one second. No
timer of its own: tag and panel would disagree.

## 4. Other hovers that show rider figures

| Hover | Says so today | Here |
|---|---|---|
| Line, track, bus and ferry line | only with no figures | yes |
| Line in the network diagram | no | yes |
| Station, ridership circle, diagram station | only with no figures | yes, one place |
| Train: riders on board now | "(estimate)" on a first estimate | no: a count of now |
| Station and waiting room: riders waiting now | no | no: a count of now |
| Riders changing trains, station building's hall | no | no: counts of now |
| City, commuter and airport bubbles: the train part of their bar | no | no: not tied to a line; needs its own rule |

## 5. Tests

Typecheck and one screenshot: change a line's trains, hover its track in the Profit view before the result lands; the row is above the unchanged
rows. Then look once after it lands: the row is gone with the pointer still. No new check. One raw changelog item.

One game run for section 3, on her save, recording `linesPending`, `linesCalculating`, `demandCapped` and `demandUpdating` every 100 ms:
1. an intercity edit (a new long line): the words last to the whole final, `linesPending` and the cap end at the local result;
2. a city edit (trains on a city line): both end together at the local result;
3. a second edit within the 8 s gap of an intercity one, then undone: `linesCalculating` is empty after the last final.

Docs: `docs/ui-inspectors.md` (the paragraph on the pending label) takes section 3's rule. `docs/ui-map.md` "Hover tags on the network", one sentence with the rule (it still says "Calculating demand" twice where the game says "Calculating trips": fix with it).

## 6. Not covered

- Other lines whose riders shift because of the edit are not marked, so they get no row. The panel is the same.
- A new far stop on a line gets no whole solve today, so its words end at the local result until T-7858 step 2 lands.

**Minutes**: about 45 to build, 12 of checks (25 and 5 without section 3).

## Production files
- trainworld/app/src/ui/LinesTab.tsx
- trainworld/app/src/map/networkTips.ts
- trainworld/app/src/map/trackHover.ts
- trainworld/app/src/diagram/view.ts#lineTag
- trainworld/app/src/game/lineFigures.ts
- trainworld/app/src/game/today.ts#pendingOf
- trainworld/app/src/workers/demandClientPublish.ts#publishCluster
- trainworld/docs/ui-map.md
- trainworld/docs/ui-inspectors.md
- trainworld/changelog/next.json
