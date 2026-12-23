# Plan: T-7552, a city's bubbles show within seconds, whatever is calculating

By reading only. I ran no game, test or benchmark and changed no files. Plan mode asked for a plan file, but I have no write tool, so the plan is printed here as the brief asks. Anything marked "check" is to be confirmed in the landing.

## 1. The model

**Rule: the first drawing of a city's bubbles never waits for a solving worker.**

There are two questions, kept apart:

| Question | Who may be asked | Used by |
|---|---|---|
| **First drawing**: homes, destinations, walking, car | the page's kept drawing, then the helper worker's copy of the city with no lines | bubbles only |
| **Full answer**: with train share and trips with other places (today's `cellModes`) | anyone | bubbles, airport marks, attractions, the saved result |

One new module, `app/src/game/cityBubbles.ts`, answers "this city's bubbles" for the city in view and the cities beside it:

1. A kept drawing (`keptBuilt`, the saved result's `cachedModes`) is drawn at once.
2. The full answer is asked for at once.
3. If the full answer isn't in after 1 s (one constant), the helper's copy is opened and drawn.
4. The full answer replaces the first drawing when it comes. If it comes back empty, it is asked for again until it arrives.

The first-drawing function is given only the helper worker to ask. It has no way to reach a solving worker, so a new pool state can't break the rule. Step 3 is a clock, not a list of bad states, so causes nobody has found yet are covered too.

**Two landings, not three.** The diagnosis's landing 1 adds a fallback at two null returns (`demandQueries.ts` L876, L885), and its landing 3 later deletes the machinery that fallback uses. Building the owner first avoids that. It is as safe, because the full answer's code stays as it is in landing 1.

**On the edge:** sums the page still holds could give a first drawing with the train share. I left that out. It is a third source, and it only helps a city that was on screen at the last final and is no longer among the six kept drawings. Landing 2 covers it within a worker's break.

### Checking the diagnosis

- **S1, S2 and S3 are right** by the code.
- **More to S2:** `solvedShown` (`demandClientPacks.ts` L454) is true from the kept result's own log entry, so no helper copy opens.
- **The "nothing calculating" recordings: a likely cause, not reproduced.**
  - In `commuterView.ts` L317-325, `again` does nothing while an older retry timer is pending. That timer then sees it is out of date and also does nothing. Nobody asks again until the figures change or she pans.
  - `bareOpened` (`demandClientPacks.ts` L1263) asks again only for a city in `fetching` or `unreadable`, so not for a city none of her lines reach.
  - Both fit "a helper copy had just opened, nothing calculating, ended when she panned".

## 2. What can still make the first drawing wait

| Way it waits today | After landing 1 | After landing 2 |
|---|---|---|
| Sums gone after an edit (S1) | gone | gone |
| Kept result on screen (S2) | gone | gone |
| Five questions in a row for trips with other places (S3) | gone | gone |
| Estimates on screen, not a final (`bareAfterFinal` false) | gone | gone |
| City's cells asked of the focus pool's worker (`cityCells`, `viaFocus`) | gone, helper only | gone |
| City's squares asked of a solving worker first (`zoneSq`) | full answer only | full answer only |
| Lost retry, helper copy opened with no new ask | gone | gone |
| Shown network dropped after 6 newer ones | full answer only | gone |
| Solving worker busy composing the market while "not calculating" | full answer only | full answer only |

What still delays the first drawing after both landings, none of it a solving worker:

- **Slow or failed download.** Retried after 10, 30 and 60 s. The status tag already covers it.
- **Helper busy** opening another city, or restarting. The city in view goes first (`first: true`).
- **A phone.** Its one solving worker is also the helper, so it waits for that worker's next break. This is the one real exception, and the docs must say so.
- **A game still loading.** Before the first figures the loading card covers the map. Check that `inGameLoad()` is false once a kept result is on screen. If it isn't, the "not while loading" condition must allow for `cacheShown()`.

Two more checks:

- `bubblesWaiting` (L61) ignores `zonesLoadForView`. Between that zoom (7.5) and the far-out city view, the tag could wait for a city nobody loads. If the two limits leave a gap, add the condition.
- `setRough` can hold opens in a worker (`demandWorkerPacks.ts` L325). It is called from the solve code, so it should never be on in the helper.

## 3. Memory

- **T-3493's saving stays.** No sums are sent for cities off screen, so page memory should not change.
- **The cost is one extra copy of a city in the helper**, only when the full answer took over 1 s. By `zoneGB` (0.0012 GB per million local trips), New York at 71M trips is about 85 MB. That rate was measured for a solving worker, so it is an estimate.
- **The helper never gives memory back**, so its peak is what counts.
- **Order and closing:** the city in view first, then the cities beside it one at a time. The copy closes when the full answer is drawn. `sweep` (L549) closes such copies as "redundant" today, so it must keep one while its city's full answer is out.
- **Measure:** on `t1156-all-china.save` and her Asia save, read `demandWorkersWasmMB().aux` before and after panning to the three biggest connected cities during a calculation. Add one `perf_bench` run for page memory. The numbers to compare with are 353 MB for the helper on her Asia save (T-4501) and 657 MB page peak on all-China (T-3493).
- **Stop and report** if the helper grows by more than 150 MB, or the page by more than 5%.

## 4. What the player sees

Planned for "yes" to the question already filed for Anita ("City bubbles at once, train share filling in later?").

| Moment | First, within seconds | Later |
|---|---|---|
| City with none of her lines | normal colours; 0% train is true | trips with other places added |
| Connected city, workers free | the full bubbles, as now | |
| Connected city, calculating | right places, neutral colour, no train share | train share: at the final (landing 1), at a worker's next break (landing 2) |
| City a line just reached | neutral colour | train share at the final |
| After an edit, city on screen | the old bubbles stay, as now | new ones replace them |
| After opening a save, kept result | its own city at once, others neutral | the final |
| Cores at 1 | the same, since the helper is a separate worker | the same, slower |

**A missing share never looks like 0%.** When the newest network reaches the city, or its reach isn't known yet, a first drawing:

- uses one neutral colour, under every colour scheme
- has no mode bar in the hover, and shows the line below instead
- gives `totals: null` when clicked, which already means "waiting"

It also carries a `first` mark. It is never put in `keptBuilt`, `modesP` or the saved result, and `isCurrent` never accepts it.

Sizes can grow slightly when the full answer comes, because trips with other places are missing at first (5.5% of Nanjing's). Record that in DECISIONS.md.

**New string, for her review:** bubble hover, (none) -> "Train share still calculating"

**If she says no:**

- Connected cities get no neutral drawing. Cities without her lines are still fixed.
- Landing 2 then matters most, and the wait becomes one worker's break.
- With a kept result or a restarted worker, a connected city still waits for the final. The 20 s goal can't be promised there.

## 5. The one check

`app/src/game/cityBubbles.test.ts`, run with `vite-node` like `demandWorkerQuery.test.ts`. The solving and focus workers **never answer**, and only the helper does. In every case the module must produce a drawing, with no solving-worker question among those the drawing waited on.

- **Cases:** no lines, connected, newly reached, after an edit, kept result, restarted worker, estimates only, an old retry timer pending.
- **Purposes:** all, work, one everyday purpose, airport.
- **Two more asserts:** a first drawing of a reached city is marked "share unknown", and a full answer that is empty twice and then arrives does replace it.

## 6. Diagnostics

Add to `dm-tag` (`demandTrace.ts`):

- `zone`: the city in view
- `bubbles`: `none`, `first` or `full`
- `asking`: the kind of bubble question that is out
- `empty`: the last kind that came back empty
- `hidden`: whether the tab is hidden

No running times, because entries are written only when something changes.

## 7. Docs and notes to correct

- `docs/demand-runtime.md`: L119-129, L214 (the phone exception), L263-264 against L290-296, L304. State the rule once.
- `DECISIONS.md`: L577 (accepts the wait in writing), L581, L608.
- `notes/T-4501.md`: "no case left where bubbles wait minutes".
- `notes/T-4265.md`: "the page has every zone's sums".
- `notes/T-3493.md`: the accepted wait.
- `notes/repeats.md`: "The loading bar sits at 90% for minutes". T-6924 fixed a clicked bubble, not the bubbles.
- Comments at `demandQueries.ts` L864-871 and `demandWorkerState.ts` L116-126.
- The wiki and `docs/ui-demand-views.md`: only if they say bubbles wait.

## 8. Landings

### Landing 1: the owner and the first drawing (about 90 min, TypeScript only)

**Builds**
- `cityBubbles.ts`, used by both effects in `commuterView.ts`. The nearby cities' effect has no retry today and gets one.
- One retry, owned by the newest ask: a newer ask cancels the older timer.
- A helper copy for any drawn city that asks for one, also for a city the shown result covers. `isBare` stays false there, so clicks and trips still go to the solving workers.
- `bareOpened` asks again for every drawn city.
- The neutral look, the string, the `dm-tag` fields, the test and the docs.

**Deletes**
- `unreadable`, `markUnreadable` and its two calls
- `bubblesBare`, `bareForBubbles`, and the bubble half of `bareFirst`
- the retry code in `commuterView.ts`

**Keeps**
- T-4051's half of `bareFirst`, which makes a new city's first calculation short
- `solvedShown`, which `fillNewZones` and `isBare` use
- `lastLegs`, until landing 2

**Done when**
- The test passes.
- One run on her Asia save, Cores at 1: edit, then pan to a connected city that was off screen at the last final. Bubbles within 20 s while still calculating, and the train share after the final.
- The memory figures in section 3 are reported.

### Landing 2: the train share from the last final (about 110 min, Rust and worker)

**Builds**
- Solving workers answer `subSums`, `purposeModes`, `regLegs` and `airLegs` from the kept last final at their next break, through `finalSource` as clicked bubbles do.
- **Everyday trips:** `modes_flow` already takes the kept figures, so this is a thin wrapper.
- **Commutes:** `sub_sums_day` read from `Shown.sub`.
- **Trips with other places:** `zone_legs` and `airport_legs` read from `RailFigures` and `PairTables`. This is the least certain part. Check first that those hold everything the two functions read.
- The shown network is kept in the workers' `versions` and the helper's `auxJobs`, however many newer ones there are.

**Deletes**
- `gone`, `lastLegs`, `lastReg`, `lastAir`, `addLastAir`
- `keepShownSums`, if the run shows on-screen cities keep their bubbles without it (on the edge)

**Doesn't cover:** a kept result or a restarted worker has no last final. The share waits for the final there; the drawing doesn't.

**Done when**
- A Rust test shows the kept answers equal the final's after a new network is set, like `shown_answers_survive_a_new_network`.
- The same Asia run shows the train share before the final.
- The full answer on the real NYC save is unchanged.

**Basis for the minutes:** T-6924's build took 112 min, T-6925's 82, and T-4501's two rounds 32 and 40. Reviews and the landing itself are extra.

**Changelog (landing 1, a fix):** "A city's demand bubbles show up within seconds while trips are being calculated."

## Production files

Landing 1:
- `C:\Users\anita\projects\maps\trainworld\app\src\game\cityBubbles.ts` (new)
- `C:\Users\anita\projects\maps\trainworld\app\src\game\cityBubbles.test.ts` (new)
- `C:\Users\anita\projects\maps\trainworld\app\src\map\commuterView.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\map\bubbles.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\map\demandHover.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\game\palette.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demandQueries.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demandClientPacks.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demandTrace.ts`
- the English strings file under `C:\Users\anita\projects\maps\trainworld\app\src\i18n\` (exact name not looked up)

Landing 2:
- `C:\Users\anita\projects\maps\trainworld\sim\src\demand\api\views.rs`
- `C:\Users\anita\projects\maps\trainworld\sim\src\demand\everyday\selection.rs`
- `C:\Users\anita\projects\maps\trainworld\sim\src\demand\intercity\selection.rs`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demandWorkerQuery.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demandWorkerPlan.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demandWorkerState.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demand.worker.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demandQueries.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demandClientPublish.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demandClientSolve.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\workers\demandClient.ts`

No new question for Anita: the yes/no this depends on is already filed. The one new string is in section 4.

VERDICT: PASS - two landings: one owner whose first drawing can only ask the helper worker, then the train share from the kept last final. The diagnosis's three-landing order is not needed.


## Corrections from the check (notes/T-7552-check.md); these win over the text above

- **Section 3:** measure on her Asia save (`asianita-day568.save`), never on `t1156-all-china.save` (her call, DECISIONS.md). Compare with master's figures from the same kind of run, not with old notes. The helper's memory is read in the one Asia run; the New York `perf_bench` run is asked for in the report and the orchestrator has it run.
- **Landing 1 files also:** `app/src/workers/demandClientPublish.ts` (calls `bareForBubbles`), `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`.
- **Section 5:** the test runs with `npm run test:ts --prefix trainworld/app src/game/cityBubbles.test.ts`.
- **Color by purpose:** `attachPurp` in commuterView.ts asks `cellModes` for four purposes: it skips a first drawing.
- **DECISIONS.md lines** are 578, 582 and 609, one lower after today's added line.
- **Changelog:** area demand, `--fix`.
- **Start:** once T-7493 and T-7548 free en.json. TypeScript only, so it can be built during the cut; it lands after the release.
- **Anita's answer, 12-23: yes.** "would rather see bubbles. most important thing is seeing bubbles fast so that i know where i want to build track and stations. so like itd be grey or osmething and say still calculating if u hover it?" The neutral color is gray. Both landings are wanted. The test of section 5 is what keeps this from being undone: its failure message names her 12-23 rule in DECISIONS.md.
