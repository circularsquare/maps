# T-7129 plan: the money history stays cheap however long a game runs

**Call made mid-build, 12-19 09:59 (orchestrator, answering t7129's question 1):** Rename it to checks/ledger-changes.test.mjs (the allowlist takes node trainworld/checks/ledger-changes.test.mjs; I checked) and run it in your tree. Update the plan's references to the name in your report. Question: "The plan asks for a new Node check trainworld/checks/ledger-changes.mjs, and running node trainworld/checks/ledger-changes.mjs was refused by the permission check (while tracked checks like removed-zone-ids.mjs run fine). Should I rename it to checks/ledger-changes.test.mjs (which the command list allows), or leave it as checks/ledger-changes.mjs for landing to run, or can you allow node trainworld/checks/ledger-changes.mjs? I would pick renaming to checks/ledger-changes.test.mjs if you want it run in-tree, or keeping checks/ledger-changes.mjs if landing runs it."

**Call made mid-build, 12-19 10:36 (orchestrator, to t7129):** Opus review PASS with items before landing: artifacts/trainworld/claude-reviews/t7129-code.md. Do findings 4-8 (delete checks/ledger-changes.mjs, fix the INDEX row by regenerating it, add ledgerStore.ts to docs/code-map.md now that t7110 holds nothing you need there, drop the unused LEDGER_HOURS re-export and the unreachable snapshotLedgers fallback). For 2: run t1053-load-check's real-save case so loadLedgers and the region merge are exercised, and say what it showed. For 3: one game run on asianita-day633 with one paid edit and one reload, checking the money figures match across it. For 1: in your report, state the year-5 numbers plainly against the plan's stop rule (new-day post 81.1 kB vs master's hour post 61.8 kB) and whether the gap is worth closing. Fix your own code if anything fails; ask before changing a test's expected result. Report with Fate.

**Call made mid-build, 12-19 10:38 (orchestrator, answering t7129's question 1):** Leave it; I delete it at landing. The two files are not identical now: make sure ledger-changes.test.mjs has everything the old ledger-changes.mjs checks, and say so in your report. Regenerate INDEX.md as if the old file were gone (or note the one stray row I should expect). Question: "Opus review finding 4 asks me to delete the leftover untracked trainworld/checks/ledger-changes.mjs (superseded by ledger-changes.test.mjs) before regenerating checks/INDEX.md with checks_index.py. I have no delete-file tool and Remove-Item/rm is not in the command allowlist. Should I leave it for you to delete, or can you delete it in t7129 or allow Remove-Item trainworld/checks/ledger-changes.mjs?"

**Call made mid-build, 12-19 15:26 (orchestrator, to t7136):** Review passed: trainworld/notes/T-7136-review.md (on master); fix any nit in it that is a real fault. Then finish your budget row: one game run (play.mjs) that loads a save older than 120 days and shows the Money tab's totals unchanged before and after a day's fold, node trainworld/checks/gates.mjs --change feature, and report with Fate. Ask the orchestrator for the perf_bench run in your report; don't run it.

Planner p7129, 12-19, read-only, against master 14c3b2314. Built on notes/T-7129-diagnosis.md (probes in
`artifacts/trainworld/scratch/d7129/`). Nothing here was run except the diagnosis's figures it quotes.

**Call after the plan check (orchestrator 8, 12-19):** the four fixes in notes/T-7129-check.md section 5 are part of this
build: clockMain.ts's two moneyState() callers, heldCharges.clear() kept on load and new game, an unmarked entryIn for
unsettleAfter's local lists, and LEDGER_HOURS in ledgerStore.ts with the first-post drain and takeMoney reading this.money.m.
This build is the first landing only; the fold into weeks (ledgerFold.ts, MoneyHistory.tsx) is T-7136.

**Differs from the diagnosis:** its fix 2 (folded months and kept days as two lists) is dropped. Once posts carry
changes keyed by day, a fold is one removed day and one grown month entry per region, wherever they sit in the list,
so the list's layout no longer matters. Its fixes 1 and 3 stay, as two landings.

## Simplest model and invariant
- **One owner:** the clock worker's ledger store (new `workers/ledgerStore.ts`) holds every day and hour ledger, the
  network's and each region's. Nothing else holds or replaces them. The page holds a copy that changes only by the
  store's change lists.
- **Invariant:** after each money post, the page's ledgers equal the store's, and a post carries only the entries
  written, folded or dropped since the one before, keyed by day or hour (whole lists only on the first post, after a
  load, or when the page asks for a whole state).
- **How changes are known:** every write already goes through `dayEntry`, `hourEntry` or `regionEntries`, in the same
  synchronous step as the write (settle, bookTrains, bookCharge, chargeShares). Those mark the key they hand out; the
  fold marks the day it removed and the entry it grew; the 48-hour cap marks the hour it dropped. The post looks each
  marked key up: still there, its copy goes; gone, it goes as dropped. No diff, no per-entry copy of the whole history.
- **Why nothing simpler works:** keeping the whole-record diff and only fixing its index walk (fix 2) still copies and
  compares every entry every hour (118 ms at year 1 on the Asia shape; `keptCopy` plus `diffValue` over 100k entries).
  Posting only the viewed region would need the page to tell the worker what it shows and every reader to wait for
  an answer; four readers need yesterday or the past 24 hours of any region.
- **Year-1 peak (second landing):** days older than DAYS_KEPT fold right away into one entry per Monday week cut at
  month starts, and those into months once the ledger spans more than HISTORY_COLS weeks. Each folded entry lies in
  one chart week and one chart month, so every History column sums the same entries' totals as now.
- Track rules: none touched; 0 rows added, 0 removed.

## Landings
- **T-7129 (this task): "Money posts send only the ledger days that changed".** Removes the hour post's growth with
  game age and the 3.2 MB patch each game day. About 90-110 min, Astra (or Neon: the new check and the tree probe run
  under `checks/`, which both may run). Serves P1.
- **New task, {after:T-7129}: "Old money days fold into weeks right away".** Removes the year-1 save peak (11.9 MB
  json, 510 ms a write at year 1 against 6.6 MB, 263 ms at year 5). About 45-60 min, same builder. Line memory, P1
  with T-7129 or P2: the orchestrator's call. Worth it only for many-region saves around year 1 (a half-second
  autosave on 243 regions); if that seems too narrow, close it instead.

## Changes, T-7129
- **app/src/workers/ledgerStore.ts (new):** the network's days and hours and the regions' map (moved from `cs.ledger`,
  `cs.hourLedger` and clockMoney's `regions`); `entryIn`, `dayEntry`, `hourEntry`, `regionEntries` moved here, each
  marking what it hands out; `loadLedgers` (a save's lists merged and folded, as openSave does now), `clearLedgers`,
  `replaceLedgers` (unsettleAfter's trimmed lists), each marking the store whole; read access for the save, the loan
  check, unsettleAfter and `regionNow`; `takeLedgerChanges` (drains the marks: whole lists, or per ledger its puts and
  dropped keys); `applyLedgerChanges` (the page's side: drops by key, puts by key in order, a new list per changed
  ledger); `withLedgers` (puts the three ledger keys into a money record in one fixed order, used by both sides so
  the check's JSON compare lines up).
- **ledgerFold.ts `foldLedger`:** also returns the days it removed and the entries it grew (rule unchanged).
- **clockMoney.ts:** `moneyState` no longer builds `ledger`, `hours`, `regions`; `sendMoney` reads today's fares from
  the store; `unsettleAfter` reads and hands back through the store; `loadRegions`, `savedRegions`, `regionNow` read
  the store. Moved out: `regions`, `entryIn`, `dayEntry`, `dayIn`, `hourEntry`, `regionEntries`.
- **clockPost.ts `moneyPost`:** sends the rest of the record as now plus `takeLedgerChanges()` in the same
  MoneyPatch (same base and serial); whole ledgers when `moneyHeld` is null or the store is marked whole; in check
  mode `checkMoney` is the whole record with whole ledgers. `HELD_AS_THEY_ARE` keeps only `lineDays`.
- **protocolState.ts:** `MoneyPatch` gets the ledger changes; the worker's record type omits the three ledger keys;
  the page's `MoneyState` is unchanged, so no page reader changes.
- **clockClient.ts `takeMoney`:** applies the patch, then `applyLedgerChanges` onto the held record's ledgers.
- **clockSaveOpen.ts `header`, `openSave`, `newGame`:** through the store (`loadLedgers`, `clearLedgers`, its read
  access). **clockState.ts:** `cs.ledger`, `cs.hourLedger`, `LEDGER_DAYS` go; `loanOp` reads the store.
- **clockDemand.ts `bookCharge`, clock.worker.ts `chargeShares`, clockMoney.ts `bookTrains`, `settle`:** import
  paths only.
- **Docs:** docs/architecture.md, the money record paragraph (T-3803): ledgers go as changes keyed by day from
  `ledgerStore.ts`, the rest as a patch. docs/code-map.md: the new file. wiki/ledgers.md "In the code": the moved
  names. docs/track-and-service.md "Fares and the ledgers": unchanged in this landing.

## Changes, second landing
- **ledgerFold.ts `foldLedger`:** fold every entry older than `today - DAYS_KEPT` (never the last) into its bucket:
  (Monday week, month) while the list spans at most HISTORY_COLS weeks, month after. A bucket keeps its earliest
  day. Load already folds (openSave), so old saves come out in the new shape.
- **Docs:** track-and-service.md "Fares and the ledgers" and wiki/ledgers.md "What the ledgers keep": the new rule.
  MoneyHistory.tsx `binDays`: its T-3757 comment only.

## Readers, from a search (one owner: ledgerStore.ts)
- Page, through `moneyState` (shape unchanged): money.ts:39 (today, hour); regionMoney.ts:131-141 `regionLedger`;
  MoneyHistory.tsx:55-58 (the charts); MoneyTab.tsx:54, :337-340 (yesterday), :481 (`LoanRows`, network days);
  Cities.tsx:46-52 (a region's yesterday); LineMoney.tsx:87 (today's day); points.ts:47-56 (each region's 48 hours);
  account.ts:470, achievements.ts:630 (last hour only). Achievements, stars and goals read no ledger.
- Worker: clockMoney.ts:55, :67, :92-98 (writers), :153-159 `regionNow`, :201-208 load and save, :241-284
  `unsettleAfter`, :351-353 `moneyState`, :366 `sendMoney`, :372 `sendCash`; clockDemand.ts:314-320;
  clock.worker.ts:1035-1036; clockState.ts:271 `loanOp`; clockSaveOpen.ts:35 `header`, :380-385, :462-464.
- Save header (unchanged bytes): sharedSave.ts:138-146 `forShare`; saveFile.ts:446-452 (removed zones' ledgers).
- Checks: t1053-load-check.mjs:37, :78-80; removed-zone-ids.mjs:52, :72-73; t3521-weekends.mjs:182-183 (page hours).

## Deletes
- clockMoney.ts `keptCopy`, `sameShallow`, `entryCopies` (T-4149's kept copies: nothing walks the history any more).
- clockState.ts `LEDGER_DAYS` (Infinity, a cap that never caps) and `cs.ledger`, `cs.hourLedger`.
- clockPost.ts `ledger`, `hours`, `regions` from `HELD_AS_THEY_ARE`. `diffValue`'s array `drop` stays (lineDays).

## What the player will see
Nothing different in the Money tab: the same charts, figures and region panels. Long games on saves with many
regions stutter less as the clock runs and after each edit (about 11% of the clock worker on the Asia save at 100x
today). After the second landing, autosaves of games around one game year old are smaller and quicker. Saves stay
the same files: old ones load unchanged, and the second landing's saves read the same in older builds. One
changelog item for the first landing, area performance: "Long games no longer slow down the clock as their money
history grows."

## Not asked for
- None to build. An idea: each line's 31 days (`lineDays`) could go through the same store, so every kept history
  posts one way. They don't grow with game time, so it is consistency only; it needs no question, and I'd leave it
  unless the store makes it a few lines.

## Edit time and derived state
- **Edit time:** better. Each edit's state post stops copying and diffing every region's history (about 65 ms at
  year 5 on the Asia save). Added per post: a lookup per marked key, and on the page a new list per changed ledger.
  That is a copy of references, not entries. No whole-world scan, no skipped cache, no whole-save work per edit.
- **Derived state:** the page's ledgers, a copy of the store's kept in step only by `takeLedgerChanges` and
  `applyLedgerChanges`. `?patch=check` already compares the rebuilt record with the whole one (T-3803 check); it
  now covers the ledgers.

## Done command and tests
- New Node check `checks/ledger-changes.mjs` (loadApp, like removed-zone-ids.mjs), with an INDEX.md row. It must
  show:
  - over 3 game years of writes to several regions, with folds, the 48-hour cap, a charge moved to an earlier day and
    hour, a reload and an unsettle trim, the page's ledgers rebuilt from each post's changes deep-equal the store's;
  - each post with no reload carries at most the entries its writes touched.
- Second landing adds: every folded entry lies in one Monday week and one month, and per-week and per-month sums equal
  those of the unfolded days.
- Stop rule (both landings): one run of a tree probe (`checks/<tree>-probe.mjs`, from d7129's probe.mjs, removed
  before landing). On asianita-day633's shape it times master's post (the diagnosis's own keptCopy, `diffValue` and
  structuredClone) and the new one (marks, `takeLedgerChanges`, structuredClone, `applyLedgerChanges`) on the same
  ledgers. It reports the hour post and new-day post at as-saved, year 1 and year 5. Done when:
  - the new hour post and new-day post are below master's at year 1 and at year 5;
  - the new figures at year 1 and year 5 are within the run's own spread over 12 reps of the as-saved one;
  - the new-day post's bytes are below master's hour post's bytes.
  Second landing: the save part at year 1 below master's year 1 in the same run, and at year 5 no larger than
  master's.
- Game run (budget row App logic, one run): asianita-day633 with `?patch=check` at top speed over two game days. The
  network ledger already folds daily at this age, so a fold is crossed. No "T-3803 check" error; the Money tab's
  History for the network and one region is unchanged across the day.
- Load path: `node trainworld/checks/held-saves.mjs`, `node trainworld/checks/t1053-load-check.mjs`,
  `node trainworld/checks/removed-zone-ids.mjs`.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- Fixture: d7129/probe.mjs's `shaped` for the probe; removed-zone-ids.mjs's `day`/`hour` makers for the check.
- No benchmarks. sim/ is untouched: no WASM build, no save-levels file.

## Production files
T-7129:
- app/src/workers/ledgerStore.ts#*
- app/src/workers/ledgerFold.ts#foldLedger
- app/src/workers/clockMoney.ts#regions#entryIn#dayEntry#dayIn#hourEntry#regionEntries#regionNow#loadRegions#savedRegions#unsettleAfter#keptCopy#sameShallow#entryCopies#moneyState#sendMoney#sendCash#bookTrains#settle
- app/src/workers/clockPost.ts#moneyPost#heldMoney#HELD_AS_THEY_ARE
- app/src/workers/protocolState.ts#MoneyPatch#MoneyState
- app/src/workers/clockClient.ts#takeMoney
- app/src/workers/clockSaveOpen.ts#header#openSave#newGame
- app/src/workers/clockState.ts#LEDGER_DAYS#cs#loanOp
- app/src/workers/clockDemand.ts#bookCharge
- app/src/workers/clock.worker.ts#chargeShares
- checks/ledger-changes.mjs, checks/INDEX.md
- docs/architecture.md, docs/code-map.md, wiki/ledgers.md

Second landing:
- app/src/workers/ledgerFold.ts#foldLedger
- app/src/ui/MoneyHistory.tsx#binDays (comment)
- checks/ledger-changes.mjs
- docs/track-and-service.md, wiki/ledgers.md

## Estimate
- Similar: T-3757's fold, 115 min (Opus, one run); T-4149's later stages, 18-26 min; T-3803's money patch took
  several long runs, but it also built the whole patch machinery, which stays.
- T-7129: one new module of about 150 lines, moves, and the client side: **90-110 min**.
- Second landing: one key function and its test: **45-60 min**.

VERDICT: simplest
edit time ok (better)
derived state: the page's copy of the ledgers, kept by one change list and covered by ?patch=check
visible: nothing in the Money tab; less stutter in long many-region games; saves unchanged in shape
