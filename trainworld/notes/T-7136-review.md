I found nothing that blocks landing. The fold keeps every Money tab figure the same: each folded entry sits inside one chart week and one chart month. Everything below comes from reading the code; I ran nothing.

**Simplicity first.** I don't think a simpler model works.
- If the fold went straight to months, the chart could no longer draw week columns while the game spans 90 weeks or less.
- If weeks were not cut at month starts, a week that crosses into the next month could not be split when the fold later switches to months.
- The switch from weeks to months uses the same 90-week test as the chart (`weeksSpanned(...) > HISTORY_COLS`). The fold measures the stored list, which never spans more than the list the page draws, so whenever the fold has gone to months the chart has too. Nothing is repaired after the fact. On the plan's own terms it is the simplest model.

## 1. Readers of the ledger entries, and whether any needs a single old day

| Reader | What it reads | Days back | Safe |
|---|---|---|---|
| `MoneyHistory.tsx:55-99` (all-time chart) | whole list, grouped | all | yes, see below |
| `MoneyHistory.tsx:146` (30-day view) | entries in the last 30 days | 30 | yes, under the 120 kept |
| `MoneyTab.tsx:337-340` | yesterday, network and region | 1 | yes |
| `MoneyTab.tsx:481/497`, `loan.ts:57-61`, `clockState.ts:268` (loan) | last 7 entries before today | 7 | yes, the network writes a day entry every settled hour |
| `Cities.tsx:46-52` | a region's yesterday | 1 | yes |
| `LineMoney.tsx:87`, `money.ts:39`, `regionMoney.ts:131-141`, `clockMoney.ts:111-117` (`regionNow`), `:276-291` (`sendMoney`, `sendCash`) | last entry only | 0 | yes |
| `clockMoney.ts:174-219` (`unsettleAfter`) | days after the clock day | 0 to 2 in practice | yes, the load folds against the clock day first (`clockSaveOpen.ts:380`) |
| `sharedSave.ts:141-147` (`recentRegions`) | region days from today minus 120 on | 120 | yes, folded entries are all older than that and get dropped |
| `saveFile.ts:446-452` (removed zones) | joins two regions' lists | n/a | yes, `mergeLedger`, then `foldLedger` on load re-joins any split bucket |
| `clockSaveOpen.ts:35` header, `ledgerStore.ts:161-167` | save copy | n/a | yes, the shape is unchanged |
| points.ts, account.ts, achievements.ts | hour ledgers only | n/a | not affected |

**The all-time chart.**
- **Always grouped.** A fold only touches entries older than today minus 120. The page list always ends at today: the network has today's entry, and a region gets `newDay(day)` added (`regionMoney.ts:139`). So any list holding a folded entry spans at least 122 days, more than the 90 the chart shows ungrouped (`MoneyHistory.tsx:73`), and the chart always groups it.
- **Same sums.** Week columns (keyed by Monday) contain whole (week, month) buckets, and month columns or runs of months contain whole months.
- **Same date ranges.** A bucket keeps its earliest day, so `first`, `start()` and `n = to - from` stay the same. Each column's sum and daily average come out identical.

## 2. A bucket never mixes two weeks or two months
`ledgerFold.ts:35` asks for the same Monday and the same month, compared against the bucket's earliest day. A week cut at a month start therefore stays two buckets. In month mode (`:34`) those two pieces land in different months anyway.

## 3. Folding twice changes nothing, and day-by-day folding equals folding once
- **Twice.** After one pass, neighbouring entries older than the cut are in different buckets, so a second pass merges nothing. A day is only ever inserted at today or a day or two back (`chargeShares`), always newer than the cut.
- **Day by day.** The switch to months depends only on the list's first and last day. Neither moves backwards in normal play, so the switch happens on the same day either way. Merging week buckets later gives the same keys as merging raw days.

## 4. Saves
- An old save with every day kept is folded on load (`ledgerStore.ts:136-137`) at the clock day, after the start zone sets the day shift (`clockSaveOpen.ts:379-380`). That is one fold in one go, which point 3 shows equals the running game's.
- A save written after folding reloads with the same entries. Saving rounds each entry to the dollar, now once per bucket, which no chart can show. Older builds read these saves correctly: week buckets fit their week columns and their month fold.

## 5. Cost
The fold runs only when `dayIn` adds a new entry (`ledgerStore.ts:82`), which means at a day change. It never runs per frame or per edit.

## Findings (all nits)
1. **The test's number choice hides rounding-order effects** (`checks/ledger-changes.test.mjs`, around lines 240-258). Every value in the "day by day equals folding once" test (`10 + (d%17)*0.5`, `1.5`, `5.5`, whole numbers) can be stored exactly as a float. Real fares can't. Once the fold switches to months, the running game adds week totals together, while a one-go fold on load adds the days one by one. Real figures then differ in the last bits (about 1e-15 relative), so `deepEqual` would fail on real fares. No player sees this (saves round to the dollar), but the test claims more than the code gives. The test should say "equal up to rounding" or use an approximate compare.
2. **A code comment is now wrong** (`app/src/game/sharedSave.ts:138-140`). It still says region ledgers hold "one entry per region per day for 90 weeks before `foldLedger` folds them". The rule is now 120 days, then weeks.
3. **Cost grows with the folded history, not with what is newly folded** (`ledgerFold.ts:40`). Each new day the loop starts at the first entry and walks every bucket already folded, then shifts the list (`:49`). That is up to about 110 buckets per list in week mode and 12 a year after. With 243 regions that is about 27,000 cheap date comparisons per game day (`weekdayOf` and `dateOf` are a few integer operations each), so no change is needed. It is just a little more than "linear in the entries it folds".

Not new and not worth action: if a load pulls the clock back across the 90-week line (`unsettleAfter` trimming), a list can go back to week mode while still holding month buckets. The old month fold had the same edge case. Only the pre-T-715 case of a clock behind its ledger by more than 120 days could reach it.

VERDICT: PASS
