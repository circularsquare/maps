I couldn't edit anything: this session is read-only and the Write tool is turned off, so neither the design note nor a plan file was changed. The revision is below for the orchestrator to apply to `C:\Users\anita\projects\maps\trainworld\notes\T-5494-design-v2.md`. It covers only what you listed: findings 1 and 2, the rebuilt resend order, and the additions on 5 and 7. I left the stray agent text at lines 1-9 and 143-151 alone because it wasn't in the brief.

## Review claims checked against the code

All of these held:
- `lineFigures.ts:111` overwrites `since` on every change.
- `clockFeeds.ts:66-71` freezes `settledIncome` from the moment a line is first held.
- `clockClient.ts:1171` calls `resendFigures()`, which bumps `resend` (`clockFeeds.ts:205`), before `gameStamp.value = msg.game` at `:1173`.
- `regionMoney.ts:308` reads `lineShares.peek()` for the trains split, and `clockClient.ts:966` calls it as the state arrives.
- Run shares come only from track layout and whether the line is running (`regionMoney.ts:81-85`). So the worker can work them out for a new line without demand figures.

## Edits

**E1. §1 `pending` bullet (line 42): replace with**
- **`pending`**: `[lineNum, first][]` for the lines `linesPending` marks `"change"`. `first` is the world version the line first became pending at. `lineFigures.ts` keeps it in a second map beside `since` (`:27`). It is set only when the line is not already pending and deleted wherever `since` is (`:36`, `:105`). `since` keeps its job in the release rule (`:35`) and stays on the page.

**E2. §2 "Stand-in and release", second paragraph (line 63): replace with**

The `settledIncome` block moves into the worker with its rule unchanged: a held line is paid what it earned before it was first held, and keeps that through later edits (`clockFeeds.ts:66-71`). The worker can't take "the last entry before this feed" as the page does, because it remakes entries from its own world (`money.ts:213`) before the page's `pending` arrives, and `demandFeed` waits behind a follow-up. So:
- Each worked-out line entry is stamped with the worker world version it was made on.
- A line in `pending` with `first = F` is paid the newest entry made on a version below F. If there is none (a line just loaded, or after `restart()`), it is paid its current entry, as the page does now.
- Entries are pruned only by what the page has said, never by count:
  - When a feed shows a line not pending at world version W, every entry older than its newest one at or below W goes.
  - While a line is pending, the worker keeps only the stand-in and the newest entry.

Pending and figures travel in one message, so a line is never released before the figures that released it arrive. The signature rule (`lineFigures.ts:97`) stays on the page only.

**E3. §2 "Worker inputs (finding 7)" (line 54): append**

Stage 1 also needs a module split before a worker can load the rules:
- `stopsById` lives in `game/world.ts`, which imports i18n and page modules.
- `points.ts` imports i18n and `loading`.

The rules and `stopsById` move to files a worker can load, and the page modules re-export them.

`worldDiff` gets its changed ids from the page's `noteStep` (`clockClient.ts:952`). Without them it walks every node on each state (`worldDiff.ts:233`). The worker passes the ids its own state build already knows. Stage 1 times `toWorld` and the diff together on NYC.

**E4. §2 "Zones (finding 5)" (line 67): append**

The page and the worker load outlines at their own moments. For a while, the page's build split (`chargeShares`) and the worker's upkeep shares can place the same track in different regions. This moves only region ledgers, never cash, and it ends once both have the place's outlines. Accepted. Stage 1's worker-load check adds `game/boundaries.ts` with `dataUrl` and `patientFetch`, and the NYC timing includes the outline load.

**E5. §3 (lines 70-81): replace the whole section with**

The worker answers **every** `demandFeed` with a `workedFigures`. That includes feeds where no result changed and feeds with no lines: a feed that changes only `pending`, `starsWait` or `made`, or brings equal figures, still gets the stamps back. The worker also sends one unasked after any of its own input changes. It is never sent with the hourly money state.
- **Stamps:** `game`, `world`, `seq` and **`inputs`**. `inputs` is one worker counter, bumped whenever the worker changes an input of the sums by itself: fares and other money terms, run prices, zone outlines arriving. The money state also carries its current value.
- **Per-line deltas with `order`:** as before. They are empty when nothing changed.

`moneyCaughtUp` is true when all three hold:
- `workedFigures.seq` equals the last `seq` posted.
- `workedFigures.world` has reached `moneyWorld`'s version.
- `workedFigures.inputs` is at least the money state's `inputs`.

The same three readers wait for it as before (`scoreSettled`, `editNote.ts:220`, `fareEstimate.ts:104`). This also fixes the ambiguous citation: the latch is `points.ts:392-395`.

**Trains charge split.** The worker does it, and the page's `chargeShares` carries `build` only. When it arrives, the worker splits the held trains charge (`clock.worker.ts:992`) by the line's run shares on its own world for that edit. If the line was built in that edit, the worker works them out on the spot. `build` is the fallback only for a line that isn't running. The page's read at `regionMoney.ts:308` goes.

**Display readers accept a round trip's lag**, since none of them feeds money or a save: `profitEstimate.ts:59,68,84`, `stretchMoney.ts:69`, `today.ts:242`, `LineInspector.tsx:405`.

The `moneyWorld`/`sameShape` paragraph stays.

**E6. §5 (line 93): replace the "On rebuilt" sentence with**

On `"rebuilt"` (`clockClient.ts:1171`, and the side flip at `clock.worker.ts:1046`), the page sets `gameStamp` first and calls `resendFigures` after it, so the whole feed carries the new game's stamp. Today the resend comes before the stamp. With stamped feeds, the worker would drop the whole feed, and income and points would stay at zero after a side flip or a rebuilt model with no new solve.

**E7. §6 `clockFollowUpOrder.ts` bullet: append**

`chargeShares` still passes ahead, now carrying only the build split.

**E8. §7 runs: add after "A second game… side flip."**
- **A line edited twice while held**, with the second edit after partial results of the first. It is paid its pre-edit income throughout.
- **An edit that changes only pending or the market gate, and a fare change with no new figures.** The score and the edit note still settle.

**E9. Self-check (lines 129-141): replace the lines for 1, 2, 5, 7 and smaller points**
- Finding 1: PASS. The page sends the version each line first became pending at. The worker pays the newest entry made before it and prunes only on the page's word, with no fixed count.
- Finding 2: PASS. Every feed gets a reply, the `inputs` counter covers what the worker changes by itself, the worker does the trains split, and display readers accept the lag.
- Finding 5: PASS. The coupling between the two outline loads is accepted, and `boundaries.ts` is in the stage 1 check.
- Finding 7: PASS. The module split and the `worldDiff` ids are named as stage 1 work.
- Smaller points (game stamp, rebuilt resend order, cover, what comes back): PASS.

## Self-check of this revision

- VERDICT (finding 1): PASS. The stand-in is chosen by the first-pending version and entries are pruned by what the page has said, which closes both the twice-edited case and the long-held case.
- VERDICT (finding 2): PASS. The gate can't stick and the stamp covers the worker's own inputs. The trains split no longer reads page shares, and each display reader is accounted for.
- VERDICT (resend order): PASS.
- VERDICT (findings 5, 7 additions): PASS.
- VERDICT: FAIL. The text is drafted but not applied, because this session can't write. The orchestrator needs to apply E1-E9.

**For Anita** (via the orchestrator)

Questions
- T-5494, region ledgers: while zone outlines load at different moments in the page and the clock worker, a new track's build cost can sit in a neighbouring region for a moment. Cash doesn't change. Is that OK? I'd say yes.
- T-5494, edit timing (reworded from v2): a changed line can be paid on its old figures moved onto its new stops until the page reports it pending. Stage 2 measures how long that wait is. Is that OK? I'd say yes.
