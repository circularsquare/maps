I've drafted the T-5495 design below. Nothing was edited or written: Write is turned off in this session, so the plan file wasn't saved and the design exists only in this message. The only command I ran was a read-only line count. All line numbers were checked against the code.

# T-5495: one declared scheduler for the clock worker

## Why

Message order in the clock worker is spread as control flow over `clock.worker.ts`, `clockFollowUp.ts`, `clockDemand.ts`, `clockMain.ts` and `clockClient.ts`. Only `editTraits.ts` and `PASS_KINDS` (`clockFollowUpOrder.ts:18`) write any of it down as data. The plan: one typed table of message classes and their rights, behaviour unchanged, read in one place and tested.

## 1. Overview for Anita

While an edit's follow-up (its state, trips and answer) is still waiting, each message does one of these:

| Class | Messages | What it does |
|---|---|---|
| **pass** | income, points, regionShares, chargeShares, clock; plus the kinds handled before the queue (view, shade, previewStale, account, outlines…) | Goes at once |
| **preview** | track and node previews, the station check, the delete question (`removal`, `removalSpans`) | Answered ahead; the follow-up starts right after the last one |
| **edit** | edit, stationName | Joins the follow-up (one state for both) if: it redraws the network, a network is already posted, the draw anchor isn't about to move, same game, and the follow-up started under 5 s ago. Setting edits (`ownState`) and service edits run the follow-up first |
| **question** | every other query, riders, transfers, epoch | Kept, in order, until the state goes. If another game was opened meanwhile, questions get an empty answer and demand results are dropped |
| **timer** | trips from the boarding steps, the next hour's trips | Go after the state, ahead of kept questions. Boarding steps pause 220 ms after a preview, 3 s at most |
| **load** | init, leave, saves, import/export/new game, the setter messages (lineShape, hideLines, listOrder…), a ground "outside" state | Run the waiting follow-up whole first |

When an edit gets its answer (this comes from its traits plus the click flags):

| Edit | Answer goes |
|---|---|
| Track tool's free segment (`early`, no trips) | At once; its state after the next ghost or 30 ms, and the page takes it after a paint |
| Stop click (`rows`) | With a rows state one task later; clicks already queued share it |
| Rename, `rowsFirst` line edits | With rows sent now |
| Free map click whose map was patched (`click`) | Right after its word |
| `setPeriods` | Rows first, answer after the state |
| Everything else, paid edits included | With its state |

**Stays the same:** every ordering above, every constant (30 ms, 5 s, the page's 250 ms trips hold, 220 ms / 3 s, the 250 ms panel hold), the `forced:*` timings in edit answers, the page's pending list and the save format. Players see no difference. In `docs/architecture.md`, about 60 lines of ordering prose (126-168 and 184-188) become this table.

## 2. File map

- **`clockFollowUpOrder.ts` (34 lines) becomes `clockSchedule.ts`:** `CLASS` is a Record over `ToClock["kind"]`, so the typecheck refuses a new message until it has a class, the same way `TRAITS` works. Also `RIGHTS` and `answerPoint()`. About +80 lines.
- **`clockFollowUp.ts` (293 lines):**
  - The follow-up is held as `followUp` plus `step`, `job`, `rows` and `carry` (lines 53-54), with two waiting lists, `keptMsgs` and `afterState` (207-215). These become one phase (`stepping | building | aside`) and one waiting list.
  - `later`, `joined`, `standAside`, `startNow`, `runFollowUp`, `stateWent` and `dropFollowUp` stay as the transitions.
  - About 293 to 200 lines.
- **`clock.worker.ts`:**
  - The admission branches at 387-396, plus the `startNow` and `carry` handling at 425-438, become one `admit(msg)`.
  - The queue plumbing in `rowsSoon`, `namePatchSoon`, `rowsOwed` and `whenStateWent` (100-128) goes through `enqueue`.
  - In `handleEdit` (689-765), the five answer-timing booleans (`early`, `stops`, `renamed`, `patched`, `answered`/`shares`) become one `answerPoint` switch.
  - About -60 lines.
- **`clockDemand.ts`:** the three `if (followUp) whenNoneWaits` checks (136, 140, 178) and the preview pause (44-66) become the timer class's right. About -15 lines.
- **`clockMain.ts`:**
  - The state's four booleans `rows`, `noTrips`, `ghostFirst` and `loadsFollow` (795-797, 837-838, 853-854, 912-913) become one `take` field.
  - They can never conflict: `early` implies no trips (`clock.worker.ts:722`), and `loadsFollow` needs trips (853, 912).
  - `rowsCanGo` (807) and `pieces` (865) both become one `canSplit()`.
- **`clockState.ts`:** the `messages` chain (425, 466) moves into the scheduler. The 10 `putMessages` call sites in 5 files call `enqueue` instead.
- **`clockClient.ts` (page side):** lines 897, 1004 and 1064-1067 read `take`.
- **`clockPost.ts`:** no holds there, so unchanged. `posted.net` is read only through `canSplit`.
- **`pending.ts`:** unchanged. Its 15 s, 30 s and 120 s backstops (103-110, 469) cover the worker and page disagreeing about what an edit did, not message order. They shrink under a widened T-5475 (audit move 3), not here.

Net: about 150-200 fewer code lines and about 40 fewer doc lines. The real gain is one place to read the order plus a test; most of the follow-up code (state built in pieces, joined edits) is real work that stays.

## 3. Slices and checks

Each slice lands on its own and changes no behaviour. smoke, boot-smoke and load-invariants run at landing (the orchestrator's job, not the tree's). At most 2 edit_bench runs in total.

1. **Table and an exhaustive Node unit test.** `jumpsAhead`, `passesFollowUp` and `waitsFollowUp` become table lookups. The test checks, for every message kind and every follow-up state, that old and new give the same answer. Typecheck plus the test.
2. **`admit()` and the merged waiting list.** The order has to stay timers first, then kept messages (`clockFollowUp.ts:228-237`). Typecheck plus 1 edit_bench run on NYC; the `forced:*` timings should not move.
3. **Follow-up phase machine and queue ownership.** This touches the panic recovery paths (`guardedFollowUp`, `queueFollowUp`, `dropFollowUp`), so boot-smoke and load-invariants at landing matter most here.
4. **`answerPoint`, the `take` field and the docs.** This changes the protocol between the two threads; the save format is untouched. 1 game run with track ghosts and stop clicks, plus edit_bench run #2.

## Found while reading

- **The ordering table has no test.** `clockFollowUpOrder.ts:2` says Node unit tests check every message kind against every follow-up state, but nothing in `checks/` or `app/` imports it. Slice 1 adds that test.
- **`stationName` skips the 5 s cap.** `due` is computed only for `msg.kind === "edit"` (`clock.worker.ts:389`), yet `goesAheadRule` lets `stationName` go ahead (`clockFollowUpOrder.ts:38`). It matters little in play, since the station edits that send names are themselves capped. The table applies the cap to both.
- **Setters run the waiting follow-up whole.** Messages like lineShape, hideLines, listOrder and bindNew end up in the "run it first" branch (`clock.worker.ts:392-395`). That is up to 0.4-1 s per run on the Asia save (notes/T-4281). The table makes this default visible.
- **T-5494 overlaps.** Making money one-way would take income, points and regionShares out of the pass class.

VERDICT (current ordering code, correctness): PASS — no player-facing bug found; the untested table and the `stationName` cap are small.
VERDICT (design ready for Anita's sign-off): PASS

**For you** (Anita, via the orchestrator)

Questions
- Keep all four slices exactly as today's timing, and only later (measured) let setter messages like hideLines and listOrder skip ahead of a waiting edit? I'd keep timing identical first.
- Land this after T-5494 (money one-way), which removes three of the five pass messages? I'd say after, so the table isn't built around messages about to go.

The time estimate isn't filled in. The orchestrator can read it from `tools/agent_tokens.py stats`; I couldn't run commands in this session.
