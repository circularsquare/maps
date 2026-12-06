I've read the design, the audit note and the eight worker files; here is the review.

# T-5495 design review: tweak, then approve a smaller version

Read-only review. Nothing edited, nothing run.

## 1. Is it a net simplification?

Partly. The table and its test are a real gain. The rest is mostly re-arranging code that works.

- **Worth doing:** a typed class table that the typecheck forces every new message kind into. Today a new kind falls silently into "run the waiting follow-up whole first" (`clock.worker.ts:392-395`).
- **Confirmed:** `clockFollowUpOrder.ts:2` promises Node tests, and nothing outside notes and docs imports that file.
- **Oversold:** the design admits most follow-up code is real work that stays. The 150-200 line saving comes mainly from slices 3 and 4, which are also the risky ones.

## 2. Soundness against the code

**The `take` collapse rests on a false claim.** The design says the four state flags never conflict because `early` implies no trips (`clock.worker.ts:722`). That holds for one edit only.
- When two edits share a state, `joined` takes `early` from the later edit and `trips` from either (`clockFollowUp.ts:72`).
- `settleOwed` can also turn trips on for a waiting early follow-up (`clockFollowUp.ts:129`).
- So a stop click followed quickly by a free track segment gives a state with `ghostFirst` and trips together.
- The page handles the two separately: `clockClient.ts:897` defers past a paint, `clockClient.ts:1064` holds for trips.
- A one-value `take` would drop one of them, giving either a ghost that shows late or a frame of old trips on new runs.
- Only `loadsFollow` with `ghostFirst` is truly impossible, because service edits never join.

**Class cannot be a Record over kind alone.**
- `query` splits by `q.what`: `removal` and `removalSpans` jump ahead, the rest wait.
- `blueprintQuote` and `lineCost` are re-queued after a ground wait (`clock.worker.ts:196`).
- `epoch` and `leave` skip the queue only in some states (`clock.worker.ts:137`, `141`).
- The table needs a class function plus guards, or it describes less than the code does.

**Merged waiting list.** The design notes timers go first. It misses that the two lists stamp the game differently.
- Kept messages record the game when they are kept (`clockFollowUp.ts:210`).
- Timer work records it when the state goes (`clockFollowUp.ts:229`).
- After a panic rebuild (`clockPanic.ts:286` calls `dropFollowUp`), one stamp for both could drop a `sendTrips` that today still runs.

**Three phases are too few.** The code has five situations:
- held, with no step or job yet (the test at `clock.worker.ts:427`);
- stepping;
- building;
- aside (`carry`);
- inside a piece, where `followUp` is set to null on purpose so the trips at the piece's end don't wait on their own follow-up (`clockFollowUp.ts:157`, `clockDemand.ts:178`).

A phase field that stays set during a piece breaks that last one.

**`answerPoint` works only as a function of runtime facts.** The five booleans are mutually exclusive, so one value is fine. It does not come from "traits plus click flags" alone:
- it depends on `trips`, `charge`, whether a patch exists, `rowsCanGo()` and whether `sendRows()` succeeded (`clock.worker.ts:722-743`);
- `shares`, an early answer that still owes a world, is a second dimension (`clock.worker.ts:749`, `760`);
- the `setPeriods` rows are an extra send, with the answer still going with the state.

**Slice 1 contradicts itself.** It promises that old and new give the same answer, yet applies the 5 s cap to `stationName`. That is a behaviour change and should be its own line.

**The lasting test.** Once the old functions are gone, the test should check rules, such as "a preview never waits" and "no kind both passes and waits". A copy of the table would be a second hand-kept list.

**`rowsSoon` and `namePatchSoon`.** Both take a `setTimeout` hop before joining the queue, on purpose (`clock.worker.ts:102`, `110`). Routing them through `enqueue` must keep the hop.

## 3. Recommendations

- **Timing identical first:** yes. Letting setters skip ahead is a separate, measured change, which the table makes easy to do later.
- **After T-5494:** yes for slices 2-4. Slice 1 can land before: it is cheap, and T-5494 would then only delete three entries from it.
- **For Anita: tweak, then approve in part.**
  - Approve slice 1, with the class as a function and the `stationName` cap split out.
  - Approve slice 2 only with the game-stamp rule written down.
  - Defer slice 3 until slice 1's test exists and T-5494 has landed, then judge whether it still pays.
  - Slice 4: keep `answerPoint` as a pure function. Either drop `take` or make it two fields, one for when the page takes the state and one for the trips hold.

VERDICT (current ordering code): PASS
VERDICT (class table and test, slice 1): PASS
VERDICT (`take` collapse and the three-phase machine as written): FAIL
VERDICT: FAIL — the design is sound in outline but its `take` collapse rests on a claim that joined edits break; fix that and the phase list before sign-off.

**For you** (Anita, via the orchestrator)

Questions
- Approve T-5495 as slice 1 now (table plus test, timing identical), with slices 2-4 re-proposed after T-5494 and the `take` and phase fixes? I'd say yes.
