I read the code and ran nothing. The closed-lap mend is right; the button change leaves one fault.

1. **FAULT: the old button text is still in all 15 translations.** `schedulePanel.dropTrainChanges` is gone from `en.json` and `context.json`, but it stays in every other `app/src/i18n/messages/*.json` and `sources/*.json` (e.g. `de.json:3916`, `ar.json:2347`). `checks/i18n.mjs:190` faults each one ("no such key in en.json"), and smoke runs that check. Fix: `node trainworld/checks/l10n.mjs drop schedulePanel.dropTrainChanges`.

**Closed lap: PASS.** `runs.rs:809` now clears the departure copy's time when the new closed order visits that station twice. Outbound B starts unset and return B keeps 90 s, on both laps. A lap that visits it once keeps its time, and so does an opened loop.
**Test: PASS by reading.** `turn_tests.rs:704-718` restores A-B-M-K-M-B-A through `set_stops`. Without the mend, outbound B would get 90 and its `None` check would fail. It checks lap 0 only; lap 1 uses the same code.
**Rebase: PASS.** T-8370's level is 133 (`save.rs:545`) and T-8314's file makes 134, so older saves still reroute once. T-8370 changed route steps and T-8204 map drawing and speed reasons; I found no function that either shares with this task, and no conflict markers.
**Messages: PASS on screen.** Each message wraps onto its own line under its box, 2 px below it and with 4 px extra after it. "Drop changes" serves trains and trams, and other languages show it in English until translated.
Minor, not counted: the message has class `bad`, but I found no style rule that colours it red there.

VERDICT: FIX 1
