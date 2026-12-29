I found one real fault: a price called off just after the edit is tried can leave a bus line's hourly rates changed. I read the code only; I ran no tests or builds, and I haven't reproduced the fault in a game.

## The fault: rates not put back when the price stops just after the trial edit

**Where:** `sim/src/track/world/history.rs:1443-1447`. This stop comes after `apply_checked` and before `services_after`. It takes the edit back with `roll_back` alone (`history.rs:648-674`), which reapplies the inverse and restores only `line_broken`. The later stop (`1456-1458`) is safe, because it goes through `restore`, which puts the recorded `Rates` back.

**Why the inverse isn't enough:**
- When a line's service settings change, `write_line_with_service` rebuilds `line_tph` from the line's rows (`net/edit.rs:599, 655-657`). Its own comment says this flattens rates that were set slot by slot.
- The trial does this once and the inverse does it again, so the original rates are gone.
- `wasm/mend.rs:116-120` already saves and restores `line_tph` around `set_line` for this reason.

**A Construct price does this to running lines.** `construct_ops` writes a constructed bus route whose BRT lanes are still in the blueprint, changing `brt` and `brt_bp` (`wasm/links.rs:487-496`). `LineData::same_service` counts that as a changed service (`net.rs:702-716`).

**What a player would do:**
1. Have one line on 4 or 5 rows, or with its own hours, so midday and afternoon are worked out separately.
2. Run a 3-row bus route whose settled midday rate differs from its rush rate.
3. Draw BRT lanes on that route, leaving them in the blueprint.
4. Make another edit or save while the price is being worked out, so the stop lands at this point.

**What goes wrong:**
- The route's midday and afternoon rates become its rush rate, while the worked-out service still has the old ones.
- A save stores the wrong rates, and the next edit settles from them.
- If the last edit moved that route's rates, `found` (`history.rs:1136-1157`) no longer matches. Undo then settles again instead of putting the old rates back exactly.

Planned bus and ferry routes take the same path when their rates differ by slot.

**Fix:** keep `line_tph` next to the `line_broken` copy and put both back in that branch. Dropping this stop and relying on the one after the services is simpler, but the stop then waits for the services. Add a cut test with a running 3-row bus route, BRT lanes in the blueprint, and a second line on 5 rows.

## Checked, no fault found
- **Work that must finish:** owed work, `restore`, `put_back` and `retime` run with the sign set aside. The stops in `commit_with` need `timing_held`, so real edits and undo never take them.
- **Stop during the settle:** weekdays stop between rounds and the weekend swaps are undone. `restore` then puts back rates, phases, spans and moved lines.
- **Stop signs:** `end_question` always runs in a `finally`, so no sign stays raised for the next edit. Edits, saves, leaving, import, new game, export and side flips all raise the price sign. Pointer hovers have their own.
- **Crossovers and money:** laid pieces are released and `drawn_xos` is cleared on every way out. Cash and fleet are not touched.
- **Refusal text:** a called-off price returns early (`wasm/money.rs:482`) and never builds the refusal rows.
- **Prices shown:** a skipped answer leaves the old price up and asks again after the last unanswered edit. I found no way for the retry to be lost. After a skip the new price can take up to about 3 s, the existing poll rest.

## Do the tests cut at several points and compare everything?
They do cut at every look in turn until the trial finishes, but neither compares the whole state in a scene that would show this fault.
- **`world_tests.rs:89-105`** compares line data, rates, spans, history lengths and the next edit. It does not compare the save, train timetables or the weekend service. Its edit removes a stop, which counts as the same service, so the rates are never rewritten.
- **`blueprint_tests.rs:558-568`** compares the save, phases, spans, cash, fleet and undo flags. Its only line is planned rail and automatic crossovers are off, so it covers neither crossover release nor running lines being settled.
- **`stopSign.test.ts`** covers the sign and the retry class, not a skipped answer going through `ClockClient` and `quotes.ts`.

VERDICT: FIX 1
