**T-8334 last look: the slot fix is right and I found nothing to fix. I only read the code and ran no tests.**

It is also the simplest version: one condition at the single place a line's rates are put back (`world/ops.rs:819-827`), with nothing extra stored.

**What changed since the last review**
- By the file hashes in the two diffs, only three files differ: `world/ops.rs` (the slot condition), `wasm/scope_tests.rs` (the new test) and `notes/T-8334.md`.
- The brief lists `world/history.rs` as changed, but its hash is the same in both diffs (`1fa67af74`), so the earlier reviews already covered it.

**1. Is it right in each case?**

| Case | Result |
|---|---|
| Undo after slots were retired (review 3's fault) | Fixed. The two retired slots stay 0, so the line still shares its weekday service on weekends. |
| Redo of the same station after the slots went | Fixed too: `redo_click` (`put_back.rs:141-147`) goes through the same code. |
| Refused edit (`history.rs:1558`), cancelled price (`history.rs:1445`) | Exact. The slots in use change only in `services_begin` (`history.rs:1613`), which neither has reached. |
| Price cancelled after services began | The inverse is applied, then `reslot` or `put_rates` puts the recorded rates back over it (`load.rs:773-775`, `history.rs:1716`). |
| Slots renumbered | Can't happen. Slots keep fixed positions 0-4, and four rows only leaves out slot 2 (`params.rs:1225`). |
| Undoing the deletion of the five-row line | Its midday and afternoon slots are masked, then `seed_slots` fills them, then the recorded rates go back. Before this change `seed_slots` overwrote them anyway. |
| Weekend rates | `RestoreLine` doesn't touch them. |
| Per-hour rates in worked slots | Exact: `[0, 3, 4, 1, 2]` reverses how `line_data` reads them. |

**2. Can a worked slot lose its rate, or a retired one get one back?**
- **Retired slot:** no, not through `RestoreLine`.
- **Worked slot:** I found one narrow path where it is 0 for a moment, and it repairs itself:
  1. The game is set to five periods, but every existing line has its own three.
  2. The player draws a new line that follows the game's setting. Its train work is owed, so three slots are still in use.
  3. Before that work starts, they place a station on line X. The inverse records 0 for X's midday and afternoon.
  4. The work runs and five slots are in use. They undo the station, and X gets 0 in two worked slots.
- **Why it repairs itself:** this undo settles as a new edit, and `settle_counts` rebuilds a zero rate from the line's train count (`settle.rs:1070`, `1161-1173`). X's old rate still holds its place on full track (`settle.rs:1096-1100`).
- **Not from this fix:** the previous version wrote the same zeros. It needs no change.

**3. Anything the earlier reviews didn't see?** No, only the three files above.

**4. Do the tests fail without the fix?**
- **Retired slots:** yes, by reading. The new test follows review 3's path (`scope_tests.rs:906-929`) and checks that five slots are in use at the station edit and three at the undo. Without the condition, line 928 would see the old rates. The builder's note records that failure as `[15.0, 15.0]`.
- **Worked slots:** `blueprint_construct_run` and the refused-price test use a bus with different rates within one row, so they would fail if worked slots were cleared or flattened.
- **Not tested directly:** the redo case and the path in section 2. Neither needs a test before landing.

Both faults from the earlier reviews are gone: rates flattened by a refused or cancelled price, and rates put back into unused slots.

VERDICT: PASS
