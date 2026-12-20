**Review of T-7163 (tree t7163): the stop click explains a new reversal**

The core works as planned. `toggle_stop`, `add_stop`, `one_way_stop` and `platform_stop` now save `insert_tier`'s (tier, node) on the committed line. The worker reads it with the `last_click_tier()` getter after `toggleStop`, `toggleStops`, `insertStop`, `oneWayStop` and `platformStop`. It passes through `Applied`, the worker's `edited` message, `protocolState.ts` and `EditAnswer`, and `lineTool.ts` shows the tag on tier 4. I found no other code that copies the answer's fields (checked by grepping for `autoSpaceWhy`).

**Checked and correct**
- **Same pair as the hover:** `click_snapshot` takes the "before" line, stops and path exactly as `click_path` did (`lines.rs:982-987`, `:380`). `record_stop_click` runs inside `add_stop` before `add_stop_in`, so it sees the same state the hover's dry run started from. The new test proves hover and click give the same pair (`stop_edit_tests.rs:686-693`).
- **No stale value on any stop op:** the removal branch resets it (`lines.rs:314`), as do the multi-station `toggle_stops` (`:326`) and `platform_stop` up front (`platforms.rs:634`). A refused click (`r != 0`) gives -1 (`lines.rs:997-1003`), so does a bus or ferry line (the snapshot is None), and so does a click that commits with no route (empty path, so tier 1 or 2).
- **Dry runs never write it:** every write checks `dry.is_none()`. The test checks that a later hover doesn't overwrite it.
- **`one_way_stop_in` and `add_stop_in`** are pure moves. The one internal call changed from `add_stop` to `add_stop_in` (`lines.rs:515`), which avoids recording twice.
- **`withAutoFast`:** the last `edit()` call wins and its snapshot comes before that call. `withClickTier` only runs when `r === 0`, after the `FOLD_SPLIT` and `STOP_NOOP` early returns.
- **Folded clicks:** the copies `clockState.send` makes for the other clicks of a fold carry `clickTier` along, but the multi-station path always resets it, so no click gets another click's tag.
- **Name lookup:** node to name goes through `byNum` and `names`, the same as the hover's `reverseAt` (`stopMarkers.ts:1199-1200`). The 4 s comes from `REASON_MS = 4000`. "Tram" comes from the line (`lineStats.tram`).

**Findings**

1. **Minor bug: the tag can name the wrong line, or show after the line tool has closed.** `lineTool.ts:322` and `:381` call `noteReversal` with no check that the line tool is still open on line `id`. `stopEdited` right above does check this (`lineTool.ts:335`).
   - The tag element sits beside the marker box, not inside it (`stopMarkers.ts:277`).
   - `byNum` and `names` survive the line being cleared (`:330-346`), and `pointer` is only cleared when the pointer leaves the map.
   - Scenario: click a stop on a big save (the answer takes seconds), then press Escape or select another line. The result is a stray tag for 4 s, saying "Trains" or "Trams" according to the newly selected line, not the edited one.
   - Fix: wrap the call in `tool.peek() === "line" && lineDraft.peek().line === id`.

2. **Nit (on the edge): the success tag uses the same lock as a refusal tag.** `flashTag(..., String(station))` sets `reasonFor` (`stopMarkers.ts:1043`). For 4 s:
   - the clicked station's platform circles get no highlight or ghost path (`hover`, `:1253-1256` and `:1316`);
   - over empty map, `hover` returns true (`:1283`), which blocks waypoint and crossover hover.

   Without the lock, the first mouse move would replace the tag, so some lock is needed. Worth confirming this behaviour is wanted after a successful click.

3. **Nit (on the edge, simplicity): one rule is written twice.** The "this click added the stop" test appears both in `click_path` (`lines.rs:384`) and in `record_stop_click` (`:466-467`).
   - At least make it one function.
   - A simpler model: let the recording also run inside dry runs and restore `last_click_tier` in `dry()` along with the other fields it already restores (`edits.rs:1239-1253`). `click_path` then reads the saved value, so hover and click share one computation, and the dry-run checks plus the three hand-placed resets go away.
   - The cost: platform dry clicks would start carrying a tier too.
   - As built, a future stop op added under `withClickTier` that forgets the reset would hand out the previous click's reversal.

4. **PLAN CHANGE (question, not a blocker): a new reversal away from a named station shows nothing.** A tier-4 node that is not a named station (end of track, or a station with no name) gives no tag (`stopMarkers.ts:1057-1058`). The hover has words for both cases (`reverseEnd`, `reverseSome`). Covering them would need a fallback string, which goes beyond the plan.

5. **Low:**
   - Quick clicks folded into one `toggle_stops` never get a tag (`lines.rs:326`).
   - On an `autoFast` retry, the "before" snapshot is the line after its type change (`clockEdits.ts:85-89`), not what the player saw. The hover never applies autoFast, so the two can disagree on a new line's first stops. This is rare.
   - The plan said "one `turn_nodes`"; each real click now costs two, plus two `line_data` copies. That is negligible next to routing.

**Text**

| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `stopMarkers.reversedAt` | tag for 4 s after a stop click | new | Trains reverse at {name} / Trams reverse at {name} | keep: the plan's wording, "reverse" is the project's word, no period like the other tag rows, tram select matches `reverseAt` |

The context note is accurate and has an example value for `name`.

VERDICT: PASS (fix finding 1, the tool and line check before the tag, at landing; finding 4 is a PLAN CHANGE question for the orchestrator, not a blocker)
TEXT: PASS
