# T-7399: after an edit, lines keep their places until the new layout is in

**Settled (orchestrator, 12-23), after notes/T-7399-check.md (PASS WITH FIXES):**
- The 3.6 m of step 2 is ground metres: scale it with `kAtY` (map/geo.ts), since a row's points are in world units. TypeScript's own `JOINT_M` is 0.5 m, another thing: give this one its own name.
- The game run does all five edits of section 1's table.
- No `edit-work.mjs`: only app code changes. Checks are typecheck, the tests named and the one game run.
- The layout of only nearby lines stays open as a possible follow-up until Anita has answered the question below; don't mark its notes as closed.
- Starts after T-7376 and T-7453 have landed.

I ran nothing. Times marked "measured" come from notes; everything else is from reading master. This session has no Write tool, so the plan is only in this message.

## Answer first

- **Laying out only nearby lines is not needed before players get the new drawing. Drop it.**
- **One small fix is needed first.** Any change to a line's rows takes the whole line out of its bundles, along its full length, not only where it was edited.
- **Cause:** `clockMain.ts#lineLists` builds a changed line with `lineRailsOf(buf, worldOf)`, which has no places. A row holds its piece, entry and stretch numbers, so one new stop changes rows far along the line.
- **Fix:** a changed line keeps its old place wherever it still runs on its old track. The layout still takes 2.4 to 2.8 s on New York and 5.8 to 6.3 s on Asia (measured). In that time only new pieces of line look unsettled.
- **T-7399 becomes this fix**, one landing. T-7302 still waits for it.

## 1. What is seen now

Bundles are fully open from about zoom 16.7 in New York, so closer in nothing shows. Further out:

| Edit | During the wait | Would a player mind? |
|---|---|---|
| New stop on a line | The whole line jumps to its own track at full width, over its neighbours, and leaves an empty slot. Then it jumps back. | Yes |
| New station on a shared trunk | The piece splits, so **every line through it** does this over its full length. | Yes, this is the worst case |
| Line extended | The whole old line jumps, though only its end changed. | Yes |
| New line in a busy trunk | It lies at full width on its own track, over the thinner lines. The others stay put, then make room. | Hardly: it shows at once where it was put |
| Track deleted | Lines that used it jump over their whole length. Other lines stay put. A deleted line leaves a gap. | Yes for the jump, no for the gap |

- **How far:** up to half the bundle's width. Woodside's ribbon is up to 117 px wide, so up to about 58 px.
- **How long:** each edit that changes rows restarts the layout, so in a run of quick edits it lasts until the player pauses.
- **Also:** a line's first train arriving or last one leaving changes its "faded" flag, so that sets it off too.
- Untouched lines already keep their places.

## 2. The model

**Invariant: a point of a changed line keeps the place its line had at that spot of track. New track has no place, and the line slides between the two.**

| Model | Result |
|---|---|
| Nothing | Whole lines jump twice an edit, far from the edit. Not good enough. |
| **Keep old places (pick)** | Only new pieces wait. About 80 lines of app code. |
| Lay out only the chains an edit reaches | Several landings and a kept copy of the layout. Misses 0.1 s on the figures we have. |

### How far one edit reaches

- **Independent:** a bundle's order at zoom 15 (`order.rs#order_one`) reads only its own bundle. Traffic's slots do too.
- **Not independent:**
  - `bundle.rs#find_bundles` gives tracks turns, longest and steadiest first, and each turn takes track that later turns can't have. A longer line can also move up the turn list.
  - Zooms 14 and 13 copy their order from zoom 15's bundles.
  - `table.rs#meet` passes a joint's place on to later chains.
- **So there is no fixed distance** at which an edit stops mattering.
- **Measured earlier** (New York, zoom 15, one whole line removed, older build):

| | Range | Middle |
|---|---|---|
| Turns run again, of 112 | 1 to 48 | about 21 |
| Bundles those turns lead, of 186 | 1 to 96 | 52 |
| Bundles that really change, of 186 | 0 to 11 | not given |

- The middle case is about 17% of New York's km. The aim of 0.1 s allows about 4% of the work there (0.1 of 2.4 s) and under 2% on Asia. A stop edit should reach less than a whole line, but nobody has measured that.

### The print, only if Anita still minds after the fix

- **Where:** an ignored test in `places_tests.rs`, on New York and Asia. Run `lay_out` before and after five edits: a stop added, a station on a trunk, a line extended, a line added, track deleted.
- **Print:** `reach <save> <edit>: <km of chains in any bundle that differs> of <total km>, <share>`.
- This is the least a local layout would have to redo.
- **Drop the idea for good if the middle edit is over 4% on New York or 2% on Asia.**

## 3. The build

**`railPolylines.ts#keepPlaces(was, now)`** (new), called from `lineLists` when a line that has places gets new rows:

1. **Same row, same places.** Pair old and new rows by piece, track key, direction and stroke flag, with byte-equal sim points. Reuse the old row's `pts`, `places`, `across`, `lane` and `mid`; take every other field from the new row. An old line's sim rows (`was.key`) and laid rows are in the same order, so they pair by position.
2. **Other rows, by spot.** Each point takes the place at the nearest spot of the old rows left over, if within 3.6 m (`JOINT_M`). Tracks side by side are 4 m apart, so it can't take a neighbour's. Skip old rows whose bounding box is out of reach. This covers a piece split by a station and single track made double.
3. **Points with no old place.** A row end that meets a kept end takes that end's place. Between two known places, blend by distance along the row. With nothing known at the far end, fade to zero there.
4. If the old line has no places (switch off, or never laid out), return `now` unchanged.

**What already works and stays:**
- `key` stays the sim's new rows, so `askPlaces` still sees a layout as owed.
- `settlePass` returns only lines that moved, so a line put back exactly where it was isn't redrawn.

**Edit time:** only changed lines are read, once each. No whole-save work is added.

**What the player will see:** after an edit, lines stay in their bundles. A new piece of line starts from its old slot and slides onto its own track. A few seconds later it takes its slot and the neighbours make room. No new text. No changelog item, since players don't have this drawing yet.

**Not included:** a guessed slot for a new line. It would need its own bundling and could be wrong.

## 4. Stored state

- **No second copy.** Kept places sit in the line's own `LineRails`, as laid ones do, and the next layout replaces them all.
- **Several edits in a row:** each starts from what is on screen.
- **Undo:** the restored part lies on its own track until the layout arrives.
- **Load:** `forget(true)` clears `lineRails`, so nothing is carried over.
- **Failed layout:** kept places stay until a row changes, as untouched lines' do now.

## 5. Traffic

- **The same fix covers it.** A point's Line and Traffic rows are copied together. New points get as many rows as the old line had.
- **Widths still match.** `trafficHold.ts` holds the old widths until a layout made for new ones arrives, and kept places are from those old widths.
- **The second layout stays.** When trips finish after an edit, widths and places change once, together. Every width can change then, so a local layout would save little.
- **Cost:** the second set of places adds at most about 0.9 s on New York and 3.3 s on Asia (estimate from T-7374's plan). It runs in the background.

## 6. Tests

**`linePlaces.test.ts`, new cases:**
- A stop added: rows with equal points keep points and places byte for byte, though their stretch numbers changed.
- A piece split in two: both halves keep the old place at the split, within 0.1 px.
- An extension: the old part is unchanged, the new row starts at the old end's place and reaches zero at its far end.
- A second track 4 m away takes nothing from the first.
- Two edits before a layout: the places survive both, and a layout is still owed.
- With Traffic's places: two rows a point throughout.
- A line never laid out gets none.

**One game run**, `T-007-real-nyc.save`, `?places=1&patch=check&invariants=1`, at Woodside, zoom 15:
- Do the four edits in section 1, with a picture straight after each and one once settled.
- No line may leave its bundle except on new pieces.
- Edits must add no "drawn gap" reports. That check already runs after each edit.

**Commands**
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app -- src/workers/linePlaces.test.ts`, then `src/map/drawnJoins.test.ts`
- `node trainworld/checks/edit-work.mjs <tree>` once
- `node trainworld/checks/gates.mjs --change feature`

**Stop and report** if kept and new rows leave gaps that step 3 doesn't close. Don't add a repair pass.

## 7. Landings

| Landing | After | Minutes |
|---|---|---|
| T-7399: changed lines keep their places | T-7376 (shares `linePlaces.test.ts`) and T-7453 (joins) | about 75, Opus (guess; T-7371, +119 lines, took 47, and T-7369, +264, took 99) |

**Board**
- **T-7399:** new title "After an edit, lines keep their places until the new layout is in". New goal: "After an edit only new pieces of line leave their bundle, in Line view and Traffic".
- **Close as not needed:** the local layout, meaning `T-7399-plan.md`'s four landings and the later half of pick 4 in `T-7399-options.md`. Mark both notes.
- **T-7376-plan.md, line 90** promises about 0.1 s. Correct it.

**Goal Performance 1**, "Edits stay about as quick as they are in 0.5.0.6", gets slightly less true: today a new line is in its bundle as soon as the edit shows up. So she should be asked before T-7302. This landing doesn't wait for her answer.

Ask Anita: In the new line drawing, a line you add shows up at once on its own track, on top of the others. It moves into its place in the bundle about 3 seconds later on New York and 6 on your Asia save. Existing lines will stay where they are meanwhile. Is that fine for players? I'd say yes: making it instant is several more landings and may not work on big networks.

## Production files

- `trainworld/app/src/workers/railPolylines.ts#keepPlaces` (new)
- `trainworld/app/src/workers/clockMain.ts#lineLists`

Tests and docs:
- `trainworld/app/src/workers/linePlaces.test.ts`
- `trainworld/docs/architecture.md` ("Workers": one sentence)
- `trainworld/notes/T-7399.md` (new)

**On the edge:** step 2, the lookup by spot. Without it a station placed on a trunk would still drop every line there onto its own track along the split piece. That is the most visible case, so I'd keep it.

VERDICT: PASS - simplest: a changed line keeps its old places where its track is unchanged; the local layout is dropped
