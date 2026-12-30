I read the mend diff, the whole diff and the surrounding files, and ran nothing. I didn't use `git show`: this review role allows only file reads, so unchanged code comes from the working tree. Line numbers are the branch's, counted from the diff.

Both earlier points are fixed. One small new fault came in with the `owe` path.

## Fix
**A click can send rows, with a price, from before a landing** (`clockFollowUp.ts:375-380`)
- **Cause:** `owe` leaves `f.rows` as it was. Those rows were kept at `:135`, before the landing. The next click goes through `standAside` (`:256`) and `rowsOwed` (`:263`), which posts them. `sendRows` refreshes only the cash and the money record, not `blueprintCost` or the edge prices (`clockMain.ts:919`, `:939`).
- **Path:**
  1. An edit still waits for its answer, or for its charge to be split.
  2. Two landings have restarted its state, and the rows are built again.
  3. A third block lands while the network pieces run.
  4. The player clicks Construct. The page gets the old price, then the new one is charged.
- **Size:** rare and brief, as Construct's own state corrects it. The charge itself is right. It does break the rule test 5 states (`groundOrder.test.ts:303`): the world before the charge has the new price.
- **Fix:** clear `f.rows` on `owe` too. The running job doesn't read it, and `rowsOwed` builds new rows if a click needs them.
- **Test:** add a third landing after the rows are built, then Construct, and check the rows state's price. The nearest test (`:442`) strips `, rows` from the log at `:450`, so it can't see this.

## 1. Does an owed state always arrive?
| Case | Result |
|---|---|
| Undo, redo, clicks | **PASS.** A network edit takes the debt over, with its trips (`clockFollowUp.ts:88-91`). A train count or rename leaves it for the callback (`:386`). A refused edit restarts the old follow-up, and the callback stays. |
| Clicks all the time | **PASS for track clicks.** `holdLimitMs` still forces a state. A landing after that state's read waits for the next one, so two limits at worst (60 s at 1x). Train count clicks can still delay it, as the first review said. |
| Save | **PASS.** The follow-up runs first, the save reads the model, and the callback is queued behind it. |
| Leave | **PASS.** If the game stays open, the callback is still queued. |
| Load, new game | **PASS.** The game number drops the old debt, and `restart` sends a state. |
| Panic rebuild | **PASS.** The callback finds no model or a new game number. `restart` sends the state (`clockPanic.ts:339`). |

A second callback left over after a takeover does nothing, because the mark is already empty (`:388`).

## 2. Older price, line or trips after a newer click
- **Price: FAIL**, only through the fix above.
- **Full states: PASS.** Every applied network edit drops the begun job, so no full state from before a click goes out after it.
- **Lines and trips: PASS.** Terrain and roads change only prices (`edit.rs:813`, `:853`), and so does water (`:894-925`). Street speeds change times, and they always restart the state.
- **The stated reason is inaccurate.** `architecture.md` and the task note say the page keeps the landing's newer patch. Once the state's read has begun, `patchOutside` sends no patch (`clockPatch.ts:139`). The page keeps the old edge prices until the owed state, which is harmless, but the text should say so.

## 3. Street speeds restarting the state
**PASS.** They can't hold it for long.
- Each zone lands once per model (`clockGround.ts:450`, `:459-460`), and zones asked for together count as one landing (`:452`, `:473`).
- It restarts only if a bus line was timed again (`:466`). Loads and bus edits already wait for their zones, so this mostly follows a failed download.
- The worst case is one partial state lost per separate request. I have no timing for a big save.

## 4. `sendStateOutside` during a load
**PASS.** `restart` clears `midLoad` and sends a full state in the same task (`clockMain.ts:857`, `:896`), so nothing can land between them.
- **Small gap, older than this change:** if a picked file is refused while being decoded, the old game stays and a landing in that moment gets no state until the next one. The old `sendState` also returned during a load.

## 5. Do the new tests fail without the fix?
By reading, not by running them on the old code:
- **Fail without it:** `groundState.test.ts`, and in `groundOrder.test.ts` five landings (`:378`), quick clicks (`:390`), road bursts (`:407`), landings then a click (`:442`), streets past the limit (`:454`) and streets during a load (`:574`). The road tile loop (`:426`) fails only through the old false `?patch=check` error.
- **Pass either way:** both rename cases (`:528`, `:541`), undo (`:551`) and export, save, leave (`:562`). Each has one landing, so they cover the gaps I listed but never reach `owe`.
- **Pass either way:** the `clickMap.test.ts` lines (`:96-101`). `pendingTaken` didn't change, and the order they test doesn't arise from a landing.
- **Missing:** undo, save or leave while a state is owed.
- **Load test:** it sets `cs.midLoad` by hand, so it doesn't check that a real load sends the state afterwards.

## Not blocking
- **An extra full state after quick clicks:** `joined` carries the count, so a landing on a state not yet begun is still owed (`groundState.ts:19`), though that state will include it. Counting only when `f.job` exists would avoid it, and is the simpler rule.
- **Rebuild after a panic:** returning early for `saves.rebuilding` as for `midLoad` would drop a state sent from a half-built model, since `restart` sends one anyway.

VERDICT: FIX 1
