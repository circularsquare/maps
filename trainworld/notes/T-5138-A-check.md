Nothing was run. I checked both plans against the copied `.go.txt` files, the live server folder (restore, scan, quarantine) and the game's `cloud.ts` and `slots.ts`.

**1. Can anyone lose work? Yes in two cases, both fixable.** Upload halfway, restart, two devices, removal mid-turn and the owner deleting their account are covered.
- **Repeated turn number (A2 section 2, `mine`).** Stopping deletes the record, so sharing again restarts `n` at 1, but the game's index still says `turn: 1` from last time. A page holding the new turn 1 with an old `baseRev` gets `moved, mine: true`, "may send again", and overwrites the friend's version. A `shared.json` restored from backup does the same. Fix: a random id per turn. Test: share, save, stop, share, stale save.
- **Missing row: shared to not shared.** Bob gets `gone` and an own copy, which is fine. Alice's old pages then get the old rules back:
  - Same browser as the last saver: `moved` is retried blindly (`cloud.ts:379`). A backup is kept only if one is due (`trainworld_games.go.txt:1120-1124`).
  - Another device: `editedThere` compares two people's clocks, then forces (`slots.ts:356-358`, `:441`). A forced write does keep a backup.
  - Fix: stopping sets `writer` to a word no device matches. A5 settles a formerly shared slot by version number. Add the row and a test.
- **Old-tab row is partly wrong.** When `openOnAccount` or `settleSlot` forces and gets `elsewhere`, nothing calls `giveWay` (`slots.ts:441-443`, `cloud.ts:467`), so that tab says nothing. Fix this in the game before the switch goes on.
- **Other missing rows, no loss:**
  - Bob deletes his own account mid-turn: his place and the turn must go in one change.
  - Bob's save is refused as `full`, `daily`, `too-big` or `newer`: he can't hand over, and it ends as an own copy.
  - Upload stored, then the page reloads before the answer: the new turn gives `mine: false`, so he gets a needless own copy. Compare `rec.sent`, as today.

**2. Lock order: one deadlock risk, in `handleSharedPut`, `handleSharedLeave`, `settleShared`, `sharedView` and A2's `handleSharedCheck`.**
- `accountGone` and `friendFacts` take `nori.mu`. `handleAccountDelete` holds `nori.mu` while `deleteAccount` waits for `gamesMu`. Settling, building the answer or looking up names under `gamesMu` would hang every sign-in and save.
- A1 says this only for `sharedAccess`. The house habit is `defer s.gamesMu.Unlock()`, so the plan must say: unlock first, then settle and answer. Get the facts for the 20-map check before the lock.
- `gamesMu` then `shared.mu` is safe in `handleGameDelete`, and so is `shared.mu` alone in `deleteAccount`. A2 must also name the lock that guards the in-memory turn state.

**3. Access: ok, with two corrections.**
- Every map-id route uses `sharedAccess`. `PUT /shared` and the old `PUT` go by the caller's own index, which is right. Unknown, malformed and stranger get the same 404 and bytes. Timing differs slightly for an ex-friend still listed (`friendFacts` runs), not worth padding.
- A1 section 4 says the owner's game id is never sent, but `facts.origin` is often exactly that (`versions.ts:1-2`, `cloud.ts:407`). Drop `origin` from the friend's row, or correct the claim.
- A friend's damaged upload would store their device id in the owner's quarantine record (`trainworld_quarantine.go:147`) and outlive their account. Blank it.

**4. A1 on main, switched off: safe, if the plan says two things.**
- Both delete hooks must do nothing on a nil store: `newTwServer` attaches none. T-8561 step 1 said so; A1 dropped it.
- The list is untouched by A1. In A2, `by` and `turn` need `omitempty`, or every player's list and index changes with the switch off.
- `friendCaller` is refactored outside the switch, so the Friends tests are its only guard.

**5. Simpler still:** the random turn id replaces "n only goes up" and removes the repeat case. On the edge: `done` as a field of the save would make handing over one request instead of upload, wait, `done`. The rest earns its place.

**6. T-8561's fixes: five of six kept.** Missing: the whole suite run once with the switch on, attached in `frFixture`. Add it to "Done when" for A1 and A2.

**Brief's questions**
VERDICT: simplest
- rule: "You can open a map while its owner is your friend and has you on its list, and save it only while it's your turn"; exceptions: the owner always has access (keep).
- edit time ok: server only.
- derived state: the newest version's number, time and saver in memory. Only a shared save changes them (scan and restore never change a live game's version), so ok.
- visible: as asked. controls: none new. limits: ok.
- gaps: the fixes above. The route counts (`+12`, then `+13`) are right.
- goals: none further away. GOALS.md has none on shared maps.

CHECK: PASS WITH FIXES
