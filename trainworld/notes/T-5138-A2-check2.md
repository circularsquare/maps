# T-5138 A2, second check, after the rewrite (2027-01-01)

Of the plan as rewritten in `984beabdc`, against `shonei-server-shared` at `80048bd` and the game's `cloud.ts` and `slots.ts`. Read only, nothing run. Looked at: F1 to F7, the simpler version, the author's three calls, and what the rewrite broke. Server files are named without `trainworld_`.

**In short**: six of the seven are settled. F2 and the new wording of F6 each leave a hole, and `done` needs one more row. Each is a line in the plan; the model doesn't change.

## Fix before building
- **N1. Two tabs of one browser at the same version lose work (section 5, item 1).** The new rule stops a tab only when its `rev` is *behind* the slot's, and drops every comparison of edit times. Tab 1 writes changes to the slot that haven't gone up yet, so both tabs are still at version 4. Save in tab 2 takes the slot and writes over them: no copy, no notice, and the server never saw them. Today `keepOtherTabs` and `writeSlot` catch exactly this (`slots.ts:684`, `saveFile.ts:1294`).
  Fix: each write of the slot gets a random id. A tab may write the slot only if it still holds the write that tab last read or made; else its changes become an own copy. That covers both cases, so the comparison with the slot's `rev` can go.
- **N2. `twSaveHeader` can't read big saves (F2).** It gives up on a header over 4 MB (`latch.go:55`), and the largest stored saves are up to 76 MB unpacked, almost all header (`savecheck.go:50`). Depending on how the builder treats that error, friends can't save big maps, or an oversized header gets past the check. My first check pointed at this function and missed the limit.
  Fix: the save check already reads the whole header (`twCheckGameSaveBytes`), so let it return the three marks, for the friend's save and the newest one. Keep them out of the quarantine record. A friend's save whose marks can't be read (`unverified`) is refused.
- **N3. A lost answer to a save with `done` comes back as `elsewhere`, not `moved`.** The turn has already gone on, so section 3's "crash after it is written" row is wrong for the commonest hand-over. Bob would be told his changes didn't go in and get a needless copy. Nothing is lost.
  Fix: `elsewhere` carries `{rev, upload}` too, and the page looks for its own id first. If the next person has saved by then, the id is gone and the needless copy stays: acceptable. Add the row and a test.

## The first check's points
- **F1, level**: settled. The server writes `level` in the facts and the index, for a friend's save and for `back`.
- **F2, marks**: the rule is right, and reading the newest header before the lock is sound: a page can't name a version that doesn't exist yet, so an equal `baseRev` means the same file was read. Only the reader is wrong (N2).
- **F3, facts**: settled. Taking `mode` from the newest version is right too.
- **F4, `upload` cleared by `back`**: settled.
- **F5, list changes**: settled. The owner is never on the list, so "its holder leaves the list" must not catch the owner's own turn: one test.
- **F6, base version in memory**: settled for a friend's version, open for the same version (N1).
- **F7, `force`**: settled. `back` has no `baseRev` in its body; the server must fill in the current one under the lock.
- **Simpler version**: `back` through `storeGameLocked` settles pin, caps, file order and crash safety. The idle rule in the page is fine.

## The author's three calls
- **`done` hands the turn to whoever waits: right**, and better than my "keep it for them". Two conditions: count them as seen from that moment, not from the old holder's last sign; and let a check without `want` withdraw the request, or someone who cancelled is handed a turn up to 60 s later. Write it on the record as it is then, as `handleSharedLeave` does (`shared.go:563-572`), so a deleted map isn't put back.
- **Only this map's own turn copies make room: right**, and simpler. But "a full account is `full` as today" isn't quite so: a map's copies can take 30 MB of the 256, so another game can be refused where it fits today. The player is told and the browser keeps the game. With typical saves (0.1 MB) it won't be met. Say it in "Left out".
- **`back` skips the day's upload count: right.** Nothing is uploaded, the request limit holds it, and an owner at the day's limit can still repair their map. It shouldn't add to the count either.

Nothing else broken was found: locks, stopping, the switch and old pages read as they should.

VERDICT: wrong: three lines are missing: a slot-write id so two tabs at one version can't overwrite each other (N1), marks read by the save check and not by `twSaveHeader`, which stops at 4 MB (N2), and `elsewhere` carrying `upload` after a save with `done` (N3); with those it is the simplest
