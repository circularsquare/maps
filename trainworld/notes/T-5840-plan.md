I couldn't save this plan to the plan file (writing files is turned off in this session), so the plan is all here.

# T-5840 plan: the server save check follows the game's save format again

## Where things stand
- **On the server:** the save check committed and deployed is at save level 49 (commit 4fc77cb, deployed 11-30).
- **Uncommitted in shonei-server:** T-5214's update to level 68, about 800 lines added and 90 removed.
- **The game is at level 80:** `save-levels/BASE` says 59, plus 21 `.level` files, all added 12-01 to 12-08.
- **What the check is:** `trainworld_savecheck.go` re-reads every save with a hand-written copy of save.rs's reader, about 1,900 lines covering 61 blocks.

## 1. What it protects, and what a stale check does
- **Why it exists:** T-3395 (Jordan's saves). A browser's compressor cut gzip streams short, and the old server kept them. The server pins each game's newest "intact" rev as a recovery copy that backups can never push out.
- **A stale check doesn't block uploads.** A save above the server's level is stored as "unverified" and never pinned (trainworld_games.go:1087-1094). Since about 12-01 every pin has stayed on the last level-49 rev. The recovery copies are days old and still take account space. Players see nothing until they need a restore.
- **It has already gone wrong worse than that.** In T-4866 (11-29) a copied game constant (track levels -3 to 3) made the check call real saves corrupt. The server answered 422 `damaged`, refused the upload and quarantined the bytes.
- **What the walk catches that nothing else does** (docs/architecture.md:1123): "a network cut inside a whole gzip sent from the main thread". Uploads from the clock worker already run the game's own reader before sending (`checkSave`).

## 2. Simplest model: the server checks only the outer shape
I'd drop the network walk. The server keeps checking only the outside of the save, the part that never changes with save levels:
- gzip to its end, with the CRC-32 and length trailer, and only zero padding after it;
- the 128 MB cap;
- `TWG1` and a header length that fits;
- a UTF-8 JSON header naming `anitabuilder`, with a whole-number `format` and a finite `clock`;
- `level` if present;
- network bytes starting `TWT`.

That is already lines 105-181. Community shares are checked the same way (`twCheckSharedSave`, trainworld_community.go:478; docs/trainworld-api.md:577: "Everything inside is the game's to check"). The format then lives in one place, save.rs. The game is its only reader and already checks saves before upload. Nothing on the server changes when LEVEL changes, so there is no server deploy per save level.

Why not the other options:
- **The game generates a JSON table for the server:** it would cover only the block names and constants. Each block's contents still need hand-written Go. Each level still needs a server deploy, which waits for her word and never runs overnight, at about 3 levels a day. The drift stays.
- **Check known tags without reading each block's contents:** not possible today. Blocks carry no length, and an unknown block stops the reader (save.rs:291), so the next tag can't be found without reading the block. It would need a save-format change.
- **A landing gate that runs the server test:** it finds drift but fixes none. Every save-level landing would wait on Go work in the other repo plus a deploy, or the gate would get ignored.

**What we give up:** if a game bug writes a cut-short network and the slot is uploaded from the start menu, that save becomes the pin. The game's loader still calls it damaged, and the local good copy (`backup:<slot>:good`) is still there. I'd accept that.

**Verdicts after the change:**
- The server gives intact, corrupt or too-big.
- "unverified" is left only for a header `format` other than 1, or a `TWG` magic with another digit. Today a new magic would be called "corrupt", which is the same kind of trap as T-4866.
- The word stays in the API because stored records use it.
- `twSaveCheckV` goes from 3 to 4, so the 04:00 scan reads every rev again and the stuck pins move to current revs.

## 3. Steps
1. Save the uncommitted level-68 diff as `trainworld/notes/T-5214-savecheck-68.patch`, as was done for `T-4866-savecheck.patch`. The new version replaces it, so it never gets committed, and nothing is lost.
2. In `trainworld_savecheck.go`:
   - Keep the outer-shape logic in `twCheckGameSaveBytes`, and keep recording `Track` (the first 4 network bytes).
   - Delete `twWithoutEras`, the byte reader, `twNet`, every `twWalk*`, `twFaceValid`, `twOnlyValid`, `twTrackBlocks`, `twSaveLevel`, `twMaxBodyLevel` and the copied game constants.
   - Rewrite the comment at the top.
   - The function signature stays the same, so trainworld_games.go and the scan code don't change.
3. Tests:
   - Keep the outer-shape cases: truncated, CRC, length, damaged deflate, padding, two members, header failures, the cap, a newer format, and a new `TWG` magic giving "unverified".
   - Keep the real local saves coming out intact.
   - Remove the walk tests and `TestTwSaveCheckFollowsTheGame`. A compare of format and magic against saveFile.ts can stay if it fits in 20 lines.
   - Fix the callers. trainworld_games_test.go:355 and :372 and trainworld_games_recovery_test.go:231 use `twSaveLevel`; give them a local constant. The "network cut" case at recovery_test.go:95 is now intact, so delete it. `twTrack()` shrinks to a small fixed byte slice.
   - These test files are outside the save check files the brief allowed, but they stop compiling without these edits.
4. Run `go test ./...` in shonei-server.
5. Docs:
   - shonei-server CLAUDE.md:246-255: drop "When the game raises save.rs LEVEL...".
   - docs/trainworld-api.md:206-218: the verdict list.
   - maps trainworld/docs/architecture.md:811 and :1123.
   - One DECISIONS.md entry on why the walk went.
6. Commit (the orchestrator, in shonei-server, explicit paths). CLAUDE.md and docs/trainworld-api.md also hold other sessions' uncommitted edits (CLAUDE.md:226, api.md:121 and :141). Stage only our edits with `git apply --cached` on a patch of them, never the whole file.
7. Deploy with the publish skill's shonei-server job, on her word and never overnight, then push.

A possible follow-up, kept separate because it is a different file: have `twCheckSharedSave` call the same outer-shape function, so the rule lives in one place.

## 4. Files and time
- **shonei-server:** trainworld_savecheck.go (2,216 lines down to about 250), trainworld_savecheck_test.go, trainworld_games_test.go, trainworld_games_recovery_test.go, CLAUDE.md, docs/trainworld-api.md.
- **maps:** trainworld/docs/architecture.md, trainworld/DECISIONS.md, notes/T-5214-savecheck-68.patch.
- **Time:** one Sonnet worker, about 35-45 minutes. It is mostly deleting code and adjusting tests, with `go test` as the check. T-4866's save-check agent took 16 minutes for a smaller edit.

Ask Anita: should the server stop reading the network inside a save? The game already checks it before upload. The one case we lose: a game bug that writes a cut-short network, uploaded from the start menu, would become the recovery copy. I'd accept that. This goes with the deploy ask.

VERDICT: simplest PASS - outer shape only; the format lives once, in save.rs, and the server never has to follow it
VERDICT: edit time ok PASS - one deletion now, no work per save level after it
VERDICT: derived state PASS - removes the hand-kept second reader instead of adding a generator or a gate
VERDICT: visible PASS - recovery copies become current again; no UI or text change
VERDICT: gaps PASS - one accepted gap (a game bug's save uploaded from the start menu), named for Anita

**For you**

Questions
- Should the shonei-server save check stop reading the network inside a save? The game already checks it before upload, and server updates stop with it. One case is lost: a game bug that writes a cut-short save, uploaded from the start menu, would become the recovery copy. I'd accept that. A yes here goes with the deploy ask (her word, never overnight).

## Her go (12-08 ~16:00) and Fable's fix
She approved the outer-shape model ("ok cool for server save check"); the deploy is a separate yes. Fable (artifacts/trainworld/review/t5840-fable-review-2026-12-08.md): add the 3-line pinIfNone fix (trainworld_scan.go:704) so stuck pins move; the header level stays read; confirm what ships (shonei-server holds other sessions' uncommitted edits).
