# T-5840 plan: the server save check stops following the game's save format

## Simplest model and invariant (Anita approved 12-08 ~16:00: "ok cool for server save check")
- **Model.** The server checks only the outer shape of a save, which no save level changes:
  - gzip read to its end, with CRC and length, and only zero padding after it;
  - the 128 MB cap;
  - `TWG1` and a header length that fits;
  - a UTF-8 JSON header naming `anitabuilder`, with a whole-number `format`, a finite `clock` of 0 or more, and `level` if present;
  - network bytes starting `TWT`.

  This is trainworld_savecheck.go:105-181 today. `level` stays read because the rule that an older build never writes over a newer build's copy uses it (trainworld_games.go:1059-1066, :1206).
- **Invariant.** The server calls a save corrupt only for bytes no game build writes: gzip damage, a header that is not the game's, or a network that doesn't start `TWT`. A version mark it doesn't know is "unverified": stored, never refused, never pinned. That means a `TWG` digit other than 1, or a header `format` other than 1. Nothing on the server names a save level or a block, so a game landing never needs a server change.
- **Pin rule.** A game's pinned copy is its newest intact rev that is on disk. Uploads already keep it that way (trainworld_games.go:1088-1089). The nightly scan will now do the same.
- **Why now:**
  - Every save since about 12-01 is "unverified", so pins are stuck on level-49 revs.
  - deploy.ps1:44-46 runs `go test` before every deploy. TestTwSaveCheckFollowsTheGame reads ../maps master (level 80), so every shonei-server deploy fails today, whatever it is for.

## What the player will see
Nothing on screen changes. The account's recovery copy (the "Last undamaged copy" offered when the account's copy is damaged) moves from a days-old save to the newest one. For a game that is still played, this happens at its next upload. For a game nobody opens, it happens within a few nights of the scan. Retired networks (TWT2, TWT3) and newer ones (TWT8) now count as intact.

One case is lost, and Anita approved losing it: a save with a bad network written by a game bug, uploaded from the start menu, is accepted and can become the recovery copy.

## Plan check findings (notes/T-5840-check.md), checked against the code
All seven findings are right; I found none wrong.
- **Worker permissions:** right.
  - `claude_allow` (tools/worker_allowlist.py:249-258) starts only python, node and git.
  - Writing to a file with `>` is refused (:395-396).
  - DECISIONS.md and CLAUDE.md are bookkeeping files (tools/twpaths.py:37-39).
- **`twNewerSave` and the `twSaveLevel` callers:** right.
  - `twNewerSave` is at trainworld_savecheck_test.go:316-318.
  - Four recovery tests need its "unverified" verdict (trainworld_games_recovery_test.go:178, 278, 321, 328, 349).
  - `twHeader` uses `twSaveLevel` (savecheck_test.go:276). trainworld_games_test.go:372 uses it; :355 does not.
- **Real-save network cuts and the `TWG` digit:** right. The cuts are savecheck_test.go:658-674. Step 2 never changed savecheck.go:138-140.
- **`pinIfNone`:** right.
  - It returns early on any sound pin (trainworld_scan.go:704).
  - Moving a pin must also delete the old pin's own file and adjust the byte count, as `handleGameDelete` does (trainworld_games.go:1309-1323).
- **Fixtures, the player paragraph and the stale first line:** right. All fixed below.
- **Missed by both the plan and the check:**
  - checks/t3395-saves.mjs reads `twSaveLevel` from shonei-server HEAD (:96). It also expects the server to refuse a network cut inside a whole gzip (`NETCUT` at :58-61, used at :213 and :227-232). Both break.
  - deploy.ps1:51 builds the working tree, so other sessions' uncommitted .go edits would ship.

## Who does what: I recommend the split, with no new permission
- **Worker** (Sonnet, a maps tree):
  - Edits the Go code in a clone of shonei-server inside its scratch folder, which it may already write.
  - Edits the maps files in its own tree.
  - Writes the shonei-server CLAUDE.md text and the DECISIONS.md entry in its report.
- **Orchestrator:**
  - Makes the clone.
  - Runs `go vet ./...` and `go test ./...` in the clone and resumes the worker with the output until both pass.
  - Then applies the change in shonei-server, runs the tests there and commits.
- **Why not new rules:**
  - The worker would need `go`, plus writes in C:/Users/anita/projects/shonei-server. That folder is the live working copy, which other sessions edit and deploy.ps1 builds from.
  - After this task, maps workers rarely touch server Go, so a standing rule would cover a one-off.
  - The cost of the split is one or two go-test round trips of about 5 minutes each.
- **If wanted later, the smallest rule:** allow `go -C <own scratch>/srv (vet|test) ./...` and nothing else. That is a Bash rule plus a go branch in `claude_refusal` that refuses `-exec`, `-toolexec`, `-o`, `-c` and `-overlay`. It adds no write paths. It needs the separate review before it goes in.

## Changes in shonei-server (made in the clone)
- **trainworld_savecheck.go, `twCheckGameSaveBytes`:**
  - Keep :105-181.
  - Before :138, a `TWG` start with another digit gives "unverified" (reason "save magic TWGn").
  - After the header, `format` other than 1 gives "unverified". Any network starting `TWT` is intact.
  - `twSaveCheckV` goes from 3 to 4. Rewrite the comment at the top. The signature stays the same.
- **Readers of the check** (all use only Status and Level, none change):
  - trainworld_games.go:981 (PUT), :1206 (`revLevelLocked`), :1227 (`findIntactLocked`);
  - trainworld_restore.go:274 and :313;
  - trainworld_scan.go:574;
  - the game reads only the verdict words (app/src/workers/cloud.ts:53).
- **trainworld_scan.go, `pinIfNone`:** rename it `pinNewest` (its one caller is :494).
  - Find the newest rev that is intact at the current check version and has its file on disk.
  - If that rev is already the pin, return.
  - If there is no such rev, keep today's rule: keep a sound pin, otherwise count NoIntact.
  - Otherwise:
    1. Note `ix.usage()`.
    2. Set the pin and write the index.
    3. Call `s.removeLeftovers(acct, gid, g.files(gid))`.
    4. Call `s.addGamesUsed(ix.usage() - before)`.
  - Rewrite :36-41, which says the scan "never deletes or moves". The new text says the scan moves the pin and deletes the replaced pin's own file.
- **trainworld_savecheck_test.go:**
  - `twTrack()` becomes a fixed byte slice starting `TWT7`.
  - `twHeader`'s level becomes a local constant.
  - `twNewerSave` sets `"format": twSaveFormat + 1`.
  - TestTwSaveCheckCases: keep the cases at :343-374 except the `twTrackParts` and `withTail` ones. Keep :579. Cases :581-582 now expect intact. Add a TWG2 case that expects unverified. :591 checks the new network.
  - TestTwSaveCheckRealSaves: drop :658-674.
  - Delete TestTwSaveCheckFollowsTheGame, TestTwSaveCheckTwt7 and their writer helpers.
  - Add TestTwSaveMagicAndFormatFollowTheGame, about 15 lines. It compares `SAVE_MAGIC` and `SAVE_FORMAT` in ../maps/trainworld/app/src/workers/saveFile.ts:27-28 with `twSaveMagic` and `twSaveFormat`, and skips when the maps repo isn't beside shonei-server.
  - Drop the imports that become unused (regexp, strconv, math). Go refuses to compile with them.
- **trainworld_games_test.go:372:** use a local constant.
- **trainworld_games_recovery_test.go:** delete the "network cut" case at :95. Remove the meta level line at :231, since a format-2 save keeps the same level.
- **trainworld_scan_test.go:** add TestTwScanMovesAnOldPinToTheNewest.
  - Setup: `twoRevs`, then set the index so rev 1 is the pin as a file of its own (no backups) and rev 2 is "unverified" at the old check version.
  - After one scan run: the pin is rev 2, gid1.r1.save is gone, and `s.gamesUsed` equals a restart's count (`newTwServer(s.dir, nil)`, as at recovery_test.go:214-223).
- **docs/trainworld-api.md:208-229:**
  - The check reads up to the `TWT` network start.
  - "unverified" means only an unknown `format` or `TWG` digit.
  - The scan moves the pin to the newest intact rev.
- **CLAUDE.md:246-255:** the orchestrator writes it into the clone from the worker's report. It says the check is outer shape only and drops the paragraph "When the game raises save.rs LEVEL ... (T-4026)".

## Changes in maps (the worker's tree, except DECISIONS.md)
- **checks/t3395-saves.mjs:**
  - `NETCUT` becomes a whole gzip whose network does not start `TWT`. The main thread passes it and the server refuses it.
  - `atLevel` and `PAST_LEVEL` become one copy with `"format": 2`, which the server stores as unverified.
  - The report text changes to match.
- **docs/architecture.md:**
  - :811: drop the `twSaveLevel` clause.
  - :1123-1124: the 422 example becomes "a network that does not start TWT".
- **trainworld/DECISIONS.md** (the orchestrator writes it from the worker's report):
  - why the walk went;
  - Fable's "network decoded here" upload flag, as the follow-up if a writer bug ever ships.

## Deleted
- **From trainworld_savecheck.go** (2,216 lines down to about 230): `twWithoutEras`, `twTrackReader`, `twNet`, every `twWalk*`, `twFaceValid`, `twOnlyValid`, `twTrackBlocks`, `twSaveLevel`, `twMaxBodyLevel`, `errTwNewerBody` and the copied game constants (:54-63).
- **From the tests:** about 700 lines of walk cases and helpers.
- **The uncommitted level-68 walk** is never committed. It is kept as notes/T-5214-savecheck-68.patch.

## Edit time and derived state
- **Edit time:** no game code changes. Uploads and the nightly scan do less work, since there is no network walk.
- **Derived state:** nothing new. The pin and the store's byte count already exist. The scan now keeps them right the same way PUT and delete already do.

## Done command and fixtures
- **Done command:** `go vet ./... && go test ./...` in C:/Users/anita/projects/shonei-server. This is the orchestrator's to run, since no worker may run go.
- **In the clone:** the orchestrator sets `TW_SAVE_FILES=C:/Users/anita/projects/maps/trainworld/*.save;C:/Users/anita/projects/maps/trainworld/checks/fixtures/*.save`, because ../maps is not beside the clone.
- **The worker's own checks:**
  - `node --check trainworld/checks/t3395-saves.mjs`
  - `node trainworld/checks/gates.mjs --change delete`
- **Fixtures:**
  - shonei-server testdata/level19/*.save;
  - ../maps/trainworld/*.save (T-007-real-nyc.save);
  - ../maps/trainworld/checks/fixtures/*.save;
  - t3395-saves.mjs uses `REAL_SAVE`.

## Steps
1. **Orchestrator, before launch:**
   - Run `git -C C:/Users/anita/projects/shonei-server status --short`.
   - Save T-5214's diff of its .go files to notes/T-5214-savecheck-68.patch, and confirm `git apply --cached --check` passes on it.
   - Restore only those files to HEAD.
2. **Orchestrator, make the clone and launch:**
   - Run `git clone -q --shared --no-checkout C:/Users/anita/projects/shonei-server <scratch>/srv`.
   - Then run `git -C <scratch>/srv checkout HEAD -- . ":!tools" ":!deploy"`, which leaves out the scripts that reach the server box.
   - Launch the worker.
3. **Worker:** makes the changes above and stops with "ready for go test". The orchestrator runs go vet and go test in the clone and resumes the worker with the output. Repeat until both pass.
4. **Orchestrator, apply and land:**
   1. Write `git -C <scratch>/srv diff` to notes/T-5840-server.patch and `git apply` it in shonei-server.
   2. Apply the CLAUDE.md and docs/trainworld-api.md hunks with `git apply --cached` and then `git apply`. Those two files hold other sessions' uncommitted edits (CLAUDE.md:226, api.md:121 and :141).
   3. Run the done command and commit with explicit paths.
   4. Land the maps tree and write the DECISIONS.md entry.
   5. Run t3395-saves.mjs once. It builds the new HEAD and takes about 9 minutes.
   6. Delete the clone.
5. **Deploy, on Anita's word and in the daytime:**
   - First confirm `git status --short` in shonei-server shows no uncommitted .go file, since deploy.ps1:51 builds the working tree.
   - Then run the publish skill's shonei-server job and push.

Follow-up, filed as its own P3 task: have `twCheckSharedSave` (trainworld_community.go:478) call the same outer-shape function.

## Files, budget, estimate
- **shonei-server:** trainworld_savecheck.go, trainworld_savecheck_test.go, trainworld_scan.go, trainworld_scan_test.go, trainworld_games_test.go, trainworld_games_recovery_test.go, docs/trainworld-api.md, CLAUDE.md.
- **maps:** trainworld/checks/t3395-saves.mjs, trainworld/docs/architecture.md, trainworld/DECISIONS.md, trainworld/notes/T-5214-savecheck-68.patch, trainworld/notes/T-5840-server.patch.
- **Budget row** (server Go; the closest row is "App logic"):
  - go vet and go test, run by the orchestrator;
  - `node --check` and the gates, run by the worker;
  - one t3395-saves.mjs run at landing;
  - no game run and no benchmarks.
- **Estimate:**
  - Worker: about 50 minutes. T-4866's save-check agent took 16 minutes for a smaller edit. This one is mostly deletion, plus the pin fix and two go-test round trips.
  - Orchestrator: about 30 minutes, for steps 1, 2 and 4, including the 9-minute check.
  - That fits in one task.

VERDICT: simplest PASS - outer shape only; the format lives once, in save.rs, and the pin rule is kept where the pin is already stored
VERDICT: edit time ok PASS - no game code changes; uploads and the nightly scan do less work
VERDICT: derived state: none PASS - no new cache or copy; the scan keeps the existing pin and byte count right the way PUT and delete already do
VERDICT: visible: as asked PASS - recovery copies become current again; no screen or text change
VERDICT: gaps: none PASS - every reader of the check, twSaveLevel and the pin is listed with its change, including checks/t3395-saves.mjs; the one accepted gap was approved 12-08
