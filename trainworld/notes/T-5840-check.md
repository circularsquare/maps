VERDICT: simplest
edit time ok
derived state: none
visible: as asked
gaps: none

Earlier findings ([T-5840-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5840-check.md)) — all 7 confirmed fixed:
- **Worker permissions:** Split cleanly matches [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L249-L258): worker edits `<scratch>/srv` and maps files and runs `node` checks; orchestrator runs `go vet`/`go test`, applies the server patch, and writes `CLAUDE.md`/`DECISIONS.md`.
- **`twNewerSave` & `twSaveLevel` callers:** [trainworld_savecheck_test.go](file:///C:/Users/anita/projects/shonei-server/trainworld_savecheck_test.go#L276) (`twHeader`), [:316-318](file:///C:/Users/anita/projects/shonei-server/trainworld_savecheck_test.go#L316-L318) (`twNewerSave`), [trainworld_games_test.go](file:///C:/Users/anita/projects/shonei-server/trainworld_games_test.go#L372), and [trainworld_games_recovery_test.go](file:///C:/Users/anita/projects/shonei-server/trainworld_games_recovery_test.go#L231) are all updated.
- **Network-cut tests & `TWG<n>` magic:** Cuts at [trainworld_savecheck_test.go](file:///C:/Users/anita/projects/shonei-server/trainworld_savecheck_test.go#L658-L674) and [trainworld_games_recovery_test.go](file:///C:/Users/anita/projects/shonei-server/trainworld_games_recovery_test.go#L95) are dropped; `TWG<n>` early-return before [trainworld_savecheck.go](file:///C:/Users/anita/projects/shonei-server/trainworld_savecheck.go#L138-L140) and `TWT2`/`TWT3`/`TWT8` -> `intact` are specified.
- **`pinIfNone` -> `pinNewest`:** [trainworld_scan.go](file:///C:/Users/anita/projects/shonei-server/trainworld_scan.go#L691-L721) moves the pin to the newest intact rev, calls `removeLeftovers` + `addGamesUsed(ix.usage() - before)`, updates [:36-41](file:///C:/Users/anita/projects/shonei-server/trainworld_scan.go#L36-L41), and adds the `gamesUsed` restart test.
- **Fixtures, player paragraph, and `t3395-saves.mjs`:** All fixed; confirmed [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L639-L654) passes a non-`TWT` network on the main thread so the new `NETCUT` in [t3395-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3395-saves.mjs#L58-L61) still tests server 422 refusal.

Minor non-blocking notes for execution:
- Extend the [docs/trainworld-api.md](file:///C:/Users/anita/projects/shonei-server/docs/trainworld-api.md#L238-L250) edit range to `:243-246`, where the daily scan's pin rule and "It never deletes, repairs or replaces a rev" live.
- In Step 4.1–4.2, exclude `docs/trainworld-api.md` (and `CLAUDE.md`) from 4.1's `git apply` so 4.2's `git apply --cached` + `git apply` does not double-apply them.
- Also drop unused `math/bits` ([trainworld_savecheck.go](file:///C:/Users/anita/projects/shonei-server/trainworld_savecheck.go#L13)) and update/drop the `:580` `"a newer save level"` case ([trainworld_savecheck_test.go](file:///C:/Users/anita/projects/shonei-server/trainworld_savecheck_test.go#L580)); the deploy script path is [deploy/deploy.ps1](file:///C:/Users/anita/projects/shonei-server/deploy/deploy.ps1#L44-L51).

PASS
