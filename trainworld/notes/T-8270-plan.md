**Call made mid-build, 12-29 10:52 (orchestrator, to t8270):** One addition from the server's review: the game gives up on an account upload after 120 s, sending included (CLOUD_STALL_MS, patientFetch.ts). Raise it to 180 s for the save's upload, since 6 MiB on a slow line needs longer; if other calls share the constant, change only the save upload's. The server allows 5 minutes. You may touch that file.

## T-8270 — What happens on about December 31

**The game keeps saving in this browser. The account falls behind.** I read the released v0.5.2.1 at `56ff0943c` with `git show`. Paths below are in maps unless marked server.

- The browser writes the save first. Above 4 MiB, the game records an error before sending anything. The account keeps its last good copy. Clearing browser storage or losing that device risks everything played since. `trainworld/app/src/workers/slots.ts:639-656`, `trainworld/app/src/workers/cloud.ts:319-331,354-360`.
- Saved games shows a crossed cloud with the tip “Not on your account yet. This game is too big to keep on your account.” `trainworld/app/src/ui/SavesPanel.tsx:157-161`, `trainworld/app/src/i18n/messages/en.json:2013`.
- After two minutes of failure the yellow dot beside search says:
  > Not on your account yet  
  > This game is too big to keep on your account. This game is saved in this browser.
  
  `trainworld/app/src/game/keepNudge.ts:37-50`, `trainworld/app/src/ui/KeepDot.tsx:16-24`, `trainworld/app/src/i18n/messages/en.json:1340`.
- It retries every minute. Saving by hand cannot get past the same check. `trainworld/app/src/workers/slots.ts:309-334,367-369`, `trainworld/app/src/workers/clock.worker.ts:539`.
- Another device gets the older account copy. Playing there can leave two versions when the first browser catches up. `trainworld/app/src/workers/cloud.ts:171-206,444-466`.
- Leaderboard figures go separately and can keep updating. Sharing makes its own copy from the playing game. Neither needs a successful account upload. `trainworld/app/src/game/account.ts:443-454,511-542`, `trainworld/app/src/game/community.ts:262-290`.
- The measured shared copy fits at 3.12 MiB. Those measurements used the current tree, not the release. The account's 3.81 MiB and two days of growth suggest another 1.6 days of room. Growth may change. `trainworld/notes/T-5520.md:41-59`, `trainworld/TASKS.md:417-419`.

## Simplest model

Keep one complete save, identical in the browser and on the account. **Raise the account limit to 6 MiB now.** That buys about 18 days from December 29 at this rate, without changing the file or losing history.

### A. Raise both account limits

- Deploy the server first, then publish the game. The player must load the new build. A server deploy alone buys this release nothing.
- Keep Community at 4 MiB explicitly. Its server limit currently follows the account limit, while released viewers still refuse larger copies. Server `trainworld_community.go:131-135`, `trainworld/app/src/game/sharedSave.ts:25-31,96-103`.
- The server allows 50 games, 256 MiB per account including backups, 1 GiB uploaded per UTC day. At 6 MiB, about 170 full uploads without pictures, or 5 hours 40 minutes at the two-minute interval. At 8 MiB, 128 uploads. A long session can already hit the daily limit. Server `trainworld_games.go:122-137,1156-1171`, `trainworld/app/src/workers/cloud.ts:67-70`.
- The multipart request limit follows the save limit, plus 512 KiB picture, 8 KiB metadata and 64 KiB overhead. Writes have 30 requests/minute per IP, burst 20. The checked-in Caddy configuration shows no additional body cap. Server `trainworld_games.go:688-724`, `trainworld.go:1157-1166`, `deploy/Caddyfile:14`.
- The 2 GB machine unpacks one save at a time, up to 128 MiB. Compressed requests and their parts are buffered before that check, so simultaneous uploads still cost memory. I cannot verify live headroom. Server `trainworld_savecheck.go:50-56,73-97`, `trainworld_games.go:688-724,998`, `trainworld/notes/T-3642.md:21-22`.
- Disk is the earlier deadline. At 25.7 GiB growing 0.85/day, expect the 32 GiB alert around January 5 and 40 GiB around January 14–15. Growing writes then fail after giving up eligible backups and held deletions. Shrinking writes can continue. `trainworld/notes/handoff.md:43`, server `trainworld_games.go:129-133,1129-1168`.
- Expand the volume before raising its 40 GiB budget. Recheck growth after the backup cleanup. A larger per-save limit does nothing for that deadline.

### B. Trim region history

Publish the game only. Reuse the region cut, **not** all of `forShare`, which also removes private progress and lineage details. `trainworld/app/src/game/sharedSave.ts:125-148`.

Keep the last 120 days and each region's last entry. Cash, track, recent figures and whole-network history stay. Earlier regional Money history disappears from the account copy, including monthly totals. Restoring it or continuing elsewhere makes that loss real. `trainworld/app/src/workers/ledgerFold.ts:1-12,25-35`, `trainworld/app/src/ui/MoneyHistory.tsx:55-75,183-199`.

The measured difference is about 0.69 MiB, roughly six days at the observed growth rate. I cannot attribute all of it to the cut. Account-only trimming also creates two versions of the same save. I would reject it.

### C. Keep the same data in fewer bytes

First measure stronger gzip on real long saves. Both encoders currently use default compression. A compatible improvement needs only a game publish. Savings and extra save time are unknown. `trainworld/app/src/workers/gzipCore.ts:26-29,37-45`.

For years, measure compact lossless ledger records against today's repeated JSON fields, preserving every number and missing field. Read old saves, version the new representation and test older builds' refusal before publishing writers. Keep the existing gzip envelope. Server changes depend on its format checks. `trainworld/app/src/workers/saveFile.ts:29-46,128-132,517-541,630-645`, server `trainworld_savecheck.go:22-37`.

**On the edge** — a new format may cost more than it saves. Track alone is already 2.36 MiB. Monthly entries still accumulate. No fixed byte limit guarantees years of unlimited building and history. Measure both before committing to a format. Plan disk growth separately.

## Files, both repos

Recommended immediate change, approximately 6–10 changed production lines.

| Repo | File and lines | Change |
|---|---|---|
| shonei-server | `trainworld_games.go:122` | 6 MiB account limit |
| shonei-server | `trainworld_community.go:131-135` | Keep shared saves at 4 MiB and correct comment |
| maps | `trainworld/app/src/workers/cloud.ts:68-70` | Match 6 MiB |
| maps | `trainworld/app/src/game/sharedSave.ts:25-26` | Correct comment |

Update server `docs/trainworld-api.md:312,588`. No player text changes. Existing wording stays.

**Tests** — Extend server `trainworld_games_test.go:804-918` and Community checks. Exercise 4 MiB + 1 byte, exactly 6 MiB, 6 MiB + 1 byte, raw and daily limits, previous revision retained, and Community still refusing above 4 MiB. In two browsers verify local save, warning, retry after upgrade, account download and identical history. Estimate 40–70 test lines.

**Undo** — Revert the game first. Keep the server accepting 6 MiB until larger saves are accounted for. Lowering either limit strands their next upload. No migration or file rewrite is needed.

Ask Anita: Approve 6 MiB for account saves now and the 50-to-100 GB volume increase before January's disk deadline?

Read-only review. No files changed, tests run or server contacted.
