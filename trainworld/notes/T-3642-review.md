# T-3642 review (read-only, before landing)

Read: share3642 tree diff of game/sharedSave.ts, shonei-server e6151ca, and the code around them (game/community.ts, workers/gzip*.ts, workers/ledgerFold.ts, workers/saveFile.ts, shonei-server trainworld_community.go and trainworld_savecheck.go).

## Tried to break, held

- A copy a viewer can't open: forShare runs readChecked(out) on what it made, the same function copyFromShare runs, so the node count, header size and field checks pass before sending. Region trim leaves 121 days x regions, far under 4M nodes. lineDays is "the last month" and region hours are "recent hours", so neither grows. A region with no ledger gets "ledger: []", which FIELDS accepts.
- A save of the player's own changed: the header is a fresh JSON.parse of exportForShare's bytes, recentRegions spreads into new objects, and readChecked(.., true) is called only from forShare. Nothing writes back to the game or its slot.
- The trim and what reads region ledgers: points are "past 24 hours" (Cities.tsx), the money tab reads today and yesterday (MoneyTab.tsx:54, 337), charts read the window. Only the region all-time History chart shortens, by design. The network's own ledger is whole.
- A stranger's header past 32 MB: n > MAX_HEADER is checked (sharedSave.ts:100) before the TextDecoder and JSON.parse.
- A server reader still assuming 2 MB: none left. The only "2 << 20" in shonei-server is noritetsu's own save cap. The upload body cap (trainworld_community.go:1207) and the save part limit (1232) both follow MaxTwCommunitySave. MaxTwCommunitySave is read into a var at init from MaxTwSaveBytes, so tests that shrink MaxTwSaveBytes do not move it (the community test sets MaxTwCommunitySaveUnpacked itself).
- Slot deadlock: twCheckSharedSave is called from handleCommunityShare (line 1315) with no lock held and not inside another twCheckSlot holder.

## Findings (all minor)

1. community.ts:139 and 141 (not in the diff): the viewer's side still shows "This copy can't be opened." (errCopyBad) for a CopyRefused "big" and for a 413 "too-big" on download. The goal says every size refusal reads "too big"; only the sharer's side (community.ts:247, 253) does. A real share can't hit it unless a header is over 32 MB or 4M nodes, which the old 32 MB server cap already kept out, so it is cosmetic.
2. sharedSave.ts:95-96: gunzipCapped returns null for any failure (damaged stream, failed allocation, the cap), and null now reads "big" (it read "bad" before). A damaged own export (valid gzip magic, cut short) shows "too big to share". gzipCore.ts has GZIP_DAMAGED to tell damage from the cap, but the worker's error text crosses as a plain Error message, so it can be matched there.
3. sharedSave.ts:93-107, own path: forShare now reads and JSON.parses a header up to 128 MB on the main thread with no node limit (it stopped at 32 MB before). The biggest stored saves are about 76 MB unpacked (shonei-server trainworld_savecheck.go:70), so a big game's share can freeze the tab for seconds and use several hundred MB. The cut needs the whole header, so it can't be avoided without moving the work to the gzip worker.
4. sharedSave.ts:95: a viewer unpacks up to 128 MB (4x before) from a 4 MB file before the header check runs; the track part (up to about 96 MB) is not size-checked after that, and encodeSave re-gzips it. A stranger's bomb costs the viewer's tab 4x the memory it did. The server caps match, so only an upload that skipped the server could differ; matches account saves.
5. trainworld_community.go:482-523: twCheckSlot is held through the BestCompression re-gzip of up to 128 MB, not just the unpack, so a big share holds up account save checks and the scan for several seconds. ReadAll's growth also peaks near twice the unpacked size, as the account check does. Rate limit (3 a day) bounds it.
6. docs/ui-panels.md around line 1459-1480 (What goes up with the tick) still says "the save as the game writes it", and View's size line has no caps. Both are now untrue: regions' days older than 120 are left out, and caps are 4 MB gzipped / 128 MB unpacked / 32 MB header. Docs rule: the spec says what is true now.
