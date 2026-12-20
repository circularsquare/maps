# T-7250 plan: Community saves show their game version

**Call made mid-build, 12-20 15:18 (orchestrator, answering t7250's question 1):** Split it: finish the maps half only; I file the shonei-server half as its own task. Write your suggested Go and API-doc change as an unapplied patch in your scratch folder (not in trainworld/notes), and give the exact response shape the game expects in your report. Where the live server doesn't send the version yet, the game shows nothing new (no error, no blank label). A local fixture screenshot is fine. Question: "The approved plan requires shonei-server outside my writable tree. I recommend I finish maps and prepare an unapplied Go and API docs patch in trainworld/notes for the orchestrator to apply and test in shonei-server. Or will you assign the server half separately? Also confirm whether a local fixture screenshot is acceptable if live Community is unreachable."

**Call made mid-build, 12-20 15:19 (orchestrator, answering t7250's question 2):** Keep the approved plan's series fallback (v0.4 or v0.3 from row.at on unstamped shares). My 'nothing new' only meant: if the server sends no field at all, no error and no blank label. Question: "Clarify the missing release rule: approved plan explicitly shows v0.4 or v0.3 from row.at on every unstamped share, but your reply says nothing new on those rows. I recommend keeping the approved series fallback. Which should I build?"

Written 12-20 against maps master 4ff379f8e and shonei-server as it is on disk; revised after Neon's check
(notes/T-7250-check.md: simplest, PASS) and the orchestrator's picks. Nothing here was run.

**Needs a server change and deploy (her yes).** Nothing on the server or in the share records the version today.
**Shown as the saves menu's existing version tag** (" · v0.5.0.5"), no new string (orchestrator's pick).
**Also in this build:** the live v0.4.7.3 and v0.4.7.4 entries join master's update list, since without them saves
(and old shares) made on those releases show as v0.4.7.2.

## Where the version is known today
- **The save header** has `release` (clockSaveOpen.ts:35, `runningRelease()`), but only from v0.5 builds (stamping
  landed 12-12, commit 39603facc). Live 0.4.7.4 does not stamp (checked at tag v0.4.7.4). Community is off in every
  beta build (community.ts:67, T-5243), so **every share on the server today came from a 0.4.x (or 0.3.x) live build
  and carries no version**. The save is also only there when "Let others open a copy" was ticked, and reading it means
  downloading up to 4 MiB.
- **The drawing** is re-encoded from the server's struct (trainworld_community.go:429 `twPackDrawing`), so a field
  added to it is dropped. No server-free route.
- **The share record** (`twShare`, :545) and the meta the page sends (:1296) have no build or release. The score
  request has `build` (trainworld.go:619) but it isn't kept per game.
- **Date:** `releaseOf` (release.ts:33) guesses a release from a date for unstamped saves, but it reads nothing for
  records after the first stamped release (12-13), and master's update list lacks v0.4.7.3 and v0.4.7.4 (they exist
  only on the backport tags), so it reads those as v0.4.7.2.

## Simplest model and invariant
- **Invariant: a share's release is recorded once, by the page that shares it, and kept with that rev.** The card
  reads it; nothing derives it from the save or repairs it.
  - The page sends `release: runningRelease()` in the share's meta; the server keeps it on the share (cleaned) and
    returns it on the row. Share again replaces it (or clears it when an older page re-shares).
- **A share with none recorded was made on 0.4 or earlier**, since beta builds can't share and every build from this
  change on sends one. It reads as its series from its `at`: "v0.4" (last shared on or after v0.4.0, 11-18), else
  "v0.3". Exact at that grain; only the last numbers are unknowable. A fixed fact about old records, not derived state.
- **Why nothing simpler works:** no stored field anywhere holds it; the save header misses copy-off shares, costs a
  download, and is empty for every 0.4 share; dates alone go blank after 12-13.
- **Why not also read `release` from the save header on the server** (twCheckSharedSave already parses it): a second
  source for one fact, covering only copy shares. Not needed if the order below holds.
- **Order:** the server deploy goes out before (or with) the 0.5 live publish, and this lands in master (the 0.5 line)
  before that publish. Otherwise 0.5 shares go up unrecorded and read "v0.4". Old pages sending no field is harmless
  (Go ignores it; the row omits it).
- **The update list is the one source for release dates.** The two missing live entries go in it, newest first
  between v0.5 (12-13) and v0.4.7.2, copied from tag v0.4.7.4. Saves made on them then read right in the saves menu.
- Track rules: 0 rows added, 0 removed. Goals: none made less true; no refusal added.

## Changes
**shonei-server** (line refs re-checked on disk 12-20)
- trainworld_community.go
  - `handleCommunityShare` (:1256; meta struct :1296): meta gains `release`; kept only if it matches
    `^v\d+(\.\d+){0,4}$` and is at most 16 characters, else dropped (never a refusal). Passed on in `twShareWrite`.
  - `twShareWrite` (:1027): a `release` field. `commit` (:1043): sets `sh.Release` on every rev, beside
    `sh.Title = w.title` (:1098).
  - `twShare` (:545): `Release string json:"release,omitempty"`. `twShareRow` (:1445): the same. `twRowOf` (:1889)
    copies it (its one owner).
- docs/trainworld-api.md "Community": the meta example and fields (:564) and the row example (:702) gain `release`.
- Test, new `TestCommunityShareRelease` beside `TestCommunityGameTitle` (trainworld_community_copy_test.go:404):
  a share with `"release":"v0.5.0.5"` lists and fetches (`GET .../<id>`) with it; Share again without it clears it;
  a bad value ("dev", too long) is dropped and the share still succeeds.

**maps/trainworld/app**
- game/release.ts: new `shareRelease(row)`: the row's `release` when it is a release name (the existing `parts`
  check), else the series (first two numbers) of the newest visible update before `FIRST_STAMPED` published by
  `row.at * 1000`. One owner for reading releases, beside `releaseOf`.
- game/community.ts: `ShareRow` gains `release?: string`; `shareGame` adds `release: runningRelease()` to the meta.
- **New ui/ReleaseTag.tsx**: `ReleaseTag` moves here out of SavesPanel.tsx and takes the resolved release
  (`release?: string`). Neon's catch: SavesPanel.tsx imports `CommunityButton, ShareButton` from Community.tsx
  (SavesPanel.tsx:34), so Community.tsx importing from SavesPanel would make a cycle. Look, tint and hovers unchanged.
- ui/SavesPanel.tsx: `SlotFacts` and `VersionsLine` import `ReleaseTag` and pass `releaseOf(...)` themselves.
- ui/Community.tsx `Detail`: the counts line (:255) ends with `<ReleaseTag release={shareRelease(row)} />`.
- ui/updates.ts: entries v0.4.7.4 (12-12T06:20:07Z, no row line, one change) and v0.4.7.3 (12-11T22:57:15Z) as on
  tag v0.4.7.4; `Update.line` becomes optional as it is there, and its readers (`updateToShow`, the start-menu row,
  Changelog.tsx) skip an entry without one the way the tag does.
- i18n: the five keys from tag v0.4.7.4 (`updates.v0474Change1`, `updates.v0473Line`, `updates.v0473Change1-3`) in
  messages/en.json, context.json and each language file the tag has them in, copied word for word.
- docs/ui-panels.md "Community" (:1476-1479): the opened network's counts line ends with the release it was shared
  from, as the saves menu's tag; none recorded reads its series.
- SPEC.md:408 (T-5799's release sentence): "and Community shows the release a network was shared from".
- Changelog item (community): "opened community networks show the game version they were shared from".

## Readers, from a search
- `twRowOf`: trainworld_community.go:1875 (lists), :1915 (one share). `twShareRow` built only at :1890.
- `twShare` rev fields written only in `commit` (:1094-1100). Meta parsed only at :1296-1304.
- `ShareRow`: community.ts:38 (type), :126, :211, :322, :357, :379; Community.tsx:73, :84, :120, :125, :130, :163,
  :286, :290, :329. Only `Detail` reads the new field.
- `ReleaseTag`: SavesPanel.tsx:130 (definition), :105 (`SlotFacts`), :350 (`VersionsLine`). `releaseOf`: only
  SavesPanel.tsx:131. `compareRelease`/`runningRelease`: release.ts, SavesPanel.tsx:133, clockSaveOpen.ts:35, :183.
- `UPDATES` / `visibleUpdates`: updates.ts:64, :855-866; release.ts:8, :35. `Update.line` readers: grep `\.line\b`
  on `Update` values (updateToShow, the start-menu row, Changelog.tsx).
- CSS `.save-release*`: style-screens.css:132-136, global through main.ts.
- Owners: the release fact is the server's `twShare.Release`; its display text is release.ts `shareRelease`; release
  dates are `UPDATES`.

## Deletes
- `ReleaseTag` in SavesPanel.tsx (moved to ui/ReleaseTag.tsx).

## What the player will see
In Community, an opened network's line "45 lines · 30 stations" becomes "45 lines · 30 stations · v0.5.0.5": the
version it was shared from. Older than the game they're running, it is slightly red with the hover "Saved in an older
version of the game"; newer, blue with "Saved in a newer version of the game"; the same, plain. These are the saves
menu's tag and hovers, reused. Networks shared before this change read "v0.4" (a handful last shared before 11-18
read "v0.3"). Community is off in beta builds, so players first see this when 0.5 goes live; on 8800 or a dev page it
shows wherever Community does. In the saves menu, saves made on v0.4.7.3 or v0.4.7.4 now show that version instead of
v0.4.7.2, and the changelog lists those two updates. Player text: no new strings; the tag, its two hovers and the five
v0.4.7.3/4 changelog lines are reused word for word (the last includes "added link to try 0.5 beta!", which will
read oddly in the 0.5 changelog but is what live players were shown).

## Not asked for
- None.

## Edit time and derived state
- Edit time: nothing per edit or preview. One short string per row; `shareRelease` scans the update list (about 30
  entries) once per opened network.
- Derived state: none. Stored once per rev on the server; the old-share series comes from fixed dates in `UPDATES`.

## Production files
- C:\Users\anita\projects\shonei-server\trainworld_community.go#handleCommunityShare#twShareWrite#commit#twShare#twShareRow#twRowOf
- C:\Users\anita\projects\shonei-server\trainworld_community_copy_test.go#TestCommunityShareRelease
- C:\Users\anita\projects\shonei-server\docs\trainworld-api.md
- trainworld/app/src/game/release.ts#shareRelease
- trainworld/app/src/game/community.ts#ShareRow#shareGame
- trainworld/app/src/ui/ReleaseTag.tsx#* (new)
- trainworld/app/src/ui/SavesPanel.tsx#ReleaseTag#SlotFacts#VersionsLine
- trainworld/app/src/ui/Community.tsx#Detail
- trainworld/app/src/ui/updates.ts#Update#UPDATES#updateToShow (plus any other `line` reader the typecheck names)
- trainworld/app/src/i18n/messages/*.json, trainworld/app/src/i18n/context.json (the five keys)
- trainworld/docs/ui-panels.md, trainworld/SPEC.md

## Done command, tests, budget
- Server: `go test -run 'TestCommunity' ./...` in shonei-server (if a worker's allowlist refuses `go test` there, the
  orchestrator runs it). Commit in shonei-server only if the launch brief says so; the deploy waits for her yes.
- App: `npm run check --prefix trainworld/app` (with checks/i18n.mjs if gates run it); `node trainworld/checks/gates.mjs --change feature`.
- Budget row "UI, text, CSS": typecheck plus 1 screenshot of an opened network in Community on the worker's own Vite
  with `?community` against the live server (today every share reads "· v0.4": that shows the old-share path; the
  recorded path is the server test's).
- Fixture: `TestCommunityGameTitle`'s upload helper for the server test. No app unit test (a small rule, seen in the
  screenshot).
- Stop rule: if the saves menu's tag looks different in the screenshot from master's, stop and report.

## Estimate and builder
- Similar: T-3652 (Newest tab, client and server) took 9.8 min (agent-tokens.jsonl); this adds a test, two repos, a
  moved component and the update entries with their strings. **About 40 min.**
- **Builder: Astra** (app/UI), the Go half in the same run; split the server half to a Claude Sonnet run only if
  Astra can't run `go test` in shonei-server.

VERDICT: simplest
