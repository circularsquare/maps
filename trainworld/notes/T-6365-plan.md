# T-6365 plan: players and plays by game version on twboard

**Call made mid-build, 12-20 15:01 (orchestrator, answering t6365's question 1):** Yes, split. Build the twboard half only, against a local fixture of the planned server response, exactly as the plan specifies it. Where the live server doesn't send the new field yet, the board shows nothing new (no error, no empty section). I'll file the shonei-server half as its own task. In your report, say what response shape the board expects (field names and an example), so the server task can match it. Question: "T-6365 requires shonei-server changes and Go tests outside the permitted worktree. Can you handle the server half separately while I implement twboard and verify via a local fixture using the planned response, or should I stop? I recommend splitting, as this worker cannot write the server repo or run its Go commands."

Planner p6365, 12-20, revised after the orchestrator's note (people, not only plays). Read-only; nothing here was run. Paths starting `server/` are in `C:\Users\anita\projects\shonei-server`; the rest are under `trainworld/`.

## Task text
- **Title:** twboard shows players by game version
- **Goal:** twboard shows how many people play each game version per day (beta and 0.4 side by side), today's split on top

## Differs from the task as written (her 12-19 rule: say so up top)
- **Where:** the old Goal said twstats (`tools/analytics/index.html`, the player-numbers page). Her words today name **twboard**, which is the trainworld board (`board/`). The plan builds it on twboard only.
- **People, not page loads:** her ask is "how many people are playing beta vs 0.4".
  - Today the server counts only plays (page loads with a game open) per build. It does not count distinct players per build.
  - So the server starts counting distinct players per build each day. That is a small change to what it records, and it ships in the same deploy as the read.
  - Players per version start on the deploy day. Earlier days show plays only.

## Simplest model and invariant
- **A player** is a browser: the localStorage id the page already sends, which the server counts per day today (`browsers`).
- **Invariant:** a day's players for a stamp are the distinct browsers that opened a game on that stamp that day.
  - It is kept the way the day's minutes histogram is. While the day is open, it is worked out from that day's play records. When the day closes, it is stored as counts and the records go.
  - Each play's record already holds its browser's hash for the open day (`ptPlay.Browser`). It also gets the play's build stamp (`ptPlay.Build`, open day only).
  - At close, `rollLocked` stores `ptDay.BuildBrowsers` (stamp to distinct browsers) beside `Hist`, using one helper. While the day is open, `handleStats` calls that same helper on the IDs, as it does with `histOf` for the histogram.
  - So no second counter has to be kept in step with the play records, and no new identifier is kept past the day.
- **Families on the board:** `tools/feedback-inbox/builds.json` names each published stamp's release (`v0.5 beta` and `v0.5.0.1` are v0.5; `v0.4.7.4` is v0.4). Unlisted stamps (track builds, anything deploy.py missed) are "other".
  - The "after vX" rule (builds.py `label`) would put unlisted betas under 0.4, because beta and live stamps interleave.
  - A family's figures are the sums over its stamps.
- **The one approximation:** someone who opens two builds of the same version on one day is counted once per build when the board adds up the version.
  - For example, a beta update lands and they reload onto it.
  - The server can't add up by version itself, because it doesn't know which stamp belongs to which release. Its published-builds list holds live stamps only.
  - So that day's player total for the version runs slightly high.
  - A player on both beta and 0.4 in one day rightly counts in both.
- **Why no simpler route:** the only route with no server change is copying the whole playtime.json down over ssh as root. That has no players per build either, and it would bring account ids and browser hashes down to her machine.
- **The server change:**
  - one field on each day of the existing admin answer `GET /trainworld/stats`;
  - one open-day field on the play record;
  - one count stored when the day closes.
  - No new route.
  - **The deploy waits for her yes.**

## Changes
**Server** (Astra, in shonei-server):
- `trainworld_playtime.go`
  - `ptPlay` gets `Build` (json `v`, open day only). `record` sets it on a new play. It is kept only when the stamp is counted in `d.Builds`, which holds 40 stamps a day at most.
  - `ptDay` gets `BuildBrowsers map[string]int` (json `buildBrowsers`, closed days).
  - New helper `buildBrowsersOf(ids)`: distinct (browser, build) pairs counted per build. Plays with no browser or no build are skipped.
  - `rollLocked` stores it beside `d.Hist` before the IDs go.
  - `twStatsDay` gets `Builds` (json `builds`, plays by stamp) and `BuildBrowsers` (json `buildBrowsers`, players by stamp).
  - `handleStats` fills both: closed days from the stored maps, the open day from `buildBrowsersOf(d.IDs)`. Empty maps when a day has none, so a reader can tell a new server from an old one.
  - The file's header comment ("What is kept", "Answer") says what is now kept.
- `trainworld_playtime_test.go`, one test beside `TestTwPingBrowsers`. It must show all of these:
  - two browsers on stamp A, one of them also on stamp B, and a reload: `buildBrowsers` is A 2, B 1, and `builds` counts plays;
  - after the day closes and the file reloads (as `TestTwPingDayClosesAndReloads` does), the same counts come back from the stored map;
  - a ping with no browser id adds to plays but not players.
- `docs/trainworld-api.md`: the ping paragraph (what is kept per day) and the `GET /trainworld/stats` example and paragraph gain `builds` and `buildBrowsers`.
- `CLAUDE.md` "Plays and playtime": "plays and seconds by start city and by build" becomes "plays by build, and distinct browsers by build".

**Board** (maps repo):
- `board/board-plays.js#*` (new, beside linecounts.js, in the same style; uses `$` and `el` from board.js):
  - `loadPlays` reads the key from localStorage `twfeedback.adminKey`. twstats and twfeedback keep it there, and the board is on the same 8800 origin.
  - It fetches `https://market.anita.garden/trainworld/stats?days=14` with `Authorization: Bearer`. The server's CORS already admits localhost:8800 (server/cors.go:66).
  - It also fetches `../twfeedback/builds.json`, the way board-text.js fetches `../twnotes/`.
  - A local-only `?server=` override copies twstats' `LOCAL_SERVER` rule (analytics/index.html:153-155), for the builder's screenshot. Name this second copy in the report.
  - `playsFamily(stamp, builds)`: `vX.Y` from the start of the release name, else "other".
  - `renderPlays` fills the box described below. It shows one plain line instead when there is no key, the key is refused (401), or the server is older than the change.
- `board/board.js#load#render`:
  - `load` starts `loadPlays()` next to `loadLineCounts()` without awaiting it (Neon's check, fix 1). The stats call goes over the internet. Awaited, a slow or offline server would hold up the whole board, on load and at every 2-minute rebuild.
  - When the fetch resolves, `loadPlays` calls `renderPlays()` itself, if the view is the board.
  - `render` lists `#plays` with `#history` and `#linecounts` (board view only) and calls `renderPlays()` with the last data it has.
- `board/index.html`: `<section id="plays" class="histbox" hidden>` above `#history`, plus a script tag before board.js, as linecounts.js has.
- `board/board.css`: a small table rule inside `.histbox`, only if the existing styles don't fit.

## What she will see
At the top of twboard's Board view, a new box, "Players by version". The figures below are made up.
- **First line, today (UTC):** "Today: v0.5 140 players (41%), v0.4 200 players, other 2".
- **Under it, the last 14 UTC days, newest first.** For each version, players with plays beside them, then the v0.5 share of players.
- **Days before the deploy** show plays only, with the players cells blank.
- **Columns** are whichever versions appear in the 14 days, so a later v0.6 beta gets its own column with no code change. Days before the first beta (12-12) have only v0.4.
- **Refresh:** with the board, about every 2 minutes.
- **Before the deploy,** the box says it needs the server deploy. **Without the key in this browser,** it says to open twstats once and enter the key.
- **Players:** nothing changes in the game. No game text and no changelog item.

## Not asked for
- **Minutes per version:** not counted today. It would be the same kind of recording change. Only if she wants time played as well.

## Readers, from a search
- **`ptPlay` / `ptDay` (owner: `record` and `rollLocked`):**
  - server/trainworld_playtime.go:104-136, :202 (load closes old days), :222-243, :269-378 (record), :403-423 (`browserPlayLocked` sets `rec.Browser`), :438-454 (deleteAccount walks IDs), :463 (flush), :615-618 and :714-722 (`histOf` use in handleStats), :733-738 (`now` walks today's IDs).
  - server/trainworld.go:418 makes a broken `twPlaytime` with no days, so nothing to change there.
  - Tests: server/trainworld_playtime_test.go:257 (a closed day has no IDs and has a `Hist`), :364 (calls `rollLocked`).
  - A browser past the cap (`ptMaxBrowsers`) never gets `rec.Browser`. Its plays count, but not as players, as with plays that send no browser id.
  - Checked by grep in shonei-server on 12-20, since Neon's check couldn't read outside the maps repo. cors.go:66 admits `http://localhost:8800`.
  - shonei-server tools/trainworld_plays.py:56-62 reads `ids` and `hist` from the file and ignores unknown keys.
- **`ptDay.Builds`:** written at server/trainworld_playtime.go:324-330. Read nowhere else today.
- **`twStatsDay` / `GET /trainworld/stats` (owner: `handleStats`):**
  - server/trainworld_playtime.go:619; tests server/trainworld_playtime_test.go:49, :99, :135, :424-432; server/trainworld_crashes_test.go:17.
  - maps: tools/analytics/index.html:156, :607, :614. It compares `days` as JSON strings, so the new fields are harmless.
- **builds.json (owner: deploy.py `record_release` through tools/release/builds.py `record`):** tools/release/builds.py:13; tools/deploy.py:77, :430; tools/feedback-inbox/index.html:286, `buildLabel` :287-294; tools/ops/feedback.py:21.
- **Admin key in localStorage (owner: the unlock forms):** tools/analytics/index.html:162; tools/feedback-inbox/index.html:158. The board only reads it.
- **Board loaders and sections:** board/board.js:253 (`loadLineCounts` in `load`), :473 and :485-486 (`render`); board/index.html:31-32, :41.

## Deletes
None.

## Edit time, derived state, goals
- **Edit time:** not game code.
  - The server adds one stamp per play record.
  - At day close and on each stats request it makes one pass over the open day's IDs, as `histOf` already does.
- **Derived state:** players by stamp for the open day, kept the same way as `Hist`. It is worked out from the play records until the day closes, then stored once. Families are worked out from builds.json on every render.
- **Privacy:** no new identifier is kept, and the stamp lives on the open day's record only.
- **Goals:** no refusal, rollback or player-visible change, and no goal made less true. Track rules are not touched: 0 rows added or removed.

## Production files
- `C:\Users\anita\projects\shonei-server\trainworld_playtime.go#ptPlay#ptDay#record#rollLocked#buildBrowsersOf#twStatsDay#handleStats`
- `C:\Users\anita\projects\shonei-server\trainworld_playtime_test.go#TestTwPingBuildBrowsers` (new)
- `C:\Users\anita\projects\shonei-server\docs\trainworld-api.md`
- `C:\Users\anita\projects\shonei-server\CLAUDE.md`
- `trainworld/board/board-plays.js#*`
- `trainworld/board/board.js#load#render`
- `trainworld/board/index.html`
- `trainworld/board/board.css` (only if needed)

## Done command and check
- **Server tests:** from shonei-server, `go test ./... -run 'TestTwPing|TestTwStats'`, then `go vet ./...`.
- **Board screenshot** (kind "UI, text, CSS"): one shot of twboard's box, fed by a local shonei-server built from the tree.
  - Run the server with a scratch TRAINWORLD_DIR, the dev flag and a throwaway admin key.
  - Send pings with stamps mxuhvinv (v0.5 beta) and mxk13p4r (v0.4.7.4) from a few browser ids, plus one unlisted stamp.
  - **Serve the tree's board the way 8800 does** (Neon's check, fix 2). 8800 serves the main tree, and `../twfeedback/builds.json` only resolves when the board and the inbox are sibling folders.
    - In the builder's own scratch folder, make two directory junctions: `twboard` to the tree's `trainworld/board`, and `twfeedback` to the tree's `trainworld/tools/feedback-inbox`.
    - Serve that folder with `python -m http.server` on the builder's port, and open `/twboard/`.
    - The board's JSON files are gitignored (`trainworld/.gitignore:12`), so a tree has no `data.json`, and `render` draws nothing without it. Copy the main tree's `board/data.json`, `history.json`, `line-counts.json` and `requests.json` into the tree's `board/`. They stay gitignored there.
    - The board's `_inbox` and `_messages` calls 404 under this server. The board already handles that.
  - Open the board with `?server=http://127.0.0.1:<port>/` and the throwaway key in localStorage, in a headless browser with its own profile.
  - **Stop rule:** in the same response, today's play columns sum to the day's `plays`, and each version's players equal the distinct browser ids the pings used.
- **Gates:** `node trainworld/checks/gates.mjs --change tooling`.
- No benchmarks and no game checks.
- **Landing:**
  - The maps commit is the orchestrator's. The shonei-server commit follows its shonei-server rule.
  - Before asking her for the deploy, check what else is undeployed on shonei-server master, since the deploy ships that too. The newest commit there is af1805b (T-6853).

## Estimate and builder
- **Builder:** Astra (server and tools).
- **About 40 min:**
  - Similar runs took 7-15 min (T-6272 board 7.1, T-6540 server 11.1, T-6510 board UI 10.4; notes/agent-tokens.jsonl).
  - The recording change and its close-and-reload test add about 15, and the local-server screenshot about 10.

VERDICT: simplest. Players per build are worked out from the play records the server already holds and stored when the day closes, the way the minutes histogram is. Versions come from the one stamp-to-release table. The only cost is a small overcount when one person opens two builds of the same version on one day.
