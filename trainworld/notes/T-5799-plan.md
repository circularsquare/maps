# T-5799: the saves menu shows the game version of each save

Plan only, nothing built. Written for the orchestrator (read-only helper, 12-08).

## Her ask (12-08)
On each save card and each entry in "N other versions": show the release the save was made in ("v0.5", "v0.4.7.2"), never the save format number. Slightly red when older than the running game, blue when newer.

## What exists now
- A save's header records `level` (the save level, `sim/save-levels/BASE` plus one per `*.level` file; workers/saveFile.ts `SAVE_LEVEL`). Not the build id, not a release name. Levels do not name releases: 0.4.7, 0.4.7.1 and 0.4.7.2 are all level 41 (checked at their commits; 0.4.6 is 39, 0.4.5 is 34), and 0.4 hotfixes cannot be told apart by level.
- The build id (`__TW_BUILD__`, base-36 time stamp) is not stored in a save at all. tools/feedback-inbox/builds.json (deploy.py `record_release`, T-3770) maps build id -> release for published builds only (21 releases, v0.1 on 11-09 to v0.4.7.2 on 12-05). The app does not ship it and a dev or beta build is not in it.
- The release name of a build is the newest `version: "v..."` in `app/src/ui/updates.ts` (what deploy.py reads; `changelog.py publish` writes it before the build). Today that is v0.4.7.2; v0.5 appears there when its update entry is published.
- Where a save's facts live: `SlotSummary` (saveFile.ts) sits in the stored record beside the bytes, built in clockSaveOpen.ts, and feeds all four places the panel reads: `listSlots` (cards), `listBackups` (backup versions), `factsOf` in cloud.ts (account games, then `cardOf` in game/accountGames.ts), and the cards' "other versions" rows (`versionFacts` in ui/SavesPanel.tsx). `SlotFacts` draws the card, `VersionsLine` the rows.
- Colours: `--bad` (red) and `--dl-low` (blue, #3f7fd4 light, #6aa2ea dark; the demand "low" colour) exist in both themes and all three colour themes. No blue token that is the same in every theme otherwise (the accent changes with the theme).

## Simplest model (invariant)
**A saved record says which release wrote its bytes, stored once, in the same place as its other facts (the summary).** Every card, backup and account row reads that one field; nothing is derived at draw time except the colour.

- Add `release?: string` ("v0.4.7.2") to `SlotSummary`. The summary is rebuilt at each save from the running build, so it always means "the build that wrote these bytes", the same meaning as `level` in the header. A file imported and then saved takes the importing build's release, as its level does.
- The running build's release is one constant, `__TW_RELEASE__`, defined in vite.config.ts from the newest version in updates.ts (the same regex deploy.py uses; "dev" if none). `listBackups` copies it from the stored record, `factsOf` copies it into account facts (the server stores facts unread, so no server change).
- **Not in the save header.** A new header field would count as a field this build "does not know" for older builds (`headerUnread`), so 0.4 would refuse every 0.5 save, and it would need a level file. The summary is not read by older builds, so no level bump and no old-build effect.
- Why not a level -> release table: levels do not separate 0.4.7 from its hotfixes, and every 0.5 build until publish shares level numbers that name no release. Why not build id -> builds.json: the id is not in the save, and dev or beta builds are not in the file.

## Old saves with no record
Records written before this ships have no `release`. One frozen table, `app/src/game/releaseDates.json` (release -> first publish time, 21 rows, made once from builds.json; the game did not exist before 11-09), gives them a release by the save's `at`: the newest release published at or before it. After the last row (a save from a 0.5 dev build) or before the first: **nothing is shown**, not a guess. The table never needs updating, because every new save carries its own release. The next autosave of a game gives its card a real label; only old backups and old account copies keep the date reading. Sample: a save from 12-01 reads v0.4.7.1, from 12-06 reads v0.4.7.2 (a 12-06 save from a dev build of 0.5 reads v0.4.7.2 too, an accepted wrong answer for a few days of old saves only; if that bothers her, hide the date reading for `at` after 11-30, when the level reached 42, and leave blank).

## What the player sees
- Card, on the "Saved ..." line: `Saved today at 14:05 · v0.4.7.2` (SlotFacts, after the time, before the sandbox mark).
- Other-versions row: `Saved Dec 5 at 14:05 · Day 12 · 30 stations · v0.4.7.2` (after the stations).
- The release is plain text "v0.4.7.2", not translated (a name, like a city), no new key for the label. Same release as the running game: normal muted text. Older: the text in a slight red, `color-mix(in srgb, var(--bad) 65%, currentColor)`. Newer: the same mix with `--dl-low`. Compared as dotted numbers (v0.4.7.10 > v0.4.7.2); "dev" or an unparsable release shows no colour.
- Hover only on the coloured ones, since the colour itself is the thing the player cannot read:
  - older: `Saved in an older version of the game`
  - newer: `Saved in a newer version of the game`
  Same version: no hover.
- Newer saves normally cannot be opened by this build; they still list (the card already shows the "newer build" reason), and blue is for them.

All strings, exactly as shown: "v0.4.7.2" style label (new, not translated), "Saved in an older version of the game", "Saved in a newer version of the game" (new, two keys under `savesPanel.` in i18n/messages/en.json; other locales through the usual translation pass).

## Production files
- app/vite.config.ts: `__TW_RELEASE__` define (read updates.ts).
- app/src/workers/saveFile.ts: `SlotSummary.release`; `listSlots` and `listBackups` pass it; `SlotBackup.release`.
- app/src/workers/clockSaveOpen.ts: the summary builder sets `release`.
- app/src/workers/cloud.ts: `GameFacts.release`, `factsOf`; app/src/game/accountGames.ts: `cardOf` carries it.
- app/src/game/release.ts (new, small): `runningRelease`, `releaseOf(record)` (the field, else the date table), `compareRelease`; app/src/game/releaseDates.json (new, frozen).
- app/src/ui/SavesPanel.tsx: one `<ReleaseTag release at />` used by `SlotFacts` and the version rows (all five version kinds go through `versionFacts`); ui/style-screens.css: two classes.
- app/src/i18n/messages/en.json: two hover strings. docs/ui-panels.md saves-card paragraph (line ~1188): one sentence; SPEC section 11 (what a save holds) only to say the summary holds the release. No wiki change.
- Changelog: one item, area saves: "The saves menu shows which version of the game each save was made in." (`tools/changelog.py add`).

## Cost and tests
- One agent, about 25 minutes (UI median 10 min, app logic 18 min, with the new JSON and the account path).
- Tests: typecheck, `gates.mjs --change feature`, one game run: save a game, open the Saves panel with a seeded older backup (a stored record with `release: "v0.4.6"` and one with none and `at` 11-22 for the date reading), screenshot of a card and an opened "other versions" list showing plain, red and blue. No benchmarks, no standing check.
- Stale-copy risk: `compareRelease` is the only logic; a 4-line unit test is not worth it.

## Brief decisions (orchestrator, before launch)
1. Release name for 0.5 builds: this plan reads it from updates.ts, so a beta or dev build says v0.4.7.2 until the v0.5 entry is in updates.ts. If the 0.5 beta is published before that entry exists, its saves are stamped v0.4.7.2 and read as the old release. Decide whether the 0.5 entry lands in updates.ts before the beta build (then nothing to do), else read the name from the roadmap file's newest version ("0.5" there) instead.
2. Old records after 11-30 (dev-build saves): blank, or the date reading? Plan: date reading, accepted as wrong for a few days of old saves. Change to blank if you prefer.
3. Colour mix 65% is a starting point; judge it on the screenshot in light and dark.
4. A hotfix tree (like 0.4.7.2) builds from its own tree: it gets its own `__TW_RELEASE__` from its own updates.ts, so hotfix saves read v0.4.7.x correctly; the feature itself lands only in 0.5.
