# Beta release plan: v0.4.7.3 for live, v0.5 beta beside it (12-11)

**Revised ~18:15 after Neon's check (artifacts/trainworld/gemini/beta-plan-check.md, FAIL).** Fixed: the live deploy
route (both old routes fail), full deploy and verify commands, the beta build route, the save-first beta button, and
added the UI-settings probe, a beta smoke and the core claim. Every finding was checked against tools/deploy.py,
pipeline/freeze.py and the publish skill.

Read-only planner, 12-11. Her words (12-11): live stays as is, gets a settings link to the beta (v0.4.7.3),
"ideally also that 'tram one way stop' fix". Nothing here was built, committed or deployed.

## 1. The one-way tram stop fix, and what is live

- **Tasks:** T-4714 (stray stations: a one-way tram stop's ghost or undo leaves stations behind that refuse delete
  with "A line stops here"; reports tw-feedback 1795949090 and Discord 1576049555, St Petersburg trams) and T-4817
  (one-way stops drawn and run as two-way; shift-click on a line end toggles a setting that changes nothing).
  T-5900 was the 0.4.7.3 backport, closed 12-10 ~22:00 on her "it doesn't impact that many people"; her 12-11 words
  revive it.
- **On master:** yes. T-4817 is d9930ee7b (11-29). T-4714 has no code commit on master: its fix was a patch
  (notes/archive/trees/tram4714-master.patch, d241468df), and master's refusal was later deleted by the track rework
  (7f8012e18, T-3960). Neither is in v0.4.7.2 (`merge-base --is-ancestor` checked).
- **In tw/t5900:** yes, as uncommitted hand ports. Tree HEAD = 1270443ae = tag v0.4.7.2; diff 6 files +163/-41
  (stations.rs, wasm/lines.rs, two new Rust tests, track-and-service.md, a frontier.rs compile fix). Untracked:
  notes/T-5900.md, changelog/next.json, a stray local-splits.json (delete). Checks done: notes/T-5900-plan.md.
- **Live is v0.4.7.2, settled:**
  - website commit b3acd17 "trainsworld v0.4.7.2" (12-05), and website master equals origin/master;
  - live builds.json's newest build is mxb06f5v;
  - ARCHIVE T-5470 records the publish (12/12 verify pass);
  - the only tag is v0.4.7.2. Live reads R2 data 2026-11-25.
  The board's "v0.4.7.1" is only the line-count chart's milestone (board/linecounts.py).

## 2. v0.4.7.3 for live

- **Base:** tag v0.4.7.2 (1270443ae), tree t5900, branch tw/t5900. Save level 41, no game json, no data upload.
- **Changes:**
  1. Commit the T-4714 and T-4817 ports, plus the SPEC.md section 6 clause that T-5900-plan names.
  2. **Beta save isolation (required):** notes/T-5217.md "Notes for 0.4.7.2 hotfix build", item 2:
     - cloud.ts: `GameFacts.channel?: "beta"` and `isBetaAccountGame`;
     - accountGames.ts: filters in `accountOnly`, `pictures`, `downloadAccountGame`, `deleteVersions`.
     Without it, 0.4.7.x lists beta account games as "newer version" cards that can be deleted. Neon found the list
     complete.
  3. **Settings button.** In `trainworld/app/src/ui/SettingsTab.tsx` (0.4.7.2: `SettingsTab()` lines 52-264), at the
     top of the last group (line 252: feedback, ko-fi, credits).
     - Shown only while `beta/beta.json` says active: port `checkBetaActive` from master's updates.ts, minus the
       dismiss check.
     - It leaves a running game, so it saves first: `saveThen(() => location.assign("beta/"))`. `saveThen` is at
       0.4.7.2 clockClient.ts:935, as master's "Save and return to 0.4" does.
  4. Optional (Ask below): master's start-menu banner `BetaOptInRow` (StartMenu.tsx:120). No game runs there, so
     no save is needed.
- **Strings** (her review; "reused" = on master already, translated in all 15 locales):
  - Settings button, new `settingsTab.betaTry`: "Save and try the 0.5 beta"
  - Its hover, new `settingsTab.betaTip`: "Saves are kept separate from 0.4"
  - Start-menu banner, if wanted, both reused:
    - "0.5 beta is out, saves stay separate from 0.4" (`beta.optInLine`; a two-part line she may reword, which
      costs 15 retranslations)
    - "Try the 0.5 beta" (`beta.optInButton`)
  - Changelog line: "update v0.4.7.3: a button in settings to try the 0.5 beta, and a fix for one-way tram stops"
  - Items: "fixed one-way tram stops leaving stations behind that couldn't be deleted" (trams, fix); "added a
    button in settings to try the 0.5 beta" (settings)
- **Build, without touching master** (T-5900-plan steps 1-6; Sonnet builder in t5900; never `agent-tree.mjs
  finish`, never snap8800):
  - commit on tw/t5900; the tree's `changelog.py line` and `publish --version v0.4.7.3`;
  - translate `updates.v0473*` and the two settingsTab keys, and copy the `beta.*` keys into the tree's 12 locales;
  - `i18n.mjs --stale` clean;
  - release WASM, then a `TW_LINK_PACKS=1` vite build **after the last commit** (preflight refuses a dist older
    than HEAD);
  - `git -C .tw-trees/t5900 status --porcelain -- trainworld` empty (preflight counts untracked files);
  - smoke on static-serve, one game run.
- **Deploy needs one master tooling fix first (~10 min, the orchestrator lands it).** Without frozen.json, master's
  `deploy.py` preflight (line 214, `if not frozen:`) reads `pipeline/zones_shipped.json` under the tree, which
  1270443ae lacks, so it always refuses.
  - The old fallback is dead: the tree's own deploy.py works out `WEBSITE` from its own location, so from the
    worktree it writes into `maps\.tw-trees\website\`, not the real website repo (checked).
  - Fix: `if not frozen and not r2_version:`. A `--skip-data` publish uploads no data, and lines 231-233 already
    check every registry zone's files against that R2 version.
- **Commands** (maps root, PowerShell):
  - `venv\Scripts\python.exe trainworld\tools\deploy.py --dry-run --version 2026-11-25 --skip-data --dist .tw-trees\t5900\trainworld\app\dist --app .tw-trees\t5900\trainworld\app`
  - [her yes] the same without `--dry-run`, plus `--smoked`
  - `git -C ..\website add trainsworld/ trainworld/`, commit "anitabuilder v0.4.7.3: ...", `git -C ..\website push`
  - after Pages builds: `venv\Scripts\python.exe trainworld\tools\deploy.py --verify --page --version 2026-11-25`
  - Live publishes touch only trainsworld/ (assets and fonts via keep_assets, which protects `beta/`), index.html,
    builds.json and the trainworld/ redirects. The terrain-count check also runs with `--skip-data`: the dry run
    shows whether R2's terrain-world/v2 still matches.
- **After:**
  - tag v0.4.7.3;
  - sync master (updates.ts entry, changelog/v0.4.7.3.json, `updates.v0473*` and the settingsTab keys in master's
    15 locales);
  - open-source sync under the same yes.

## 3. The v0.5 beta

- **Where:** `anita.garden/trainsworld/beta/` (her 12-02, DECISIONS T-5213). Already on master:
  - `deploy.py --channel beta` writes website `trainsworld/beta/` with the `tw-channel=beta` meta, `beta.json`
    `{"active": true}`, and an unranked beta/builds.json. Live's builds.json is left alone.
  - Data goes to a new R2 prefix (about 1 GB, 10-30 min; can slow her Wi-Fi). Terrain is shared
    (terrain-world/v2). r2_purge keeps both pages' versions.
- **shonei-server: nothing to deploy.** 78f488d (deployed 12-10, T-5840) checks only a save's outer shape. Facts are
  stored as-is. Beta scores are never sent (account.ts:510).
- **What is shared:**
  - Sign-in: shared.
  - Local saves: separate. The beta uses IndexedDB `anitabuilder-beta` and beta-prefixed slot, keep and score keys.
    It reads 0.4's database only for "Copy from 0.4" (fresh cloud ids), never writes it, and never reopens 0.4's
    last game.
  - Cloud: one account and one 128 MB quota. Beta uploads carry `channel: "beta"`; 0.4.7.3 hides them.
  - Community: off in the beta. Leaderboards: beta unranked.
  - UI settings (`trainworld-ui`): shared, not yet checked: step 12 probes it.
  - Blueprint clips: 0.4 refuses 0.5's with `clips.newer`.
- **Risk to live saves:** low once 0.4.7.3 is out (Neon found no data-loss path). Left over: a 0.4.7.2 tab kept open
  lacks the isolation until it reloads (it gets the "updated, Save and reload" prompt).
- **Beta's own UI:**
  - Already on master: the badge, "Return to 0.4" in the start menu, "Save and return to 0.4" in the saves panel.
  - Proposed: the same "Save and return to 0.4" (reused `beta.saveAndReturnTo04`) as a Settings row (Sonnet,
    ~15 min).
- **Build route (publish skill: "build the newest publishable freeze").** `snap8800.py <hash> <freeze>` rebuilds
  8800 with the freeze's packs. But snapbuild does not overlay the freeze's game json, rebuild the corridor file or
  write frozen.json; only `freeze.py build` does. So:
  1. `snap8800.py` (8800 and the smoke target, at the release commit);
  2. then `freeze.py build <stamp>`, which builds `.tw-snap` (now at that commit) into
     `artifacts\trainworld\publish\<stamp>\dist`;
  3. deploy that dist.
- **Freeze:** 20261211-090028 is gone (rotated out before tonight). `freeze.py list`: 20261211-174234 (made by my
  mistake), -152850 (vn-drives), -152128, all publishable. The world orch names one and **holds new freezes from
  build to `--verify`**: deploy refuses a build whose freeze has rotated out.
- **Feedback label:** `record_release` takes the newest version in the build's updates.ts: "v0.4.7.2", or "v0.4.7.3"
  if step 6 lands first. Neither is right without a beta entry.
  - **Never `changelog.py publish` on master for the beta:** it empties next.json (543 items, 361 visible).

## 4. Tonight, in order (minutes of one agent; [her] = waits for her word)

1. Orchestrator: reopen T-5900 (fold in T-5217's live half); brief a Sonnet builder on t5900 — 10
2. Orchestrator: land the deploy.py `not r2_version` fix on master — 10
3. Builder (in parallel with the beta tasks): section 2 build and checks — 60-80
4. [her] OK on the 0.4.7.3 strings and changelog line; optional play at 8800/trainworld-hotfix/
   (`serve.py add trainworld-hotfix .tw-trees/t5900/trainworld/app/dist "0.4.7.3"`) — 10
5. Live dry run (section 2 command) — 5
6. [her] Publish 0.4.7.3; website commit and push; Pages (5-10); `--verify --page --version 2026-11-25`;
   open-source sync — 25
7. Master sync of v0.4.7.3 (Sonnet) and tag — 20, any time
8. Beta tasks land: T-6179, T-6183, T-6191, T-6188+T-6189 (60-110 each, per handoff); the long pole
9. Optional: "Save and return to 0.4" in the beta's Settings — 15
10. World orch names `<stamp>` and holds freezes. `venv\Scripts\python.exe trainworld\tools\ops\snap8800.py <hash> <stamp> --log <scratch>\snapbuild.log` (also her wanted 8800 rebuild) — 20-30
11. `checks\smoke8800.cmd` (light, dark) — 6. Beta smoke on 8800: `http://localhost:8800/trainworld/?beta=1` shows
    the badge, "Copy from 0.4" opens a copy, Community is hidden, the save lands in `anitabuilder-beta` — 10
12. UI-settings probe: change settings in `?beta=1`, then open 8800/trainworld-hotfix/ (0.4.7.3). It must load
    without errors, keep its own settings, and the beta must keep its own after the return trip — 10
13. Pre-beta checks, per her answer: a saves-focused Gemini review (~25) and/or perf_bench three saves (~40,
    T-6192), side by side
14. [her] OK on master's unacknowledged strings (handoff: T-6069, T-6111, T-6126, T-6127, T-6080, T-6102) — 5
15. `venv\Scripts\python.exe -I trainworld\pipeline\freeze.py build <stamp>` — 15-25 (full WASM if light)
16. `venv\Scripts\python.exe trainworld\tools\deploy.py --dry-run --channel beta --version 2026-12-11 --dist artifacts\trainworld\publish\<stamp>\dist` — 5
17. [her] `python cores.py claim 4 beta-pack --pid <shell pid> "beta data packing"`, then
    `venv\Scripts\python.exe trainworld\tools\deploy.py --channel beta --version 2026-12-11 --dist artifacts\trainworld\publish\<stamp>\dist --smoked`
    (packing and upload 10-30), `python cores.py release beta-pack`. Then `git -C ..\website add trainsworld/beta/`,
    commit, push, Pages, and `venv\Scripts\python.exe trainworld\tools\deploy.py --verify --page --channel beta --version 2026-12-11`.
    Keep `2026-12-11` written out even past midnight. beta.json going live turns on 0.4.7.3's button — 35-50
18. Check live once: anita.garden/trainsworld/ still v0.4.7.3, settings button showing — 5

## 5. Risks, unclear points, asks

- Ask Anita: put the beta link in the start menu too (the dismissible banner already on master), or settings only? Most players never open settings; I'd add it.
- Ask Anita: strings OK? Settings button "Save and try the 0.5 beta", its hover "Saves are kept separate from 0.4", changelog line "update v0.4.7.3: a button in settings to try the 0.5 beta, and a fix for one-way tram stops".
- Ask Anita: for tonight's beta, skip the full changelog review and the full release review (2743 commits since 0.4.7.2), and run only smoke plus a saves-focused review?
- Ask Anita: interface text without translations ships in English in the beta. OK for a beta?
- Ask Anita: sync the open-source copy for 0.4.7.3 only, and leave the beta's code out until 0.5?
- Ask Anita: add "Save and return to 0.4" to the beta's settings too, mirroring live?
- Risk: the chosen freeze rotating out between `freeze.py build` and deploy, as 090028 already did.
- Planner slip: `freeze.py --help` here made freeze 20261211-174234 at 17:42 (no argument means "freeze now"),
  rotating out 20261211-150924; 090028 was already gone. World orch: keep or delete 174234 by your rules.
