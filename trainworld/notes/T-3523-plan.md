# Moving trainworld into its own repo (T-3523): plan and estimate

No files changed, and I didn't write the plan file because this role is read-only. Everything is in this message.

## Summary

- **Recommended:** make the public repo `github.com/circularsquare/trainsworld` the real dev repo, but keep it on disk where it is now, at `maps\trainworld`. Its contents move up to the repo root, maps stops tracking the folder, and the private files go into their own small private repo inside it, `trainworld\private\`.
- **Why this layout:** everything around trainworld keeps working unchanged. That covers `cores.py`, `venv`, `artifacts\trainworld`, `serve.py` (8800), the `.claude` hooks and allow-lists, the Claude memory folder, the Gemini `.agents` setup, the reads from noritetsu, riders and flights, and shonei-server's tests. It also leaves the 78 GB `data\` folder where it is.
- **Effort:** about 19-30 hours of one agent, spread over 3-5 days. Normal work continues until a half-day freeze for the switch. These are my estimates; I couldn't run `tools/agent_tokens.py stats` to compare with past agents. The task's own "1-2 days" is too low, and T-2913's "two weeks" assumed moving the folder.
- **Risk: medium.** The likeliest breaks are tools that quietly fall back to the wrong folder (a split CPU ledger, the wrong Python) and the worktree tooling. The likeliest leak is a private file landing in a public commit. Both have prevention steps below.
- **Check first:** three notes say the maps repo itself is public (`trainworld/.gitignore:10`, `notes/T-3389.md:40`, `notes/T-3391.md:155`). If so, some private things are already published today; see "Already exposed" below.

## What already exists

- **Decision:** `DECISIONS.md:569` (Anita, 2026-11-17) says the public repo becomes the real one after v0.4.0, with pull requests merged there directly.
- **Task:** `TASKS.md:561-564`, T-3523.
- **One-way export:** `tools/opensource/export.py` copies the committed `trainworld/` into the public layout.
  - It keeps a `trainworld/` folder under the repo root.
  - Its include and exclude lists (`export.py:36-57`) and its private-server markers (`:72`) are the split list that was already reviewed. Reuse them rather than starting over.
- **Public repo history:** `C:\Users\anita\projects\trainsworld-export` points at `github.com/circularsquare/trainsworld`. It has 20 sync commits, branch `main`. The last sync was 2026-11-26 (maps `a7180878`), so it is 8 days behind.
- **Publish step:** `.claude/skills/publish/SKILL.md:63-69` applies pull requests by hand with `gh pr diff` and `git apply`.
- **Partial path helpers:**
  - `pipeline/maps_root.py` works out the maps root from inside a worktree.
  - `TW_MAPS_ROOT` exists, but only `claude_agent.py:39`, `claude_play.py:31` and `gemini_agent.py:68` read it.
  - Most other tools work out the maps root on their own.

## Everything that ties trainworld to maps

Counts are from searches over the code folders. I left out `notes/` and `checks/old/` unless noted.

| What | Files | Recommended layout | Moving to a sibling folder | Risk |
|---|---|---|---|---|
| Scripts that find the maps root on their own (`MAPS = TW.parent`, `parents[3]`, `.tw-trees` regex, `--git-common-dir`) | about 45: board 3, checks about 8, pipeline about 10, tools about 30 | Only the 5 `--git-common-dir` ones change (`agent-tree.mjs:45`, `t5149`, `t5179`, `snaptrack.py:24`, `maps_root.py`) | All of them | High: several fail quietly (below) |
| Shared tools at the maps root: `cores.py` and `cores.json`, `venv`, `artifacts/trainworld` | `cores.mjs:24-33`, `light_pass.py:239`, `agent-tree.mjs:48,1160,1340`, `perf_bench`, `edit_bench`, `bench_gate` | None | All | High |
| Hardcoded `C:\Users\anita\projects\maps` in live code | `pipeline/world_plan.json` (31), `world_water.py`, `brief.py`, `test_quiet.py` (4), `aws/daily_task.ps1`, 3 checks | None | All | Medium |
| Git calls that assume the maps repo and `trainworld/` path prefixes | tools 29 files (65 calls), checks 11 (30), board 2 (4) | All | All | Medium |
| Branch `master`, against `main` on the public repo | `agent-tree.mjs` (20 mentions), plus snaptrack and worktrees | All, unless the public branch is renamed | All | Medium |
| Private paths (`notes/`, `TASKS.md`, `DECISIONS.md`, `handoff.md`) | tools 37 files (180 refs), board 6 (139), checks about 10, `.claude/hooks/orchestrator.py` (reads `<project>/notes/handoff.md`), the Gemini `.agents` skill | All, through one path helper | All | Medium |
| Reads from other projects in maps: noritetsu (`realauto`, `realcolour`, `realgraph`, `real_extra`, `realnet`), riders (`calib_sdj`, `calib_seo`, `calib_tyo`), flights (`longhaul_fit`, `market_zones`), citybrowser (`plan_sources`), religiondots `web_wrap` (`deploy.py:69`), `../website` (`deploy.py:79`, `wiki_site.py`) | about 14 | None | All | Low; pipeline only |
| Maps-wide hooks that run trainworld files | `.claude/settings.json:156` (AWS guard on every shell call in every maps session), `:176` (`tree_guard` on every edit), `:230` (`reports.py` when a subagent stops) | Only if those files move to `private/` | All | **High**: one wrong path breaks every maps session |
| Permission allow-list entries naming trainworld | about 45 in `.claude/settings.json:25-104` | Only the ones for private tools | All; expect prompt storms | High for her day |
| Orchestrator guards | `orchestrator.py:177,483,637` (code-guard regex on `trainworld/(app\|sim\|...)`) | None | All | Medium |
| 8800 and other served pages (`served.json:19,44,49,54,59,64,70,75`) | 8 entries | Only the ones for notes, analytics and the feedback inbox, if they go private | All | Low |
| Worktrees and the 8800 snapshot: `agent-tree.mjs` (sparse checkout of maps `:234`, links `:48`), `.tw-snap`, `snap8800.py`, `snaptrack.py`, `worktrees.py`, `test_worktrees.py` | about 7, including the 1,500-line `agent-tree.mjs` | Rework to the new repo (the hardest code) | Rework, plus moving the folders | **High** |
| shonei-server tests | `trainworld_savecheck_test.go:622` (glob on `checks/fixtures`), `trainworld_games_recovery_test.go:249`, `:687` | Only the fixtures glob | All 3 | Low, but see risk 6 |
| `data\` (about 78 GB, not tracked), `sim\target`, `node_modules`, all linked into trees | — | Stays put; must be ignored before the new `.git` arrives | Move it or link it | High (risk 2) |
| Git LFS | none under trainworld | — | — | — |

## Layouts compared

1. **Recommended: own repo, same folder.** The public repo's contents move up to its root. It is checked out at `maps\trainworld`, and maps gets `/trainworld/` in its `.gitignore`.
   - Contributors clone it into a folder named `trainworld` and run commands from the folder above. Then every doc path (`node trainworld/checks/smoke.mjs`) is right for them and for us.
   - Private files live in `trainworld\private\`, which has its own `.git` and a private GitHub repo as backup. Git never publishes the contents of a repo nested inside another one; at most it records a pointer to it. That makes this split physically safe, not just a list of ignore rules.
2. **A sibling folder, `projects\trainsworld` plus a private companion.** Every row in the "Moving to a sibling folder" column changes.
   - That means new `.claude` settings, hooks and skills, a new memory folder, every `venv\Scripts\python.exe trainworld/...` command line in docs and briefs, and the data move.
   - It adds roughly 10-15 hours and a real risk of permission prompts stopping sessions.
   - Not now. Once the path helper exists, it becomes a settings change if she still wants the folder out of maps later.
3. **Sibling folder with private ops kept in `maps\trainworld-ops`.** Same cost as option 2. If maps is public, files kept there aren't private either.

## Step-by-step plan

The game stays buildable and agents keep working at every step.

**Phase 0: decisions and the split list (2-3 h, no code)**
- Confirm whether maps is public: `gh repo view circularsquare/maps --json visibility`.
- List open pull requests on `trainsworld`.
- Write one split list, file by file, starting from `export.py`'s lists, with three groups: public, private, delete.
- Proposed private: `notes/`, `TASKS.md`, `DECISIONS.md`, `ARCHIVE*`, `LINES.md`, `TODO.md`, `board/` data, `research/`, `checks/fixtures` (player saves), `app/public/sounds` (Pixabay licence), `tools/aws`, the feedback inbox, analytics, and the ops tools that touch her server.
- Proposed public: agent plumbing (`agent-tree.mjs`, `dev-nowatch.mjs`). It isn't secret, and agents in trees need it.
- Gate: Anita answers the decisions below.

**Phase 1: one path helper, landed in maps, no visible change (6-10 h)**
- Add `trainworld/paths.py` and `trainworld/paths.mjs`. They name:
  - the workshop folder (`cores.py`, `venv`, `artifacts`, the other projects)
  - the git root and path prefix (today `maps` and `trainworld/`)
  - the private folder (today `trainworld/` itself)
  - the main branch (today `master`)
- They **fail loudly** when `cores.py` or `venv` is missing, instead of falling back.
- Move every private-path site and every git call onto the helper, plus `orchestrator.py`'s handoff path.
- Fold `maps_root.py` and `TW_MAPS_ROOT` into it.
- Gate: defaults match today, so typecheck, `tools/tasks.py check`, the board build and one agent tree round trip all behave exactly as now.
- Rollback: ordinary reverts.

**Phase 2: worktree and 8800 tooling (5-8 h, the riskiest code)**
- `agent-tree.mjs` makes a tree as a plain folder `.tw-trees\<name>\` containing:
  - `trainworld\`, a worktree of the new repo
  - copies of the root `CLAUDE.md` and `cores.py`
  - `.claude`
- `TW.parent` and the `cores.mjs` regex then still work unchanged.
- `.tw-snap` gets the same treatment, so `served.json`'s `.tw-snap/trainworld/app/dist` stays valid.
- Rehearse the whole thing against a throwaway clone of `trainsworld` in a scratch folder, using the helper's settings. No live trees are touched.
- Gate: in the rehearsal, a new tree, an edit, landing it, `snap8800` and a typecheck all work.

**Phase 3: prepare the public repo, in a scratch clone (3-4 h, plus her text review)**
- One commit moving `trainworld/*` up to the root, with `.gitignore` merged.
  - The ignore list must cover `/data/`, `/sim/target/`, `/app/node_modules/`, `/app/dist/`, `/private/` and `/artifacts/`.
- Rewrite `README` and `CONTRIBUTING` so pull requests merge directly. This is public text, so it goes through her voice rules and her review.
- Add GitHub Actions: WASM build plus typecheck, and `cargo test`. Smoke can't run there because it needs the data.
- Add a pre-commit and pre-push leak guard, reusing `PRIVATE_MARKERS`. It also catches `C:\Users\anita`, `notes/`, `*.save` outside the two test saves, and `sounds/`.

**Phase 4: the switch (2-3 h, a freeze window right after the v0.5 publish, with the 8800 hold lifted)**
1. Land or remove every agent tree through `agent-tree.mjs`. Stop the board watcher and anything running a check.
2. Final sync of maps HEAD into the scratch clone, as the cutover commit.
3. Move the private files from `maps\trainworld` into `trainworld\private\` and `git init` it there.
4. Move the scratch clone's `.git` into `maps\trainworld`. Run `git reset`, which changes the index only. The new repo's ignore rules are already in place.
5. **Gate 1: the files match exactly.** `git -C maps ls-tree -r HEAD:trainworld` must show the same file hashes as the new repo's HEAD for every public path. `git status` must be empty.
6. Maps commit: `git rm -r --cached trainworld`, plus `/trainworld/` in maps' `.gitignore`.
7. **Gate 2: everything runs.**
   - A harmless shell command fires the AWS guard.
   - An edit fires `tree_guard`.
   - Smoke and the save checks pass.
   - One agent round trip works (new tree, land, push).
   - `snap8800` rebuilds 8800.
   - The board shows the tasks.
   - `go test` passes in shonei-server, with the fixtures glob updated.
8. Rollback before step 6: delete the new `.git`, move `private\` back, `git -C maps checkout HEAD -- trainworld`. After step 6: revert that maps commit, then do the same.

**Phase 5: cleanup (1-2 h)**
- Retire `export.py` and the publish skill's open-source section.
- Update `docs/orchestrator.md`, `CLAUDE.md`, the maps root `CLAUDE.md`, and the memory pointer `project_trainworld.md`.
- Add a "history before <date> is in the maps repo" line to the README.

## Top risks and how to prevent each

1. **Tools quietly using the wrong folder.**
   - `cores.mjs:29` builds the ledger path from the maps root. A wrong root starts a second, empty ledger, and checks then oversubscribe the CPU across every project.
   - `cores.mjs:32-33` falls back to the system `python`.
   - `agent-tree.mjs:1340` falls back to the temp folder for logs.
   - Prevention: the Phase 1 helper fails loudly, and a `paths --check` command runs at both switch gates.
2. **Deleting data through a link.** `worktree remove --force` already followed a link and emptied the shared `node_modules` once, on 2026-11-18. There is also the risk of `git add` staging 78 GB.
   - Prevention: remove all trees before the switch.
   - Put the ignore rules in place before the new `.git` arrives.
   - `data\` never moves.
3. **A private file landing in a public commit.** Prevention: private files sit in a nested repo, with the ignore list as a backstop, the leak guard in the hook and in CI, and a review of the cutover commit's file list.
4. **Two people writing to `main`.** Agents fast-forward master locally while pull requests merge on GitHub.
   - Prevention: only the orchestrator merges.
   - It checks out each pull request locally, runs agent-level checks, merges with a merge commit and pushes. GitHub marks the pull request merged.
   - Nobody uses the GitHub merge button, and local commits are never rebased.
5. **Commit hashes from before the switch stop resolving.** These include 8800's `f8b41875`, perf baselines keyed to maps commits, and "since the last publish" in the release review.
   - Prevention: switch right after a publish, and record the maps hash ↔ new repo hash mapping in the cutover commit message.
6. **Fixtures moving out from under shonei-server's test.** Its fixtures glob (`trainworld_savecheck_test.go:622`) may pass with zero files found. Check that it fails on zero matches.
7. **Sounds missing from 8800 and from publishes** once `app/public/sounds` becomes private. A build step copies them from `private\`. Smoke should check for the files.

## Already exposed, before any move (for Anita)

If maps is public, as the three notes say, these are visible on GitHub today. I'm going by T-2913's inventory and `export.py`'s exclusions:

- her `TODO.md`
- agents' notes that quote players
- `checks/fixtures`, which holds a player's two Tokyo saves
- `app/public/sounds`, whose Pixabay licence forbids handing the files out on their own
- `docs/aws.md`, which names the friend's (now retired) cloud account

Moving the game doesn't make any of this worse, but it's worth deciding about on its own.

**For you** (for Anita, from the planning agent)

Questions
- Is the maps repo really public? Three agent notes say so. If yes, her TODO, a player's saves and the Pixabay sounds are public now. Remove them from maps (new commits only, history untouched), or leave them?
- Layout: keep the game at `maps\trainworld` as its own repo, with private files in a nested private repo, or move it to its own folder outside maps? I'd keep it in place; moving it out costs about 10-15 more hours and many permission prompts.
- TASKS.md and DECISIONS.md: public, so contributors see what's being worked on (they quote her and name players), or private, with a short public roadmap made from the board instead? I'd keep them private and publish the roadmap.
- History: continue the public repo's existing 20-commit history and leave the older history in maps, or rewrite the history? I'd continue it; no force-push, and open pull requests stay valid.
- Branch name: rename the public repo's `main` to `master` (one click on GitHub, open pull requests follow), or change the tooling to use `main`? I'd rename.
- Timing: switch right after the v0.5 publish, once the 8800 hold is lifted? I'd do that, with the no-visible-change path helper landed before.
- A private GitHub repo `trainsworld-private` for notes and tasks as a backup: OK to create?

VERDICT: PASS — moving to its own repo is doable at medium risk with the same-folder layout; plan only, no code changed or reviewed.
