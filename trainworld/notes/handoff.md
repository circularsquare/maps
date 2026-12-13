# Orchestrator handoff, trainworld

Orchestrator: session 59820956-4a71-4165-9c68-6e3150c29cb1, name trainworld orchestrator 4, account 1, since 2026-12-13 04:16
Updated: 2026-12-13 04:16

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** She went to bed ~01:00 12-13: overnight, no publish or server deploy. **Owed to her in the morning (her ask):** the lost-saves result. Done 01:00: aqsed3 (live 0.4.7.4, Android) had its day-106 game and its day-94 version deleted 12-12 10:11 UTC, probably by the player; restorable as a new card until 12-19 10:11 UTC (ask a-2026-12-13-3; `restore_game.py undelete ubedbcf6cc257fe91 6xuifnhgtbmj`, dry run first). shion0605 (live, Chrome) reported while signed out, signed in after; no deleted games on the server; likely fine once signed in; reply is hers (ask a-2026-12-13-4). Not one bug: one other loss report in 140 threads over 7 days (12-07, no account). Tell her both asks in the morning. File (after the tooling freeze 12-14): `restore_game.py list <account>`, a read-only admin GET listing an account's live games (ids, revs, day, counts). Her words this session: artifacts/trainworld/scratch/orchestrator/her-words-orch19-for-orch0.md (pass on at handover with the two files it names).

**0.5.0.1 PUBLISHED to the beta channel 12-13 ~00:38.** Build 11098d8e5 on freeze 20261212-230124 (kept for world data's T-6385; world data clears it), R2 prefix 2026-12-13, website 4ad1627; `--verify --page` all pass except "entry script" (a check fault, same on the first beta; the page's ./assets/index-D7gUSvD7.js loads as JavaScript). perf_bench v0.5.0.1 marked published. T-6336 shipped reverted. Publish timings: notes/release-timings.md (her 12-13: estimates ran short). Releases from now: short-lived release branch in its own worktree (her 12-13, DECISIONS Tooling and process, orchestrator-ref release prep); the publish skill still needs that step and the timings pointer (skill edits go through the settings changer).

Landed 12-13: orch 0: T-6272, T-6388, T-6367, T-6345 (left: browser benches), T-6323, T-6389, T-6284, T-6351, T-6361, T-6313 L1 (left: R80 wording a-2026-12-13-15), T-6283 L2. Orch 4: T-6314 (b2cd5d5e7, c595), T-6283 L3 (610ed9d99, c596, DECISIONS entry), T-6392 (dfd7cba60). Last push 03:44 (over 30 commits since; push once 50).
**Order (her 12-13: line routing first, several at once; at most two route-moving tasks):** T-6333 (running) -> T-6348 L1 (plan + check committed; shares net/cycle.rs Pass::new/search with t6333 and t6336b, so after t6333 lands) -> T-6393 -> T-6390 (P3). Core model first among track tasks (T-6395, T-6396 running).

**Running (06:05, orch 4):**
- t6333 T-6333 (Astra): Korea load 223 -> 162 s, all 8 target lines run, Belgrade clicks ~40% faster; stop rule 1 fired (25 of 151 Korea lines' costs changed). Diag notes/T-6333-diag.md: 15 are rounding on re-cut track, 4 were capped on master, 77/83 the only possible fault. Mid-build call at the top of notes/T-6333-plan.md: same-network probe of both estimates replaces stop rule 1. Resumed 05:55. Then Opus close-ish review is done (t6333-review.md); land. If line 105's propose_cycle shows a crossover saving >20 s: file "a line coming off legacy ends gets D1's candidate search at load".
- t6395 T-6395 (Astra): done, visual PASS (t6395-visual.md), Neon text PASS (gemini/t6395-text.md). Resumed 06:00 only to put back master's R59/E29 rule sentences (her OK pending, a-2026-12-13-31). Then land (--change fix; changelog item is in the tree; new string 'Too close to a station for its tracks to come back together.' to list for her).
- t6399 T-6399 (Astra, 06:00): stop click prices only candidate orders that can win (plan + check). Done needs an NYC edit_bench of a b922922ef build (orchestrator builds both dists: `perf_bench.mjs build b922922ef`, then the tree) by a Sonnet builder, stop-edits only (`--only stop,burst --steps`; the full run's drawTrack press is blocked), no redirect, read via `edit_bench.mjs --show`.
- t6396 T-6396 (Astra, 06:00): a branch leaves from the track it branches off (route_end_targets); R6 wording waits on her (a-2026-12-13-29), worker leaves the row. T-6397 is {after:T-6396}.
- t6398 T-6398: built and measured, NOT landing: it reverses her 12-06 T-5505 call (DECISIONS:495, exact one-at-a-time lowering). Ask a-2026-12-13-32 with the numbers (Osaka first map 123 -> 35 s, CPU -30%, Tokyo level, Osaka rail trips +2.5%). If she says yes: add DECISIONS entry replacing :495, changelog 'Games with many over-full lines load faster.' (area: closest), land, then T-6336 on top (rebase, re-measure Osaka browser load). If no: T-6336 needs another way to load fast.
- t6336b T-6336: held behind T-6398 (quiet on purpose; don't release, it would clear its marks).
- t6326 (world data's).
- Parked: T-6285 {waits:Anita} (plan's shape doesn't reproduce on master; ask a-2026-12-13-30 for the player's save; test kept artifacts/trainworld/shelved/t6285-test.patch). T-6391 shelved {after:T-6390} (patch artifacts/trainworld/shelved/t6391.patch). T-6304's split: T-6394 (waits on ask -19), T-6395, T-6396, T-6397.
- Owed: NYC figure diff for T-6283 L3, T-6276, T-6278, T-6267, T-6266 (scratch/fdtrack/run5.sh). T-6345 browser benches. T-6305 waits on her design pass (ack a-2026-12-13-7).
- Tell her in the morning: lost-saves result (asks -3, -4); T-6398 reverses her 12-06 call (my slip: decided a-17 overnight without grepping DECISIONS; fix: grep DECISIONS for the subject before settling any ask); T-6283 L3 click timing vs b922922ef (+35% removal, add level); retry-limit notice on T-6283 (landed stages and a bench builder count as runs; tooling fix after 12-14); commits during two landings (orch 0 and orch 4).
**File (owed):** saves review leftovers (artifacts/trainworld/gemini/b0501-saves-review.md: a beta loop that can stop when no crossover fits; retryLegacy marks the game edited from 0.5.0.2 on); after the tooling freeze (12-14): edit_bench.mjs's drawTrack press on NYC is blocked by an svg.rtl-chevron Track marker (actions.mjs:85, 12-13 bench6283c); the launch retry counter counts landed stages and measuring builders as runs (T-6283, 12-13); smoke.mjs:143 start-menu check counts T-4725's intended prefetch; deploy.py --verify's entry-script parse fails on the beta page.
**Owed:** NYC figure diff for T-6276, T-6278, T-6267, T-6266 (scratch/fdtrack/run5.sh).
**After the tooling freeze (12-14):** T-6302, T-6303, T-6312, T-6297, T-6259; agent_cargo's rerun-note check.
**Release leftovers:** open-source sync for 0.4.x (check export.py won't export master's beta code first); master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900).
**Standbys:** A taken by orch 4 at 04:16; B local_6030e730 left: start a replacement on the first turn she begins (`next_orchestrator.py trainworld --standby`).
**Unread reports:** ~30 old reports from 12-12 (18 Ask Anita lines, mostly settled by later plans and landings) still unread; sort and file or mark read when quiet.


## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
- 12-13 00:30: keep freeze 20261212-230124 (0.5.0.1's) marked kept after the publish; world data clears it once T-6385 L1 lands (skip the publish skill's keep --off this time).
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- T-5960's two pinned Rust tests need your OK when its values land (world data, later, with one world market pass after Europe's re-solve). T-6327 landed 12-12 (c4354dc84).
- 12-11 09:20 world data orch 17: for a publish (her 09:15: "publish is in view i think. maybe this evening"), use
  freeze **20261211-090028** (after Russia's census; freeze.py says publishable). Her call on Bangladesh: "im fine
  shipping with a 130k hole here" (Feni Sadar is in no zone until Bangladesh's rebuild ships, about a day). Thailand,
  Vietnam and Bangladesh rebuild all day; freezes taken while they run carry their rows, so prefer this one.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours. Fix (Opus review artifacts/trainworld/t5885/opus-review.md,
  finding 1): replace Vite's `/noritetsu` proxy to 8800 in app/vite.config.ts with a configureServer middleware serving
  `<maps>/noritetsu/dist` (HEAD/GET/206 like serve.py). Neon's Playwright-route handler is a start: artifacts/trainworld/t5885/diff.patch,
  with findings 2-7. Not urgent (8800 restarts outside any session since T-6084). World data's t5885 tree is already gone.

## Only a person knows
- Release prep (12-13, 0.5.0.1): the freeze kept at the start of prep went stale when world data shipped Ecuador and synced master's game json to a newer freeze; snap8800 and freeze.py build then refuse the release commit. Re-run `freeze.py list` right before the final build and keep the freeze that matches the release commit's game json (snap8800 names the mismatch). Superseded by her 12-13 call (DECISIONS Tooling and process): next release cuts a short-lived release branch at the tested commit; world data asked to confirm its sync leaves it alone. Publish skill and orchestrator-ref "release prep" still need the step written in (skill edits go through the settings changer).
- An Astra worker can't `git add` during a rebase conflict in its tree (sandbox can't write `.git/worktrees/<t>/index.lock`): check the file has no conflict markers, `git -C .tw-trees/<t> add <file>`, `agent-tree.mjs continue <t>`, resume it (12-12, t6335).
- NYC figure diff scripts (scratch/fd6124/run.sh, fdtrack/run5.sh): add `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/` before each tree remove line, or `agent-tree.mjs remove` refuses the dirty tree and it is left behind (orchestrator 8, 12-11).
- keep_hunks.py on TASKS.md after tasks.py moved a task block (launch, finish) can commit a duplicate or a dropped task (12-11, T-6164 twice): after staging, count the ids in `git show HEAD:trainworld/TASKS.md`.
- `git commit -- <paths>` commits the paths' whole working copy, not the staged hunks: after keep_hunks, commit with no paths (12-12).
- tasks.py add: title at most 10 words, Context at most 60; a line whose open tasks are all done needs another line (`--section` matches two headings); ids: check TASKS.md and ARCHIVE.md for the next free one, world data files in the same range.
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop keeps the conversation id since T-5867 (12-08), so `resume` after a stop should continue it; not yet proven live (T-6194's landing check proves it). Until then, a spinning worker may still get a new run on the same tree with the diagnosis in its brief.
- agent_cargo.py's rerun-note check needs a NEW `## Before rerun N` section each time and parses its cause table only with leading pipes (`| cause | count | what to do |`); an Astra worker lost two resumes to it on 12-12 (T-6283). Say so in the resume note when a run had >10 failures.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
