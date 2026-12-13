# Orchestrator handoff, trainworld

Orchestrator: session 6ecd50c1-b60c-43d8-b60a-14518f8cf132, name trainworld orchestrator 0, account 1, since 2026-12-13 00:39
Updated: 2026-12-13 02:28

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** She went to bed ~01:00 12-13: overnight, no publish or server deploy. **Owed to her in the morning (her ask):** the lost-saves result. Done 01:00: aqsed3 (live 0.4.7.4, Android) had its day-106 game and its day-94 version deleted 12-12 10:11 UTC, probably by the player; restorable as a new card until 12-19 10:11 UTC (ask a-2026-12-13-3; `restore_game.py undelete ubedbcf6cc257fe91 6xuifnhgtbmj`, dry run first). shion0605 (live, Chrome) reported while signed out, signed in after; no deleted games on the server; likely fine once signed in; reply is hers (ask a-2026-12-13-4). Not one bug: one other loss report in 140 threads over 7 days (12-07, no account). Tell her both asks in the morning. File (after the tooling freeze 12-14): `restore_game.py list <account>`, a read-only admin GET listing an account's live games (ids, revs, day, counts). Her words this session: artifacts/trainworld/scratch/orchestrator/her-words-orch19-for-orch0.md (pass on at handover with the two files it names).

**0.5.0.1 PUBLISHED to the beta channel 12-13 ~00:38.** Build 11098d8e5 on freeze 20261212-230124 (kept for world data's T-6385; world data clears it), R2 prefix 2026-12-13, website 4ad1627; `--verify --page` all pass except "entry script" (a check fault, same on the first beta; the page's ./assets/index-D7gUSvD7.js loads as JavaScript). perf_bench v0.5.0.1 marked published. T-6336 shipped reverted. Publish timings: notes/release-timings.md (her 12-13: estimates ran short). Releases from now: short-lived release branch in its own worktree (her 12-13, DECISIONS Tooling and process, orchestrator-ref release prep); the publish skill still needs that step and the timings pointer (skill edits go through the settings changer).

Landed 12-13: T-6272 (left open: an Astra worker's own Korea load with --save --secs), T-6388, T-6367, T-6345 (left open: browser benches), T-6323, T-6389 (changelog c592 added by hand), T-6284, T-6351. Not landed by players yet: nothing published since 0.5.0.1.
**Order (her 12-13: line routing first, several tasks at once):** T-6283 L2 (running) -> L3 (publish together; plan3) -> T-6336 plan 2 (check2 passes; Step 0 reproduces natively first; overlaps t6313's turns.rs functions? check --files) -> T-6348 L1 -> T-6333. Structural with localized allowed when no shared production files, at most two moving routes (her 12-07, 12-12).

**Running:**
- t6283b T-6283 L2 (Astra, 02:27): drag and Sort stops removed on normal lines (brief scratch/orchestrator/brief-t6283b.md). Sim: Opus review at Code written.
- t6313 T-6313 L1 (Astra, resumed 02:20): turnbacks past junctions onto the line's own leg. Master's fixture turns via a crossover 2.2 km away (the bug); building. Declared without mend_tests.rs (t6361 holds it; different test fns). Opus review at Code written. Ack a-2026-12-13-6; L2/L3 are T-6390, T-6391.
- t6361 T-6361 (Astra, resumed 02:15): fast test dropped after 2 fixture tries (diag notes/T-6361-diag.md: fixture shape, not the fix); Korea test only. Opus review PASS (claude-reviews/t6361-review.md). Land with --task once its report says done.
- t6326 (world data's; it lands it).
- Owed: T-6345 browser benches (Belgrade/NYC/Tokyo edit_bench, a Sonnet builder with bench_hold; task left open). T-6305 waits on her (ack a-2026-12-13-7; its check's three gaps go to a planner before building). T-6321 was closed 12-12; ignore its 12-13 plan revision.
- Tell her in the morning: T-6351's design (a long blueprint's cost shows at once as "~$1.24B", exact once roads and terrain load; strings quote.estimate "~{money}", quote.estimateTip "Estimate until roads and terrain finish loading"); T-6389 R82 + D5 rule wording waits on her (a-2026-12-13-2).

**File (owed):** saves review leftovers (artifacts/trainworld/gemini/b0501-saves-review.md: a beta loop that can stop when no crossover fits; retryLegacy marks the game edited from 0.5.0.2 on); after the tooling freeze (12-14): smoke.mjs:143 start-menu check counts T-4725's intended prefetch; deploy.py --verify's entry-script parse fails on the beta page.
**Owed:** NYC figure diff for T-6276, T-6278, T-6267, T-6266 (scratch/fdtrack/run5.sh).
**After the tooling freeze (12-14):** T-6302, T-6303, T-6312, T-6297, T-6259; agent_cargo's rerun-note check.
**Release leftovers:** open-source sync for 0.4.x (check export.py won't export master's beta code first); master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900).
**Standbys:** B local_6030e730 and a new one local_de627924 (started 00:45).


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
