# Orchestrator handoff, trainworld

Orchestrator: session 2495cf4f-80a0-45f9-945d-bc694d13eb9f, name trainworld orchestrator 13, account 1, since 2026-12-13 13:04
Updated: 2026-12-13 14:40 (real clock)

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words, verbatim, to pass on at handover: artifacts/trainworld/scratch/orchestrator/her-words-orch9.md, her-words-orch10.md, her-words-orch19-for-orch0.md (and the files it names); her words to orch 13 are in asks-log.jsonl answers -86/-88/-89/-92 and DECISIONS 12-13 (stop clicks show final order in most cases; edit timing on boblovespi's save). She is outside until about 16:00-17:00; wants judgement calls, simple code, several tasks in parallel, a full recap when back.
**Her track principle (DECISIONS Track 12-13):** each track behaves as if stored as a single track from its real start to its real end; "branch" only for one track becoming two; v0.4 turning only from converting a legacy save; refusals basically 0.
**0.5.0.1 on the beta since 12-13 00:38.** 8800 = f79cf2cb5 (09:58), about 50 behind master. Her 12:00: "no need to rebuild 8800 now"; next rebuild ~16:00 or her word. T-6121 L1 on master has a live bug L2 fixes (a neighbour's refresh can drop a branch's push): L2 must land before any publish.
**Landed by orch 13:** T-6416 fa3305c86 (c615), T-6348+T-6393 56e12e60e (c616), T-6269 L2 3cbd0f29d (left open: NYC's 2.3 s slot step), T-6424 c1cc7fb99 (c617), T-6422 7c8aa718a (c618). NYC figure diffs T-6416 and T-6348: identical (12,947,054, hash c4a3889e). T-6422 owes one 8800 look at her kink shape after the next rebuild.

**Running (Astra unless noted):**
- t6121b T-6121 L2: design 3 built (notes/T-6121-design3.md), reviews passed; resumed 14:35 to fix two 1.5 mm branch gaps (claude-reviews/t6121b-gaps.md: one laid_at read in route.rs). Then full suite, land. String for the Neon text pass at landing: "Track can't branch where a station is curving tracks apart." -> "Track can't join both tracks where a station is curving them apart." Then T-6414 L1.
- t6390 T-6390: Code written, review's PLAN CHANGE settled as mid-build call 2 (far_turn_run walks on past unbuilt track to a track end); resumed 14:35 for a test, full suite, report. Moves routes: NYC figure diff after landing. Then T-6410, T-6336.
- t6238 T-6238 L4: built; resumed to sort its 8 I5 join errors on boblovespi's save into master's (T-6405's) and its own, then screenshot. Visual change: Opus visual review of its screenshots before landing.
- t6421 T-6421 (started 14:28): junction marks only where tracks cross or branch; plan check fixes are calls at its plan top.
- t6417 T-6417 (started 14:30): ghost start from the worker's drawn rails at a spread end (cause in notes/T-6417-plan.md). She tests on 8800.
- bench6399b (Sonnet builder): edit_bench stop rows on boblovespi's save, to answer her "is under 2 s pretty guaranteeable?".
- t6425 is world data's (done, unread; passed to them 14:40).

**Next to start:** T-6336 after T-6390 (both touch cycle.rs/propose.rs). T-6410 after T-6390. T-6405 after T-6238 (same app map files). T-6305 (one-box call at its plan top; her -88). T-6414 L1 after T-6121 L2. T-6423 [P3].
**Waiting on her:** acks -1/-6/-7/-13/-54/-57/-60, -21, -30; T-6313 L1's R80 wording (-15). T-6310 waits on her board read of the changelog.
**Owed:** Osaka real network train-count edit in the browser (T-6336 diag 3). T-6345 browser benches. T-6401 follow-up (schedule-tip and TrainType copies of the car buy rule). T-6348 follow-up "Offers and the way-back check read where trains stop" (P3, not yet filed). Older NYC figure diffs: T-6398, T-6317, T-6283 L3, T-6276, T-6278, T-6267, T-6266. edit_bench NYC runs owed by T-6404 and T-6412 now run on boblovespi's save.
**File after the tooling freeze (12-14):** edit_bench's default save to boblovespi (her 12-13); a worker probing its own app edit runs launch-time code (checks/dev-nowatch.mjs; T-6413-diag.md); refuse a commit while landing.lock is held; `restore_game.py list <account>`; edit_bench drawTrack press on NYC (actions.mjs:85); the launch retry counter; smoke.mjs:143 prefetch; deploy.py --verify entry-script parse; T-6260's perf_bench `--query`; T-6302, T-6303, T-6312, T-6297, T-6259; saves review leftovers (gemini/b0501-saves-review.md).
**Release leftovers:** open-source sync for 0.4.x; master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900, the stale tree).
**Standbys:** only B (local_e0fb22b8) left; start a new A on the next turn she begins (`next_orchestrator.py trainworld --standby`).
**Lessons (orch 13):** a land-together round stops at the first close-check refusal before anything lands; settle it (a mid-build call on master's plan) and rerun. A worker's test failures after review: one Opus claude_audit --tree classification each time (failures.md), then resume with the verdict: saved a diagnosis round three times today. The watch's "quiet" line fires for trees being landed: ignore those.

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
