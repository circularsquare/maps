# Orchestrator handoff, trainworld

Orchestrator: session 0a8ee166-35f8-4a8c-863c-71ae06bf052b, name trainworld orchestrator 9, account 1, since 2026-12-13 09:05
Updated: 2026-12-13 10:25

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** She is up and playtesting 8800. Her words to orch 9 verbatim: artifacts/trainworld/scratch/orchestrator/her-words-orch9.md (pass on at handover with her-words-orch19-for-orch0.md and the files it names). Her answers in orch 6's tab: asks-log.jsonl. Plain explanations she has had: notes/her-answers-2026-12-13.md (incl. Round 2).
**Her new track principle (DECISIONS Track, top 12-13 entry):** new track behaves as if each track were stored separately as a single track; straight from its real start to its real end; a group closes up only to the spacing its own tracks need, never toward the centre of the piece it came off (her quad 4/10/4 m example). Check every track plan against it. Use "branch" only for one track becoming two (never turnout/switch); explain plainly, one word per thing.
**0.5.0.1 on the beta since 12-13 00:38.** 8800 = f79cf2cb5 (rebuilt 09:58 with her yes); master e3f38e815 has T-6317 and T-6403 on top. Next 8800 rebuild: her word or 6 h.
**Landed 12-13 by orch 9:** T-6269 L1 2c79451c8 (left: L2 after T-6403, final v0472 comparison), T-6398 c4df0ec98 (c605), T-6401 (c606), T-6317 abdc7f25d (c607, quad 1.8x double; station spread priced by moved tracks, one track of a double 0.6 not 0.5), T-6403 (L2 of T-6238, nothing on screen).
**Owed NYC figure diffs:** T-6398, T-6317 (should be identical), T-6283 L3, T-6276, T-6278, T-6267, T-6266 (pattern scratch/fdtrack/run6394.sh). Route-moving: T-6400 and T-6348 at their landings.

**Running (10:25):**
- t6348 T-6348+T-6393 (Astra): design4 built, review fixes done; full suite 12 failures (T-5348 dwell, T-6013 collector, save probe 74 disagreements). Opus diagnosis running -> notes/T-6348-diag4.md; then resume with it (settle any PLAN CHANGE first). Ask -53 settled by orch 9: old stored routes use the first valid pass, re-route where its reversal is illegal (one Melbourne case). Unreachable set stop: line shows broken (top of T-6348-plan.md, L3).
- t6400 T-6400 (Astra): crossover assertion now vs a fresh edit (notes/T-6400-diag.md, mid-build calls at top of T-6400-plan.md); full suite running. Moves routes. Ack -40 yes.
- t6405 T-6405 (Astra, ~10:05): NYC joins; step 1 a 10-min master run; visible: lines on doubles wider than 4 m drawn per track (tell her at landing).
- t6326 (world data's).
- Helpers (Agent tool, Opus): plan6410 -> notes/T-6410-plan.md, T-6412-plan.md, and the four L3 gaps fixed in T-6238-plan.md (then Neon checks; T-6404 launches after). plan6414 -> notes/T-6414-plan.md, T-6121-plan.md (both P1, station spread code; say order). Junction-marker helper -> one P1 task for false flat-crossing/junction markers (her quad-to-quad singles AND her shape-19 picture: tracks don't cross, X shown anyway), one P2 task for the ghost-start flicker at a spread loose end, her save C:\Users\anita\Downloads\trainsworld-niigata-day-5.save near "nakanoyama 2-chome" into docs/test-scenes.md "Her saves". T-6414's Context may wrongly say the tracks cross: fix.
**Ready / waiting:** T-6336 re-land (plan2 checked; patch artifacts/trainworld/shelved/t6336b.patch; needs a browser load of every pack it mends): after T-6400 lands (shares mend.rs; at most two route-moving tasks). T-6414 and T-6121 after their plans and checks. T-6412 [P2], T-6410 [P1] after theirs. T-6413 [P2] tutorial 1% step in a sandbox (needs a plan). T-6411 waits on her (-21).
**Waiting on her:** -1/-6/-7/-13 acks (T-6305's build waits on -7), -21 (bus over planned busway), -30 (ask a player for their save). Answered today: see asks-log.
**Owed:** T-6345 browser benches (NYC/Tokyo halves can run; v0.4.7.2 half needs the edit_bench isRefused fallback after the freeze, r-0031d3c3). T-6401 review follow-up: schedule-tip and TrainType copies of the car buy rule (file). T-6348 design4 follow-up "Offers and the way-back check read where trains stop", P3, track-simplify (file once it lands).
**File after the tooling freeze (12-14):** refuse a commit while landing.lock is held (three orchestrators did it, orch 9 at 979af0697); `restore_game.py list <account>`; edit_bench drawTrack press on NYC (actions.mjs:85); the launch retry counter; smoke.mjs:143 prefetch; deploy.py --verify entry-script parse; T-6260's perf_bench `--query`; T-6302, T-6303, T-6312, T-6297, T-6259; saves review leftovers (gemini/b0501-saves-review.md).
**Release leftovers:** open-source sync for 0.4.x; master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900, the stale tree).
**Standbys:** orch 10 is standby A from 10:25; B remains; start a new A on her next turn (`next_orchestrator.py trainworld --standby`). **Unread reports:** ~30 old ones from 12-12, sort when quiet.
**Lessons (orch 9):** a worker resumed on an existing tree may carry on its old approach: say in the resume note which design to build and what is over. Mid-build call times written this session ran ~2 h ahead of the clock; run `date` first.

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
