# Orchestrator handoff, trainworld

Orchestrator: session 0a8ee166-35f8-4a8c-863c-71ae06bf052b, name trainworld orchestrator 9, account 1, since 2026-12-13 09:05
Updated: 2026-12-13 09:54

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** She is up (gm ~09:40); answering in this tab and earlier in orch 6's. Her answers 12-13 are verbatim in notes/asks-log.jsonl (answers on -2 to -49); plain explanations given to her: notes/her-answers-2026-12-13.md; morning catch-up file artifacts/trainworld/review/catchup-2026-12-13.md (now partly stale).
**0.5.0.1 on the beta channel since 12-13 00:38** (build 11098d8e5, freeze 20261212-230124 kept for world data's T-6385). Next release: short-lived release branch in its own worktree (DECISIONS Tooling and process; the publish skill still needs that step, via the settings changer).
**Landed 12-13 by orch 9:** T-6269 L1 2c79451c8 (left: L2 after T-6403, final v0472 comparison), T-6398 c4df0ec98 (her yes on -32; DECISIONS :497 replaced; changelog c605; owes the NYC figure diff, pattern scratch/fdtrack/run6394.sh). T-6401 landing at 09:50 (bvt74cln1).
**8800:** she said yes 09:45 ("we can rebuild 8800 sure"): rebuild to master once T-6401 has landed (`snap8800.py <hash> --log <scratch>\snapbuild.log`), then tell her: master has T-6394's closing-up (going, task pending -50) and T-6396/T-6397's branch fix, so she can judge -50/-51 on screen.
**Order:** line routing (T-6348) first; core track model first; at most two route-moving tasks (T-6348, T-6400 now).

**Running (09:54):**
- t6348 T-6348+T-6393 (Astra): design4 built, compiles; Opus "Code written" review running -> claude-reviews/t6348-review.md; then resume with findings (settle PLAN CHANGE lines first), collector + save probe + full suite. Her answer on unreachable set stops (line shows broken) is at the top of T-6348-plan.md (design4 L3). Live bug fixed by it: one-way stop first passed the wrong way.
- t6317 T-6317 (Astra): rebuilding the spread price per notes/T-6317-design-spread.md pick (c) (longest moved track 0.6, others 0.4); then full suite, land. At landing: DECISIONS T-6317/T-4775/T-4520 entries already edited in the main tree (uncommitted, mine); also DECISIONS' 2026-11-30 spread lie per that note's PLAN CHANGE lines; tell her moving one track of a double at a station costs 0.6 (was 0.5).
- t6400 T-6400 (Astra): review FAIL settled (not a save bug; Auto-build off -> existing-track write only); crossover assertion now compares with a fresh edit (diag notes/T-6400-diag.md); mid-build calls at top of T-6400-plan.md; resumed for full suite. Moves routes: NYC figure diff at landing. Ack -40 yes.
- t6403 T-6403 (Astra): L2 done, all five suites pass; Opus review running -> claude-reviews/t6403-review.md; then land (rebases over T-6269's lineBands.ts hunks). Next T-6404 (L3): fix the four L3 gaps in notes/T-6238-check2.md in the plan first (Opus planner), then launch. L4 carries: walk-step middle on one S, the 70 m cap into the walk.
- t6326 (world data's).
**Ready to launch:** T-6405 (brief artifacts/trainworld/scratch/orchestrator/t6405-brief.md; waits for T-6317 to land: params.rs). T-6336 re-land (plan notes/T-6336-plan2.md, check2 PASS; patch artifacts/trainworld/shelved/t6336b.patch; T-6398 now in, which fixed its Osaka stall cause; needs a browser load of every pack it mends). T-6410 [P1] lengthening finds somewhere to turn back (revisits T-6340; needs a plan). T-6412 [P2] edit lowers train counts (needs a plan).
**Waiting on her:** -50 (keep the normal curve past a station; draft task in her-answers section 4), -51 (branch sideways move after seeing master), -52 (T-6121 at P1 for branches on a station's curve), -15 (rewritten rule line, her-answers section 3), -21 (bus over planned busway; T-6411 waits on it), -1/-6/-7/-13 acks, -30 (ask a player for their save).
**Owed:** NYC figure diffs for T-6398, T-6283 L3, T-6276, T-6278, T-6267, T-6266. T-6345 browser benches (NYC and Tokyo halves can run now; v0.4.7.2 half needs the edit_bench isRefused fallback after the freeze, r-0031d3c3). T-6401 review's follow-up: the schedule-tip and TrainType copies of the car buy rule (file a task). Follow-up from T-6348 design4: "Offers and the way-back check read where trains stop", P3, track-simplify.
**File after the tooling freeze (12-14):** refuse a commit while landing.lock is held (three orchestrators did it, orch 9 at 979af0697); `restore_game.py list <account>`; edit_bench drawTrack press blocked on NYC (actions.mjs:85); the launch retry counter counts landed stages and measuring builders; smoke.mjs:143 prefetch; deploy.py --verify's entry-script parse; T-6260's perf_bench `--query` (bench6260-brief.md); T-6302, T-6303, T-6312, T-6297, T-6259; saves review leftovers (gemini/b0501-saves-review.md).
**Release leftovers:** open-source sync for 0.4.x; master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900, the stale tree).
**Standbys:** A and B (started 09:00 12-13). **Unread reports:** ~30 old ones from 12-12, sort when quiet.
**Uncommitted, mine:** DECISIONS.md (T-6317 entries), notes/T-6238-plan.md (12:30-labelled call, written ~09:50), notes/T-6400-plan.md, TASKS.md Context lines for T-6403/T-6404: commit after T-6401 lands (no commits during a landing). Times I wrote in mid-build calls this session run ~2 h ahead of the clock.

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
