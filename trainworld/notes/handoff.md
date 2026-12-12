# Orchestrator handoff, trainworld

Orchestrator: session 13bd4cb0-30e9-44c1-982b-3f269bffc941, name trainworld orchestrator 13, account 1, since 2026-12-12 13:46
Updated: 2026-12-12 13:46

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Her direction (12-12, DECISIONS.md Track):** beta 0.5.0.1 when more automatic crossover cases work (T-6299, T-6332, T-6323), tonight if ready (her yes to publish). Beta exit conditions (docs/orchestrator.md Scope): no line newly stopped on held community saves; >99% of real world network starts' lines running (T-6330); speed within 20% of 0.4.7; every track tool by tap. Her plan doc: notes/plan-0.5.0.1.md, keep it current. She is out, reachable by remote control: decide what's reversible, don't stall on her.

**In the builders (Astra, trees on the board; each resumed with exact steps, reports reach the inbox):**
- t6299 T-6299 legacy turnbacks: review FAIL settled (3 calls at the top of notes/T-6299-plan.md); fixing two save-size tests (+6 bytes LLT1), then full suite. Then YOU run its Korea test on the tree under bench_hold: `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "venv\Scripts\python.exe trainworld/tools/agent_cargo.py --tree t6299 test --save C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save t6299_old_save_end_without_room_runs -- --ignored --nocapture"` (it failed once: two legacy ends, now fixed). Then the Korea load-time test (t6179_day324_loads_in_time, same form), the held community saves before/after, land, NYC figure diff. Then T-6332 and T-6323 can start.
- t6315 T-6315 end stations (E14, E31, E32): review settled (2 calls at plan top: E32 only while automatic crossovers are on). Fixing 3 old tests (2 move to real obstacles; the bay preview's NoRoomToSpread must be shown to be E14, else fixed in code), then full suite, WASM, game run + screenshot -> Opus visual review -> land. Her on E32: "build with it for now and discuss later with me": revisit with her after landing.
- t6295 T-6295 phone direction box: code PASS, visual FAIL (box covers the add-track +, sits on the bar's edge): resumed to place it 6 px clear and retake screenshots; then land (Neon kept its 4 strings; ack a-90 open).
- t6331 T-6331 finger drag: Opus PASS; resumed only to add the review's after-drag tap guard and report Fate done; then `agent-tree.mjs finish t6331 ... --task T-6331 --change feature` (first finish was refused on its Fate line).
- t6320 T-6320 edit_bench burst mode: tool faults fixed (short line by name, quiet wait, stops off screen). Its Sonnet bench builder runs INSIDE orchestrator 11's session (agent a22e2c6): rerunning step 1, then steps 2, 4, 5 (~2 h: NYC, Tokyo, Belgrade, dist t6320-master vs v0472). Orchestrator 11 forwards its report to you. Long-line bursts so far: line path ~1.2 s median at 0.4 s gaps (players report 10-20 s). Then land T-6320, relaunch t6321 (released, Code written r-4cb0ad0b) for its bench rows.

**Stopped, redesign running:** T-6283 (tree t6283 kept). Her 12-12: "the order in which we click sotps should actually in general not matter. in nonexact mode. it should just take the best path" (DECISIONS Track). An Opus design round inside orchestrator 11's session writes notes/T-6283-design.md (orchestrator 11 forwards it). Next: explain the design to her step by step (her standing call), then plan check, then Astra on the same tree (keep its reproducing fixture, Sort stops and stand-in fixes; drop the append-only click mode and my three mid-build calls at the plan top). R75 (approved) may need revisiting under the new model: ask her with plain wording if so.

**Ready, next slots:** T-6332 (plan + check committed; old lines get a return run at load, old one-way rings load One way, ~75 min Astra in tree t6332: rebase, drop the probe hooks) right after T-6299 lands. T-6323 (crossover room past a merge; plan + check) after T-6299. T-6330 probe (41 real world network starts on master vs v0.4.7; Up next, --trivial). T-6314 (Palmeiras-Barra Funda): Connor's save artifacts/trainworld/feedback/discord/bug-reports/1581360765879713963-1-trainsworld-sao-paulo-day-925.save; copy to the worker's fetched folder.
**Then:** T-6334 rules pass: apply notes/T-6334-proposal.md (no meaning changes) after T-6283/T-6299/T-6315/T-6332 land their rows; check its Unsure list against code; checks/track-rules.mjs. T-6300 (alert + after-show retry) after T-6299; T-6333 (bigger search in that retry) after T-6300. Korea group D (lines 87, 141: saved running, path breaks in a load step, notes/korea-lines-2026-12-12.md): no task yet. T-6324 has a load-time lead (capped existing-track searches).

**Owed by the orchestrator:** one NYC figure diff covering T-6276, T-6278, T-6267, T-6266 (pattern artifacts/trainworld/scratch/fdtrack/run5.sh). T-6310: v0.5 beta changelog entry after her board read (notes/T-6310.md; changelog/next.json uncommitted with that pass). 8800 = 02bfc4648, far behind master: rebuild when something she should test lands (T-6299 + T-6283 are the ones).

**After the tooling freeze (12-14):** T-6302, T-6303, T-6312, T-6297, T-6259; agent_cargo's rerun-note check (see "Only a person knows").

**Release leftovers:** open-source sync for 0.4.x (check export.py won't export master's beta code first); master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900).

**Standbys:** B local_6030e730, A local_d110b4b9 (started 12-12 by orchestrator 11). One will be used for orchestrator 12: start its replacement on the next turn she begins.

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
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
