# Orchestrator handoff, trainworld

Orchestrator: session c28d281a-7c16-49ed-920b-f7e7c1392f7b, name trainworld orchestrator 9, account 1, since 2026-12-12 09:19
Updated: 2026-12-12 11:30

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Her direction (12-12, DECISIONS.md Track):** the beta's feedback reads "buggy, unexplained, changed my save". Five must goals come before any new track feature, and the beta stays a beta until its exit conditions hold (docs/orchestrator.md Scope): T-6299 old saves load with every line running (legacy turnback fallback, rule D6), T-6300 a line still runs when its automatic crossover fails, T-6301 direction/crossover marks only when needed, T-6295 phone track tools, T-6283 loop keeps clicked order + Sort stops; plus speed within 20% of 0.4.7 (T-6269, T-6282, T-6260, T-6275). Fable's assessment: artifacts/trainworld/claude-reviews/v05-assessment-2026-12-12.md.

**Running (orchestrator 9's session holds the tw-builders; it stays until they report):**
- t6267 Opus tw-builder (T-6267 service row functions only; resumed 10:20 with the mid-build call at the top of its plan). Then Neon adversarial review, land.
- t6278 Opus tw-builder (T-6278 daily fleet one owner). Sim: Code-written review by Neon when it stops.
- t6282 Astra (T-6282 pinned cycle search): Code written (r-30cc91d9, 11:45); Opus review running -> artifacts/trainworld/claude-reviews/t6282.md (log scratch/orchestrator/review-t6282.log). Then: Opus Code-written review (`claude_audit.py --tree t6282`), then the orchestrator runs the held master/tree day-324 timing pair (pattern t6210/runs.ps1), resume with the numbers.
- t6276 Astra (T-6276 turnback room past passing-track platforms; moves routes). It stopped before editing: Astra's sandbox refuses the Korea load (T-6272). Orchestrator 9 is running the baseline on the untouched tree -> artifacts/trainworld/scratch/t6276/korea-baseline.log; then `codex_agent.py resume t6276 --note "baseline: <log>; build the plan, full suite + t6276, stop at Code written"`; orchestrator runs the after-load; Opus review; NYC figure diff at landing.
- plan-t6299 Opus planner (helper in orchestrator 9's session) -> notes/T-6299-plan.md (+ T-6300). Then Fable review (major design), explain to her step by step before building (her rule), then build (Astra sim, Opus UI).
- bench6269c: T-6269 probe done; its notes landing with --left (log scratch/orchestrator/finish-bench6269c.log). Result: the re-saved gap is the clock's first build: band corridors pass (T-6079) ~2.2 s NYC and line slots pass (T-6077) ~2.0 s, then rows' sRest/sSamples; demand contention ruled out. Next: an Opus planner on that first-build fix.

**Up next, in order:** T-6272 (her 12-12 lift of the freeze; Astra, --trivial, brief scratch/orchestrator/t6272-brief.md, --files trainworld/tools/codex_agent.py#*; Neon reviews the permission rule), T-6279 (Opus, plan + check committed; step 1 also says whether T-6280 runs), T-6281 (Opus, after or beside T-6278; fold its check's three fixes). Board cap 7 counts world data's agents too.

**Next after that:** T-6269 fix plan; T-6260 (after T-6269); T-6283..T-6291 feedback bugs (beta ones first: T-6283, T-6284, T-6285); T-6300/T-6301/T-6295 plans; bundle-drawing looks (T-6166, T-6238, T-6176) only after the must goals.

**Waits on her:** ack a-2026-12-12-26 (passing tracks ~21 m longer for turnback room). Her process calls 12-12: handoff cap done (this file); delegate her-facing write-ups to the agent that made them, and batch filing (more than ~3 tasks) to a Sonnet helper (docs/orchestrator.md "Your own context"); report length: she finds 12 lines too short and asked whether a cap exists (CLAUDE.md says 10-30 lines; reports today ran 30-60): answer pending.

**After the tooling freeze (12-14):** `handoff.py status` warns when this block passes 60 lines; T-6297 (deploy.py labels beta builds; mxjzd832 relabelled by hand); tasks.py newest_report ignores tw-builder handbacks' Fate (finish refused on an older report, T-6240/T-6088/T-6209); deploy.py --verify's entry-script parse fails on the beta page; T-6259; fps_bench.mjs as the one fps tool.

**Loose ends from orchestrator 9's session (not filed yet; act or file):**
- T-6276's planner follow-ups (notes/T-6276-plan.md): (1) the proposer offers only crossovers the placer can lay (same turn_run_out; ~40 min, worth unsure); (2) passing tracks already in saves keep 20 m (re-cutting is a save migration); (3) a branch drawn from a station starts 20 m past the platform, the same fault: a design call, put to her once T-6276 lands; (4) T-6195 should use turn_run_out.
- Beta crossover reports T-6276 may not cover (notes/T-6276-diagnosis.md section 5): manual crossovers don't take (report 1797079261; guess: a line broken at load isn't searched again on the player's edit), and "delay from single track" on double track (likely a knock-on of the missing crossover). Recheck after T-6276 and T-6299 land; file what remains.
- Track requests she put in for 0.5 (11-29 rule): copy and paste track, tighter tram curves (Vienna, report 1796614894). Check they have tasks; file if not (behind the must goals).
- Fable's sixth idea, not in her five: a "what changed" card the first time a 0.4 save opens (pictures, how many lines got crossovers or kept legacy turnbacks). Offer it to her with T-6299's design.
- Her answer 9 (12-12): "people load into the live version. they shuold know that it's available." Read as: live's start menu already shows "Try the v0.5 beta!", nothing built; she didn't confirm. If she meant telling players 0.4 stays during the beta (Fable's suggestion), the wording is hers to send.
- T-6291 (Madrid save) needs the file from Discord message 1579565548491243651: ask her to grab it (bot-walled downloads are hers).
- T-6250 single run: beta's city pan 45.5 vs 57.7 fps and street pan 41.7 vs 60.0 on Tokyo; left for the release timing run.

**Release leftovers:** open-source sync for 0.4.x (check export.py won't export master's beta code first); master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900). 8800 = 02bfc4648 (behind master; rebuild when something she should test lands).

**Standbys:** A local_a18b561e (started 10:10), B local_6030e730.

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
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
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
