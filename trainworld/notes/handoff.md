# Orchestrator handoff, trainworld

Orchestrator: session 54c8a57c-8a86-4d4c-a70f-9a89ff557db6, name trainworld orchestrator 11, account 1, since 2026-12-12 11:56
Updated: 2026-12-12 11:56

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Her direction (12-12, DECISIONS.md Track):** five must goals before any new track feature; the beta stays a beta until its exit conditions hold (docs/orchestrator.md Scope): T-6299 old saves load with every line running, T-6300 the alert for those lines, T-6301 marks only when needed, T-6295 phone track tools, T-6283 loop keeps clicked order + Sort stops; plus speed within 20% of 0.4.7. Her 12-12 settings: about 3 track tasks at once (TARGET 5 / UPNEXT 3 in tasks.py); Astra builds all code, Opus reviews code and screenshots, Neon reviews text (docs/orchestrator.md "Current settings").

**Building (Astra, trees on the board):**
- t6299 T-6299 legacy turnbacks (plan notes/T-6299-plan.md; her call at its top: retry only in a newer version; D6 says so). Stopped once at rule (a) (borrowed fixture wasn't a no-room case); resumed with a real cause from notes/T-6313-survey.md (branch ~5 m past a platform, or another platform close behind). Then: Opus Code-written review (`claude_audit.py --tree t6299`), resume with findings, the three held community saves' before/after (plan's stop rule (e)), NYC figure diff at landing. Then T-6300 (Astra, ~60 min, plan notes/T-6300-plan.md; Opus visual review + Neon text review).
- t6279 T-6279 late timed trains keep their next departure (timing.rs). Sim: Opus Code-written review when it stops.
- t6320 T-6320 edit_bench burst mode (her yes during the freeze; plan + check notes/T-6320-*). Then the orchestrator starts a Sonnet bench builder for the held runs (NYC, Tokyo, Belgrade on master and v0472 dists; plan says how), never from this session.

**Planned, waiting for a slot (her rule: one route-moving track task at a time; T-6299 moves routes):**
- T-6283 loop order (plan + check notes/T-6283-*; her answer: A X B C, around once; brief scratch/orchestrator/t6283-brief.md ready). Her 12-12 lane rule now allows two route movers with no shared function, but launch is refused: t6299's declared --files list runs.rs#legacy_kept, a function not on master, so t6299 holds all of runs.rs. Launch when T-6299 lands: `tasks.py launch t6283 --task T-6283 --tree t6283 --model astra --files "trainworld/sim/src/track/runs.rs#autofill_in,trainworld/sim/src/track/wasm/lines.rs#sort_stops"` then `codex_agent.py start t6283 --brief ... --new-tree`. Lesson: declare only functions that exist on master.
- T-6299: diagnosis notes/T-6299-diagnosis.md; probe added (r-39463808); Korea probe running under the core hold (artifacts/trainworld/scratch/t6299/probe.ps1 -> korea-probe-full.log, probe-done.txt). Read which broken lines are refused for room; none -> run it on day-212 too; still none -> tell her the fallback may hardly ever trigger before building it. Else resume t6299 with that geometry as its fixture (her 10-minute first-run rule).
- T-6283 started (Astra, tree t6283; her answer A X B C; step 1 is the 10-minute proof). t6299's --files were re-declared without runs.rs so it could start.
- T-6321: Code written (r-4cb0ad0b, unread): typecheck and gates pass; its NYC panel game run timed out before the drops; the edit_bench rows (order changed, drop end stop, drop middle stop, end line here, --steps, new build vs master) are the orchestrator's: a Sonnet bench builder under bench_hold. Then Opus code review, land.
- T-6279: Opus Code-written review running (claude-reviews/t6279.md) on its failing test (11 missing departures); resume the worker with it.
- T-6315: plan notes/T-6315-plan.md (~100 min Astra, no route moves, no shared functions); Neon check running -> notes/T-6315-check.md; then launch.
- T-6323 crossover room past a merge (plan + check notes/T-6323-*). After T-6299 (shares stubturn.rs, moves routes).
- T-6321 panel stop edits rows-first: Opus planner running -> notes/T-6321-plan.md; then Neon check, then Astra (app side, can run beside track work).

**Owed by the orchestrator:** one NYC figure diff run covering T-6276 (moves routes), T-6278, T-6267 and T-6266 (pattern artifacts/trainworld/scratch/fdtrack/run5.sh; docs/orchestrator-ref.md "Landing and commits"). The next code tidy goes to Astra as a comparison with Neon's T-6264..T-6268 (her overnight trial). T-6310: code landed; the v0.5 beta entry after her board read of the changelog (recipe notes/T-6310.md; Neon pass done, preview artifacts/trainworld/gemini/changelog-preview-0.5.md; changelog/next.json uncommitted with that pass).

**Waits on her:** a-2026-12-12-76 ack (T-6299/T-6300 design), a-84 (T-6283 loop click question), a-81 (track rules E14/E31 for end stations, T-6315), a-82 (ask the Palmeiras-Barra Funda player for their save, T-6314), ack a-26 (passing tracks longer for turnback room), her light read of the 0.5 changelog on the board.

**Next after that:** T-6314 once the save comes (cause likely: notes/T-6314.md); T-6315 once E14/E31 are OK'd (notes/T-6315.md); T-6322 (bound the slot search; decide yourself, tell her); T-6324 (load skips lines saved broken: cheap read first); T-6269 fix plan; T-6260; T-6284..T-6291 feedback bugs; T-6316..T-6318 Discord requests; T-6301/T-6295 plans; bundle-drawing looks (T-6166, T-6238, T-6176) only after the must goals.

**After the tooling freeze (12-14):** T-6302 report cap, T-6303 report asks filed on arrival, T-6312 board rebuild speed, T-6297, T-6259; `handoff.py status` warns when this block passes 60 lines; tasks.py newest_report ignores tw-builder handbacks' Fate; deploy.py --verify on the beta page; fps_bench.mjs as the one fps tool.

**Loose ends:** T-6276 planner follow-ups (notes/T-6276-plan.md: proposer offers only layable crossovers; T-6195 should use turn_run_out). Beta crossover reports to recheck after T-6299 lands (notes/T-6276-diagnosis.md section 5). T-6291 Madrid save is in Downloads. T-6250 Tokyo pan fps for the release run.

**Release leftovers:** open-source sync for 0.4.x (check export.py won't export master's beta code first); master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900). 8800 = 02bfc4648 (behind master; rebuild when something she should test lands).

**Standbys:** B local_6030e730 only (A became orchestrator 11). Start a new A on the next turn she begins (`next_orchestrator.py trainworld --standby`).

**Her a-26 question (12-12 16:58Z, board):** why longer passing tracks are needed for crossovers; answered in chat by orchestrator 11, ack still open.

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
