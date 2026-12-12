# Orchestrator handoff, trainworld

Orchestrator: session 6f51d687-e008-410c-a7c1-9469e842f9e7, name trainworld orchestrator 17, account 1, since 2026-12-12 17:59
Updated: 2026-12-12 17:59

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14** (her break ended 12-12 evening: "lets end the break. can continue as usual."). Loading with repairs (T-6335's slower real network starts) is fine by her: the repair loading bars will explain it.
**Her direction (12-12, DECISIONS.md Track):** beta 0.5.0.1 when more automatic crossover cases work (T-6299, T-6332, T-6323), tonight if ready (her yes to publish). Beta exit conditions (docs/orchestrator.md Scope): no line newly stopped on held community saves; >99% of real world network starts' lines running (T-6330); speed within 20% of 0.4.7; every track tool by tap. Her plan doc: notes/plan-0.5.0.1.md, keep it current. She is out, reachable by remote control: decide what's reversible, don't stall on her. (Evening: she is home.)

**0.5.0.1 (her 12-12 ~18:00): "i'd like to wait for 6342, 6349 and then go"; publish also waits for T-6337's findings. Release prep (publish skill) starts once T-6349 lands. Plan doc notes/plan-0.5.0.1.md is current. Beta exit conditions don't gate 0.5.0.1 (her 12-12, docs/orchestrator.md Scope). Old-save repair loads have their own goal of about 5 min (T-6337: Asahikawa day-324 141-146 s, Korea 290 s, within it). Before publish: a fresh Osaka start shows T-6244's converting bar through its repair (else skip T-6338's conversion is fine). Changelog: hide 0.5.0.1 items, publish 0.5, show, publish 0.5.0.1.**

**Landed 12-12 (orch 15):** T-6299, T-6339, T-6341, T-6320 (left: NYC/Tokyo splits), T-6344, T-6346, T-6281, T-6335, T-6332, T-6342 (5adcd4af5, first build by her call, DECISIONS Track). T-6350 landing (in orch 15's session). T-6301, T-6321 closed. NYC figure diff T-6266..T-6332: identical. Pushed at 0e4310567.

**Running:**
- t6349 T-6349 (Astra, ttcm's can't-build): Opus review FAIL, redo simpler (claude-reviews/t6349.md): one on/off switch per platform; reverses her a-126 Enable rule, so ask a-2026-12-12-129 waits on her. Either way: an explicit Construct of a line or station with a disabled station builds it whole (player act first; orch 17's call). Then a design round, a rebuild on tree t6349, land, release prep.
- t6337 T-6337 (Opus builder, orch 15's session, agent ac85d0a8b0896a305): report due ~19:30. Stopped now: day-324 5/164, day-212 7/44, Korea 6/161, Melbourne 0. Causes: (a) mid-line reversal with no crossover (0.4 free turn): all 12 + Korea 87, 141 -> file as top track task; (b) search budget: Korea 61, 97 (T-6333); (c) Korea 23 broken by T-6332's fill (follow-up); (d) Korea 9 off-track link. Melbourne "double read as single" is a separate diagnosis.
- t6323 T-6323 (Astra): stopped again 17:58, Korea lines 143 and 153 still newly stop (report r-0fae515e). Opus read-only diagnosis running (orch 17, notes/T-6323-diag3.md); resume after it. Not for 0.5.0.1; lands after T-6353 (both touch mend.rs).
- t6353 T-6353 (Astra, started 18:07; retry stopped lines once per new update, her "quite important", for 0.5.0.1): plan with check fixes folded (080d5530d). Rings keep the player's One way setting (decided).
- t6300 T-6300 (Astra, started 18:03, resumed 18:06 after its D6 ask, settled from her T-6353 words: retry only when retry_legacy_due(), tooltip ends "A newer version of the game may try again."). Player-visible: Opus visual review of its screenshots before landing, and she sees the look first (plan top). At its next report: hover text becomes "No crossover fits, so trains use v0.4 turning, with no extra wait. A newer version of the game may try again." (her 12-12 wording, "v0.4 turning").
- T-6349 plan 2 (one switch per platform, her call, DECISIONS Stations): Opus planner writing; then Neon check, rebuild on tree t6349. T-6362 (filed, design first) is her wish to divorce station from track; one switch ships now, T-6362 may undo it later.
- T-6336 plan (Opus) + Neon check PASS WITH FIXES; planner folding; launch after T-6323 and T-6353 land.
- T-6283 L1 waits for T-6353: both change saves.rs#load.
- T-6348 one price (survey notes/T-6342-diag3.md): 3 landings, Opus, after T-6342 (now landed): next track slot.

**Her standing asks tonight:** check blocking agents every 40 min (now in docs/orchestrator.md).

**Filed tonight:** T-6340, T-6343, T-6345 (P2), T-6346 (landed), T-6347, T-6348 (P2), T-6349, T-6350, T-6351 (quote at once), T-6352 (P3), T-6353.

**T-6283 live re-order:** plan notes/T-6283-plan3.md; L1 after T-6342 (now landed): pass the edit's cost as starting bound, time Belgrade.

**Ready, next slots:** T-6353, T-6348 L1, the mid-line reversal task from T-6337, T-6283 L1, T-6343 plan, T-6340 plan, T-6300 plan, T-6351, T-6314 diagnosis.**Then:** T-6334 rules pass: apply notes/T-6334-proposal.md (no meaning changes) after T-6283/T-6299/T-6315/T-6332 land their rows; check its Unsure list against code; checks/track-rules.mjs. T-6300 (alert + after-show retry) after T-6299; T-6333 (bigger search in that retry) after T-6300. Korea group D (lines 87, 141: saved running, path breaks in a load step, notes/korea-lines-2026-12-12.md): no task yet. T-6324 has a load-time lead (capped existing-track searches).

**Owed by the orchestrator:** one NYC figure diff covering T-6276, T-6278, T-6267, T-6266 (pattern artifacts/trainworld/scratch/fdtrack/run5.sh). T-6310: v0.5 beta changelog entry after her board read (notes/T-6310.md; changelog/next.json uncommitted with that pass). 8800 = 2e4a73a90 (12-12 16:15).

**After the tooling freeze (12-14):** T-6302, T-6303, T-6312, T-6297, T-6259; agent_cargo's rerun-note check (see "Only a person knows").

**Release leftovers:** open-source sync for 0.4.x (check export.py won't export master's beta code first); master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900).

**Standbys:** B local_6030e730; new one local_df9436c0 (started 12-12 18:05). Orchestrator 17 (this) was standby A; orchestrator 15 (local_85f13744) is done.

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
