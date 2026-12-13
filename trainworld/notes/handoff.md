# Orchestrator handoff, trainworld

Orchestrator: session 065df1f0-423a-42cf-9374-2eb3ff76cb62, name trainworld orchestrator 19, account 1, since 2026-12-12 19:48
Updated: 2026-12-12 19:48

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** She is home and active (12-12 evening).

**0.5.0.1: START RELEASE PREP NOW (publish skill).** Her gates are met: T-6342, T-6349 (86a33f4fc) landed, T-6337's findings in. She sanity-tested 8800 at 86a33f4fc: "1 and 2 feels good. 3 feels fine ... 4 is hard to test so ill juts take ur wor dfor it ... so yeah i think good to go." The publish itself still needs her yes to that exact action (publish skill). Plan doc: notes/plan-0.5.0.1.md. Beta exit conditions don't gate it (docs/orchestrator.md Scope); an old save's one-time repair load has its own ~5 min goal (Korea 210 s now). Before publish: a fresh Osaka start shows T-6244's converting bar through its repair. Changelog: hide 0.5.0.1 items, publish 0.5, show, publish 0.5.0.1 (her release shape; T-6310 is the v0.5 beta entry, changelog/next.json uncommitted with that pass).
Prep started 19:55 (orch 19): freeze 20261212-140543 kept "v0.5.0.1" (newest publishable; clear with `freeze.py keep 20261212-140543 --off` after --verify); review scope settled from her 12-11 "yeah lighter review for beta": smoke + saves review only (Neon, brief artifacts/trainworld/gemini/b0501-saves-review-brief.md, out b0501-saves-review.md, log scratch/orchestrator/b0501-saves-review.log); changelog 0.5 vs 0.5.0.1 split by a Sonnet helper -> scratch/orchestrator/changelog-split-0501.md. Still to do once the release hash is set: perf_bench build + 3 saves, 8800 rebuild + smoke8800, Osaka converting-bar check, Neon changelog pass on 0.5.0.1 items, strings OK, playtest list.
Release contents: master as of T-6336's landing, plus T-6363 and T-6364 if their reviews pass soon (both fix things she hit tonight); otherwise ship without them. T-6323 lands AFTER the publish (it newly stops Korea 143 and 153, which T-6333 picks up).

**Landed 12-12 (orch 17):** T-6337 (diagnosis), T-6353 (39603facc), T-6300 (0c2c26dd2), T-6349 (86a33f4fc, plan 2: one switch per platform, her call, DECISIONS Stations). T-6336 landing at 19:45 (--left: Chengdu 14 and Fukuoka 6; log artifacts/trainworld/scratch/orchestrator/finish-t6336.log): 23 of 25 real network lines run again; community day-212 all run, day-324 2 stopped, Korea 5.

**Running:**
- t6363 T-6363 (Astra; stations get the legacy mark only when an old save loads, LLG1 block, save level 93): code written; Opus review PASS; resumed 19:48 to run its full suite, WASM save check (it can't start Vite in its sandbox: host the game yourself with `node trainworld/checks/dev-nowatch.mjs <port>` from its tree, then `node trainworld/checks/t1826-saves.mjs http://localhost:<port>/`), typecheck, gates; then land.
- t6364 T-6364 (Astra; line colour joins the single track at loop merges, her repeat): done; Opus review running, out artifacts/trainworld/claude-reviews/t6364.md. It added an UNPLANNED draw-anchor change (Float32 rounding at the New York anchor; geo.ts, clockSaveOpen.ts, clock.worker.ts, clockClient.ts, protocolEdits.ts, clockState.ts): judge the review on that. Screenshot artifacts/trainworld/review/t6364-merge.png looks joined.
- t6323 T-6323 (Astra): done, full suite green, held on purpose; lands after the publish with --rest T-6333, rebased onto T-6336 (both change mend.rs, turns.rs lay_once).

**Next after the publish, in order:** T-6283 L1 (P1, her: "one of the highest prio tasks ... right after 0.5.0.1 is pushed, or possibly before"; plan notes/T-6283-plan3.md; was waiting only on T-6336's saves.rs#load) -> T-6361 (Korea 23, trivial, Up next) -> T-6348 L1 (one price) -> T-6333 (bigger search after show; now also Korea 61, 97, 143, 153) -> T-6336's two lines. T-6367 (renamed bus stop names in the corner): diagnosis notes/T-6367-diag.md, needs a short plan. T-6366 (flag lines >5% longer after conversion): measure the held saves first. T-6365 (twstats plays by version): server deploy waits for her yes.

**Owed:** NYC figure diff for T-6276, T-6278, T-6267, T-6266 (artifacts/trainworld/scratch/fdtrack/run5.sh), and one for T-6336 (moves routes on repairing loads only). Commit: TASKS.md (T-6365..T-6368 filed, T-6283/T-6314/T-6334/T-6340 priority moves), CLAUDE.md (priority meanings, "v0.4 turning"), handoff-world.md lines are world's, notes/repeats.md, notes/T-6300-plan.md (mid-build call), notes/route-choice-2026-12-12.md, notes/p1-resort-2026-12-12.md, notes/playtest-2026-12-12-evening.md, notes/T-6323-diag3.md, notes/T-6367-diag.md. Stage TASKS.md with keep_hunks (world's hunks stay).

**After the tooling freeze (12-14):** T-6302, T-6303, T-6312, T-6297, T-6259; agent_cargo's rerun-note check.
**Release leftovers:** open-source sync for 0.4.x (check export.py won't export master's beta code first); master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900).
**Standbys:** only B local_6030e730 left (A became orch 19). Start one replacement on the first turn she begins (`next_orchestrator.py trainworld --standby`). Orchestrator 17 is local_caf7d1a2 (session 6f51d687).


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
