# Orchestrator handoff, trainworld

Orchestrator: session 2495cf4f-80a0-45f9-945d-bc694d13eb9f, name trainworld orchestrator 13, account 1, since 2026-12-13 13:04
Updated: 2026-12-13 13:04 (real clock)

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words to orch 9 verbatim: artifacts/trainworld/scratch/orchestrator/her-words-orch9.md (pass on at handover with her-words-orch19-for-orch0.md and the files it names); her later words this session are in asks-log.jsonl answers -55/-56/-61 and DECISIONS (12-13 entries). Plain explanations she has had: notes/her-answers-2026-12-13.md.
**Her track principle (DECISIONS Track 12-13):** new track behaves as if each track were stored as a single track, straight from its real start to its real end. "Branch" only for one track becoming two. v0.4 turning only from converting a legacy save, never a player's action (her -55); a lengthen with no turnback room is refused after a hard search.
**0.5.0.1 on the beta since 12-13 00:38.** 8800 = f79cf2cb5 (09:58); her 12:00: "no need to rebuild 8800 now". Next rebuild: her word or ~16:00.
**Landed 12-13 by orch 10:** T-6413 66f0c5b2b (c608), T-6400 9e505dfcf (NYC figures identical), T-6404 0a028215d (owes one NYC edit_bench by a builder), T-6121 L1 (left: L2), T-6412 2f4b0c0b2 (c611; owes one NYC edit_bench for the quote's extra trial), T-6419 0d68975fc (c612; rest is T-6423).

**Landing now:** `finish t6419 --and t6418` (log scratch/orchestrator/finish6419.log): T-6419 is in; T-6418 (r-a2186eb0) was finishing at 13:01. If it stopped, read the log's refusal and finish t6418 alone.
**Ready to land, in this order (no commits while one runs):**
- t6416 T-6416 L1: done (r-82b56867, full suite 1,903); c613 added; its DECISIONS entry is written in the main tree (uncommitted, Track top). Moves capacity: NYC figure diff after.
- t6348 T-6348+T-6393: done (r-2bfc8c71, full suite 1,906, save probe clean). First commit the uncommitted mid-build call at the top of notes/T-6121-plan.md plus DECISIONS (T-6404 Map and UI line, T-6424 Stations line, T-6416 Track line) and TASKS.md's T-6424 block (keep_hunks; count ids in HEAD after). Land with --task T-6348,T-6393. Moves routes: NYC figure diff after. Then launch T-6336 (diagnosis text: "Premise of the earlier runs: a mend that passes native loads also loads in the browser...", brief scratch/orchestrator/t6336-brief.md) and T-6390.
**Uncommitted, mine:** DECISIONS.md (3 lines above), TASKS.md T-6424, notes/T-6121-plan.md (mid-build call 2), this file.

**Running (Astra):**
- t6121b T-6121 L2: third stop (r-efcf901a): L2 test fails at spread_tests.rs:1787 "refresh lost branch track 1" after the sibling-fork exemption (notes/T-6121-diag2.md). Retry rule: a read-only diagnosis next, or a design round if the refresh model is wrong. Its string change gets a Neon text pass at landing: "Track can't branch where a station is curving tracks apart." -> "Track can't join both tracks where a station is curving them apart." Then T-6414 L1.
- t6326 (world data's).

**Next to start:** T-6336 re-land (brief scratch/orchestrator/t6336-brief.md, --diagnosis text in launches; refused while t6348 holds net/cycle.rs) and T-6390 (P1, also cycle.rs; T-6410 branch A after it): both after t6348 lands, two route-movers max. T-6422 (Up next, plan checked 9330845c6; after T-6422 is on 8800 she looks at the 6 m point). T-6414 L1 after T-6121 L2. T-6405 (plan checked, after T-6404: now unblocked). T-6421 after T-6416. T-6423 [P3].
T-6424 [P2] filed (her: drop the 2-track passing-tracks exception; needs a short plan). **Waiting on her:** acks -1/-6/-7/-13/-54/-57/-60, -21, -30. T-6310 waits on her board read of the changelog.
**Owed:** Osaka real network train-count edit in the browser (about 3 s native, maybe 12 s; T-6336 diag 3). T-6345 browser benches. T-6401 follow-up (schedule-tip and TrainType copies of the car buy rule). T-6348 follow-up "Offers and the way-back check read where trains stop" (P3, file at landing). NYC figure diffs: T-6348 and T-6416 at landing (pattern scratch/fdtrack/run6400.sh); older owed: T-6398, T-6317, T-6283 L3, T-6276, T-6278, T-6267, T-6266.
**File after the tooling freeze (12-14):** a worker probing its own app edit runs launch-time code (checks/dev-nowatch.mjs; T-6413-diag.md); refuse a commit while landing.lock is held; `restore_game.py list <account>`; edit_bench drawTrack press on NYC (actions.mjs:85); the launch retry counter; smoke.mjs:143 prefetch; deploy.py --verify entry-script parse; T-6260's perf_bench `--query`; T-6302, T-6303, T-6312, T-6297, T-6259; saves review leftovers (gemini/b0501-saves-review.md).
**Release leftovers:** open-source sync for 0.4.x; master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900, the stale tree).
**Standbys:** A started 10:36 (local_50ed6573), B from before. **Unread reports:** ~30 old ones from 12-12, sort when quiet.
**Clock:** times orch 10 wrote after ~11:00 (plan calls, asks, this file) run about 1 h 10 min ahead of the real clock (real 12:59 when they said ~14:10); run Get-Date before writing a time. Review of 02:00-12:55: notes/review-2026-12-13.md (suggestions: land or split T-6348 at its next report; the four tooling fixes on 12-14 incl. real-time stamps; a shared float tolerance helper for tests; show related DECISIONS when settling an ask).
**Lessons (orch 10):** keep_hunks after tasks.py moved blocks committed tasks twice (fixed c606487ef): after a keep_hunks commit count ids in HEAD. Rebases onto today's master conflict in docs/track-rules.md: a Sonnet helper merges it (keep both sides), then finish again. A Code-written review brief can also ask the reviewer to classify the worker's test failures: saved a diagnosis round each time.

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
