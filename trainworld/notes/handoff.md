# Orchestrator handoff, trainworld

Orchestrator: session 38cff456-64cb-4c05-af03-c87c19595bbf, name trainworld orchestrator 9, account 1, since 2026-12-14 09:08
Updated: 2026-12-14 09:55

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words, verbatim, to pass on at handover: artifacts/trainworld/scratch/orchestrator/her-words-orch22.md and artifacts/trainworld/scratch/orchestrator/her-words-orch9.md, her-words-orch10.md, her-words-orch13.md, her-words-orch19-for-orch0.md (and the files it names), plus her-words-orch15.md, her-words-orch18.md and her-words-orch21.md (orch 21 keeps it current). Her 12-13 calls are in DECISIONS. New rule 12-13: docs/orchestrator.md "Unasked visible extras wait".
**Her track principle (DECISIONS Track 12-13):** each track behaves as if stored as a single track from its real start to its real end; "branch" only for one track becoming two; v0.4 turning only from converting a legacy save; refusals basically 0.
**Newest of her words: artifacts/trainworld/scratch/orchestrator/her-words-orch4.md and her-words-orch9b.md** (12-14). Pass both on with the files above.
**0.5.0.2: the plan is notes/plan-0.5.0.2.md.** 0.5.0.1 on the beta since 12-13 00:38. 8800 = eb01f4952, built 08:38 on 12-14; next rebuild after 14:38 or on her word. **Publish blockers: T-6478, T-6476, T-6481** (the clicked track).
**Landed by orch 9 (12-14):** T-6473, T-6460, T-6428, T-6429, T-6330 (1,838 of 1,838 real network lines run, simulation only), T-6297, T-6260's measurement, T-6471, T-6475 closed. NYC figure diff 28e7f7550 to c8743c214: identical.
**In order:**
1. **T-6478** Neon, started 09:38 (a branch starts on the track clicked and moves nothing; its step 0 must reproduce on her save). Opus review at code written. Then **T-6476** (plan and check done, Neon, after T-6478), **T-6481**, T-6482 (Astra), T-6483.
2. **T-6480** Neon, started 09:38 (the simulation's path per train). The cause is proved on her save (front car drawn 2.4 m from the middle, its track 12 m). Then **T-6201** (Astra; include T-6201-check.md's app gaps), then T-6477 (its check passed with fixes).
3. **T-6462** Astra, started 09:39 (the map half of faster stop clicks). Then a Sonnet bench builder on boblovespi (edit_bench, also owed for T-6454 L3), and a fresh Astra run for game checks.
4. **T-6472** Neon, resumed 09:44 with Opus's two money findings. On its final report: close check, land.
5. **T-6463** Neon, done (r-4ab56ee7, unread until it lands). **Don't touch tree t6463** until world data orch 1 says its comparison passed (about 10:45), then land at once while their queue is between jobs. It holds back **T-6366** (brief t6366-brief.md; two screenshots she wants to see) and **T-6474** (brief t6474-brief.md; launch line: the plan's files without the two new functions).
6. **T-6467** Neon, started 09:40 (crossovers recognized in one place; NYC figures must be identical).
7. **T-6489** Astra, started 09:48 (a selection of single tracks never widens).
8. **T-6484** shorter ramps, her numbers 12-14: 120 m rail, 80 m trams. Neon, small; start at the next free slot.
9. **Helpers:** an Opus diagnosis of gloomilktea's crossovers and max xiong's single track comment (notes/discord-2026-12-14-crossovers.md, its top is for her); an Opus planner on T-6362, then T-6316 (may take in T-6485).
10. **Picks as hints** (her 12-14: "we need to stop treating things as hints"): survey notes/picks-as-hints-2026-12-14.md, filed as T-6485 to T-6490. Each starts with a test that fails on master, since the survey only read code.
11. **Benches, after T-6462:** T-6269's first map and T-6275's NYC station removal on a master build, one Sonnet builder; T-6260 again after T-6269.
**Owed to her:** a screenshot of the conversion card (T-6366); whether Laluan Tambun's drawing warning on weik's save is gone after the next 8800 rebuild (an agent checks).
Screenshots and game checks: a fresh codex_agent.py run after the code is written, on the same tree with --files declared (pattern: scratch/orchestrator/t6452-shots-brief.md).
**Claude builders (new 12-14, T-6471):** every Bash call goes through `builder.py run <run> -- '<command>'`; new prompts say so. tasks.py launch takes `--files` as one comma-separated string.
**Waiting on her:** T-6310 her changelog read. Open ask a-2026-12-14-16 (may a station re-curve its own track when track carries straight on? not holding anything).
**Standby:** A and B both started 12-14.
**Trap (12-14):** a hosted check game can time out at 90 s on a cold page load (after a reboot, or with Windows Update busy); T-6458 now waits only for commit. A builder can't make trees (agent-tree.mjs new) and runs a benchmark only from its own tree's root as `trainworld/tools/...`: make reference trees yourself and start one builder per tree.
**Trap (12-13, repeat of T-6413-diag):** an Astra worker's hosted game and Vite (dev-nowatch) start before it edits, so its own game checks run old code; and a resumed Astra worker has no hosted game. Do game checks and screenshots as a fresh `codex_agent.py start <name>s --tree <t> --game <save>` run after the code is written (worked for T-6438, T-6442, T-6448, T-6449). **Trap:** Agent-tool planner and diagnosis reports land in reports.py with their Ask Anita lines; `finish` refuses until they are filed, so file and answer them as soon as they arrive.
**Owed:** Osaka real network train-count edit in the browser (T-6336 diag 3). T-6345 browser benches. T-6401 follow-up. T-6348 follow-up "Offers and the way-back check read where trains stop" (P3, not filed). Older NYC figure diffs: T-6398, T-6317, T-6283 L3, T-6276, T-6278, T-6267, T-6266. edit_bench runs owed by T-6404 and T-6412 now on boblovespi's save.
**File now the tooling freeze is over (12-14):** play.mjs takes invariant banners showing at load/reload as a baseline and fails a call only on new ones, plus I5's sign fix for a row turning back on one piece (drawnJoins.ts drawnEnd); three workers lost runs to it 12-13 (T-6305, T-6405, T-6438; notes/T-6438-diag.md). Niigata Line 4 pieces 366/367 1.78 m I5 gap may be real: give it to T-6431's landing check. edit_bench's default save to boblovespi; a worker probing its own app edit runs launch-time code (checks/dev-nowatch.mjs; T-6413-diag.md); refuse a commit while landing.lock is held (orch 13 committed twice mid-landing); `restore_game.py list <account>`; edit_bench drawTrack press on NYC (actions.mjs:85); the launch retry counter; smoke.mjs:143 prefetch; deploy.py --verify entry-script parse; T-6260's perf_bench `--query`; T-6302, T-6303, T-6312, T-6297, T-6259; saves review leftovers (gemini/b0501-saves-review.md).
**Release leftovers:** open-source sync for 0.4.x; master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900, the stale tree).
**Lessons (orch 13):** a worker's stop after review: one Opus `claude_audit.py --tree` classification of its failures, then resume with the verdict (worked eight times today); when two read-only guesses fail, an Opus builder that measures with prints in the same tree found the cause (T-6121). The close check reads the task's own plan, so design-round decisions also go at the top of `notes/T-x-plan.md`. `git commit -- trainworld/TASKS.md` commits tasks.py's uncommitted archive moves too: check ARCHIVE.md has the matching lines and commit it alongside. The watch's "quiet" line fires for trees being landed.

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
