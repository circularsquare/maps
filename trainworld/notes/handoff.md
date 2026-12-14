# Orchestrator handoff, trainworld

Orchestrator: session 35ddce1b-6efd-4122-8476-8278e34b07d2, name trainworld orchestrator 18, account 1, since 2026-12-13 18:55
Updated: 2026-12-13 18:55

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words, verbatim, to pass on at handover: artifacts/trainworld/scratch/orchestrator/her-words-orch9.md, her-words-orch10.md, her-words-orch13.md, her-words-orch19-for-orch0.md (and the files it names), plus orch 15's (write her-words-orch15.md at handover). Her 12-13 calls are in DECISIONS. New rule 12-13: docs/orchestrator.md "Unasked visible extras wait".
**Her track principle (DECISIONS Track 12-13):** each track behaves as if stored as a single track from its real start to its real end; "branch" only for one track becoming two; v0.4 turning only from converting a legacy save; refusals basically 0.
**0.5.0.1 on the beta since 12-13 00:38.** 8800 = ebd40a6b1 (rebuilt ~17:25, told her). Not in it: T-6429 (landed after; its game check is left), T-6414, T-6427, T-6430, T-6423. T-6428's browser check of weik's save is left.
**Landed today by orch 15:** T-6421, T-6405, T-6410, T-6426 (left: edit_bench beside master on boblovespi, build both dists, Sonnet bench builder), T-6429 (left: game check of desktop click/phone tap), T-6414 (rest T-6433), T-6423, T-6427, T-6336 (rest T-6434), T-6428 notes (left: browser check of weik's save). NYC figures identical through T-6423 (12,947,054); T-6427/T-6336/T-6430 owe one combined diff (pattern fdtrack/run15.sh).
**Landing now:** T-6430 (log scratch/orchestrator/finish6430.out): count stops red at a full shared track.

**Running (Astra):** t6305 T-6305 (0.4 save card; send her its screenshot review/T-6305-card.png), t6431 T-6431 (line 4 / Newark Heights joins; starts with a 10-min check on boblovespi day-511). Planner15d (Opus helper of orch 15, task T-6437: lengthening moves automatic crossovers) reports to orch 15, who passes it on.
**Ready to launch once T-6430's landing ends (plan edits need a commit):** T-6433, her answers to -109/-110 and the check's three fixes now at the top of its plan. Astra, kind sim, --files from the plan plus way.rs#way_out and spread.rs#walk. T-6437 (check PASS; landing waits on ask -113). T-6443 after T-6433 lands. T-6442 and T-6438 checks running; T-6442's 2x2 square waits on ask -114.
**Planning (orch 18's Opus helpers, 18:58):** planner6439, planner6438, planner6441, planner6440, planner6442, planner6443 (her curve-in ask; she wants to hear if it's hard) write notes/T-x-plan.md; then a Neon plan check each, then Up next. T-6263 (watch suggests it) is world data's borders work and waits on her yes.
**Up next was empty:** plan T-6439 (I3 inf banner, check on master first, save fetched/niigata-day-26.save), T-6438 (slow exact stop move on a 14-platform station, same save), T-6441 (deleting track deletes its stations, P1), T-6440, T-6442. T-6433 waits on her -109/-110.
**Waiting on her:** a-2026-12-13-102 (T-6429 desktop click picks?), -103, -104, -106 (T-6430 extras), -109, -110 (T-6433). T-6310: her board read of the changelog.
**Owed:** T-6399's rest: a stop click's 1.2-1.9 s apply on boblovespi's save (leads in notes/T-6320-plan.md: hop table dropped per click, several whole-line routes per commit); file it as its own task. Osaka real network train-count edit in the browser (T-6336 diag 3). T-6345 browser benches. T-6401 follow-up. T-6348 follow-up "Offers and the way-back check read where trains stop" (P3, not filed). Older NYC figure diffs: T-6398, T-6317, T-6283 L3, T-6276, T-6278, T-6267, T-6266. edit_bench runs owed by T-6404 and T-6412 now on boblovespi's save.
**File after the tooling freeze (12-14):** edit_bench's default save to boblovespi; a worker probing its own app edit runs launch-time code (checks/dev-nowatch.mjs; T-6413-diag.md); refuse a commit while landing.lock is held (orch 13 committed twice mid-landing); `restore_game.py list <account>`; edit_bench drawTrack press on NYC (actions.mjs:85); the launch retry counter; smoke.mjs:143 prefetch; deploy.py --verify entry-script parse; T-6260's perf_bench `--query`; T-6302, T-6303, T-6312, T-6297, T-6259; saves review leftovers (gemini/b0501-saves-review.md).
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
