# Orchestrator handoff, trainworld

Orchestrator: session 715d726a-acb7-48d6-b603-0ae5c16d8232, name trainworld orchestrator 16, account 1, since 2026-12-15 16:50
Updated: 2026-12-15 20:15

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Her 12-15: stay focused, finish track rework and edit speed before other goals. Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (rewrite it as things land).
**8800:** on 877d72bfb (T-6544 in, save level from T-6544: a save made now may not load if T-6544 is reverted). Since then landed: T-6695, T-6687, T-6699, T-6666 (90d4d460f). Rebuild 8800 after the next player-visible landing (T-6666 is one: direction change / crossover removal no longer refused).
**Her calls 12-15 (all filed or in docs):** rules approved at planning; worker trees cleaned at each handover; track rules goal T8 (113 rows now, target ~83); a-38 loops both ways (landed); a-40/41/42/43 answered (T-6669 exact lines add a second stop, ordinary move; T-6670 landed; T-6671 merged turnback rule; R34 reworded); a-35 no. Evening: question what looks wrong before working around it (trainworld/CLAUDE.md, cf579e782); a question from her is not a go-ahead to file (she was annoyed I filed T-6692 from a question); test runtime matters (T-6687 done, T-6697, T-6698); landing reruns (T-6692) and code/data only under landing.lock (T-6693, world data agreed); rules page merges row by row (T-6695 landed); guarded copy helper (T-6696); every worker message saved (T-6699 landed). Open question to her: may a structural track task run beside small track fixes that share none of its files (would start T-6562 now beside T-6671)? Not yet answered: until she says yes, T-6562 runs alone.
**Running:**
- t6671 T-6671 (Neon): rebasing, then fixing game-day-324 L41 (+55.7 km, breaks the quickest-round-trip rule; lead: far_cand never prices a crossover host piece), L44/L54/L55 likely follow; L30 round-trip seconds. Review: artifacts/trainworld/review/T-6671-held-shifts.md has the pin lists; pin only rule-explained shifts at landing (--pin per save, --why), never re-pin.
- b6673 (Sonnet builder, Agent tool of orch 16, bench only on t6673; master dev server on port 5195 runs from tree b6673m in orch 16's background shell). Its report decides T-6673's landing (plan stop rules). After it: remove tree b6673m (stop its Vite: the node process whose command line names b6673m).
- b6675c (Sonnet builder, Agent tool of orch 16, bench only on t6675b, Asia clickrun tree vs master on 5195). Its report decides T-6675's second landing (code done, Neon review PASS); tell t6675b to rebase if t6673 lands first (one shared line in edit_bench.mjs clickRunOf).
- t6646c etc. are world data's.
**Next, in order:** T-6562 (structural, alone unless she says otherwise) once T-6671 lands, then T-6563, T-6580, T-6611, T-6668 (file its landings 2 and 3 from its plan), T-6667 (after T-6666, now landed), T-6669, T-6674. T-6685 L1 (Neon) after T-6671 lands; T-6686 before T-6688. T-6697 (T-6687 L2, Astra) and T-6698 (seed cache, Opus spike first) can start now. T-6692, T-6693 (plan; its plan goes to world data first), T-6682 need plans. T-6696 waits for world data's t6681 (worker_allowlist.py). T-6614: narrow to CrossoverInUse and ExactStopInUse (T-6666 deleted OneWayNoWay).
**Owed:** NYC figure diff covering T-6576 + T-6537 + T-6577 + T-6634 + T-6640 + T-6578 + T-6579 + T-6672 + T-6544 + T-6670 + T-6666.
**Trees kept, no agent:** t6176, t6553 (P1), t6570 (P1), t6534 (all 300+ behind: fresh worker with rebase, or file and remove). t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6611 empty for T-6611. t6305/t6431/t6438 0 MB non-worktree folders (never delete recursively). b6673m: master tree for the 5195 dev server (remove after b6673/b6675c).
**Watch:** works again since serve.py runs on the venv (d7f65f4ae). It keeps naming T-6562 (it doesn't know the structural-lane rule).
**Standbys:** orch 17 came from a standby; start replacements on her next turn (`next_orchestrator.py trainworld --standby`). **Task ids:** next free T-6700. **Disk:** keep C: over 46 GB.

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md; T-6656's Python part is with Astra t6656 now). No rush: a
  missing list already reads as empty.
- 12-15 18:00 world data orch 16, her yes ("sure"): the worker question line in tools/worker_messages.py (line 203) ends
  `| waits until %s`; change it to `| if unanswered by %s, it reports and a resume answers it`, so it doesn't read as a
  hard deadline. One string; no other change.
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
- Her 12-14: a goal in trainworld/GOALS.md is marked achieved only with her yes (`asks.py answer <ask> --yes <id>`); tasks close freely; nothing lands that makes a goal less true (T-6602, landed eb5bcac14). New goals go at the end of their section.
- Never clear trainworld/data/work/pre-T5548: Anita wants it kept indefinitely (12-14, through world data). The queue's disk limit is 40 GB now (T-6530).
- Release prep (12-13, 0.5.0.1): the freeze kept at the start of prep went stale when world data shipped Ecuador and synced master's game json to a newer freeze; snap8800 and freeze.py build then refuse the release commit. Re-run `freeze.py list` right before the final build and keep the freeze that matches the release commit's game json (snap8800 names the mismatch). Superseded by her 12-13 call (DECISIONS Tooling and process): next release cuts a short-lived release branch at the tested commit; world data asked to confirm its sync leaves it alone. Publish skill and orchestrator-ref "release prep" still need the step written in (skill edits go through the settings changer).
- NYC figure diff scripts (scratch/fd6124/run.sh, fdtrack/run5.sh): add `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/` before each tree remove line, or `agent-tree.mjs remove` refuses the dirty tree and it is left behind (orchestrator 8, 12-11).
- keep_hunks.py on TASKS.md after tasks.py moved a task block (launch, finish) can commit a duplicate or a dropped task (12-11, T-6164 twice): after staging, count the ids in `git show HEAD:trainworld/TASKS.md`.
- `git commit -- <paths>` commits the paths' whole working copy, not the staged hunks: after keep_hunks, commit with no paths (12-12).
- tasks.py add: title at most 10 words, Context at most 60, Goal at most 30; a line whose open tasks are all done needs another line (`--section` matches two headings); ids: check TASKS.md and ARCHIVE.md for the next free one, world data files in the same range.
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop keeps the conversation id since T-5867 (12-08), so `resume` after a stop should continue it; not yet proven live (T-6194's landing check proves it). Until then, a spinning worker may still get a new run on the same tree with the diagnosis in its brief.
- agent_cargo.py's rerun-note check needs a NEW `## Before rerun N` section each time and parses its cause table only with leading pipes (`| cause | count | what to do |`); an Astra worker lost two resumes to it on 12-12 (T-6283). Say so in the resume note when a run had >10 failures.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `notes/agent-rounds.json`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
