# Orchestrator handoff, trainworld

Orchestrator: session 04ee0b8e-0ed2-4411-96d5-206a12047f2a, name trainworld orchestrator 20, account 1, since 2026-12-15 20:05
Updated: 2026-12-15 20:05

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Her 12-15: stay focused, finish track rework and edit speed before other goals. Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (rewrite it as things land).
**8800:** on 877d72bfb (T-6544 in, save level from T-6544: a save made now may not load if T-6544 is reverted). Since then landed: T-6695, T-6687, T-6699, T-6666 (90d4d460f). Rebuild 8800 after the next player-visible landing (T-6666 is one: direction change / crossover removal no longer refused).
**Her calls 12-15 (all filed or in docs):** rules approved at planning; worker trees cleaned at each handover; track rules goal T8 (113 rows now, target ~83); a-38 loops both ways (landed); a-40/41/42/43 answered (T-6669 exact lines add a second stop, ordinary move; T-6670 landed; T-6671 merged turnback rule; R34 reworded); a-35 no. Evening: question what looks wrong before working around it (trainworld/CLAUDE.md, cf579e782); a question from her is not a go-ahead to file (she was annoyed I filed T-6692 from a question); test runtime matters (T-6687 done, T-6697, T-6698); landing reruns (T-6692) and code/data only under landing.lock (T-6693, world data agreed); rules page merges row by row (T-6695 landed); guarded copy helper (T-6696); every worker message saved (T-6699 landed). Her 20:10 (via orch 16, and "yes" here): "lets drop the lane rule ... we should be prioritizing this core track work, not putting it behind everything". Done in docs/orchestrator/track.md and orchestrator.md: track tasks run together as file overlap, agent count and cores allow, core track work first.
**Running:**
- t6671 T-6671 (Neon): rebasing, then fixing game-day-324 L41 (+55.7 km, breaks the quickest-round-trip rule; lead: far_cand never prices a crossover host piece), L44/L54/L55 likely follow; L30 round-trip seconds. Review: artifacts/trainworld/review/T-6671-held-shifts.md has the pin lists; pin only rule-explained shifts at landing (--pin per save, --why), never re-pin.
- T-6673 (tree t6673): b6673's bench (r-603d45d6) can't show the saving (panel rows swing 6-10 s between runs; track piece long tasks equal 145 vs 146; stop-click panel rows 6503 vs 6934 ms with Lines open). Per plan, judge on DEV counters: g6673 (Sonnet builder, Agent tool of orch 20, 20:26) runs the plan's NYC game run with twListStats, Vite 5199. Lands if counters meet the plan (after rebase, 22 behind).- T-6675 second landing (t6675b): b6675c's Asia pair (r-c8d26563) meets plan2's stop rule (no name patch lap in the tree; master 133-156 ms). The close check read the older worker report, so t6675b was resumed 20:31 to put the figures in notes/T-6675.md and report Fate: done; then finish (dry run first). If t6673 lands first, t6675b rebases (one shared line in edit_bench.mjs clickRunOf). Later clicks now wait on settle: timing (152) and demand's snapshot (128) instead: T-4442's next stage.
- t6697 T-6697: Astra's code done (r-5d969881, uncommitted in tree, 5 files). b6697 (Sonnet builder, Agent tool of orch 20, 20:24) runs the plan's cold and warm timing pairs vs master; its table decides the landing. T-6698 waits for it (same seed code).
- t6646c, t6683b, t6655 etc. are world data's.
- Uncommitted, orch 20: tools/worker_messages.py question line (world data's 18:00 ask, her "sure"); TASKS.md T-6697 "Plan:" line; lane rule dropped in docs/orchestrator/track.md, tasks.md, orchestrator.md. Commit at the next landing.
- t6562 T-6562 (Astra, orch 20, 20:09): landing 7a only, with the check's five fixes (7b is T-6657). Beside t6671, no shared files.
- T-4442 bisect (b42p/b42c, read): 42ada2a77 is the cause; already handled by T-6675 (rows by its first landing, name patch by t6675b). Next stage after that: the click's own patch (notes/T-6675-plan2.md).
**Next, in order:** T-6657 (7b, after T-6562), T-6563, T-6580, T-6611, T-6668 (file its landings 2 and 3 from its plan), T-6667 (after T-6666, now landed), T-6669, T-6674. T-6685 L1 (Neon) after T-6671 lands; T-6686 before T-6688. T-6697 (T-6687 L2, Astra) and T-6698 (seed cache, Opus spike first) can start now. T-6692, T-6693 (plan; its plan goes to world data first), T-6682 need plans. T-6696 waits for world data's t6681 (worker_allowlist.py). T-6614: narrow to CrossoverInUse and ExactStopInUse (T-6666 deleted OneWayNoWay).
**Owed:** NYC figure diff covering T-6576 + T-6537 + T-6577 + T-6634 + T-6640 + T-6578 + T-6579 + T-6672 + T-6544 + T-6670 + T-6666.
**Trees kept, no agent:** t6176, t6553 (P1), t6570 (P1), t6534 (all 300+ behind: fresh worker with rebase, or file and remove). t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6611 empty for T-6611. t6305/t6431/t6438 0 MB non-worktree folders (never delete recursively).**Lead, not filed:** her North America day-640 save shows a red I5 drawn-gap banner (22 places) at load on master and t6673 alike (b6673, 12-15). Check against T-6626 (Korea 3 mm gap) and held-saves before filing.
**Watch:** works again since serve.py runs on the venv (d7f65f4ae).
**Standbys:** orch 17 came from a standby; start replacements on her next turn (`next_orchestrator.py trainworld --standby`). **Task ids:** next free T-6700. **Disk:** keep C: over 46 GB.

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md; T-6656's Python part is with Astra t6656 now). No rush: a
  missing list already reads as empty.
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
