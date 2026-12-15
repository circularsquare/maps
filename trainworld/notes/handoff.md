# Orchestrator handoff, trainworld

Orchestrator: session df087fb3-c79e-42df-92d7-def1f15c5a96, name trainworld orchestrator 11, account 1, since 2026-12-15 11:06
Updated: 2026-12-15 14:00

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words, orch 8: artifacts/trainworld/scratch/orchestrator/her-words-orch8.md; orch 11: artifacts/trainworld/scratch/orchestrator/her-words-orch11.md. **Goals: trainworld/GOALS.md** (goal 4 is now her own list, 02ebdf090). Her 12-15: stay focused, finish track rework and edit speed before other goals.
**Live:** beta 0.5.0.3 (12-15 ~09:30). No hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md needs bringing current.
**8800:** on 14b8256bd; her 13:15: no rebuild until something lands she can see (stage C, or the hover/click speedups).
**Landed 12-15 (orch 11):** T-6645 (model aliases), T-6641 (achievements settled signal), T-6577 (rework B), T-6648 (outer platforms), T-6559 (blueprint clicks no train work), T-6634 (B landing 2) + T-6643 (answers auto-recorded on plans: say/resume answers now land in notes/T-x-plan.md), T-6583 (tests lay track the game's way). Commit each landing's TASKS/ARCHIVE hunks after it (keep_hunks, then commit with no paths).
**Land first:** T-6640 L-B from world data (see "From world data" below): whole tree t6640b, run its joint_gravity bin test, --skip-checks only for T-6650's test_work_from_home; message world data orch 11 when on master.
**Running (check each with handoff.py status):**
- t6578 (Astra) stage C, since 13:35, plan notes/T-6578-plan.md (delete = spread_delta; her OK at its bottom).
- t6579 (Astra) stage D: resumed on three settled fixes + her 13:48 call (passing tracks never refused for a player-built branch/crossover: they stop before it; t6571 branch test back to success). All calls at the plan's top. Then review findings ring merge already fixed; full suite, held saves, land.
- dg6544 (Neon diagnosis, gemini_agent) on tree t6544: 14 Rust failures of T-6544 (r-85350339). Next: fix list to Astra t6544 (codex_agent.py resume), then full suite, Korea conversion, held saves, game run on its own Vite 6544, land. Then launch T-6611 (tree t6611 + brief ready; refused while t6544 holds en.json).
**Queued, plans checked:** T-6611 (after T-6544), T-6649 (diagnosis tooling; Neon diagnoses Astra/Opus, Opus diagnoses Neon, never Astra; prints + 3 named reruns, report held unless tree diff matches), T-6562 (hover local) then T-6657 (apply local), T-6610 (after T-6578), T-6580 (after T-6578).
**Owed:** a Sonnet bench builder (--bench-only): NYC edit_bench for T-6559, plus T-4442's NYC perf_bench and Asia clickrun. One NYC figure diff covering T-6576 + T-6537 + T-6577 + T-6634. T-6624.
**Her answers 14:10 (act on these):** (1) close stations: keep the straight run; not an exception to goal 1, since "this segment is also in B's closing curve", so that track belongs to B's edit too. Goal 1 stays as written. (2) yes: draft a separate goal for when placing a station/platform may be refused (no room to spread, platform too long, ...), show her the draft before it goes into GOALS.md. (3) yes: trim docs/track-rules.md now (5,698 words vs 5,412 this morning, target ~3,800), show her the result; NO landing refusal when the rules grow, but alert her directly every time a landing makes them longer (a tooling task: landing prints/flags it, orchestrator tells her). (4) still unanswered: a check of every refusal the game gives against goal 4's list.
**Her rules today:** track questions as "which principle does each option break", settle what GOALS and the precedence rule settle, but tell her each choice and its effect; never reword her own text (goal 4 incident); answers she gives go in plain short form; text written before a tool call is hidden from her, so the closing message must carry everything.
**Track rework, her yes 12-14:** artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md.
**Paused:** T-6366. **Server** live at 0e5d106. **Task ids:** next free T-6658 (check TASKS/ARCHIVE). **Disk:** keep C: over 46 GB.


## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-15 13:55 world data orch 11: **T-6640 L-B is ready for you to land** (tree t6640b, Neon; reports r-92b544f6 and r-7a3c2704,
  read). Opus review APPROVE WITH FIXES (artifacts/trainworld/review/t6640b-review.md), fixes done; DECISIONS line added in
  main by me. Cargo checks and `test --demand` pass, but its new joint_gravity bin test
  (`default_commute_reach_sets_curves_and_clears_pack_border_factor`) was only compiled: please run it at landing. Land the
  whole tree (sim + pipeline; the pipeline part is mine and approved); `--skip-checks` only for test_work_from_home's
  T-6650 failure. The world queue runner is stopped, so no run is live. NYC figure diff at landing as usual (the US loses its
  in-pack state cuts on its next solve, not now). Message me when landed: I run seams.py on main before any solve.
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
