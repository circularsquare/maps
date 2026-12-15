# Orchestrator handoff, trainworld

Orchestrator: session 60eae5d2-358b-4f92-ad93-b02979570e42, name trainworld orchestrator 15, account 1, since 2026-12-15 15:41
Updated: 2026-12-15 16:13

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words: artifacts/trainworld/scratch/orchestrator/her-words-orch11.md (orch 11) and this block (orch 13). **Goals: trainworld/GOALS.md.** Her 12-15: stay focused, finish track rework and edit speed before other goals.
**Live:** beta 0.5.0.3 (12-15 ~09:30); the live game is 0.4.7.4. No hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (rewrite it as things land).
**8800:** on c2ffa0f85 (stage D in), built 16:40 by orch 15. Rebuild again once T-6544 lands (save level 96). She is out ~15:00 for a few hours; "lets not make any drastic changes while im still outside".
**Landed 12-15 (orch 13):** T-6640 L-B, T-6658 + T-6663 (landing prints rule rows and words when they grow: tell her each time), T-6649 (diagnosis runs), T-6578 (stage C), T-6579 (stage D, 4f6327a5c: track rules 118 -> 120 rows, 5,715 -> 5,817 words; orch 13 told her). Commit each landing's TASKS/ARCHIVE hunks after it (keep_hunks, then commit with no paths).
**Her calls today (orch 13):**
- Goal Track 8 counts rules, 30% fewer than 118 (f74ce0ca3). A landing may add a rule the page already needed; she is told each time (DECISIONS Track 12-15). Anything broader (T-6676, changing the close check) waits for her look at home. Planner brief asks plans to avoid new rules (artifacts/trainworld/scratch/orchestrator/planner-brief.md, her OK).
- Goal Track 9 lists when a station may be refused (fb9b8d0b7). T-6661 (P2), T-6660 (5 m check, P4).
- Rule removals: her picks T-6664..T-6671 (+ cand 10 in T-6483). T-6664 (docs only, includes E36 reworded "every run stands for the line's turnaround at its end, reversing or looping") can start now that stage D landed.
- Passing tracks: keep the button as a thin wrapper over adding tracks. Plan checked: T-6672 (L1, one laying function, after T-6579) then T-6674 (L2). Plan top notes: joints stop not refuse; judge folding R97/R98 into one.
**T-6544 resumed 17:2x on her yes (a-38: "yes new end loops start both ways"):** t6544 makes new end loops start like circles (close_way, R62), rebases, full suite, held-saves. Land with `--task T-6544,T-6677` (T-6677 done by it). Her yes to a-34 too (passing tracks refused on tight curves, T-6672). Her 12-15 evening OK (a-39): rules approved at planning, never blocking a landing; written in docs/orchestrator/agents.md "Track rules are approved at planning" (uncommitted until T-6675's landing ends), Landing order: t6680 -> rebase+land t6676 -> t6672 (refused by the close check on T8 for the tight-curve refusal she approved, a-34; T-6676 removes that refusal) -> t6544. T-6679 plan written (notes/T-6679-plan.md), Neon plan check running -> notes/T-6679-check.md; then launch Astra. T-6676 code done (r-038d9246): it shares checks/agent-tree.mjs with t6680, so land t6680 first, then `agent-tree.mjs rebase t6676`, resume t6676 to verify if it conflicts, then land (tooling: no review). Also started T-6680 (Astra, trivial: held-saves pins only at landing) and planner p6679 (Opus helper, T-6679: the watch names only what can start or land). Standby started 17:3x (local_6e1629a1). Save level 96 (tell her a save made after may not load if reverted). Korea L93: orch 15 pinned it early from t6544's tree, which failed held-saves for other trees (t6672); being undone (pin from master's WASM, 16:5x). At T-6544's landing pin L93 again from its rebased tree (`held-saves.mjs pin --lines <korea save>:93 --wasm <tree>/trainworld/app/src/wasm/track`) when the landing's held-saves step fails on it. Then: T-6562 (hover local), T-6580, T-6563 (map redraw) all overlap its files and were refused at launch. Start them as soon as it lands; T-6611 after it too. Its out-of-scope I5 seam case (station at an arc's auto split) goes in notes/T-6544.md "Seen, not fixed": file it and check on master.
**Asia click slowdown:** confirmed 42ada2a77 (T-6462) adds rows + name patch waits to later clicks (bench pair b42p/b42c). Fix T-6675: plan checked and fixed (9430aa3c4), Up next. Also an older ~1 s "post" delay on both builds: T-4442.
**T-6624 closed (orch 15):** the Queens I3 is edit #349 edgesTracks edges 1720/1721 tracks 2 (preview, piece 1720 rail 1.2 m), noted on T-6611 as the likely same cause. T-6578 holds on Berlin Central (artifacts/trainworld/review/b6624-berlin-after.png). b6624 tree removed.
**Running (orch 15):** T-6675 code done (report r-3b4cd497): Neon review -> artifacts/trainworld/review/T-6675-review.md, and b6675 (Sonnet builder, Agent tool of orch 15) timing Asia clickrun + NYC stop on tree t6675; land after both. Also T-6672 code done (r-6d6e48b3, Fate left only on the L93 pin): Neon review -> artifacts/trainworld/review/T-6672-review.md; once the L93 undo finishes, resume t6672 to rerun held-saves. T-6674 after it.
**Landed (orch 15):** T-6664 (30a7f8af5): track rules 120 -> 117 rows, 5,817 -> 5,697 words; told her. Filed T-6677 (her ask a-38), T-6678, T-6679 (tooling, P3). TASKS/ARCHIVE hunks uncommitted. t6646 is world data's (world-tooling).
**Up next:** T-6611, T-6563 (plus T-6562 at lane head). Lane: at most 3 structural track tasks.
**Owed:** NYC figure diff covering T-6576 + T-6537 + T-6577 + T-6634 + T-6640 + T-6578 (+ T-6579).
**Open asks:** see asks.py list (station-only Add a track a-35, tight-curve ack a-34, single-to-double a-22).
**Her rules today:** never reword her own text; answers in plain short form; the closing message carries everything; track questions as "which principle does each option break".
**Standbys:** standby A was used by orch 15 (15:41); 'standby: trainworld B' remains. Start a new standby on the next turn she begins (`next_orchestrator.py trainworld --standby`).
**Paused:** T-6366. **Server** live at 0e5d106. **Task ids:** next free T-6677. **Disk:** keep C: over 46 GB.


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
