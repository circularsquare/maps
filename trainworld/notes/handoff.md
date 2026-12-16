# Orchestrator handoff, trainworld

Orchestrator: session 04ee0b8e-0ed2-4411-96d5-206a12047f2a, name trainworld orchestrator 20, account 1, since 2026-12-15 20:05
Updated: 2026-12-15 23:05

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Her 12-15: stay focused, finish track rework and edit speed first. Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (not rewritten tonight: update it from the landings below).
**8800:** on 877d72bfb, behind master. Landed since: T-6695, T-6687, T-6699, T-6666, T-6675 (2nd), T-6563, T-6673, T-6671 (if its landing finished). Rebuild 8800 once T-6562 and T-6671 are in (player-visible: T-6666, T-6671).
**Her calls 12-15 evening (all in docs, tasks or asks):** lane rule dropped (docs/orchestrator/track.md); R9 ok, named "blueprint node" (a-44, T-6564 Context); fallback yes for lines running past their last stop (a-45, T-6705); survey yes (T-6706 done); T-5951 is P2; memory off for trainworld's tools (claude_audit.clean_env, orchestrator.md).
**Open asks:** a-2026-12-15-48 R27 wording for T-5951 (starts on her yes); a-22 (only if T-6610's builder confirms the diagonal case).
**Running (orch 20's Agent-tool builders end with its tab: it stays open until they report and passes results on):**
- T-6671: landing started 23:00 with 63 held-save pins (4 game-day-324 cascades L16/L41/L44/L54 accepted, --why names T-5951/T-6705). Check `artifacts/trainworld/finish-t6671-*.log`; if it refused, rerun the form in this session's history (--pin per save, each followed by --why). Then the NYC figure diff for it (routes move).
- T-6562 (tree t6562): code done, full Rust passes, held saves 0 failures, Neon review PASS. b6562 (Sonnet builder, orch 20) reruns the ghost+track bench (NYC, NA; master via --url 5195) after a forced WASM rebuild. Lands next (rebases onto T-6671); stop rule in notes/T-6562-plan.md.
- T-6701 (tree t6701): code done, Neon review PASS (add the owed mended-line test assertion if resumed). First bench invalid (stale shared WASM). b6701b (Sonnet builder, orch 20) reruns the Asia clickrun pair after a forced rebuild; stop rule in notes/T-4442-plan-next.md. Rebases onto T-6673 (edit_bench.mjs clickRunOf) at landing.
- T-6611 (tree t6611, Astra): building the design-round plan (stored crossover mark, save body level 16); rebases onto T-6562 and T-6671. New string "A crossover stays single track." for her review at landing.
- T-6708 (tree t6708, Astra, P1): snap_wasm.py guard so a bench never builds a tree's WASM from another tree's shared cache; says how far back benches may have measured the wrong WASM. Until it lands, any bench brief deletes the tree's app/src/wasm/full.json and touches sim/src/*.rs first (workers can't rm or touch: the orchestrator does it).
- T-5951 plan (7c0265667): Neon plan check running in orch 20's shell (-> notes/T-5951-check.md); launch after T-6671 lands and her yes on a-48.
- Master Vite on 5195 from tree m6563 (orch 20's background shell): stop it (node process naming m6563) and remove m6563 once b6562 and b6701b report.
- World data's: t6646c, t6683b, t6655 and others.
**Next, in order:** land T-6562, then T-6564 (blueprint nodes 9a; T-6702, T-6703 follow), T-6657 (7b). After T-6671: T-6705 (lines never run past their last stop; R27/D6 wording to her with its plan), T-5951. Then T-6707 (close check reads bench builders' reports; Up next), T-6269 (re-check its 3-day-old plan), T-6667, T-6698 (after T-6708), T-6704, T-6580, T-6668, T-6669, T-6674, T-6685 L1 (after T-6671), T-6686 before T-6688. T-6692, T-6693, T-6682 need plans. T-6696 waits for world data's t6681. T-6614: narrow to CrossoverInUse and ExactStopInUse.
**Lessons tonight:** the close check reads only the worker's report, so a landing whose bench ran later needs the worker resumed to copy the figures (T-6707 fixes it). TASKS.md: count ids after keep_hunks (T-6705 was committed twice, then dropped; fixed fd49ef852).
**Owed:** NYC figure diff covering T-6576 + T-6537 + T-6577 + T-6634 + T-6640 + T-6578 + T-6579 + T-6672 + T-6544 + T-6670 + T-6666 + T-6671.
**Lead, not filed:** her North America day-640 save shows a red I5 drawn-gap banner (22 places) at load on master too. Check against T-6626 and held-saves before filing.
**Trees kept, no agent:** t6176, t6553 (P1), t6570 (P1), t6534 (all 300+ behind: fresh worker with rebase, or file and remove). t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6305/t6431/t6438 0 MB non-worktree folders (never delete recursively).
**Standbys:** standby A used by orch 20 (replacement started 20:10); this handover uses the next one; start a replacement on her next turn (`next_orchestrator.py trainworld --standby`). **Task ids:** next free T-6710 (world data filed T-6709). **Disk:** keep C: over 46 GB.

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md; T-6656's Python part is with Astra t6656 now). No rush: a
  missing list already reads as empty.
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
