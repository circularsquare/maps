# Orchestrator handoff, trainworld

Orchestrator: session 863d603b-968e-4ba4-8adb-6ef6de7a09b2, name trainworld orchestrator 1, account 1, since 2026-12-16 01:58
Updated: 2026-12-16 01:58

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Her 12-15: finish track rework and edit speed first; aim for 3-4 track tasks at once (docs/orchestrator.md "Choosing what to start", her 12-16). Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (not rewritten since 12-15: update it from tonight's landings).
**Her day off 12-16:** she says when she leaves in the morning; on that turn top up trainworld standbys to about 6 (names A, B, C, D..., first free; `tools/ops/next_orchestrator.py trainworld --standby` prints the call, extend its name list) and tell world data to do the same. 3 standbys exist now (B, A from 23:58, C from 00:55). No session can be started from automatic turns.
**8800:** rebuilt 01:10 with T-6671, T-6611, T-6701, T-6562. Rebuild again after T-6668/T-6564/T-6580/T-5951 land (player-visible: T-6668, T-6580, T-5951).
**Landed 12-15/16 night (orch 22):** T-6707 + T-6708 (1f3b10a68, 81d43d135), T-6696 (224d3a62e), T-6701 (e3c173008), T-6611 (f24b433ef), T-6562 (61d67230f). Pushed 430dc44a7.
**Running:**
- T-6668 first landing (`finish t6668 ... --left T-6668 "D6's update retries and v0.4 turning" --pin korea-1737:125,151,152 --why "T-6668: her 12-15 yes, R76 removed; old rings load as saved"`), log scratch finish6.txt of orch 22 / artifacts/trainworld/finish-t6668-*.log. Track rules lose R76 and E26's old-save clause (5514 -> 5469 words): tell her. T-6668 stays open for landings 2 and 3.
- T-5951 (tree t5951, Astra): building after diagnosis r-db6b6067. Mid-build calls on its plan: R27 unchanged, no new row (her 00:30); T6111 test compares live node ids (check trial allocations aren't a new leak); T6543: mirrored-stretch switch = outermost legal shunt start (nearest the reversal point), one shared step, no fallback. Code-written review (Neon) when it reports.
- T-6580 (tree t6580, Astra): held-save stop rule hit (korea-1737 piece 1262 off 29.7 mm after the linked-end migration, r-e3734c44). Neon diagnosis dg6580 running (brief artifacts/trainworld/scratch/orchestrator/dg6580-brief.md); then resume t6580 with it. Save level 98; T-6564 also adds a save block: second to land rebases and takes the next free one.
- T-6564 (tree t6564, Astra, 9a1): done r-c589abea (full Rust 2129 pass, held saves 0 failures). Neon review PASS. Bench b6564 (Sonnet, orch 22's Agent tool) one NYC edit_bench on the new build; then land (rebase onto T-6668 first). T-6710 (9a2) follows.
- T-6713 (tree t6713, Astra): code done, Neon review PASS. Bench b6713 (Sonnet, orch 22's Agent tool, ends with orch 22's tab) Asia clickrun pair vs master tree m6713 on 5195 (orch 22's background Vite). When it reports: stop that Vite (node process naming m6713), `git -C .tw-trees/m6713 checkout -- trainworld/app/src/game/`, remove m6713, release b6713, land T-6713 if the stop rule is met.
- T-6674 (tree t6674, Astra, orch 1, 02:00): landing 2 of notes/T-6672-plan.md (addtrack.rs station_* functions, passing.rs). Code-written review: Neon.
- T-6657 (tree t6657, Astra, orch 1, 02:01): landing 7b of notes/T-6562-plan.md (world/impact.rs affected_lines). Needs the plan's bench (tree vs master, her North America save) before landing.
- p6669 (Opus planner, orch 1's Agent tool): folds T-6669-check.md's five gaps into notes/T-6669-plan.md. Then commit the plan and launch T-6669 (Astra; lines.rs functions: check overlap with t6564/t6668). Ack a-2026-12-16-8 filed for its two visible points.
**Track queue after these:** T-6667 once T-6580 (net.rs Network) and T-5951 (wasm/turns.rs) land; T-6710 after T-6564; T-6705 after T-5951 and her yes; T-6669 when its plan is committed.
**Waiting on her:** a-2026-12-16-7 T-6705 rule wording (R27 + D6 with the step 0 counts: 13 lines on 6 saves lose today's run-past route). T-6705 plan notes/T-6705-plan.md (check fixes folded, b494a3387) builds on her yes, after T-5951 lands, Neon ~95 min. a-22 (only if T-6610's builder confirms the diagonal case).
**Next, in order:** T-6667 when T-6580 frees net.rs Network (brief: T-6671 removed turns.rs spot_along and drop_spot, form in artifacts/trainworld/scratch/orchestrator/t6667-brief.md); T-6710 after T-6564; T-6269's next step is the first-map bench vs v0.4.7.2 (perf_bench builds are the orchestrator's); T-6698, T-6704, T-6685 L1, T-6686 before T-6688. T-6692, T-6693, T-6682 need plans. T-6614: narrow to CrossoverInUse and ExactStopInUse.
**To file:** (1) i18n.mjs --no-scan fails on master for existing keys (help.shiftTrack, help.autoClick, help.autoTrack missing context; trackPicture.makeAuto missing {key} in 15 languages): a small Neon translation task. (2) agent_cargo.py's core wait inside a Codex sandbox can't create cores.json.lock (t6668 12-16 00:55; orch 22 ran its suite instead).
**Owed:** NYC figure diff covering T-6576 + T-6537 + T-6577 + T-6634 + T-6640 + T-6578 + T-6579 + T-6672 + T-6544 + T-6670 + T-6666 + T-6671 + T-6611 + T-6668.
**Lessons tonight:** an idle watch line whose named task is blocked still means start the next track task with a plan (T-6711 closed: reminders worked, the orchestrator under-acted). `codex_agent.py say`/`resume` commits the plan to master: avoid while a landing runs. Use `finish --left T-x` without `--task T-x`.
**Lead, not filed:** her North America day-640 save shows a red I5 drawn-gap banner at load on master too (seen by b6562c). Check against T-6626 and held-saves before filing.
**Trees kept, no agent:** t6176, t6553 (P1), t6570 (P1), t6534 (all 300+ behind: fresh worker with rebase, or file and remove). t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6305/t6431/t6438 0 MB non-worktree folders (never delete recursively).
**Task ids:** next free T-6714 (check TASKS.md and ARCHIVE.md; world data files in the same range). **Disk:** keep C: over 46 GB.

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
