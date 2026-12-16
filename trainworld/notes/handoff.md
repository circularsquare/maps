# Orchestrator handoff, trainworld

Orchestrator: session 863d603b-968e-4ba4-8adb-6ef6de7a09b2, name trainworld orchestrator 1, account 1, since 2026-12-16 01:58
Updated: 2026-12-16 04:30

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Her 12-15: finish track rework and edit speed first; aim for 3-4 track tasks at once (docs/orchestrator.md "Choosing what to start", her 12-16). Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (not rewritten since 12-15: update it from tonight's landings).
**Her day off 12-16:** she says when she leaves in the morning; on that turn top up trainworld standbys to about 6 (names A, B, C, D..., first free; `tools/ops/next_orchestrator.py trainworld --standby` prints the call, extend its name list) and tell world data to do the same. 3 standbys exist now (B, A from 23:58, C from 00:55). No session can be started from automatic turns.
**8800:** rebuilt 01:10 (98aa5b3b), far behind master. Rebuild now: player-visible since then T-6668, T-6580, T-5951, T-6669, T-6713, T-6531 (and T-6657 once landed). China's packs are out until world data's rebuild ships them (below), so China looks empty on 8800 meanwhile.
**Landed 12-16 (orch 1):** T-6714 928049839, T-6668 L1 704684508, T-6674 aac8984b3, T-6580 d7b2ebfd1, T-5951 c304f14be (86 routes pinned standalone), T-6713 dd055303c (rest to T-4442), T-6531 444369654, T-6669 e047171d3, T-6692 622d48be5 (notes-only master moves no longer restart a landing). R97 and R67 in 30 words (e687733ee; the rules gate's row limit). Track rules 5514 -> 5352 words tonight.
**Running (board max 7 shared with world data, which holds t5960l):**
- T-6657 landing (orch 1's background shell, log artifacts/trainworld/finish-t6657-*.log). Sim timing on her NA save: click 83 -> 1 ms.
- T-6667 (tree t6667, Astra): Neon review PASS, resumed for full suite and held saves. Then land (--change delete; removes E28). Holds save.rs#*.
- T-6685 L1 (tree t6685, Astra): resumed 04:15 with dg6685's two scene fixes (r-c22fcc64); full default suite next. Then land (--change refactor). L2+ are T-6688 and after; T-6686 lands before L2.
- T-6686 (tree t6686, Astra, 04:05): three duplicate tests, each proven covered by a planted fault (a balloon one uses an equivalent fault, her worker's question answered).
- T-6614 (tree t6614, Astra, 04:20): deletes CrossoverInUse and ExactStopInUse (OneWayNoWay already gone in sim).
- T-4442 plan check (Neon, gemini_audit, out notes/T-4442-check.md) of notes/T-4442-plan-next3.md (888a1e34b): on VERDICT simplest, `tasks.py upnext add T-4442`; landing 1 is TS only, about 30 min plus a 40 min Asia clickrun bench pair.
- T-6564 (tree t6564, 9a1, rebased onto 622d48be5): code fine (dg6564 r-70e393b2: empty blueprint lists cost nothing); its NYC bench pairs were on different bases with wide spread. Next: rebase t6564 onto master after T-6657, a fresh master tree (`agent-tree.mjs new`; workers can't), full WASM both (`snap_wasm.py --if-light <tree>/trainworld/sim/target <tree>/trainworld/sim/target-demand <tree>/trainworld/app`), Vites (`npx vite --port N --strictPort` in each app/), then a Sonnet bench builder (`tasks.py launch b... --bench-only`, `builder.py new`) running edit_bench from its own tree with `--url` for each, NYC 3+3 runs. Land if no row 2x worse. Then T-6710. A forced tree remove is fine when only sim/target-demand build output is dirty.
**Track queue after these:** T-6710 after T-6564; T-6705 after her yes (a-2026-12-16-7); T-6688 (T-6685 L2) after T-6685 and T-6686; T-4442 L1 after its check.
**Waiting on her:** a-2026-12-16-7 T-6705 rule wording (R27 + D6 with the step 0 counts: 13 lines on 6 saves lose today's run-past route). T-6705 plan notes/T-6705-plan.md (check fixes folded, b494a3387) builds on her yes, after T-5951 lands, Neon ~95 min. a-22 (only if T-6610's builder confirms the diagonal case).
**Next, in order:** T-6269's next step is the first-map bench vs v0.4.7.2 (perf_bench builds are the orchestrator's); T-6698 (Opus spike first), T-6704; T-6693, T-6682 need plans. Up next holds T-6269 (+ T-4442 once checked).
**To file:** (1) i18n.mjs --no-scan fails on master for existing keys (help.shiftTrack, help.autoClick, help.autoTrack missing context; trackPicture.makeAuto missing {key} in 15 languages): a small Neon translation task. (2) agent_cargo.py's core wait inside a Codex sandbox can't create cores.json.lock (t6668 12-16 00:55; orch 22 ran its suite instead).
**Owed:** NYC figure diff covering T-6576 + T-6537 + T-6577 + T-6634 + T-6640 + T-6578 + T-6579 + T-6672 + T-6544 + T-6670 + T-6666 + T-6671 + T-6611 + T-6668 + T-6674 + T-6580 + T-5951 + T-6531 (fares).
**Lessons tonight:** an idle watch line whose named task is blocked still means start the next track task with a plan. Use `finish --left T-x` without `--task T-x`. A worker's report "Fate: left" that names only the orchestrator's pins blocks `finish --task`: tell workers pins are the landing's, not left work. `finish --pin` only works when the change touches the load path; otherwise land, then `held-saves.mjs pin --wasm trainworld/app/src/wasm/track --lines <save:ids> --why ...` per save. The rules gate caps a rule row at 30 words. A bench builder's report reaches only the session that started it: write its result into the task's notes (in the tree) before finish, or the close check refuses. Bench pairs must share one master base. PowerShell 5.1 splits double quotes inside a native argument: swap them for single quotes in `--note` text.
**China packs out on purpose (world data, 12-16 02:53):** t6709-cn-build unregistered 711 China zones; packs return region by region over 6-8 h, market files at China's solve (12-17 h). Backup trainworld/data/work/pre-T6709/20261216-025359. A watch "missing: data/packs" line for China in that window is expected.
**Lead, not filed:** her North America day-640 save shows a red I5 drawn-gap banner at load on master too (seen by b6562c). Check against T-6626 and held-saves before filing.
**Trees kept, no agent:** t6176, t6553 (P1), t6570 (P1), t6534 (all 300+ behind: fresh worker with rebase, or file and remove). t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6305/t6431/t6438 0 MB non-worktree folders (never delete recursively).
**Task ids:** next free T-6717 (check TASKS.md and ARCHIVE.md; world data files in the same range). **Disk:** keep C: over 46 GB.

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
