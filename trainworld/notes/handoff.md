# Orchestrator handoff, trainworld

Orchestrator: session ede69081-2b4b-45e3-bdc5-7a1f01162061, name trainworld orchestrator 8, account 1, since 2026-12-15 08:44
Updated: 2026-12-15 08:44

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words: artifacts/trainworld/scratch/orchestrator/her-words-orch0.md (1-7), -orch21.md (1-23). She has been asleep since 01:50 and said nothing to orchestrator 4.
**Goals: trainworld/GOALS.md.** A goal is marked achieved only by her answered ask.
**0.5.0.3 READY FOR HER (publish waits for her yes, never overnight).** Release branch tw/rel0503 (.tw-trees/rel0503) tip 088e66b52, freeze 20261214-114527; 8800 serves it. Smoke passed, bench nothing 2x, release review hold fixed (T-6619). Her message is ready: scratch/orchestrator/morning-0503.md (strings review/strings-0.5.0.3.md, playtest review/playtest-0.5.0.3.md, start-menu line "update v0.5.0.3: nearby tracks stay put when you add or delete track, save fixes", Belgrade +10% memory). At publish (in .tw-trees/rel0503, `publish` skill): changelog.py line + publish, translations, deploy.py, perf_bench published, open-source export, merge tw/rel0503 to master.
**Open asks:** a-2026-12-15-8 (publish yes), -9 (0.5.0.3 text + start line), -10 (Belgrade memory), -11 (bench-only builders trip the retry count and file claims), -13 (ack: old saves load station track exactly as saved; kink kept as saved unless she says).
**Landed today by orchestrator 4:** T-6525 1c0a45682 (fares symmetric; NYC figures identical), T-6556 5d228e1cd, T-6557 ff189f52a (NA money refresh 91.5 -> 1.5 ms), T-6622 188363751 (bench harness re-centres on a covered point), T-6542 e25023e31 (NYC figures identical), T-6462 42ada2a77, T-6543 72f9bcac4 (A bubble; strings for her below), T-6481 6f329b64f. Master pushed at 42ada2a77.
**Strings for her (T-6543, landed):** new "A", "Any platform", "Turn back on any platform", "Remove the stop", "Trains use any platform here" (screens review/T-6543-any.png, -picked.png). T-6518 will remove "Too close to a station for its tracks to come back together.". T-6515's 4 strings owed before 0.5.0.4 publishes.
**Running:**
- T-6518 LANDED 79c3c8072 (old saves load ramps and pushes exactly as saved; piece 531's 7.9 m move filed T-6628). T-6561 LANDED a79f1ecb6 (changelog c681). Archive moves committed efbce2566.
- t6576 (Astra) resumed ~09:05 with d6576's diagnosis (review/T-6576-diagnosis.md): fix F1 (holds_own_shift slot order) and F2 (EndFrame::Drawn reads own end) first; class A expectation changes approved by me (plan: no edit copies a push), t5230 PlatformRoom{meets: Shift} for now, t5399 treated as a fault (ramp blend only over ramp length); piece 83's 21.9 cm move is a fault. Launch said RECONSIDER WORKFLOW + NOTIFY ANITA (2 runs on the tree): told her.
- **0.5.0.3 PUBLISHING (her yes 12-15 ~08:55: "i think we are good to deploy"; text OK, memory fine).** Changelog entry + line committed on tw/rel0503 (master's reviewed wording copied by scratch/orchestrator/rel_changelog.py). rel0503 (Neon, T-6631) translating 18 keys x 15 languages in .tw-trees/rel0503 (brief-t6631.md). Then: freeze.py keep 20261214-114527, freeze.py build on rel0503, deploy.py --channel beta --dry-run / --smoked --version v0.5.0.3, website push, --verify --page, perf_bench published, open-source export, merge tw/rel0503 to master (master's next.json minus c658-c671, which v0.5.0.3.json holds), release-timings row.
- Her 12-15: "weird curvature" on two tracks drawn off a station as a double-track crossover: "not really something to worry about... fine to ignore". No task.
- T-6577 plan written (notes/T-6577-plan.md: local, not structural; landing 1 ~90 min Astra; landing 2 to file {after:T-6577} ~50 min, own_station_edit to net/spread.rs). Neon plan check running (log scratch/orchestrator/check-t6577.log -> notes/T-6577-check.md).
- t6537 (Astra) resumed 08:57 on Landing 1 without riders staying on (split as T-6632, settled at the plan's top).
- t6633 (Astra, tree t6633, tasks.py#*) since 08:58: bench-only launch flag (her yes to a-2026-12-15-11).
- T-6559 queued: shares service/build.rs#same_build with t6537, so it starts after T-6537 lands.
- T-6623 LANDED 7048c5eee (bench fix); left on the task: three NYC edit_bench --only pieces runs on master (a Sonnet bench builder, after the publish upload).
- t6576 08:44 reported r-53bb77a6: Code written but full Rust suite 27 failed (grouped in its tree's notes/T-6576.md), stopped per the named-test rule; next is a diagnosis before any rerun (orchestrator 8). Gate is for the next master publish (0.5.0.4): T-6518 is not on tw/rel0503, so 0.5.0.3 does not wait on it. Was: t6576 (Astra, T-6576 landing 1 only, brief scratch/orchestrator/brief-t6576.md). Code written (r-9e3caabf); 6 branch_off_a_station Lengthen(280) rows now refused (PlatformRoom at the junction); those rows are new in this landing and the plan's "All Laid" was wrong at the 30 m joint (lengthening runs 10 m past the turnout), so I told it the six rows expect PlatformRoom; then Done commands and report.
- T-6522 LANDED 7a87c79ac by orchestrator 4 (WASM rebuilt, tree removed; track rule R94, not R89; complex-end sub-test removed, notes/T-6522.md). Orchestrator 4 is done.
**Next to start, in order:** T-6537 after T-6522 (brief scratch/orchestrator/brief-t6537.md), T-6559 after T-6522 (plan + check committed; brief: approve the seven test expectation changes in the plan as following from her 11-25 T-4272 call), T-6625 after T-6576. T-6583 held until t6522 lands (fix its plan's Production files paths first; brief scratch/orchestrator/brief-t6583.md). T-6623 (bench reorder step fix, P2), T-6624, T-6626, T-6627 (Astra sandbox: core hold and git checkout) filed.
**Bench pattern that works:** one Sonnet builder per tree (tasks.py launch <name> --task T-x --tree <tree> --model sonnet --trivial "bench run only" --files 'trainworld/tools/edit_bench.mjs#busyOn' (second one #boost) --diagnosis "..."; builder.py new; Agent call), master side on a fresh `agent-tree.mjs new <name>` tree; a builder's node scripts must sit in scratch/<tree>/. Astra workers can't run bench_hold (T-6627). Before removing a bench tree: `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/ trainworld/notes/edit-ledger.jsonl`.
**World data:** world data orch 10 runs eu-rest (T-6263) and Indonesia waves; it leaves freeze 20261214-114527 alone.
**Track rework, her yes 12-14 19:30:** artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md; T-6576..T-6580; closes only on zero moved rails in the add-a-track and passing-track tables.
**Paused, resume by name later:** T-6366.
**Settings changer** waits for her yes in its own tab: the three skill pointers, the light smoke line.
**Server** live at 0e5d106 since 12-14 16:07. **Hotfix list for live 0.4.7.x:** T-5634, T-6286, T-6420's fault.
**Task ids:** next free is T-6630; world data files in the same range. T-6629 (P2, world-tooling: a parked row's group is left unsolved) filed 12-15 for world data.
**Changelog to commit:** c678 (Sendai's Senzan Line stops at Toshogu, T-3325 shipped 06:30, world data's) sits uncommitted in changelog/next.json; fold it into the next changelog commit.
**Disk:** keep C: over 46 GB.
**Release leftovers:** open-source sync for 0.4.x; master sync of v0.4.7.3/0.4.7.4 updates.ts and changelog json; push tags v0.4.7.3, v0.4.7.4, v0.5.0.2 (local).
**Traps:** no commits while a landing runs. `--files` is one comma-separated string. Astra model id `gpt-6.3-astra`. A landing refuses files outside trainworld/. `git commit -- trainworld/TASKS.md` commits tasks.py's archive moves too: commit ARCHIVE.md with it. codex_agent.py notes: single quotes in PowerShell, no double quotes inside. gemini_agent.py say: no `## ` or other odd tokens in the text. Workers are refused tasks.py check and the cores lock. The close check needs a speedup's figures in the tree's notes/T-x.md (builder reports are not read). A builder's Agent hand-back is not on the board, so finish reads the older worker's "Fate: left": file it first with `reports.py add --name <b> --text-file <f> --task T-x --kind claude` (T-6522, 12-15).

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
