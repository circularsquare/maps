# Orchestrator handoff, trainworld

Orchestrator: session b8ed27f0-9040-410e-816d-dc23103ad2d4, name trainworld orchestrator 1, account 1, since 2026-12-15 01:35
Updated: 2026-12-15 01:50

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words, verbatim: artifacts/trainworld/scratch/orchestrator/**her-words-orch0.md** (items 1-7, newest), then -orch21.md (1-23). Read both. She's asleep from 01:50.
**Her goals: trainworld/GOALS.md** (T4 now names the place's own limits; new T8: track rules ~3,800 words and complete, T-6609). A goal is marked achieved only by her answered ask; the close check refuses a landing that makes a goal less true.
**0.5.0.3 hotfix: she said "lets please just deploy" (12-14 23:40).** Waits only on T-6604. Plan notes/plan-0.5.0.3.md. **Freeze 20261214-114527**, never 20261214-175242 or later. T-6201, T-6176 stay OUT.
1. **T-6604 (RELEASE BLOCKER, Astra t6604):** old saves' load lost master's turnback crossovers after T-6551 (56 held-save lines rerouted). Neon code review PASS (artifacts/trainworld/review/T-6604-review.md). Approved mid-build: (a) stub_links shared by turn_step_clear and compile_stub_turns, but single ends the player linked by hand (is_link) still block; (b) load order: mend_old_cycles and relay_load_lines on the ORIGINAL joins (store_joins_ops deferred in that phase, keyed on the phase itself), then settle_old_joins, then link_broken mends only lines settling broke; retry_legacy unchanged. 01:47: day 324 still lost e4501 and e4507..4525 and 4 lines off; worker tracing each. Done when: full suite, wasm, 41-save comparison (every crossover master-before-T-6551 lays is laid; list every line past 1 m / 100 m). Then land it (sim change), and run T-6605's check on it (below).
2. **Then cut the 0.5.0.3 release branch at T-6604's landing commit** (own worktree, never the main tree; publish.md "Release prep" 2; first use), then release prep per the publish skill: snap8800, light smoke, perf_bench on three saves by a Sonnet builder with bench_hold (+T-6590), release review, translations, playtest list, start-menu line. **Her OK on new strings + changelog lines owed in one message**, then her yes, deploy.py, open-source sync.
3. **After the cut, land 0.5.0.4 work (her 00:20 yes):** T-6201, T-6176 (rebase onto T-6201), T-6462, T-6525 (Opus close check; DECISIONS replaces T-3753; close T-5218), T-6553 (her two tooltips owed; tree parked by the watch), T-6515 (her OK on strings), T-6474 (Neon review PASS; changelog: "changing track direction now warns you only when a line changes platforms"), T-6476 and T-6519 when done.
**Running (Astra):** t6604 (above). t6476 (T-6476, draw from the clicked track, T5): DONE 01:54 (r-7d973815, full suite 2,037 passed, review findings fixed, changelog t6476-1); Opus visual review running -> review/T-6476-visual.md; lands after the cut. Line 23 on her Nisu save points at missing piece 1065: in the save already, not this change (look into later). t6519 (T-6519, moved-rail check): DONE 01:41 (r-e291f55b, full suite 2,034 passed), code-written review PASS (review/T-6519-review.md); lands after the cut with R3 + R91 text; its report says complexity went up (owner shares, station snapshots), and T-6577 should share own_station_edit with the planner. t6474: done, review PASS, waits for the cut. t6605 (T-6605 held-saves check): code done; its 4 ledger runs PASSED 01:30 (scratch/t6605/orch-runs.log; workers can't take the cores lock, so I ran artifacts/trainworld/scratch/orchestrator/run-t6605-pin.ps1). After T-6604 lands: resume it for done step 4; at landing copy scratch/t6605/held-saves to artifacts/trainworld/held-saves, name the check in trainworld/CLAUDE.md, add the pinned-baseline reason to DECISIONS.
**Up next (planned, checked):** T-6556, T-6557 (share no file), T-6583: structural track, start after t6604 lands. T-6573 after T-6519 (then T-6606, T-6607). Later: T-6594, rework T-6576..T-6580, T-6610, T-6611, T-6609 (plan + Neon check committed fcd0ec787; after T-6616; lands ~4,300 words with --rest T-6334, which folds the rest after the rework), T-6608 (deletes gate, 15 min).
**t6616 (Astra, started 01:53):** T-6616, the close check asks whether docs/track-rules.md still states everything (task G of the T-6609 plan). Tooling only, no cargo.
**0.5.0.3 follow-ups filed:** T-6612..T-6615; the rest noted on T-6578/T-6579.
**Left from T-6551:** T-6603 (World Sandbox day-73 load 112 vs 65 s, accepted), T-6590.
**Sweep follow-ups (artifacts/trainworld/review/narrowed-goals-sweep-2026-12-14.md):** widen Goals of T-6311, T-6275, T-3764; fold 100 ms into T-6567, close T-4442, T-4451; LINES.md done marks; T-6411's ask; T-5275 into T-6053; T-3247's note; T-3501/T-4020; T-6391 close text; repeats.md.
**Open asks to her:** none (a-2026-12-15-6 settled by orchestrator 0 at 01:36).
**World data:** her 01:50 "we canjust resume it": world data orch 10 started eu-rest (T-6263, rq-eu-rest, 6 cores) at 01:32, 3-7 h; it ships nothing before her riders report and leaves freeze 20261214-114527 alone; it pushed master (43 commits). Release builds after T-6604 lands share the 8 cores left: plan bench_hold claims around it. Sendai (T-3325) queued after Europe. Delete scratch/bzhc/bzhc.save (a player's).
**Standbys:** A was used for this handover (now orchestrator 1); B (local_5ee80a18) is up. Start a new A on the first turn she begins with me (the app refuses a start from an automatic turn).
**Track rework, her yes 12-14 19:30:** artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md; T-6576..T-6580; closes only on zero moved rails in the add-a-track and passing-track tables (DECISIONS Track 12-15).
**Paused, resume by name later:** T-6366, T-6522, T-6542.
**Settings changer** waits for her yes in its own tab: the three skill pointers, the light smoke line.
**Server** live at 0e5d106 since 12-14 16:07, pushed. **Hotfix list for live 0.4.7.x:** T-5634, T-6286, T-6420's fault.
**Task ids:** next free is T-6612; world data files in the same range.
**Disk:** keep C: over 46 GB.
**Release leftovers:** open-source sync for 0.4.x; master sync of v0.4.7.3/0.4.7.4 updates.ts and changelog json; push tags v0.4.7.3, v0.4.7.4, v0.5.0.2 (local).
**Traps:** no commits while landing.lock is held. `--files` is one comma-separated string. Astra model id `gpt-6.3-astra`. A Gemini worker can't write outside its tree. A landing refuses files outside trainworld/. A shell whose cwd is inside a tree blocks `agent-tree.mjs remove`. `git commit -- trainworld/TASKS.md` commits tasks.py's archive moves too: commit ARCHIVE.md with it. codex_agent.py resume notes: use single quotes in PowerShell (double quotes inside a note break the arguments). Workers are refused tasks.py check and the cores lock: run those for them.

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
