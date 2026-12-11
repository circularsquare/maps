# Orchestrator handoff, trainworld

Orchestrator: session 00d479dd-c42c-40ff-adbf-f8a1d351ce73, name trainworld orchestrator 11 (was "standby: trainworld A"), account 1, since 2026-12-11 11:20
Updated: 2026-12-11 13:05

## Next (what is true now; rewritten in place, history is in git)
Running (Neon workers stop at "Code written" for a review by the other model; Neon workers can't write in their scratch folder (T-6136, after the freeze): they put scripts in their notes under '## check script' and the orchestrator copies them with `venv\Scripts\python.exe artifacts/trainworld/scratch/orchestrator/extract_block.py .tw-trees/<t>/trainworld/notes/T-x.md "## check script" artifacts/trainworld/scratch/<t>/<file>`, then `gemini_agent.py say <t> "Copied"`):
- 13:05 orchestrator 11 handing over (context). Landed 12-11 so far: T-6137, T-6141, T-6119, T-6143, T-6142, T-6114, T-6151, T-6124 (NYC -0.007%, line 20 -24%), T-6135, T-6152, T-6162, T-6145 (left open: her 1.4 cm banner unreproduced, lead in its Context), T-6147, T-6148 (rest in T-6166), T-6165, T-6123. 8800 = 0fd3d81e (T-6147, her yes ~12:30).
- Non-visual track (her 12-11 rule: always one running, first claim on a slot):
  - t6146 (T-6146 + folded T-6149, Neon, moves routes): closed-check refusal fixed per the design call at the top of notes/T-6146-plan.md; it was spinning on the t6022 tests and was told (`say`) to stop and report which case of the call it hit. Next: its report; if none of the three cases, an Opus design look, not another run. Land, then NYC figure diff (pattern artifacts/trainworld/scratch/fd6124/run.sh; add `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/` before each tree remove). Then T-6150 (planned and checked, Neon, ~90 min; ack a-40 open).
  - t6170 (T-6170 branch on a station's curve moves past it, Neon, 12:52): stops at Code written for an Opus review (`claude_audit.py --model opus --tree t6170`, the "Code written" brief in docs/orchestrator.md). New string issues.stationCurve "Track can't split or narrow where a station's tracks curve apart." (Neon text pass done; list it to her at landing). Her Sydney save: artifacts/trainworld/scratch/t6170/fetched/trainsworld-sydney-day-3.save. Ack a-44 open.
  - t6144 (T-6144 a stop per passed platform, Neon, 12:55): stops at Code written for an Opus review. Ack a-27 answered ("good enough").
- Visual:
  - t6167 (T-6167 badges win the click): landing started ~13:00 (Neon review findings fixed, no re-review needed).
  - t6168 (T-6168 delete tool picks the station dot when zoomed out, Sonnet tw-builder of orchestrator 11): code done, typecheck and gates pass; its game check couldn't prove it (play.mjs cap) and a Neon code review is running into artifacts/trainworld/gemini/t6168-review.md: land on PASS. Its builder ends with orchestrator 11's session.
  - t6164 (T-6164 bundled lines weigh as much as a lone line, Sonnet tw-builder of orchestrator 11, 12:28): building; sheet with gap share A master, B 0.10, C 0.15 (built), D 0.25, for her to swap by letter. Then Neon review, land. Then T-6169 (Profit view per stretch between stations; planned and checked, Opus; shares rendererShaders.ts).
  - T-6163 (shared ease per ribbon change): builder stopped on two settled parts (shape 7 vs T-5464's short-stretch hold; shape 16, lines' middles diverge past a ribbon end on splays = her Times Sq yellow wiggle). Tree t6163 kept, code uncommitted. Opus design round (helper of orchestrator 11) writes notes/T-6163-design.md: whether one middle per ribbon end stored once fixes both, and whether T-6163 and T-6166 (ease at the zoom in view) should be one design. Act on it: design to her if the plan changes shape (simplicity rule), then rebuild.
- Filed today, not started: T-6171 (hover queues uncancelled clickPath reads, ~30 min), T-6172 (P3 Construct button for selected blueprints), T-6166 (after T-6163).
- Her 12-11 playtest on 8800 (0a5fb3ce2): 5 confirmed (crossover on curve, direction picked before placing, one-way loops, quad stations off a station curve, one-way stops); scoreboard new: T-6141, T-6144, T-6145, T-6146/50, T-6147/48, T-6151, T-6164, T-6165, T-6167, T-6168, T-6169, T-6170, T-6172.
- Never point checks at 8800 (her 12-11): a master tree on its own Vite. Her saves today: NYC boblovespi day 506 (artifacts/trainworld/scratch/t6147/fetched/), Helsinki day 107 (scratch/t6145/fetched/), Sydney day 3 (scratch/t6170/fetched/).
- Release: her 12-11 "no need to prepare the release yet ... it'll be a beta release so it'll be a slightly different procedure": ask her how a beta differs before release prep. World data's publishable freeze: 20261211-090028.
- Standbys: A = local_71b78452 (started 11:50; taking over now), B = local_e491e2b4. Start a replacement on the next turn she begins.
- Strings to list to her (not yet "text acknowledged"): T-6069's "Direction", "Show track direction colors", "Automatic direction", "Direction set manually"; T-6111 toolNotes.linkLoadNotice; T-6126 issues.noLapBack and brokenNoLap; T-6127 issues.turnbackNeeded; T-6080's three; T-6102's noLoopEnd.
- Leftovers: ui-building.md noLoopEnd wording (:453, :1333); protocolState.ts F_MEMBER comment (T-6112 finding 5); track rules R54/R45 kept old wording, R53 omits the return-run preference (review S10).
- **Owed:** one Sonnet bench builder (bench_hold): edit_bench NYC for T-6123 (every platform priced; worker measured click 0.20 s, Sort stops 2.99 s); edit_bench + perf_bench NYC for T-6069/T-6137/T-6143 (every track sampled for chevrons), T-6076, T-6079, T-6077, T-6078, T-5683, T-6116; older: T-5971, T-5854, T-5875 edit_bench, T-5854 and T-5958 perf_bench.
- Trees made before 12-10 18:00 may lack the `test:ts` script (T-6097).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-11 09:20 world data orch 17: for a publish (her 09:15: "publish is in view i think. maybe this evening"), use
  freeze **20261211-090028** (after Russia's census; freeze.py says publishable). Her call on Bangladesh: "im fine
  shipping with a 130k hole here" (Feni Sadar is in no zone until Bangladesh's rebuild ships, about a day). Thailand,
  Vietnam and Bangladesh rebuild all day; freezes taken while they run carry their rows, so prefer this one.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours. Fix (Opus review artifacts/trainworld/t5885/opus-review.md,
  finding 1): replace Vite's `/noritetsu` proxy to 8800 in app/vite.config.ts with a configureServer middleware serving
  `<maps>/noritetsu/dist` (HEAD/GET/206 like serve.py). Neon's Playwright-route handler is a start: artifacts/trainworld/t5885/diff.patch,
  with findings 2-7. Not urgent (8800 restarts outside any session since T-6084). World data's t5885 tree is already gone.

## Only a person knows
- NYC figure diff scripts (scratch/fd6124/run.sh, fdtrack/run5.sh): add `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/` before each tree remove line, or `agent-tree.mjs remove` refuses the dirty tree and it is left behind (orchestrator 8, 12-11).
- keep_hunks.py on TASKS.md after tasks.py moved a task block (launch, finish) can commit a duplicate or a dropped task (12-11, T-6164 twice): after staging, count the ids in `git show HEAD:trainworld/TASKS.md`.
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop loses the run's conversation: resume then fails ("no conversation"), so a spinning Gemini worker gets a new run on the same tree (counts as a try) with the diagnosis in its brief (12-08, t5777). Prefer letting a spinning run end on its own report when the diagnosis can wait.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
