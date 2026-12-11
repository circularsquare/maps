# Orchestrator handoff, trainworld

Orchestrator: session 00d479dd-c42c-40ff-adbf-f8a1d351ce73, name trainworld orchestrator 11 (was "standby: trainworld A"), account 1, since 2026-12-11 11:20
Updated: 2026-12-11 11:20

## Next (what is true now; rewritten in place, history is in git)
Running (Neon workers stop at "Code written" for a review by the other model; Neon workers can't write in their scratch folder (T-6136, after the freeze): they put scripts in their notes under '## check script' and the orchestrator copies them with `venv\Scripts\python.exe artifacts/trainworld/scratch/orchestrator/extract_block.py .tw-trees/<t>/trainworld/notes/T-x.md "## check script" artifacts/trainworld/scratch/<t>/<file>`, then `gemini_agent.py say <t> "Copied"`):
- 11:20 orchestrator 11 took over. T-6152 landed (001078d57). 8800 = c04e6439, 16+ behind master.
- t6123 (T-6123 every platform priced, Neon): Opus code-written review PASS (t6123-code-written.md); resumed 12:25 for a comment fix, two timings, rebase, test --full, gates. Land on its report. T-6144 waits for it (both change platforms.rs plan_click and lines.rs passed_slots).
- t6146 (T-6146, Neon): Opus code-written review FAIL (t6146-code-written.md); resumed 11:35 to fix it and to build landing B too (T-6149 folded in and closed). Moves routes: NYC figure diff at landing (pattern artifacts/trainworld/scratch/fd6124/run.sh + scratchpad linediff). T-6150 {after:T-6146} needs a plan.
- T-6145 landed fa56ecc1e (WASM rebuilt), left open: her 1.4 cm banner unreproduced; lead in its Context.
- T-6147 LANDED 0fd3d81e6 (changelog c530). t6148 (T-6148, Sonnet tw-builder, 12:11) building. t6146's landing refused by the close check (artifacts/trainworld/review/close-check-T-6146-2026-12-11.md: rebuild.rs's own ordering copy, a counts<2 exception, t6022 fixtures changed); an Opus design round (Agent helper) writes a call at the top of T-6146-plan.md, then `gemini_agent.py resume t6146 --note` to follow it. Moves routes: NYC figure diff after landing. Then T-6150 (Neon). 8800 rebuild at master (with T-6147) started ~13:20, her yes. t6165 (T-6165 idle walking riders, Opus tw-builder 12:15) and t6167 (T-6167 badges win the click, Opus tw-builder 12:22) building; t6148 resumed (SendMessage) for her-save scan + W 4th sheet, then Neon review, then land (DECISIONS entry and changelog item are mine: its report has the wording). Planned and checked, waiting: T-6163 (after T-6148; Opus), T-6150 (after T-6146; Neon). Planner plan6164 (T-6164 bundle weight) running. T-6166 filed (ease at the zoom in view, design round, after T-6163).
- (older) t6147 rework done (r-80c83157 unread until landed; sheet artifacts/trainworld/review/t6147-tsq2.png looks right: red and yellow sit together at z15.5). Neon review FAIL (t6147-review2.md: holds() cache misses split walks; fitGroups checks unmerged spans); worker resumed 12:20 to fix both; land after its report (no re-review unless the fix is large), then start T-6148 (Sonnet) and plan T-6163. T-6164 (her bundle weight ask, Fanwood to Plainfield) is filed; it likely shares bandConstants.ts with T-6147, so plan and start it after T-6147 lands.
- (older) T-6147 HELD (tree t6147 kept, worker idle): her 12-11 Times Sq: "my main isue is that these three gaps, highlighted in cyan, are like unnecessarily wide" (artifacts/trainworld/review/her-8800-2026-12-11/times-sq-gaps-cyan.png). Neon review FAIL (t6147-review.md) not fixed. W 4th St sheet done (artifacts/trainworld/review/t6147-w4th.png): zig-zag unchanged (66 swaps both); cause is the ribbon order flip, likely track F crossing C/A twice within COINCIDE_M. diag-tsqgaps answer (notes/tsq-gaps-2026-12-11.md): land T-6147 with T-2141's pull cap removed, about 40-50 min plus Neon's FAIL findings (t6147-review.md); her yes 11:45 (a-39 answered): t6147 resumed (Opus, claude_agent) on the call at the top of T-6147-plan.md (cap removed, hold only where lines wouldn't fit on their own tracks, review findings, sheet t6147-tsq2.png). Then a Neon review before landing (Opus built it). T-6148 refiled to the W 4th St flip and splay ends; W 4th's first diagnosis is notes/sidebyside-loops-2026-12-11.md.
- Never point checks at 8800 (her 12-11): a master tree on its own Vite. Her save for Times Sq / W 4th St: artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save.
- Planned and checked (PASS WITH FIXES, the brief points at the check): T-6148 (Sonnet, 30-40 min, after T-6147 lands), T-6150 (Neon, ~90 min, after T-6146 lands; ack a-40 filed, work doesn't wait). T-6163 (shared ease per ribbon change, split from T-6148) plans after T-6147's sheet.
- Up next: T-6144 (start when t6123 lands; same functions). `upnext short` set with that reason. Opus planning helpers (Agent tool, 11:40) plan6150 and plan6148 write notes/T-6150-plan.md and T-6148-plan.md (T-6148's diagnoses the W 4th flip first); then each gets its plan check from Neon (`gemini_audit.py`, plan-check-generic.md).
- Landed 12-11 so far: T-6137, T-6141, T-6119, T-6143, T-6142, T-6114, T-6151, T-6124 (NYC: -0.007%, line 20 -24%), T-6135, T-6152, T-6162.
- Her 12-11 playtest on 8800 (0a5fb3ce2): 5 confirmed (crossover on curve, direction picked before placing, one-way loops, quad stations off a station curve, one-way stops); new: T-6141 (landed), T-6144, T-6145, T-6146/49/50 (her "only crosses are real crossovers that are deletable"), T-6147/48 (side-by-side loops and Times Sq gap), T-6151, hover arrow colour (in T-6135).
- Release: her 12-11 "no need to prepare the release yet ... it'll be a beta release so it'll be a slightly different procedure": ask her how a beta differs before release prep. World data's publishable freeze: 20261211-090028.
- Open asks: a-40 (T-6150 ack).
- Standbys: A = local_71b78452 (started 11:50), B = local_e491e2b4.
- Strings to list to her (not yet "text acknowledged"): T-6069's "Direction", "Show track direction colors", "Automatic direction", "Direction set manually"; T-6111 toolNotes.linkLoadNotice; T-6126 issues.noLapBack and brokenNoLap; T-6127 issues.turnbackNeeded; T-6080's three; T-6102's noLoopEnd.
- Leftovers: ui-building.md noLoopEnd wording (:453, :1333); protocolState.ts F_MEMBER comment (T-6112 finding 5); track rules R54/R45 kept old wording, R53 omits the return-run preference (review S10).
- **Owed:** one Sonnet bench builder (bench_hold): edit_bench + perf_bench NYC for T-6069/T-6137/T-6143 (every track sampled for chevrons), T-6076, T-6079, T-6077, T-6078, T-5683, T-6116; older: T-5971, T-5854, T-5875 edit_bench, T-5854 and T-5958 perf_bench.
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
- keep_hunks.py on TASKS.md after tasks.py moved a task block (launch, finish) can commit a duplicate or a dropped task (12-11, T-6164 twice): after staging, count the ids in `git show HEAD:trainworld/TASKS.md`.
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop loses the run's conversation: resume then fails ("no conversation"), so a spinning Gemini worker gets a new run on the same tree (counts as a try) with the diagnosis in its brief (12-08, t5777). Prefer letting a spinning run end on its own report when the diagnosis can wait.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
