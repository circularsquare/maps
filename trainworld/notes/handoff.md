# Orchestrator handoff, trainworld

Orchestrator: session 9a400cf9-3fa6-45b3-990f-318061f23aef, name trainworld orchestrator 8 (was "standby: trainworld A"), account 1, since 2026-12-11 08:48
Updated: 2026-12-11 09:57

## Next (what is true now; rewritten in place, history is in git)
Running (Neon workers stop at "Code written" for a review by the other model; Neon workers can't write in their scratch folder (T-6136, after the freeze): they put scripts in their notes under '## check script' and the orchestrator copies them with `venv\Scripts\python.exe artifacts/trainworld/scratch/orchestrator/extract_block.py .tw-trees/<t>/trainworld/notes/T-x.md "## check script" artifacts/trainworld/scratch/<t>/<file>`, then `gemini_agent.py say <t> "Copied"`):
- t6114b (T-6114 structural ends, Neon): Opus code-written review PASS (artifacts/trainworld/claude-reviews/t6114b-code-written.md); resumed 09:50 to fix nits, rebase, run --full. Two tests failed in its first full run: told to stop and report if they still fail.
- t6124 (T-6124 wrong-way price, Neon, moves routes): Code written; Opus review running into artifacts/trainworld/claude-reviews/t6124-code-written.md: read its VERDICT, then `gemini_agent.py resume t6124 --note "review findings: <path>; fix, rebase, run test --full and gates, report"`. NYC figure diff at landing.
- t6135 (T-6135 Direction clicks + her hover-arrow colour, Neon): building; told to rebase onto T-6143 (blueprintBox.ts onUp is its) and fix only its test's setup (agreed_way is right).
- t6147 (T-6147 shared ribbon middle, Opus via claude_agent.py, 09:56): plan's top has the check's three fixes; her save artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save.
- t6142 (T-6142 landing retry guard, Neon tooling, 09:56): plan's top has the check's four fixes.
- t6151 (T-6151 tooltip shortcut marking on player names, Opus via claude_agent.py, 09:57, trivial).
- 8800 rebuild at c04e64396 started 09:55 (her ask: once T-6119 + T-6141 land): carries T-6119, T-6141, T-6143, T-6137, T-6138. Tell her what to try when it's up.
- Up next: T-6146 (A; B = T-6149, C = T-6150, chained), T-6123, T-6144, T-6145. Track lane is full (t6114b structural, t6124 routes, t6135): start the next track task when one lands.
- T-6148 {after:T-6147}: needs a plan (diagnose the W 4th St order flip first, then her no-quick-swap rule; pull cap dropped by our call, a-28 answered).
- Landed this session: T-6137 (a5acd68e3), T-6141 diagnosis (a946f2257) and fix (d6a13bc87), T-6119 (aec30a1ff), T-6143 (f1e0d6b2f). NYC figure diffs for T-6138 and T-6119: no change.
- Her 12-11 playtest on 8800 (0a5fb3ce2): 5 confirmed (crossover on curve, direction picked before placing, one-way loops, quad stations off a station curve, one-way stops); new: T-6141 (landed), T-6144, T-6145, T-6146/49/50 (her "only crosses are real crossovers that are deletable"), T-6147/48 (side-by-side loops and Times Sq gap), T-6151, hover arrow colour (in T-6135).
- Release: her 12-11 "no need to prepare the release yet ... it'll be a beta release so it'll be a slightly different procedure": ask her how a beta differs before release prep. World data's publishable freeze: 20261211-090028.
- Open asks: a-27 (T-6144 ack).
- Standbys: A = local_6416b494 (started ~09:20), B = local_e491e2b4.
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
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop loses the run's conversation: resume then fails ("no conversation"), so a spinning Gemini worker gets a new run on the same tree (counts as a try) with the diagnosis in its brief (12-08, t5777). Prefer letting a spinning run end on its own report when the diagnosis can wait.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
