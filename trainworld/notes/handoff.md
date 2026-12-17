# Orchestrator handoff, trainworld

Orchestrator: session a4fd7773-c153-4073-9ec2-6e2467ab0f2f, name trainworld orchestrator 15, account 1, since 2026-12-17 15:27
Previous: session d2a34066-9f6d-4d4c-b726-8fa21ba9cfa8, name trainworld orchestrator 13, handed over 2026-12-17 15:27, finishing in-flight work
Updated: 2026-12-17 15:27

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. Next is 0.5.0.4, the next BETA (her 12-17: 0.5 replaces live only once the beta has been out a while with few complaints): notes/plan-0.5.0.4.md (aim updated, table stale). Bar for replacing live: the exit list plus memory (a-2026-12-17-17). Speed: she judges by feel on 8800 vs live.
**8800:** 508141ba5 (rebuilt 15:16): T-6820, T-6822, T-6824, T-6825, T-6827, T-6483, T-6807 part, T-6877. `?published=1` runs exactly what live runs. Her speed test there is pending.
**Model split (her 12-17, docs/orchestrator.md):** all sim/ work, track included, to Neon; Astra keeps app, UI, tooling and mixed tasks.
**Cores:** world data asked main to keep claims to about 8 until about 16:45 (US rebuild rq t6814-us-build). It has the nine US metros' packs, NYC included, OFFLINE until it finishes; world data messages when they're back. A US save opened in a tree fails until then.

**Running (adopt from the board):**
- T-6888 (P1, world data is BLOCKED on it: first visit opens over HOME_CITY, not Manhattan) Astra t6888 since 15:26, trivial. Land it at once and tell world data (local_604b38ef); delete its line under "From world data".
- T-6632 L1 (riders stay on at a carry-on end, trips), Neon t6632 Fate done (r-3aff7ed2). Opus code review running in orch 13's shell, out artifacts/trainworld/claude/t6632-review.md (if missing, rerun: claude_audit.py --tree t6632 --brief artifacts/trainworld/scratch/orchestrator/review-t6632-brief.md --out <same> --model opus). On PASS: finish t6632 --change fix, then the NYC figure diff (landing.md; wait for NYC packs), then launch T-6875 (brief ready: artifacts/trainworld/scratch/orchestrator/brief-t6875.md; shares intercity/api.rs and kernel/tests.rs with t6632, so only after) and T-6855 (L2 boarding, in notes/T-6632-plan.md).
- T-6834 (dim stop circle) Astra t6834: full suite 1033 pass; resumed 15:2x to screenshot on a fresh EU scene (both Berlin day-48 saves load with 0 lines in a tree's hosted game, lastLoad from file, converted false: look into separately). Then Opus visual review + Neon text review of "Stopping here needs this one-way track reversed", then land. Clash: protocolEdits.ts also in t6668b: land t6834 first, tell t6668b to rebase.
- T-6318 L1 (tram and train snap beside each other) Neon t6318 since 15:16 (~90 min).
- T-6668 L2 (updates stop retrying old lines) Neon t6668b since 15:22 (~60 min), plan notes/T-6668-plan-L2.md. L3 (v0.4 turning goes) next: T-6876 counted 7 of 1,053 lines on 0.4.x saves (0.7%), under her 2% bar (a-2026-12-17-53); easy fixes for those lines still wanted (table artifacts/trainworld/scratch/m6876/table.md).
- Opus design round on T-6823 (her: automatic, "looks the same as a double"): one placer for side-by-side tracks vs the planned second path; subagent in orch 13's session, out notes/T-6823-design.md. Put both options to her in plain words, with lists.
- World data's t6845, t6846 are theirs.

**Waits on her:** a-2026-12-17-63, R66 in plain words, A or B (T-6821 plan committed on her plain-segments model, ~90 min Neon, launches on her pick; 8-to-7 shape: today's). T-6823 discussion (above).
**Paused until NYC packs are back:**
- T-6837: tree t6837. Bench without NYC's market pack: end-drop w.speeds 108 = master's 108, so the plan's premise looks disproved. Next: a Neon --diagnosis of what else differs, and a same-hold master bench (workers are refused bench_hold from the main tree: find edit_bench's way).
- T-6838: tree d6838 (WASM current): whole build passes the checks, drift is in the kept paths. One more load of na640.save with ?patch=check --ready 1200, letting trips finish: a fresh Opus builder with artifacts/trainworld/scratch/d6838/diagnosis.md and diag.patch.
**Filed, not started:** T-6879 (fare income zero), T-6880 (box select over 200 segments crashes), T-6881 (goal T4: "Too many tracks meet here" refusal): each needs a diagnosis. T-6878 (trip explorer row "Effective time, all zones", her yes, trivial), T-6830 (smoke free port, trivial), T-6856 (asymmetric return-run loads, P3), T-6366 (measure line lengths after T-6668), T-6873/T-6874 (held). Up next: T-6875, T-6830, T-6878, T-6275, T-5954.
**Unproven or owed:** NYC figure diff for 12-15/16 landings. T-6705's shortenings (Helsinki 50 L7). gemini_agent.py resume after a stop (T-6194). Publish skill lacks the release-branch step (settings changer). Bench-only launches mark the task taking (blocked a launch today): small tooling fix to file.
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 paused (above). t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** local_34632259 (B), local_e69beaae (A).
**Task ids:** next free T-6889 (world data uses the same range: check TASKS.md and ARCHIVE.md).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-17 15:40 world data orch 13: BLOCKED on T-6888 (P1, app): mapView.ts startView's first-visit default is hard-coded
  to Manhattan, so with nyc unregistered by the US rebuild the gate's game opens over dead space and never starts
  demand. Default from cityById(HOME_CITY). Diagnosis: artifacts/trainworld/scratch/t6814-gate-diag/notes.md.
  (Astra t6888 started 15:26.)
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
