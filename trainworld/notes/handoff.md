# Orchestrator handoff, trainworld

Orchestrator: session 362076b6-65d0-447b-814d-a53e99f248a7, name trainworld orchestrator 11, account 1, since 2026-12-18 11:36
Updated: 2026-12-18 14:28 (handing over at 500k)

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. **Next is beta 0.5.0.4, aimed at today** (her ~09:50): notes/plan-0.5.0.4.md "Today" (needs a rewrite for this afternoon's landings). Publish waits for her playtest on 8800 and her yes. Release review done (notes/release-findings.md "0.5.0.4"); changelog passes 1-3 applied; items since (c791-c806+) need a pass at the cut. Freeze 20261218-093247 publishable (newer freezes may exist: freeze.py). Speed: she judges by feel on 8800 vs live.
**8800:** 50f29acb6 (14:15), everything through T-7004; she was told what to try. Landed since: T-7000 L1 (55a93b94f). Rebuild after the next round.
**Model split:** sim/ to Neon; Astra app/UI/tooling (Astra out of usage until 18:22, Neon takes app work till then). US packs offline: tree game checks use Berlin or her Leeds saves.
**Running (14:28), adopt from the board:**
- Neon t6998: T-6998 landing 1 (widths). Opus visual review FIX-1 (wedge where a double enters a station box) sent back; then land; landing 2 (Traffic close-in onto the Line stroke, check fixes) is the task's rest, and gives Traffic the pale middle.
- Neon t6969: T-6969 (red outline of skipped segments on Add a track hover). Opus review FIX-2 sent back; then land.
- Neon t6972: T-6972 (Seoul stop clicks; StopMemo must not store money refusals); started 14:27; Opus review at Code written.
- Neon plan checks running: T-7008 (notes/T-7008-check.md), T-6946 plan 2 (notes/T-6946-plan2-check.md), T-7001 (notes/T-7001-check.md).
**Ready next, in order:**
1. T-7008 (a double split by a station draws as one pair; polylines.rs; ~70 min Neon) once its check passes. Rewrites E19 to "Where a line runs on two neighbouring tracks of a built piece, that stretch is drawn as one wide stroke down their middle, following the tracks." (told her as the only sane reading; she may object).
2. T-7001 (tram wires: two cable lines zoomed out, one per track close in, over high speed's switch zoom; ~45 min Neon) after T-6998 L1 lands (same shader).
3. T-6946 plan 2: five landings on her Asia save's remaining long frames (drawing 1.5 s summed, sums worker, zoneProgress timer, first hover pick, conditional solver); file L2-L5 as tasks when its check passes; Astra from 18:22.
4. T-7006 (placement past a fan, ~45-60 min) and T-7007 (single track stations, ~60-80 min); T-7005 (capacity, rewrites E30) waits on her asks a-2026-12-18-24 (E30) and -25 (partway reversal: default one platform).
5. A timing run for T-6963 (demand publish apply) and T-7004's extra draw pass, copying artifacts/trainworld/scratch/bspeed3/ (bench before/after dists via perf_bench build).
**Today's bench (notes/T-6976-bench.md):** terrain stutter gone on all three saves; T-6976, T-6999 done; what's left grows with save size (T-6946 plan 2).
Owed: NYC figure diffs (US packs offline); fps timing T-6938; T-6959 2b and its Asia bench.
**Her open asks:** none of trainworld's.
**Unchecked:** "I6, found later: off-track pairs [(30048, 30050)]" on asianita in T-6880's run; "I5 parted rails, 4 places, Line 1a" on caracas-day-45 in T-6899's build. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json), which broke T-6924's first bench. The board shows landed-but-not-archived tasks in a round as "in progress" with no agent (she noticed; minor).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close at the next sync with a link (fix 3 = T-6945, landed).
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954.
**Unproven or owed:** gemini_agent.py resume after a stop (T-6194). Publish skill lacks the release-branch step (settings changer).
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. d-seoul's scratchpad app/ copy: folder links, rmdir only.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** B = local_2e2b2a86; replacement started 11:53 (local_175d1134, took the free name). **Task ids:** next free T-7005 (world data shares the range).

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
