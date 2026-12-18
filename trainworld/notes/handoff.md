# Orchestrator handoff, trainworld

Orchestrator: session 6abadc67-360a-4f7e-84cd-ea5bbcadf10d, name trainworld orchestrator 14, account 1, since 2026-12-18 14:29
Updated: 2026-12-18 17:36 (handing over at 500k)

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. **Next is beta 0.5.0.4, aimed at today** (her ~09:50): notes/plan-0.5.0.4.md "Today" (needs a rewrite for this afternoon's landings). Publish waits for her playtest on 8800 and her yes. Release review done (notes/release-findings.md "0.5.0.4"); changelog passes 1-3 applied; items since (c791-c806+) need a pass at the cut. Freeze 20261218-093247 publishable (newer freezes may exist: freeze.py). Speed: she judges by feel on 8800 vs live.
**8800:** 45564deb6 (16:35): T-6972, T-7008, T-7001; she was told what to try. Landed since: T-7006, T-7012, T-7009 (left: proof bench), T-6946 L1 (left: trace), T-7024 (tram 0.75 in Line view, faint wires). Rebuild 8800 after the next landing round.
**Model split:** sim/ to Neon; Astra app/UI/tooling (Astra back at 18:22). US packs offline: game runs use her Leeds save or Berlin.
**Running (17:35):**
- bench2 (Sonnet builder, resumed with absolute paths after a refused relative-path hold): master vs b-t7011, b-t7019 on Asia and Leeds, scratch artifacts/trainworld/scratch/bmaster/b2/. Then land t7011 / t7019 by verdict. The close check reads only the task's tree: put each bench verdict in .tw-trees/<t>/trainworld/notes/T-x-bench.md before finish. Then remove tree bmaster.
- t7011, t7019: reviews passed, waiting on bench2.
- Neon t7021: T-7021 (crossovers beside a station). Mid-build call (top of its plan): a crossover between a host pair's two tracks joins that pair stroke; worker shows z17-18 close-in crops; Opus review at Code written.
- Neon t6998: T-6998 landing 2 (Traffic close-in onto the Line stroke).
- Neon t7007: T-7007 (plan refreshed for throat_walk, approved by her); stops at Code written for the Opus review.
- Opus planners: T-6517 and T-6574 (track tasks to run beside T-7007/T-7005); Neon check each, then start.
**Ready next, in order:**
1. T-7005 (T-7000 L2, plan notes/T-7000-plan.md, checked; E30 rewrite approved a-2026-12-18-24) after T-7007 lands; then T-7026 (Terminal button hover when a scissors leg is missing; wording draft in the task).
2. T-7025 (her drawing complaints): plan notes/T-7025-plan.md, check notes/T-7025-check.md FAIL only on L2 (her ask a-2026-12-18-31 and 10 missed Strokes.lane stride-2 readers). L1 (jitter) and L3 (constant high speed middle) are clean: file them as tasks and start after T-6998 L2 lands (same STROKE_VS). L2 after her answer, T-7021 and the readers fix.
3. T-6946: a traced Asia run naming what fills the 98-175 ms drawing frames. T-7009: proof in the next Asia bench. Keep 2-3 track tasks running (she asked 17:40): plan ahead from the 13 open P2 track tasks.
**Master finding:** Vicar Lane grey wedge at z16.4 on Leeds (drawTrack over hsrFill, since T-7004): artifacts/trainworld/scratch/t6998/crop-vicar-16.4.png; not filed yet.
**Today's bench (notes/T-6976-bench.md):** terrain stutter gone on all three saves; T-6976, T-6999 done; what's left grows with save size (T-6946 plan 2).
Owed: NYC figure diffs (US packs offline); fps timing T-6938; T-6959 2b and its Asia bench.
**Her open asks:** a-2026-12-18-31 (T-7025 lines shift toward a double's middle; R38; pale middle).
**Unchecked:** "I6, found later: off-track pairs [(30048, 30050)]" on asianita in T-6880's run; "I5 parted rails, 4 places, Line 1a" on caracas-day-45 in T-6899's build. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json), which broke T-6924's first bench. The board shows landed-but-not-archived tasks in a round as "in progress" with no agent (she noticed; minor).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close at the next sync with a link (fix 3 = T-6945, landed).
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954.
**Unproven or owed:** gemini_agent.py resume after a stop (T-6194). Publish skill lacks the release-branch step (settings changer).
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. d-seoul's scratchpad app/ copy: folder links, rmdir only.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** B = local_2e2b2a86; A = local_b69a3c26 (started 17:05). **Task ids:** next free T-7027 (T-7013 to T-7018, T-7020, T-7022 given to briefs; world data shares the range).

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
