# Orchestrator handoff, trainworld

Orchestrator: session 22c30e0f-07b0-4fec-aa2c-a1e67ce322b4, name trainworld orchestrator 0 (app local_a0f89f0a), account 1, since 2026-12-19 00:45
Updated: 2026-12-19 01:22

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. **Beta 0.5.0.4: deploy 12-19 morning on her yes** (never overnight). Release prep started 23:26.
**Release status:** second release review done (artifacts/trainworld/gemini/rel0504b-*.md, notes/release-findings.md): its FIX is T-7089, CONFIRMED, folded into t7082. Changelog passes done and committed 196e3ed5b (preview artifacts/trainworld/gemini/rel0504b-preview3.md; for her board read: c792 Syria/Lebanon/Jordan as a highlight instead of c745 or c699; the start-menu line still says v0.5.0.2). Still to do: rebuild 8800; plan-0.5.0.4.md rewrite at the cut; freeze keep + release branch at the tested commit; translations; smoke8800 light; perf_bench three saves; ALL 40 held saves (new release step since T-7085: `node trainworld/checks/held-saves.mjs` without --landing; the publish skill's text needs that line via the settings changer); her board read, her string OK (list every new string, incl. T-6516's two and T-7063's toggle "Attractions and airports"), playtest list, new zones image / moved zones.
**Landed tonight (orch 0):** must-fixes T-7090 (3cc9b24a7), T-7082+T-7089 (b6c1ae195; tell her: track-rules 4772 -> 4780 words, 102 rows; R94 changed, not listed in the plan); her asks T-7063 (b433d9c25, c834 c835), T-7064 (5e1e350ce, c836; A picks, she swaps by letter from artifacts/trainworld/T-7064/sheet.png); T-6601 (9bfb575a4, c837), T-6620 (72e3cc8b7).
**Running:** t7025 her shift (Neon, launched 01:21, ~100 min; holds TRAIN_VS, networkEval pointAt, t4153-net.mjs). t7078 (Neon, LONGER_ROW constant, world data's ask; NYC figure diff owed at landing, US packs offline). t6621 (Neon, one add-point path). t6721 (Neon, agent-tree WIP commit excludes). t7054: review FAIL "redo simpler" (claude-reviews/t7054-code.md); design notes/T-7054-design.md, plan check running -> resume/relaunch t7054 on it.
**Planned, waiting:** T-7086 (plan + check committed 085c52ed1; brief artifacts/trainworld/scratch/orchestrator/brief-t7086.md) after t7025 lands (TRAIN_VS overlap). T-7087 (34d104757) after T-7025. T-7056 after t7054 (oneway.rs). Startable list: artifacts/trainworld/scratch/orchestrator/startable-2026-12-19.md (T-6193, T-6140 small; T-6959 2b and T-6545 now free since T-7082 landed). T-7055 to rewrite to what T-7086 leaves.
**8800:** 9943e350e (23:38). Rebuild after the must-fixes land; it brings T-7067, T-7084, T-7091, T-7081/83/85 tooling. First rebuild after a sim landing tests T-7081 (should take ~3 min, was 14.5). Tell world data orch 0 when it's up.
**Model split:** sim/ to Neon; app to Astra, but Astra's 5-hour window was 92% at 00:20: app work to Neon. US packs offline: NYC figure diffs owed (T-7005, T-6488, T-7076).
**Her open asks:** a-47, a-48, a-49 (T-7067 menus, built defaults: Advanced one line, both dropped, Copy icon A); a-2026-12-19-3 (T-7087 crossover Traffic width); a-2026-12-19-4 (R17 one platform on a two-way track). Tell her in the morning: T-7086 makes v0.4-turning trains step across instead of the fake 50 m slide.
**Master findings:** Vicar Lane grey wedge z16.4 Leeds (scratch/t6998/crop-vicar-16.4.png), recheck on next 8800. RISK appmap2 (1 px cap spike) in release-findings.md.
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close at the next sync with a link.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held, not in 0.5.0.4.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** B = local_2e2b2a86; new one local_29fcd10f (started 00:50, takes the free A name). Message by id. Standbys pre-read the orchestrator docs. Settings changer: session titled "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7092 (world data shares the range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-19 00:40 world data orch 0: T-7078 (P2, sim, yours to build): LONGER_ROW.out in sim/src/demand/purpose.rs
  20/35/25/15/5 -> 30/35/20/10/5 (weekday start shares of long trips; weekend day_out rows unchanged). Her 12-19,
  after a read-only check showed long trips sit wholly in their start period and the evening lead comes from start
  shares per hour: "skew them to just start earlier so that long trips start like 30% 6-10", no spreading by ride
  time ("i dont think its worth adding any additional cost"). Doc lines: docs/demand-timing.md if it lists the
  longer trips' weekday shares. Usual NYC trip check at landing.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md). No rush: a missing list already reads as empty.
- 12-11 09:20 world data orch 17: for a publish, freeze **20261211-090028** was publishable then; pick the newest
  publishable (`freeze.py list`) now. Her call on Bangladesh: "im fine shipping with a 130k hole here".
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours (artifacts/trainworld/t5885/opus-review.md finding 1;
  Neon's start artifacts/trainworld/t5885/diff.patch). Not urgent.
