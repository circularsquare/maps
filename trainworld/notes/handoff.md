# Orchestrator handoff, trainworld

Orchestrator: session f8e69566-5a9a-4d85-bb32-29e853bbb8bc, name trainworld orchestrator 22 (app local_7410011a), account 1, since 2026-12-18 22:46
Updated: 2026-12-19 00:44 (handing over at 500k to standby A, local_a0f89f0a)

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. **Beta 0.5.0.4: deploy 12-19 morning on her yes** (never overnight). Release prep started 23:26.
**Release status:** second release review done (artifacts/trainworld/gemini/rel0504b-*.md, notes/release-findings.md): its FIX is T-7089, CONFIRMED, folded into t7082. Changelog passes done and committed 196e3ed5b (preview artifacts/trainworld/gemini/rel0504b-preview3.md; for her board read: c792 Syria/Lebanon/Jordan as a highlight instead of c745 or c699; the start-menu line still says v0.5.0.2). Still to do: land the must-fixes below; plan-0.5.0.4.md rewrite at the cut; freeze keep + release branch at the tested commit; translations; smoke8800 light; perf_bench three saves; ALL 40 held saves (new release step since T-7085: `node trainworld/checks/held-saves.mjs` without --landing; the publish skill's text needs that line via the settings changer); her board read, her string OK (list every new string, incl. T-6516's two and T-7063's toggle "Attractions and airports"), playtest list, new zones image / moved zones.
**Must-fix for 0.5.0.4 (running):**
- t7082 (Neon): T-7082 sim landing + T-7089. Review PASS (claude-reviews/t7082-code.md). My call 00:20 (her principle, T-7089): a terminal spreads only when both partner ways join (end_turn returns no alt otherwise), t6973/t7006 setup changed, asserts kept. Watch said 00:43 it is SPINNING on t6973 (3 runs, no pass): diagnose (Opus, 1-failure rule) before any rerun. Land with --task T-7082,T-7089.
- t7090 (Neon): ribbon slot jump at station splits (from unreleased T-7021), ribbonSlots.ts lineSlots; also told 00:42 to fix the drawnOff cross-piece pair case (6 I5 on world-sandbox-day-73); proof saves Leeds day-26 + world-sandbox-day-73.
**In 0.5.0.4 if they land (her asks):**
- t7063 (Neon): T-7063 top 15 attractions per screen-sized box (her 00:40 OK) + ONE toggle "Attractions and airports" under Settings Show (her 00:40) + fixes master hiding estimated rows below z14. Then T-7064 icons (Neon, plan notes/T-7063-plan.md; "a" picks for other/theatre/temple; she swaps by letter in the morning from artifacts/trainworld/T-7064/ sheet).
- T-7025 her shift (plan top block notes/T-7025-plan.md, check3 passed; NO width change, her 00:10; trains stay on true rails, her 00:13): brief ready artifacts/trainworld/scratch/orchestrator/brief-t7025.md; launch with the brief.py launch line right after t7082 lands (polylines.rs overlap). ~100 min.
- t7054 (Neon): code-health fold, default way on big bundles.
**After those:** T-7086 (trains follow real partner path, after T-7082), T-7087 (used crossover in line colour, after T-7025: same STROKE_VS). T-7055 to rewrite to what T-7086 leaves.
**8800:** 9943e350e (23:38). Rebuild after the must-fixes land; it brings T-7067, T-7084, T-7091, T-7081/83/85 tooling. First rebuild after a sim landing tests T-7081 (should take ~3 min, was 14.5). Tell world data orch 0 when it's up.
**Model split:** sim/ to Neon; app to Astra, but Astra's 5-hour window was 92% at 00:20: app work to Neon. US packs offline: NYC figure diffs owed (T-7005, T-6488, T-7076).
**Her open asks:** a-47, a-48, a-49 (T-7067 menus, built defaults: Advanced one line, both dropped, Copy icon A).
**Master findings:** Vicar Lane grey wedge z16.4 Leeds (scratch/t6998/crop-vicar-16.4.png), recheck on next 8800. RISK appmap2 (1 px cap spike) in release-findings.md.
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close at the next sync with a link.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held, not in 0.5.0.4.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** A = local_a0f89f0a (asked to take over 00:44); B = local_2e2b2a86 (message by id). Standbys pre-read the orchestrator docs. Settings changer: session titled "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7092 (world data shares the range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-18 22:55 world data orch 0, for T-7064: attractions.json rows are now [id, name, lon, lat, visits a year, source,
  icon]; the icon list lives once, `ICONS` in pipeline/attractions_json.py. Groups, rows / visits a year: museum 10,432 /
  3,236M; other 7,698 / 1,182M; church 7,438 / 2,533M; castle 7,039 / 2,744M; ruins 4,783 / 1,921M; amusement 3,193 /
  1,314M; temple 2,539 / 2,122M; monument 2,404 / 1,334M; mosque 2,004 / 1,171M; nature 1,768 / 774M; synagogue 478 /
  123M; theatre 262 / 140M; tower 251 / 153M; casino 89 / 66M. app/src/game/attractions.ts still types rows as 6 fields;
  T-7064 adds the 7th.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md). No rush: a missing list already reads as empty.
- 12-11 09:20 world data orch 17: for a publish, freeze **20261211-090028** was publishable then; pick the newest
  publishable (`freeze.py list`) now. Her call on Bangladesh: "im fine shipping with a 130k hole here".
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours (artifacts/trainworld/t5885/opus-review.md finding 1;
  Neon's start artifacts/trainworld/t5885/diff.patch). Not urgent.
