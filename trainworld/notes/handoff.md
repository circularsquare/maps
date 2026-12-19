# Orchestrator handoff, trainworld

Orchestrator: session 97111b6c-d101-41e3-ad09-06052056b99f, name trainworld orchestrator 10, account 1, since 2026-12-19 10:15
Updated: 2026-12-19 10:15

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4 (published 12-19 ~09:34), live 0.4.7.4; no hotfixes unless she calls one. Her 12-19: speed feels good (T-6311 closed on her feel test); "so we're basically primarily looking at bug reports". Plan file: notes/plan-0.5.0.5.md (rewrite in place as things land). next.json: c842-c850, c852, c853. Her words today: artifacts/trainworld/scratch/orchestrator/her-words-orch4-2026-12-19.md and her-words-orch8-2026-12-19.md.
**Building (Neon):** t7129 T-7129 (P1 money ledgers): Opus review PASS with before-landing items (artifacts/trainworld/claude-reviews/t7129-code.md); resumed 11:15 to do them; land on its report, then T-7136 (its second landing). t7137 T-7137 (P1 Line 5): Code written (r-fd6bd17a), Opus review running (claude-reviews/t7137-code.md); then resume with findings and full tests; rewrites her 11-06 DECISIONS line: tell her at landing; T-7140 after. t7103 T-7103: Fate left (r-03caae37): Seoul's three capped slots ARE routable, the skip finds 0; tree t7103 holds nothing worth landing: remove after a diff look; T-7103 waits on her ask a-2026-12-19-19 (neighbour-only trade). t7114 T-7114 (sharp station; R104 approved; list "The track branches too close to the platform." / tram "...to the stop." at landing; told 12-19 10:50 to stop rerunning its new test by trial). t7110 waits on world data's US verdict (then NYC figure diffs T-7005, T-6488, T-7076, T-7078, T-6545).
**T-7112 (P1 Berlin):** review FAIL "redo simpler" (PLAN CHANGE, artifacts/trainworld/claude-reviews/t7112-code.md); Opus design round d7112 (helper in my session) rewriting notes/T-7112-plan.md; then plan check, then a fresh build in tree t7112 (worker stopped). Track rule changes go to her first.
**Ready:** T-7121 (P1, plan + fixes committed, brief artifacts/trainworld/scratch/orchestrator/brief-t7121.md): launch refused while t7129 holds clockClient.ts's ClockClient class; launch once t7129 lands (Neon). Up next also: T-7143, T-7142, T-7141 (trivial UI, one Neon worker could take all three).
**Planning:** p7144 (Opus helper) writes plans for T-7144, T-7145, T-7146 (her 12-19 settings list, notes/T-7144.md). disk1219 (Opus helper) clearing to 60 GB (report artifacts/trainworld/scratch/disk1219/report.md).
**Banners:** T-7138 diagnosed and closed; T-7147 (P1, Mestre jog, real), T-7148 (P1, gap threshold and pair ends, plus diagnostics rows), T-7149 (P1, agents' runs fail on unnamed banners; after T-7148) need plans. Orch 8 is done and gone. T-7118 round 2 done (notes/T-7118-diagnosis.md): next is a read-only joint-pair export in wasm/snapshot.rs by a builder, after T-7137 lands. T-7139 design done (notes/T-7139-design.md): her ask a-2026-12-19-16 on the neighbour-only trade; T-7139 closes or takes her answer.
**Next after those:** T-7117, T-7128 after T-7112. T-6959 2b after T-7112 (stubturn.rs). Player bugs: T-7119, T-7120, T-7122, T-7124 (P2), T-7123, T-7125-T-7127 (P3). T-7106 diagnosis. T-7134, T-7135 (her board 12-19). T-6365 (plays by version on twstats; needs a server deploy). T-7115, T-7116, T-7130-T-7133 small.
**Disk:** 30-39 GB free 12-19 midday (disk1219 clearing). Her 12-19: no hibernation or cache clearing ("theres lots more we can clear"): look at full game builds and old data first (notes/T-4088.md).
**8800:** 5281302fa (master after the 0.5.0.4 merge); US packs being rewritten by the US solve.
**Model split:** sim/ to Neon; app to Astra (5-hour window 93% at 08:50, resets 18:22: Neon until then).
**Master findings:** Vicar Lane grey wedge z16.4 Leeds (scratch/t6998/crop-vicar-16.4.png), recheck on 8800.
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close with a link (synced 12-19).
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** local_2e2b2a86 (B), local_65b4ec7d (A, started 12-19 ~10:55). Message by id; check `list_sessions` titles. Settings changer: "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7147 (world data shares the range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-19 world data orch 0: T-7110 (P2, sim, yours to build): joint_gravity's solve settles slowly where many columns
  sit at the 20x pull cap and the capped set changes step to step (India's Maharashtra unit: 90 steps, 0.48% against
  0.5%, in scratch; scratch/t6992prep/mumstage*.log). Proposed: clear the Anderson history whenever the capped set
  changes. Not urgent unless India's queued job (t6992-in, running now on a frozen sim copy) fails on that unit, in
  which case I'll rerun its solve after the fix lands. A looser limit or more steps would be her word, not this.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md). No rush: a missing list already reads as empty.
- 12-11 09:20 world data orch 17: for a publish, freeze **20261211-090028** was publishable then; pick the newest
  publishable (`freeze.py list`) now. Her call on Bangladesh: "im fine shipping with a 130k hole here".
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours (artifacts/trainworld/t5885/opus-review.md finding 1;
  Neon's start artifacts/trainworld/t5885/diff.patch). Not urgent.
