# Orchestrator handoff, trainworld

Orchestrator: session 97111b6c-d101-41e3-ad09-06052056b99f, name trainworld orchestrator 10, account 1, since 2026-12-19 10:15
Previous: session 33f17184-6eac-4b40-a30c-11cb1b495549, name trainworld orchestrator 8, handed over 2026-12-19 10:15, finishing in-flight work
Updated: 2026-12-19 10:15

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4 (published 12-19 ~09:34), live 0.4.7.4; no hotfixes unless she calls one. Her 12-19: speed feels good (T-6311 closed on her feel test); "so we're basically primarily looking at bug reports". Plan file: notes/plan-0.5.0.5.md (rewrite in place as things land). next.json: c842-c850, c852, c853. Her words today: artifacts/trainworld/scratch/orchestrator/her-words-orch4-2026-12-19.md and her-words-orch8-2026-12-19.md.
**Building (Neon):** t7112 T-7112 (P1 Berlin repeat): "Code written" (r-17e923aa), 4 of 9 new tests fail on two-way-single stub edge cases; Opus code review running (claude_audit --tree t7112 -> artifacts/trainworld/claude-reviews/t7112-code.md); settle PLAN CHANGEs at the plan's top, then `gemini_agent.py resume t7112 --note "review findings: <path>; fix them, run your full tests and report"`; held-saves required at landing. t7129 T-7129 (P1 money ledgers; check renamed ledger-changes.test.mjs); then T-7136 (P1, its second landing). t7103 T-7103 (Seoul unroutable-slot skip). t7114 T-7114 (sharp station at a branch; R104 approved 12-19: list the refusal string at landing: "The track branches too close to the platform." / tram "...to the stop."). t7110 waits on world data's real-unit verdict after the US solve (started 09:23, ~4.5 h; world data messages when done: then NYC figure diffs T-7005, T-6488, T-7076, T-7078, T-6545).
**Planned, ready to launch:** T-7121 (P1, reload after open lands on the menu): plan notes/T-7121-plan.md, check notes/T-7121-check.md just finished: read its verdict, then launch (app: Astra after 18:22, else Neon). T-7137 (P1, fewer trains at a shorter headway; her Line 5): plan rewritten as deleting clamp_auto after Neon's FAIL; needs a fresh Neon plan check (`gemini_audit.py --brief artifacts/trainworld/gemini/plan-check-generic.md --out trainworld/notes/T-7137-check.md ...`), then launch; it rewrites her 11-06 DECISIONS line ("a typed 4:00 runs 4:07, no alert"): tell her at landing. T-7140 (lasso pairs) after it.
**Diagnosing (helpers in orch 8's session; orch 8 forwards their reports):** d7118 (T-7118 P1 joined track "no route": round 1 in notes/T-7118-diagnosis.md, leading cause unpaired ends at wider-to-narrower joints from settle_old_joins; round 2 fetching two reporters' synced saves and counting unpaired ends on held saves). d7138 (T-7138 P1 red banners: real or noise, and agents' game runs must see them; her repeat frustration). d7139 (T-7139 Seoul: search only near the new stop; its "For Anita" section goes to her).
**Next after those:** T-7117, T-7128 after T-7112. T-6959 2b after T-7112 (stubturn.rs). Player bugs: T-7119, T-7120, T-7122, T-7124 (P2), T-7123, T-7125-T-7127 (P3). T-7106 diagnosis. T-7134, T-7135 (her board 12-19). T-6365 (plays by version on twstats; needs a server deploy). T-7115, T-7116, T-7130-T-7133 small.
**Disk:** 61 GB free. Her 12-19: no hibernation or cache clearing ("theres lots more we can clear"): look at full game builds and old data first (notes/T-4088.md).
**8800:** 5281302fa (master after the 0.5.0.4 merge); US packs being rewritten by the US solve.
**Model split:** sim/ to Neon; app to Astra (5-hour window 93% at 08:50, resets 18:22: Neon until then).
**Master findings:** Vicar Lane grey wedge z16.4 Leeds (scratch/t6998/crop-vicar-16.4.png), recheck on 8800.
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close with a link (synced 12-19).
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** local_2e2b2a86 (B), local_43914db0 (A, started 09:10). Message by id; check `list_sessions` titles. Settings changer: "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7141 (world data shares the range).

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
