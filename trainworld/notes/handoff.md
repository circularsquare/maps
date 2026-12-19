# Orchestrator handoff, trainworld

Orchestrator: session 97111b6c-d101-41e3-ad09-06052056b99f, name trainworld orchestrator 10, account 1, since 2026-12-19 10:15
Updated: 2026-12-19 10:15

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4 (published 12-19 ~09:34), live 0.4.7.4; no hotfixes unless she calls one. Her 12-19: speed feels good (T-6311 closed on her feel test); "so we're basically primarily looking at bug reports". Plan file: notes/plan-0.5.0.5.md (rewrite in place as things land). next.json: c842-c850, c852, c853. Her words today: artifacts/trainworld/scratch/orchestrator/her-words-orch4-2026-12-19.md and her-words-orch8-2026-12-19.md.
**Landing:** T-7114 landed 12:06 (c854; strings listed to her). T-7137 finishing (finish-t7137.log); T-7129 done (r-42246a18, year-5 day post 81 kB vs plan 62 kB, accepted): finish it after T-7137, then launch T-7121 (brief-t7121.md; refused while t7129 held ClockClient), then T-7136. Run the NYC figure diff for T-7137 (capacity) with figdiff1219's batch.
**Building (Neon):** t7112 T-7112 round 2: Code written (r-25ff74b4), Opus review running (claude-reviews/t7112-code2.md); then resume with findings + full tests; held-saves at landing; ack a-2026-12-19-18. t7144 T-7144 settings layout: done (r-8c9414a7, strings in report); resumed 12:20 for review screenshots (artifacts/trainworld/review/t7144-*.png): then Opus visual review + Neon text pass, land after t7114's i18n keys (rebase). t7110 waits on world data (US done 11:02; Pakistan next, then T-7110's real-unit checks). t7103: Fate left, skip finds 0 (Seoul slots routable): remove tree after a diff look.
**Ready (plans checked):** T-7139 (exact line-end shortcut for stop clicks; check PASS WITH FIXES), T-7145 and T-7146 (after T-7144), T-7150 (P1 board shows all 0.5 changelog; trivial), T-7143/T-7142/T-7141 (trivial UI).
**Helpers:** figdiff1219 (Sonnet): NYC figure diffs owed by T-7005, T-6488, T-7076, T-7078, T-6545 + T-6814's riders check (report artifacts/trainworld/scratch/figdiff1219/report.md; tell world data if T-6814's NYC riders leave its range).
**Filed today, need plans:** T-7147 (P1, one middle for a double: Mestre + Tashkent), T-7148, T-7149 (banners), T-7153 then T-7152 (P1: line panel says why not running; stop click always adds; T-7152's rule wording is her ask a-2026-12-19-27), T-7151 (P3 design: per-train spacing shifts; notes/T-7151.md has her questions). T-7118 next: read-only joint-pair export (wasm/snapshot.rs) by a builder.
**Her open asks:** a-2026-12-19-25 (Seoul doubling-back stops), a-2026-12-19-26 (spread double: one stroke or one per track), a-2026-12-19-27 (stop click rule wording + two calls).
**Next after those:** T-7117, T-7128 after T-7112. T-6959 2b after T-7112 (stubturn.rs). Player bugs: T-7119, T-7120, T-7122, T-7124 (P2), T-7123, T-7125-T-7127 (P3). T-7106 diagnosis. T-7134, T-7135 (her board 12-19). T-6365 (plays by version on twstats; needs a server deploy). T-7115, T-7116, T-7130-T-7133 small.
**Disk:** 59 GB free 12-19 10:53 after disk1219 (report artifacts/trainworld/scratch/disk1219/report.md). Next to go: publish/2026-12-19 (3.4 GB) once 0.5.0.4 is settled; loose git objects (7.5 GB) expire on their own after 12-30, no prune. Her 12-19: no hibernation or cache clearing ("theres lots more we can clear"): look at full game builds and old data first (notes/T-4088.md).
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
