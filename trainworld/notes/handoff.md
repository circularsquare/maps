# Orchestrator handoff, trainworld

Orchestrator: session a7da1cf4-5c8e-4640-9317-b228f03a55d1, name trainworld orchestrator 12, account 1, since 2026-12-19 12:14
Updated: 2026-12-19 12:14

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4 (published 12-19 ~09:34), live 0.4.7.4; no hotfixes unless she calls one. Her 12-19: speed feels good (T-6311 closed on her feel test); "so we're basically primarily looking at bug reports". Plan file: notes/plan-0.5.0.5.md (rewrite in place as things land). next.json: c842-c850, c852, c853. Her words today: artifacts/trainworld/scratch/orchestrator/her-words-orch4-2026-12-19.md and her-words-orch8-2026-12-19.md.
**Landing:** T-7112 is orch 12's now: held-saves refused it (helsinki-day-99 lost 58.1 m rail; day-77 Line 25 run 1 442 m off; tree t7112 rebased, not landed; retry line in artifacts/trainworld/scratch/orchestrator/finish-t7112.log). d7112 found both intended (notes/T-7112-heldsaves-diagnosis.md, its --pin/--rail-loss --why lines): land with them right after t7154's landing frees the lock. Ack a-2026-12-19-18. T-7139: review PASS, worker resumed for its two fixes (between one direction; notes drop the Seoul test), then 1 edit_bench NYC, then land. Landed today by orch 10: T-7114 (c854), T-7137 (c855), T-7129 (c856), T-7144 (c857), T-7145 (c858), T-7153 (c859, reworded by T-7159).
**Building (Neon):** t7154 T-7154 redo done (r-e8788eb8); Opus review running (claude-reviews/t7154-code2.md), then land; world data reruns `rebuildq.py again t6993-pk` once it lands: message world data orch 0. t7121 T-7121 (reload lands in the game; rebase after t7154, both touch clockClient.ts). t7147 T-7147 L1 (one middle for a double; t7087 expected value changed 1.3 mm, approved). t7159 T-7159 (drop the three obvious alerts; reword c859). t7139 T-7139: done (r-aa5e69d1, 85% fewer states, picks identical); Opus review running (claude-reviews/t7139-code.md), then 1 edit_bench NYC run (Sonnet builder, bench_hold), then land. t7110 parked, waits on world data's T-7110 real-unit checks.
**Ready, waiting for a slot (max 7):** T-7146 (volume; plan+check), T-7150 (P1 board shows all 0.5 changelog; trivial), T-7143/T-7142/T-7141 (trivial UI), T-7136 (P1, T-7129's second landing; plan?).
**After:** T-7156 (wide doubles; her E19/R38 approved) and T-7148 after T-7147; T-7149 after T-7148. T-7152 then T-7155 (planner p7152 in orch 10's tab writing both plans; T-7152's rule wording approved in notes/T-7152.md).
**12:30 orch 12:** T-7159 landed. T-7154 landing (finish-t7154.log); then message world data orch 0 to rerun t6993-pk. T-7139 PASS, worker fixes done (r-7481d175); b7139's edit_bench failed in the tree (snap_wasm lock outside its writable folders): orch 12 building dists perfbench/dist/t7139-bench and m-t7139base (build-t7139.log, build-m7139.log), then resume b7139 with `edit_bench.mjs --dist <dist> --save nyc --runs 1` on each and --compare, then land. t7150 (Neon) on T-7150. Helpers: d7112 (T-7112 held saves), warsaw1219 (Katia's Warsaw save, her 12-19 report: Line 2 can't stop at Warsaw East track 1, odd reversals; notes/warsaw-2026-12-19.md), p7155fix (Sonnet folding check gaps into T-7155/T-7152 plans; then commit plans, launch T-7155). T-7152 split: A=T-7152, B=T-7162, C=T-7163. Asks open: a-31 (R71/E25 wording), a-32 (normal-lines lighting), a-33 (T-7157: the + exists since T-7067; which pick she used; plan notes/T-7157-plan.md waits on it).
**Need plans:** T-7140, T-7151 (P3), T-7160, T-7118's probe export, T-7161 (P3, T-7112's 180 s router-vs-stored price mismatch; diagnosis first).
**Board full:** 7 agents = MAX_AGENTS and cores 14/14 at 12:14; next start after a landing. Drive backup: rclone re-signed by her 12-19 12:25, gdrive:trainworld-backup reachable; next nightly run 04:00.
**8800:** 84 commits behind master: rebuild once T-7112 lands so she can test today's fixes (publish.md).
**Helpers in orch 10's tab:** figdiff1219 (Sonnet: NYC figure diffs for T-7005, T-6488, T-7076, T-7078, T-6545, T-7137 + T-6814's riders check; report artifacts/trainworld/scratch/figdiff1219/report.md; tell world data if T-6814's NYC riders leave its range). p7152 (planner). Orch 10 forwards both.
**Next after those:** T-7117, T-7128 after T-7112. T-6959 2b after T-7112 (stubturn.rs). Player bugs: T-7119, T-7120, T-7122, T-7124 (P2), T-7123, T-7125-T-7127 (P3). T-7106 diagnosis. T-7134, T-7135 (her board 12-19). T-6365 (plays by version on twstats; needs a server deploy). T-7115, T-7116, T-7130-T-7133 small.
**Disk:** 59 GB free 12-19 10:53 after disk1219 (report artifacts/trainworld/scratch/disk1219/report.md). Next to go: publish/2026-12-19 (3.4 GB) once 0.5.0.4 is settled; loose git objects (7.5 GB) expire on their own after 12-30, no prune. Her 12-19: no hibernation or cache clearing ("theres lots more we can clear"): look at full game builds and old data first (notes/T-4088.md).
**Model split:** sim/ to Neon; app to Astra (5-hour window 93% at 08:50, resets 18:22: Neon until then).
**Master findings:** Vicar Lane grey wedge z16.4 Leeds (scratch/t6998/crop-vicar-16.4.png), recheck on 8800.
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close with a link (synced 12-19).
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** local_41fa2455 (A, started 12-19 12:25 by orch 12). B missing: list_sessions showed no standby at 12:25 (old local_2e2b2a86/local_65b4ec7d not found); auto mode blocked the second start, waiting for her word. Message by id; check `list_sessions` titles. Settings changer: "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7147 (world data shares the range).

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
