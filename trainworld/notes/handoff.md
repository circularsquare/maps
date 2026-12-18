# Orchestrator handoff, trainworld

Orchestrator: session c140d76d-f078-4f69-9c8d-4df167ec8554, name trainworld orchestrator 1, account 1, since 2026-12-18 01:09
Updated: 2026-12-18 09:45 (handing over on her ask)

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14; she had raised it to 16, world data set it back).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. Next is 0.5.0.4, the next BETA: notes/plan-0.5.0.4.md (her 12-17 must: T-6318, T-6821, T-6668 incl. L3, T-6889, T-6855, T-6618, T-6881). Speed: she judges by feel on 8800 vs live.
**8800:** 34d2ef4fa (built 09:10): everything to T-6925. Landed after it: nothing yet (T-6905 landing at 09:45). Her 12-18 morning playtest on 8800 is what T-6966..T-6974 come from; she is frustrated with the high speed look (T-6967, "5th time") and with being told things about her save that weren't run (rule kept: run on her save before telling her).
**Model split (her 12-17):** sim/ to Neon; Astra app, UI, tooling, mixed. **US packs offline:** tree game checks use a fresh Berlin game; big-save checks use artifacts/trainworld/perfbench/saves/asianita-day633.save. NYC figure diffs owed (T-6632, T-6875, 12-15..18 landings) on freeze data/frozen/20261217-103605/packs.
**In flight (09:45):**
- T-6905 landing (`agent-tree.mjs finish t6905`, started 09:30 by orchestrator 1; let it finish; log artifacts/trainworld/finish-t6905-*.log). Then write its DECISIONS.md line (proposed in notes/T-6905.md: replace the 2026-11-30 T-4776 beside-spacing line) and launch T-6971 (Express pair follows Track spacing, needs a plan).
- Neon t6934: T-6934 plan 3 (turn_room for reversing candidates; Opus review at Code written). T-6972 (capped searches) after it.
- Neon t6945: Code written (r-7dd7c953); Opus review running -> artifacts/trainworld/claude-reviews/t6945.md; then resume for full suite. Strings (new, her wording 12-18): issues.trackPlatformBlock "A platform blocks this track." / tram "A tram stop blocks this track." (tram line not yet confirmed by her). R10 unchanged (her call).
- Astra t6955 reported (r-9f36fa81, unread): T-6955 = landing 1 of notes/T-6592-plan.md (four-track pieces as one stroke); Neon review, then land; then T-6592 landing 2 (her yes on the 2 px train side effect).
- Neon t6973 (P1): diagnosis on her Leeds save of why A at Regent St still turns on one track after she re-picked it (brief scratch/orchestrator/brief-t6973.md); then plan the fix.
- Plan checks running: T-6967+T-6968 (-> notes/T-6967-check.md; then launch Astra, one landing, P1, before T-6592 L2), T-6966 (-> notes/T-6966-check.md; then Astra).
- Opus planner for T-6974 (train drawn off track for 2 frames after removing a station) -> notes/T-6974-plan.md.
- T-6959 plan 2 checked (pass with fixes, notes/T-6959-plan2-check.md), in Up next: landing 2a (edit_bench rebuildquote action, Sonnet builder) first, then 2b (Neon).
Landed today after 07:40: T-6901, T-6910, T-6904, T-6934 (plan 2), T-6925. Owed: NYC figure diff and perf_bench NYC for T-6934 (packs offline); memory perf_bench on Asia for T-6925; fps timing T-6938; far-z9 timing T-6963. Closed: T-6964, T-6965 (wrong; replaced by T-6973). Astra's 5-hour window 91% used, resets 18:22. gemini_audit --out is relative to the cwd: pass trainworld/notes/....
**Ready to start:** T-6969 (red skipped segments), T-6970 (snap beside: no 'no clean line' refusal; tight curve uses the normal refusal), T-6971 (after T-6905), T-6938 fps timing, T-6806/T-6807 (NYC offline), T-6609, T-6909.
**Her open asks:** a-2026-12-18-4 (world data's Levant). Also unanswered in chat: the T-6945 tram wording. T-6967's plan raises: one high speed line's white over a neighbouring line on wide pieces (planner would accept), blueprint lines' stripe, Level/Speed/Profit views' grey middle (her rule "bare track looks the same" suggests yes).
**Unchecked:** "I6, found later: off-track pairs [(30048, 30050)]" on asianita in T-6880's run; "I5 parted rails, 4 places, Line 1a" on caracas-day-45 in T-6899's build. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json), which broke T-6924's first bench.
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close at the next sync with a link.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954.
**Unproven or owed:** gemini_agent.py resume after a stop (T-6194). Publish skill lacks the release-branch step (settings changer).
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's (T-6846, visitors from OSM hotels): leave it to them. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. d-seoul's scratchpad app/ copy: folder links, rmdir only.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json (world data's run, Toronto first), pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** local_d0120458 and local_2e2b2a86 started 08:55; orchestrator 1 hands over to A at 09:45 on her ask, so one standby is left: replace it on her next turn. **Task ids:** next free T-6975 (world data shares the range).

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
