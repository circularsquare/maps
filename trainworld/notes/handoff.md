# Orchestrator handoff, trainworld

Orchestrator: session 806e5c9e-7737-4b71-b0c4-c87ac5d44815, name trainworld orchestrator 17, account 1, since 2026-12-17 17:36
Updated: 2026-12-17 19:35

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. Next is 0.5.0.4, the next BETA: notes/plan-0.5.0.4.md (her 12-17 scope: must = T-6318, T-6821, T-6668 incl. L3, T-6823 (landed), T-6875 (landed), T-6889, T-6855, T-6618, T-6881; goal-tied track tasks nice to have). Speed: she judges by feel on 8800 vs live.
**8800:** 1dd1f586c (rebuilt ~19:25, told her): has T-6855, T-6894, T-6889, T-6897.
**Model split (her 12-17):** all sim/ work to Neon; Astra keeps app, UI, tooling and mixed tasks. A refused push holds no work (her 12-17), mention it once.
**US packs offline (NYC included), assume for a long while (her 12-17: "dont hold stuff up on it, if theres another way"):** game checks in trees use a fresh Berlin game; big-save checks and benches use her asianita save, artifacts/trainworld/perfbench/saves/asianita-day633.save (downloaded 12-17 17:53). NYC figure diffs (owed: T-6632, T-6875, 12-15/16/17 landings) run against freeze data/frozen/20261217-103605/packs.

**Landing:** t6897 (T-6897, finish in background, log artifacts/trainworld/scratch/orchestrator/finish-t6897.log). Landed today by orch 17: T-6891 (left: timing), T-6855, T-6894 (left: timing), T-6889. Owed: T-6855's NYC figure diff on the freeze; T-6897's changelog area is "other", reword to interface.
**Running:**
- T-6881 (no "Too many tracks meet here") Neon t6881 spun on its 8-track test (worker reads a test typo); Opus diagnosis d6881 (builder) running since 19:10. Then resume t6881 with it, then Opus code review.
- T-6900 L1 Astra t6900: done (r-8983e556), Neon code review running (notes/T-6900-review.md); sheet copied to artifacts/trainworld/review/t6900/sheet.png (Berlin barely changes; her Leeds check on 8800 after landing). Step 4 (drop the 1.4x width) waits on a-73.
- T-6902 ("A" leaves a turning end's side to the router, one line in RunStop::stand) Neon t6902 since 19:05; R93 wording unchanged (only sane reading).
- Owed bench builder (Sonnet, builder.py new, bench_hold, fps_bench --tool): T-6891, T-6892, T-6894 on asianita-day633.save, master before vs after; closes T-6891 and T-6894.
**Up next (planned, checked):** T-6899 (Astra, brief-t6899.md, launch refused on en.json until t6897 and t6881 land; rerun brief.py's printed line), T-6668 L3, T-6618 (after L3), T-6908 (after T-6900). T-6275 and T-5954 need NYC: re-plan on the freeze or asianita, or hold. Board max 7 counts world's agents.
**Filed, not started:** T-6901 (A shows its platforms), T-6903-T-6906 (terminal crossover notice; snap beside fixes, before 0.5), T-6907 (refusal tags at map spot), T-6909 (waits on a-72), T-6879, T-6880 (diagnoses first), T-6898. T-6856, T-6366, T-6873/T-6874 (held). Her open asks: a-72 (Traffic riders band), a-73 (drop the 1.4x high speed width).
**Was paused for NYC packs, re-plan without them:** T-6837 (tree t6837: its bench and `?patch=check` run go to asianita-day633). T-6838 (tree d6838) needs her North America save itself, so it stays paused.
**Unproven or owed:** gemini_agent.py resume after a stop (T-6194). Publish skill lacks the release-branch step (settings changer). Bench-only launches mark the task taking: small tooling fix to file.
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 paused. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** local_34632259 (B); A (local_507958e2) takes over ~19:35, so start its replacement on her next turn.
**Orch 17 still landing / waiting on (relays results to the successor):** t6900 (T-6900 L1 finish, log finish-t6900.log); helpers: pan-lag profile on asianita (her 12-17: tool-armed panning lag scales with world size, not screen; T-6891/6892/6894 were only checked on Berlin; notes/pan-lag-world-size-2026-12-17.md), demand-bubble slowness history (her 12-17: bubbles and destinations wait about a minute when stuck behind something), d-seoul. T-6881 (test typo fix + full suite) and T-6902 (full suite after Opus PASS) resumed, reports reach the inbox. T-6899 launch: rerun brief.py T-6899's printed line once t6881 lands (en.json).
**Also running:** d-seoul (Opus helper, a player's Seoul save from Discord, artifacts/trainworld/scratch/discord-seoul/fetched/, her OK to download): false stop refusals; file a task per fault. 8800 rebuilding at 1dd1f586c (snap8800, log snapbuild2.log in orch 17's scratchpad): tell her T-6897, T-6894, T-6889, T-6855 are in. T-6900: her 12-17 calls passed to t6900: keep the grey stripe on built high speed track in parted Line view at half width (her final word, 12-17); name each place on the sheet that still goes solid.
**Filed 12-17 late:** T-6910 (hover previews a stop's or waypoint's path, her yes, needs plan), T-6911 (P4 idea, incomplete lines while editing).
**Text acknowledged (her 12-17):** T-6897's rename strings. **Task ids:** next free T-6912 (world data uses the same range).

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
