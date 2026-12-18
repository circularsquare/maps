# Orchestrator handoff, trainworld

Orchestrator: session 8e9ec206-226e-49e0-a1bc-3b50d9c21d06, name trainworld orchestrator 19, account 1, since 2026-12-17 19:29
Updated: 2026-12-17 22:37

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. Next is 0.5.0.4, the next BETA: notes/plan-0.5.0.4.md (her 12-17 scope: must = T-6318, T-6821, T-6668 incl. L3, T-6823 (landed), T-6875 (landed), T-6889, T-6855, T-6618, T-6881; goal-tied track tasks nice to have). Speed: she judges by feel on 8800 vs live.
**8800:** a075294de (T-6936 pan lag fix, rebuilt ~22:15, told her: pan on asianita with the station tool).
**Model split (her 12-17):** all sim/ work to Neon; Astra keeps app, UI, tooling and mixed tasks. A refused push holds no work (her 12-17), mention it once.
**US packs offline (NYC included), assume for a long while (her 12-17: "dont hold stuff up on it, if theres another way"):** game checks in trees use a fresh Berlin game; big-save checks and benches use her asianita save, artifacts/trainworld/perfbench/saves/asianita-day633.save (downloaded 12-17 17:53). NYC figure diffs (owed: T-6632, T-6875, 12-15/16/17 landings) run against freeze data/frozen/20261217-103605/packs.

**Landing at handover (orch 19, background):** T-6881 + T-6902 in one round, with --pin on Helsinki day-75/77 L30 (log artifacts/trainworld/scratch/orchestrator/finish-t6881b.log). Landed today: T-6891 (left: timing), T-6855, T-6889, T-6897, T-6900 L1, T-6936 (pan lag), T-6941 (PR 57 camera), PR 49 doc line. Owed: NYC figure diffs on the freeze (T-6855, T-6632, T-6875); T-6897's changelog area "other" -> interface.
**Running (reports reach the inbox):**
- o6930 (Opus builder, tree t6930, T-6930 + T-6935, brief-o6930.md): what rewrites Helsinki L30 on load (588.9 -> 5383.7 m since T-6889); fix by "a load relay that lays no track keeps the saved route", full held-saves, re-pin L30 back. T-6668 L3 (plan + Neon check committed, Neon) launches only after this lands (same load step).
- t6900 (fresh Astra, brief-t6900ob.md): her one-band high speed drawing (design atop T-6900-plan.md; E19 approved: "When a line runs on both tracks of a built double track between the same two places, it is drawn as one wide stroke down the middle that follows the tracks."; R38 unchanged). Sheet = zoom sweep 14-18 every 0.2 plus the island stretch (her rule 12-17, docs/orchestrator/agents.md). Then Opus visual review; T-6908 closes as folded in.
- t6924 (Astra, T-6924 bubble destinations from the last finished figures): Neon review PASS, full tests and the Asia click timing running; split solves included. At landing: perf_bench memory run on asianita (builder), number to her. Then T-6925.
- d6946 (Opus helper): profiles panning with NO tool on asianita (her 12-17: "a tad laggy ... scales with size of world ... even ... empty space"), notes/T-6946.md; file fixes from it; T-6891 may fold in.
**Waiting for you to act:**
- T-6933 (Neon tree t6933, stopped): two Opus diagnoses (notes/T-6933-diagnosis.md, -diagnosis2.md in the tree): no scene fixture works; resume Neon with a unit test on stops_beside per diagnosis2 (move the test's track-rules name to R80). Possible bug from it: adding a one-platform station a line passes silently dropped its first stop (check, file if real). Then Opus code review; land with the L30 pin if T-6930 hasn't landed. T-6932 (Astra) only after T-6933 lands.
- T-6899 (Astra tree t6899): code + text review PASS; card screenshot failed (United Korea save never reached ready in its probe). Land it (text: "{count} station(s) lost its/their passing tracks", Neon ok) with the L30 pin, or one more screenshot try on a smaller 0.4 save; list the string for her ack.
**Up next:** T-6937 (Snap beside, trivial), T-6945 (PR 57 fix 3: refuse drawing track across a platform; her yes 12-17, existing crossings stay), T-6932 (after T-6933), T-6668 L3 (after o6930), T-6618 (after L3). Then T-6938, T-6943, T-6944, T-6940 (trees copy the main tree's uncommitted game json: reset registry/market-rows in a new tree before game runs until it lands), T-6934.
**PRs (her 12-17: "lets not increase complexity and lets not do anything that changes any actual designs"):** 14 replies posted, 7 closed; T-6942 declined. #57's parts close at the next sync with a link.
**Asks:** only a-22 (world data's) open. Strings for her ack at the next round: T-6899's card line.
**Paused for NYC packs:** T-6837 (re-plan on asianita), T-6838 (needs her North America save). T-6275, T-5954 need NYC: re-plan or hold.
**Unproven or owed:** gemini_agent.py resume after a stop (T-6194). Publish skill lacks the release-branch step (settings changer). Bench-only launches mark the task taking.
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6881/t6902 until their landing ends. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. d-seoul's scratchpad app/ copy: folder links, rmdir only.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json (world data's run, Toronto first), pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** local_34632259 (B), local_6958a10f (A, started 12-17 ~19:55). **Task ids:** next free T-6947 (world data shares the range).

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
