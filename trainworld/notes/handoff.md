# Orchestrator handoff, trainworld

Orchestrator: session a4fd7773-c153-4073-9ec2-6e2467ab0f2f, name trainworld orchestrator 15, account 1, since 2026-12-17 15:27
Updated: 2026-12-17 17:06

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. Next is 0.5.0.4, the next BETA (her 12-17: 0.5 replaces live only once the beta has been out a while with few complaints): notes/plan-0.5.0.4.md, rewritten 12-17 with her scope call (must: the running track tasks, T-6889, T-6855, T-6618, T-6881; goal-tied track tasks nice to have). Bar for replacing live: the exit list plus memory (a-2026-12-17-17). Speed: she judges by feel on 8800 vs live.
**8800:** 508141ba5 (rebuilt 15:16), about 50 commits behind. Rebuild once T-6318, T-6821, T-6668 L2 and T-6875 are in (publish.md), then tell her what to play: dim stop circles, tram beside train, R66/R105 narrowing, carry-on riders, "Effective time, all zones".
**Model split (her 12-17):** all sim/ work to Neon; Astra keeps app, UI, tooling and mixed tasks. Pushes: a refused push holds no work (her 12-17), mention it once.
**US packs offline (NYC included):** world data stopped its US rebuild at 16:15 (Overpass down everywhere); no ETA, then 3-4 h of build and solve. Game checks in trees use a non-US scene (fresh Berlin). NYC figure diffs: run against freeze data/frozen/20261217-103605/packs (has all nine) instead of waiting.

**Landing now (background finishes; logs artifacts/trainworld/scratch/orchestrator/finish-<tree>.log):**
- t6318 (T-6318 L1), t6821 (T-6821, R66/R105 her wording joined by a semicolon: quote both rows to her after landing), t6875 (T-6875 ferry fix; NYC figure diff owed after).
- t6668b (T-6668 L2) via scratchpad finish6668.ps1 with --stopped/--pin/--rail-loss approvals (Opus diagnosis: all expected, tree notes/T-6668-L2-diagnosis.md) and Helsinki L10 x5 pinned (already failing on master). If t6318/t6821 fail on Helsinki first, rerun them after this lands. Then T-6668 L3 (after T-6889: both touch turns.rs).
**Running:** T-6889 (Berlin crossover past a split, L2 of T-6823) Neon t6889 since 16:54 (~90 min). Then T-6618 after T-6668 L3.
**Up next (planned, checked):** T-6892 (tool hover redone per map move, Astra), T-6881 (ports in lists, no 8-ends cap, Neon), T-6855 (boarding for carry-on ends, Neon; declare only boarding.rs, boarding/tests.rs, TrainStops.tsx), T-6891 (stroke gather keeps padded set, Astra), T-6895 (fps_bench form for bench builders, trivial, Astra; T-6891/T-6892 measuring waits on it), then T-6275, T-5954. Board max 7 counts world's agents too.
**Filed, not started:** T-6894 (station ghost rebuilt per frame, after T-6892), T-6893 (17th-track refusal, goal T4, P3), T-6879 (fare income zero), T-6880 (box select crash): each needs a diagnosis. T-6856, T-6366, T-6873/T-6874 (held).
**Paused until NYC packs are back:** T-6837 (tree t6837; Neon --diagnosis next), T-6838 (tree d6838; fresh Opus builder with artifacts/trainworld/scratch/d6838/diagnosis.md and diag.patch).
**Unproven or owed:** NYC figure diff for 12-15/16/17 landings (T-6632, T-6875 included). gemini_agent.py resume after a stop (T-6194). Publish skill lacks the release-branch step (settings changer). Bench-only launches mark the task taking: small tooling fix to file.
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 paused (above). t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** local_34632259 (B), local_b186bc38 (A).
**Task ids:** next free T-6897 (world data uses the same range: check TASKS.md and ARCHIVE.md).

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
