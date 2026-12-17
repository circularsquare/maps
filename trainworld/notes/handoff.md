# Orchestrator handoff, trainworld

Orchestrator: session 44351eb2-ca94-4971-91a5-a0d4a21df202, name trainworld orchestrator 21, account 1, since 2026-12-16 21:53
Updated: 2026-12-16 22:55 (winding down: she is rotating to the other account; the next orchestrator starts cold from this file)

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (not updated for 12-16's landings).
**Her 12-16 evening direction (DECISIONS lines in Track and Saves and performance):** "lets not start any new ideas unless they make this code simpler." Reviews: notes/edit-speed-review-, track-review-, test-review-2026-12-16.md. Track: "every old line keeps running" dropped (0.4.7 still converts at a very high rate); new track features held (T-5456, T-6545, T-6632, T-6195, T-6318: mark the holds on the tasks); T-6516 gap mark only (update the task). Tests: cut track tests to ~500 rule-keyed, clearest first, agents judge unnamed tests (T-6768).
**Edit speed, her ~22:45:** "i think edit speed feels like vastly better overall on live (0.4.7) than currently on 8800." / "yeah we should probably have that consistency check be a bit less heavy or frequent." Told her most of 8800's 5-6 s click waits are the dev-only I5 sweep (notes/T-6767.md). Order: T-6767 first (plan it: check only edited lines, a stand point against its own piece; Astra), then T-6758 (edit_bench on a production build), then time master's production build against 0.4.7 on the same clicks and tell her the gap in s and %.
**8800:** d31d5ea3b (built 23:0x; has every landing through T-6705 and T-6766 L1). She was told what to try.
**Running:** nothing. No agents, no helpers, no trees with work.
**First, her 23:0x on the new 8800 (build 7972):** "im actually still seeing placed tack disappear. downloaded diagnostics again." (Downloads\trainsworld-diagnostics (30).json; "helsinki seems fine"). Lead from diag_report: her 2 route edits at 49-50 s got no reply in the 63 s recording while the NA save was still loading city packs (poa at 10%, zones streaming); clock heartbeat gaps of 5.2 s. clock.worker.ts handleEdit awaits worldWaterIntoModel() and masksFor() before applying, so edits likely wait on pack and water-mask loading, which T-6766 L1 didn't touch (its own check timed out the same way). Send a Neon or Opus diagnosis on that file before any build; reopen T-6766's goal.
**Ready to start, in order (Astra unless said):**
- T-6767: needs an Opus plan first (planner brief artifacts/trainworld/scratch/orchestrator/planner-brief.md), then a Neon plan check.
- T-6726: plan + check committed (d8faab206); ack a-2026-12-16-55 open (doesn't block). Closing T-6618 after it leaves goal T3 unserved.
- T-6770 (side platforms facing another track full width; her yes: one-platform stations facing another track too): plan = platform-width part of notes/T-6769-plan.md; ~25 min; needs no rule OK. brief.py may want its own plan file: copy that part into notes/T-6770-plan.md with the check's VERDICT.
- T-6769 (added track keeps clear of a side platform only alongside it): plan + check committed 0f1b46751, R90 and R16 approved (R16 her words "Platforms can move out tracks beside them so that they don't overlap."); ~70 min.
- T-6758: brief artifacts/trainworld/scratch/orchestrator/brief-t6758.md (re-run brief.py: it was refused while t6766 held main.ts).
- T-6768 L1 (plan + check 2b5f8007f; holds track-rules.md, so not beside T-6769). T-6764 (plan 021ebe549; low priority).
- T-6766 L2-L4: file as tasks from notes/T-6766-plan.md (the task stays open with them as its Context).
**To plan or ask:** T-6771 (+ N stations passed spam-click adds stations twice; small). T-6772 (placement ghost laggy snapping to a street; asked her which tool and for the save, unanswered). Autosave's ~1 s gzip read-back after a paid edit reaches players: file as an ack. T-6768's 3 proposed rule rows (undo, save round trip, spread curve speed): her OK before L4. T-6269 needs a diagnosis after 3 runs. T-6668's left part (D6's update retries, v0.4 turning): check whether T-6705 did it.
**Unproven or owed:** T-6705's big shortenings, pinned at landing as run-past removal: Helsinki 50 L7 "Line 4" 11.2 -> 1.6 km, boblovespi TX 92.9 -> 58.8 km, game 324 L56 117.7 -> 51.1 km; look at Helsinki 50 L7 on rebuilt 8800 to confirm it still serves all its stops. T-6766 unverified on her North America save (pack timeouts in the check). gemini_agent.py resume after a stop not yet proven live (T-6194's landing check). The publish skill lacks the release-branch step (settings changer). NYC figure diff for the 12-15/16 landings (list in git: this file at 2322f431a). List her NA save under "Her saves" in docs/test-scenes.md.
**World data:** T-6732 lands from t6732 after world data's market-only pass ("From world data" below). China packs out on purpose; China's solve deletes shipped rows' data/work hand-offs, so the watch's "missing: ... cells.bin" lines tonight are expected.
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t5960l, t6720, t6731, t6732 world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json (she added the PowerShell agent-tree.mjs allow rule; hers to commit), app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** account 1's (A, B, F) can't take over after the account switch; the next orchestrator starts fresh on the other account and starts its own standbys.
**Task ids:** next free T-6773 (check TASKS.md and ARCHIVE.md; world data files in the same range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-16 15:5x world data orch 14: T-6732 (tree t6732, green, r-28ad6677) needs a 2.3 h market-only pass before its code can land. Agreed: world data runs the pass from t6732's code after China's solve (first confirming master reads packs with zone_dg/zone_dt), then messages; I land t6732 code + WASM at once in one finish. If master can't read them, one finish with the pass output copied in.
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
