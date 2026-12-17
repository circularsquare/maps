# Orchestrator handoff, trainworld

Orchestrator: session 881c4fad-4f29-4b31-b764-8c36ea13b7f2, name trainworld orchestrator 19, account 1, since 2026-12-16 19:24
Updated: 2026-12-16 21:55 (orch 19 handing over at its context limit)

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (not updated for 12-16's landings).
**Her 12-16 evening direction (DECISIONS lines in Track and Saves and performance):** "lets not start any new ideas unless they make this code simpler." Reviews: notes/edit-speed-review-, track-review-, test-review-2026-12-16.md. Edit speed: later-click chain closed (T-4442, T-6750); page redo next (T-6766 L1-L4); sim scoping landings continue. Track: "every old line keeps running" dropped (0.4.7 still converts at a very high rate); new track features held (T-5456, T-6545, T-6632, T-6195, T-6318: mark the holds on the tasks); T-6516 gap mark only (update the task); T-6705 stops after plan 4. Tests: cut track tests to ~500 rule-keyed, clearest first, agents judge unnamed tests (T-6768).
**8800:** 63b2ceb0a. Since: T-6759, T-6647, T-6760, T-6491, T-6765, T-6595, T-6761, T-6763, T-6762. She asked what she'd see; rebuild once T-6766 and T-6705 land (her call pending: now vs wait; I said wait unless she plays tonight).
**Running (reports reach the inbox):**
- t6705d (T-6705, Astra, 21:37, tree t6705c): fix the sketch's phantom zero-metre steps past a planned fork at source (2 T-5970 tests; fixtures unchanged), full suite, held-saves list. Known: 12 line/save pairs shortened; game 324 L0/1/27/50 via new crossover 3526; L16 unchanged (shunt_short), out of scope. Land with --goal-ok a-2026-12-16-46, pin accepted routes with --why; close T-6668 with it.
- t6766 (T-6766 = page redo L1, Astra, 21:26): plan notes/T-6766-plan.md (calls at top). Step 0 confirmed trigger B; L1 built, typecheck green; told to run the normal check (play.mjs --cores 4) and report Fate left; then resume it fresh for the held-state check. Review: Neon (app code). After landing, file L2-L4 from the plan as tasks.
- t6747 (T-6747, Astra, 21:51): delete the play-call cap (her "ok lets delete"); tooling.
- diagaddtrack (Opus helper): notes/addtrack-side-platform-2026-12-16.md: why Add a track from the track selection lays a track ~10 m off beside a side platform and shortens it (R90's "10 m or more beside an outward platform"); she wants both entry points on the station platforms view's path ("we can just unite them"). Next: put R90's old and new wording to her, then one task (Astra).
- T-6726: plan written (notes/T-6726-plan.md: lay_joins stores joins and ramps in one step or refuses with Issue::JoinApart; +70/-51; R9/R13 Code/Check cells only; ~70 min Astra; old notes/T-6726-check.md is for the old plan). Next: Neon plan check; rewrite the task Goal to "No edit can store a join between pieces of 2+ tracks whose rails end over 0.5 m apart; old saves keep theirs as saved"; file the new-refusal ack with its string "These tracks wouldn't line up here. Try joining them at another spot". Open: her 14:47 answer on T-6618 picked mending old fake hops on load; tonight's later call says old saves load as they are, so the plan keeps them as saved: tell her that reading. Closing T-6618 leaves goal T3 unserved (tasks.py check will list it).
**Ready, waiting on files:** T-6768 L1 (plan + check committed 2b5f8007f; launch after T-6705 lands: track-rules.md). T-6764 (plan committed 021ebe549, brief artifacts/trainworld/scratch/orchestrator/brief-t6764.md, tree t6764b; after T-6705: validate.rs; low priority per the review).
**To plan:** T-6767 (measured, notes/T-6767.md: the 5-6 s block is 8800's dev-only I5 sweep; fix = check only edited lines, stand point vs its own piece). Autosave's ~1 s gzip read-back after a paid edit reaches players: file as an ack. T-6768's 3 proposed rule rows (undo, save round trip, spread curve speed): her OK before L4. T-6269 needs a diagnosis after 3 runs.
**Her open questions in chat:** OK to force-delete trees t6705b and t6764 (`agent-tree.mjs remove <t> --force` refused by auto mode)? Rebuild 8800 now or after T-6766/T-6705?
**Unproven or owed:** gemini_agent.py resume after a stop not yet proven live (T-6194's landing check). The publish skill lacks the release-branch step (settings changer). NYC figure diff for the 12-15/16 landings (list in git: this file at 2322f431a). List her NA save under "Her saves" in docs/test-scenes.md.
**World data:** T-6732 lands from t6732 after world data's market-only pass ("From world data" below). China packs out on purpose.
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t5960l, t6720, t6731, t6732 world data's. t6705b, t6764 (see her open question). t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** trainworld A, B, E, F listed (A and B by name in ListAgents).
**Task ids:** next free T-6769 (check TASKS.md and ARCHIVE.md; world data files in the same range).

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
