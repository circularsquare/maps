# Orchestrator handoff, trainworld

Orchestrator: session 0f1b9f4b-25fe-4017-82d2-e69edf0c4763, name trainworld orchestrator 16, account 1 (app), since 2026-12-21 16:48
Updated: 2026-12-21 20:45

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (16 while she is away, back to 14 when she returns).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.5, live 0.4.7.4; no hotfixes unless she calls one. Keep 5-7 slots full (the launch refuses an eighth), one always a simplification. Her words today: scratch/orchestrator/her-words-orch{3,8,9,11,12,14,16}-2026-12-21.md. World data (world data orch 0) has 4 cores by day, 6 at night: Canada's full redraw is running; message it "pause for T-x", then "landed".
**0. Anita is away about 24 h from 12-21 11:41** but writes in this tab now and then (17:30-18:00). New sessions start only on a turn she began; standbys E to H are used in order. **Opus builds by default until 12-25** (docs/orchestrator.md "Current settings"); never mention Claude usage to her, she watches it herself. A track plan that adds or rewords a rule waits for her: file the ask and take the next task.
**1. Next update: 0.5.1, the merged beta**, in a few days: notes/plan-0.5.1.md. The daily complaints scan is due 12-22 (Discord read 12-21 17:30; the 16 in-game reports sorted 20:10; resource check read, told her). The smoke passed on master 12-21 14:45 (about 207b4bbbb) and on 8800.
**2. 8800 is at 219187df9**, over 110 commits behind. She is home about 14:00 on 12-22 and needs no rebuild before (her 12-21): rebuild it once, late morning 12-22, with the smoke (docs/orchestrator/publish.md first), so it holds the night's landings.
**3. Next starts, all Opus, `brief.py <id>`; board at 7 (full):** T-7343 (simplification, planned; needs net.rs free, T-7222 holds it), T-7401 (planned, after T-7396), T-7408 and T-7409 once their plans are in (both for 0.5.1), T-7203, T-7339 (T-7352 after it), T-7313 (landing 2 of notes/T-7237-plan.md; give `--files`), T-7228, T-7229, T-7337. T-7363's Helium run at night. After T-7370: T-7398 and T-7399 (need plans), T-7410. T-6804 and T-6807 wait for section 6; T-6948 lacks only New York timings.
**4. Running:**
- **Opus builders (Agent tool, end with this session):** **t7350** (T-7350, stations on single track in 0.4 saves): started 19:32, lands after t7403. **t7370** (T-7370, redraw 1b): code written; told 20:30 to pass only voted orders to the next zoom, 20:32 the Neon review's one fix (a dropped parting vote); then real saves, timing, mock-up comparison, gates. **t7407** (T-7407, P1, money): started 20:27; stops if master doesn't explode in its first test. **t7396** (T-7396, simplification): started 20:33 beside t7222, one line each in net.rs and draw.rs. Reports may miss the inbox: after each, `reports.py sweep --session <this id>`. Opus 5.6 runs at high effort (her yes); try `--effort medium` (claude_agent.py) on a few small builds and tell her how they compare.
- **T-7397** (P1, her ask, lag after an hour): measured on master (notes/T-7397.md): 1 GB more kept in 75 minutes, freezes double, three places keep old data after edits, in 0.5.0.5 too. Opus plan then Neon check running (plan-t7397.log); build it at the next slot, before T-7409. After it lands repeat the 75-minute session at night. Told her 20:45.
- **t7403** (T-7403, P1, locals move onto passing tracks built after them): resumed 19:35 with its review's one finding (stopping asked per direction), then full suite, held saves (it lists the lines that move for my approval), natteru's IC1 and KSA2; lands before t7350 (both add tests to passloop_tests.rs). Then **T-7404** (platform picks count lines passing through; her yes, rule wording in track-rules.md) needs a plan.
- **T-7408** (P1, Android spikes): Opus builder started 20:45. **T-7409** (P2, loop trains): planned and checked, next after T-7397. **T-7222** (branch at a junction): code written, Neon review running (review-t7222.log), then full tests, gates.
- **T-7401** (single off a double serves both ways): planned and checked (fixes at the top of its plan); starts after T-7396 lands. T-7406 is its second half.
- **Compaction trial** (docs/orchestrator.md "Your own cycling"): she can't approve the settings changer's hook until about 12-22 14:00; don't check context size, just update this file now and then.
- **Closed today by orchestrator 16:** T-7391, 7392, 7394, 7395. Landed: T-7393, 7390, 7385, 7371, 7227, 7381, 7379, 7400, 7380, 7402, 7389, 7359. Pushed 20:28.
- **T-7363:** 25 public saves converted on master 5079011e7 (scratch/t7363/community-results.json): 7 saves lose 10 lines that ran in the beta (C15 2, C13 2, C02 2, C23, C07, C06, C10), 11 gain track, **C02 loses 12.7 m, look at it first**, C08 and C01 take over 300 s in every build. A Helium run repeats it on master and adds it to review/convert-survey-2026-12-21.md. Its survey.mjs reads the WASM in tree t7363: keep the tree.
- **Settings changer** asks her itself for one more test of the four denied tool groups and the skills.
**5. Models:** every Claude started from the tools runs Opus 5.6; an Opus builder started with the Agent tool takes only the short name, so check which one it runs. world data orch 0 is on 5.5.
**6. Speed for 0.5.1:** no fair pair against 0.4.7 exists (review/speed-051-stock-1221.md). On a quiet night: re-save New York and Tokyo by notes/T-6596-plan.md's steps, then one paired session of master against v0.4.7.4: perf_bench on nyc, tokyo, belgrade and edit_bench on New York; it settles T-6260, T-6804, T-6805 and what is left of T-6807 and T-6596. Also the 40 held saves and the smoke. Owed: one New York figure diff for T-7202, T-7237, T-7326, T-7329 and T-7334 together (pattern scratch/fdtrack/run1221c.sh; bus30.net since T-7385).
**7. Held:** T-7311, T-7231 until placing a blueprint station on built track is timed on a big save. T-7287: converting old saves' last node stations moves platforms by up to half a length, against goal Track 1, so ask her first (not filed). T-7324's trial of landing groups and T-7377 run to 12-24. T-7323: plan reads 18 of 20. Reports g361 fits T-6903 and T-5456; g363 needs a save. T-7347 set aside. 995 growing groups found by T-6558 have no owner task.
**Still owed to her:** Helium against Neon after T-7299; a daily summary with the net lines of game code (+3986 at 17:57) and track-rules growth; whether panning on her Asia save still stutters on 8800.
**Waits on her:** `asks.py list`. Server deploy of shonei-server ee93493 (T-7293) and 7d8eb48 (T-7296), no migration, before or with the 0.5 live publish.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (lift on her word). Backup sign-in may expire around 12-26 (notes/backup-403-2026-12-20.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused:** T-6838, T-6275 (NYC packs).
**Trees kept, no agent:** t7347, t7363, t6366 (hers), t5900 (the 0.4.7.4 backport, until 0.5.1), t6846 (world data's), t7336.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Task ids:** next free after T-7413 (world data shares the range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md). No rush: a missing list already reads as empty.
- 12-21 02:55 world data orch 0: for a publish, pick the newest publishable freeze (`freeze.py list`): **20261220-192931** now.
  Later ones aren't publishable until Anita has settled Venezuela's commute reach. Her call on Bangladesh: "im fine shipping with a 130k hole here".
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours (artifacts/trainworld/t5885/opus-review.md finding 1;
  Neon's start artifacts/trainworld/t5885/diff.patch). Not urgent.
