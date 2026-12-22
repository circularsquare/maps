# Orchestrator handoff, trainworld

Orchestrator: session 0f1b9f4b-25fe-4017-82d2-e69edf0c4763, name trainworld orchestrator 16, account 1 (app), since 2026-12-21 16:48
Updated: 2026-12-22 08:45

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (16 while she is away, back to 14 when she returns).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.5, live 0.4.7.4; no hotfixes unless she calls one. Keep 5-7 slots full (the launch refuses an eighth), one always a simplification. Her words today: scratch/orchestrator/her-words-orch{3,8,9,11,12,14,16}-2026-12-21.md. World data (world data orch 0) has 4 cores by day, 6 at night: Canada's full redraw is running; message it "pause for T-x", then "landed".
**0. Anita is away about 24 h from 12-21 11:41** but writes in this tab now and then (17:30-18:00). New sessions start only on a turn she began; standbys E to H are used in order. **Opus builds by default until 12-25** (docs/orchestrator.md "Current settings"); never mention Claude usage to her, she watches it herself. A track plan that adds or rewords a rule waits for her: file the ask and take the next task.
**1. First: beta 0.5.0.6** (notes/plan-0.5.0.6.md "Where it stands", T-7414; her 12-21 'we should prob get this memory leak fix out asap'): built and reviewed, all 15 smoke checks that play the build pass; and so does the release leak check. Two source checks were judged by reading, not run (the plan says why); two stray zz-*.mjs files in its tree wait for her OK to delete. She OK'd the five English lines 12-22 about 08:00 and has the spike picture and the memory numbers. When she is home (about 14:00) ask only for the publish yes (build `-r2`) and the server deploy yes. Then **0.5.1**, the merged beta, in a few days: notes/plan-0.5.1.md. The daily complaints scan is due 12-22 (Discord read 12-21 17:30; in-game reports sorted 20:10).
**2. 8800 is at 219187df9**, about 385 commits behind. No rebuild before she is home (her 12-21), so one rebuild late morning 12-22 with the smoke (docs/orchestrator/publish.md first), with the night's landings. Check the built game includes the layout worker's file (T-7373).
**3. Next starts, all Opus, `brief.py <id>`:** after T-7426: **T-7429** (planned, checked; 0.5.1). Next free slot: **T-7443** (reversing on a dead-end track, small; before T-7229; not beside T-7438), then T-7425. T-7429 not beside T-7432. T-7438 (P2, failing test first; can start). After T-7229: T-7339 then T-7352 (same code), T-7244 (needs a plan). T-7420 (P3). T-7416's probe. T-7436 after T-7441 and T-7426. Simplification candidates: code health track finding 6 (after T-7229), T-5993 (needs a plan). T-7363's survey rerun after T-7426 and T-7429. T-6804 and T-6807 wait for section 6; T-6948 lacks only New York timings.
**Redraw's order** (my decision, told her; notes/T-7399-options.md pick 4): T-7374 (planned) and T-7425 next, both after T-7439 lands (same app files, not beside each other), T-7427 (after T-7372, 7428; short plan), T-7433 (after T-7374, 7425, 7427; ask her about the purpose filter first), 7375 (Hoboken, Woodside, Warsaw 5 and 6, Herald Square), 7376 (each needs a plan), T-7399 (measure how far one edit carries), T-7302 turns it on with her yes. 0.5.1 waits for none of it.
**4. Running:**
- **Opus builders (Agent tool, end with this session; resume with SendMessage to the id):**
  - **t7229 is stopped** (tree kept): 21 tests fail. Design round done (notes/T-7229-design2.md, my calls at its top): finish it after **T-7443** lands, with a fresh builder on the same tree.
  - **t7313c**: landing 3 reviewed and landing (scratch/orchestrator/finish-t7313c.log); T-7313 stays open for 3b and 4. I still owe its New York figure diff (section 6's list).
  - **t7442** (T-7442, bus heavy saves, run 1: the count only; a5ac41eeb629ca490) started 08:33. **t7443** (T-7443, reversing on a dead-end track; a3749443d24624ee4) started 08:30. T-7426 closed without code; day 324's five older lines are pinned.
  - **t7437 is stopped** (tree kept until notes/T-7437-design2.md is read): Woodside tangled. She finds master's crossings fine (12-22), so T-7437 is P3 and nothing waits on it.
  - **t7432** (T-7432, for 0.5.1; started 08:07): her 12-22 yes 'ok lets build' on R33's new wording (top of its plan). Id: the newest tw-builder in ListAgents.
  - **t7439** (T-7439, scattered train cars; a0c085042e57cbbac): in Neon's review (review-t7439.log), then land `--change fix`; its t4153-net failure is on master too. **t7441** (T-7441; ab6250a56c8037c9d): in review (review-t7441.log), then full suite, gates, timetable comparison on held saves.
- **Bus heavy saves (T-7442, her 12-22 questions):** plan done, told her; tell her what the count says. **Patch survey** (her question): notes/patch-survey-2026-12-22.md, told her.
- **Landed 12-22 morning:** T-7404 with T-7337, T-7428, T-7372, T-7435. T-7404's accepted routes are recorded for all 40 saves (a landing takes `--pin` only for its own 10; the rest go through `held-saves.mjs pin`).
- **From Discord, 12-22** (notes/discord-triage-2026-12-22.md): T-7431 landed; T-7432 is being built; T-7434 (doubling between passing loops) after it, its rule change needs her. T-7436 (turning past a platform priced too low) is planned: T-7441 first (after T-7435), then T-7436 (after T-7426 too). Ctrl while drawing still snaps to track beside it (item 7.1): documented that way, a design question for her, not filed.
- **T-7350** landed 12-21, kept open for adding new-york-2-0.4.save to the held saves. Consider a wider set for `held-saves.mjs --landing`: its 10 saves miss most of what T-7404 moved.
- **T-7203's question for her, when she is home:** on full track, should a headway line's timetable panel also show the headway it actually runs?
- Reports may miss the inbox: after each, `reports.py sweep --session <this id>`. Opus 5.6 runs at high effort (her yes); tell her how the medium effort builds compare (5992: one finding; 7412, 7413: none; 7419, 7431, 7430: none).
- **T-7397** (P1, lag after an hour): stays open until 0.5.0.6 is out and players' reports show it. T-7423 (leftovers) landed for 0.5.1; the 75-minute session before 0.5.1 shows its MB.
- **T-7416** (locals that don't move): notes/T-7416-diagnosis.md names four places the move can be dropped; T-7404 (landed) may fix some, so run the one probe the diagnosis describes (a scratch test over natteru's, boblovespi's and the Shanghai save).
- **T-7406** is T-7401's second half.
- **Compaction trial** (docs/orchestrator.md "Your own cycling"): she can't approve the settings changer's hook until about 12-22 14:00; don't check context size, just update this file now and then.
- **Landed since her bedtime (12-21 22:20):** T-7203, 7350, 7401, 7228, 7415, 7343, 7411, 7423, 7398, 5991, 5992, 7412, 7422, 7413, 7419, 7421, 7431, 7430, 7373, 7313 landing 2, 7404 with 7337. New York riders: 5991 and 7412 identical, 5992 moves three lines by under 0.01 a day. Last push 12-22 07:23; push at 50 unpushed.
- **T-7363:** 25 public saves converted on master 5079011e7 (scratch/t7363/community-results.json): 7 saves lose 10 lines that ran in the beta (C15 2, C13 2, C02 2, C23, C07, C06, C10), 11 gain track, **C02 loses 12.7 m, look at it first**, C08 and C01 take over 300 s in every build. A Helium run repeats it on master and adds it to review/convert-survey-2026-12-21.md. Its survey.mjs reads the WASM in tree t7363: keep the tree.
- **Settings changer** asks her itself for one more test of the four denied tool groups and the skills.
**5. Models:** every Claude started from the tools runs Opus 5.6; an Opus builder started with the Agent tool takes only the short name, so check which one it runs. world data orch 0 is on 5.5.
**6. Speed for 0.5.1:** no fair pair against 0.4.7 exists (review/speed-051-stock-1221.md). On a quiet night: re-save New York and Tokyo by notes/T-6596-plan.md's steps, then one paired session of master against v0.4.7.4: perf_bench on nyc, tokyo, belgrade and edit_bench on New York; it settles T-6260, T-6804, T-6805 and what is left of T-6807 and T-6596. Also the 40 held saves and the smoke. Owed: one New York figure diff for T-7202, T-7237, T-7326, T-7329 and T-7334 together (pattern scratch/fdtrack/run1221c.sh; bus30.net since T-7385).
**7. Held:** T-7311, T-7231 until placing a blueprint station on built track is timed on a big save. T-7287: converting old saves' last node stations moves platforms by up to half a length, against goal Track 1, so ask her first (not filed). T-7324's trial of landing groups and T-7377 run to 12-24. T-7323: plan reads 18 of 20. Reports g361 fits T-6903 and T-5456; g363 needs a save. T-7347 set aside. 995 growing groups found by T-6558 have no owner task.
**Still owed to her:** Helium against Neon after T-7299; a daily summary with the net lines of game code (+3986 at 17:57) and track-rules growth; whether panning on her Asia save still stutters on 8800.
**Waits on her:** `asks.py list`. Server deploy of shonei-server: ee93493 (T-7293), 7d8eb48 (T-7296) and the saved games limit 128 to 256 MB an account (her yes 12-21), no migration, with 0.5.0.6.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (lift on her word). Backup sign-in may expire around 12-26 (notes/backup-403-2026-12-20.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused:** T-6838, T-6275 (NYC packs).
**Trees kept, no agent:** t7347, t7363, t6366 (hers), t5900 (the 0.4.7.4 backport, until 0.5.1), t6846 (world data's), t7336.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Task ids:** next free after T-7444 (world data shares the range).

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
