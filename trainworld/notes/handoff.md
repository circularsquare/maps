# Orchestrator handoff, trainworld

Orchestrator: session b2e1f1d8-292a-4a15-a21e-5912287e9bde, name trainworld orchestrator 23, account 1 (app), since 2026-12-23 23:00
Updated: 2026-12-24 13:45

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14 while she is home).** Goals: trainworld/GOALS.md. **Live: hotfix 0.5.1.1 for everyone since 12-24 13:20** (build my1szh8z, freeze 20261223-183010, website 7baf519, notes/plan-0.5.1.1.md); merged back (b5b0f769f), T-7666 closed, tree r051 removed (branch tw/r051 stays for a next hotfix). Keep 5-7 slots full, one always a simplification. Opus builds until 12-25, medium effort (docs/orchestrator.md "Current settings").

**0. State at 13:45 on 12-24.** Anita is awake and a bit sick: few questions; her words: her-words-orch23-2026-12-23.md. **Open with her:** a-2026-12-24-44 (tell players about very long detours, T-7681; build only on her yes) and, asked in chat, pushing the open-source copy (committed in ../trainsworld-export as 23fabec; the push was refused, so only on her yes to it).
**Builders (all under session b2e1f1d8):** T-7618 with T-7639 (t7618, a806b6b55e6386f4b): built, suite 1413 passed; traces six lines of trainsworld-game-day-324.save that load on other routes (L16 105.0 -> 49.7 km) before it may land; T-7103 closes with it, row in notes/T-7323.md; then file "hovering a stop on a line with one-way stops is slow on a big network" (50:4991, 43 s). T-7654 (t7654, a82807426ba796c16; the simplification; shares params.rs with t7618, which lands first). T-7679 (t7679, a61066dedd431d0be). T-7665 with T-7649 (t7665, a4eb69b5a762e76c1). T-7671 (t7671, a8936a092936a1a54; its count script is run by a helper once its WASM is ready: artifacts/trainworld/scratch/t7671/count7671.mjs).
**Waiting:** T-7661 (t7661, aa7623d032ea58eeb, idle, parked) is rebuilt per notes/T-7661-decisions.md after T-7618; T-7669 after it (also the two loop gaps in notes/T-7554.md). T-7667 with T-7659 after T-7618: first ask her R82, R97 and the grey button's text "Passing tracks can't be laid at this station." T-7266 (planned, checked) after T-7654 (history.rs). T-7652 may close unbuilt after T-7654. T-7653 landing 2, and one perf_bench run and the New York compare for T-7552 by a helper. T-7511 after T-7618. T-7681 on her yes.
**Next steps:** 8800 rebuild about 15:45 (now 8a8ed8777, 09:43); a bullet list to her of what starts next. On 12-25 UTC count graphics losses with scratch/orchestrator/crash7628/rate.py (T-7628). Player reports: last read 11:46, every 2 to 3 hours by an agent into notes/player-bugs-2026-12-24.md.
**World data** (orch 22, local_312917bf-651e-49c6-8677-91e910ff3148): re-solves Hong Kong and Singapore; pipeline landings wait for its freeze and sync. T-7690 (income floor 0.02, hers) is filed.
**New modes (T-7581):** design agreed, plan in 16 landings (notes/T-7581-plan.md, state in T-7581-state.md); third draft checked 12-24 (notes/T-7581-check3.md, pass with small fixes; street tram upkeep in landing 14 must be cleared up: 10k cut before or after the 0.6). Landings 1 and 3 are T-7691 and T-7692, landing 2 is T-7595; 1 starts once T-7618 and T-7654 have landed (params.rs), 2 and 3 side by side after it; file the others as they come up. Mine: a rule for old games short of cars before landing 7; two acks (picker, track bar and Modes sheet; numbers, 6 m level and upkeep by use); landing 6 also reports running costs raised. Her answer for goals T4 and T9 is recorded (a-2026-12-24-43).
**Release checks owed before the privacy page goes online:** notes/release-findings.md.
**Held on her word:** T-6730's landings B, D, E, F and T-7600 ("none of the new long trips stuff is finalized"); T-4335, T-7311, T-7229, T-6873, T-7570. No AWS run until T-7592. Riders stuck after edits (Discord 1585593208639856690): not settled, nearest T-7606. T-7640 needs the player's answer.
**To judge, probably closable:** T-6768, T-7325 (one smoke run), T-5649 (one screenshot), T-7324 (trial over).

**6. To ask her, file each with asks.py first:** the server deploy (T-7293, T-7296, 256 MB accounts, T-5868's one save check; all committed in shonei-server) now that 0.5.1 is live; friends plan's two questions (T-3850); strings: "Already a stop", "Too close to another stop", "Transit share still calculating", T-7505's "Inactive", "Inactive because it stops in {city}", "{line} is inactive because it stops in {city}.", T-7596's and T-7593's; lines partly built in 0.4 (T-7554); T-7546's design; wording in notes/T-5906-plan.md and T-7469-plan.md; design wishes from Discord (orch15/reports/findings.md section 3); which old map data to purge from R2 (8 versions, 27.5 GB); T-7287. Open: `asks.py list`; also remove tree t6366 (asked in chat); T-7631 (branch too close).
**Owed to her:** Helium against Neon; a daily summary with net lines of game code; how the compaction trial went.

**7. Planning sessions, top level, she talks to them directly:** New modes (T-7581, local_dd2983e5-75a1-4a68-88d5-bb979fe936d2; when it says the plan is checked, file its landings), Trips abroad (T-6730, local_b36dd195-1aad-4e10-be88-3d83bdd9cd66), Domestic long trips (T-7600, local_778f28aa-bde0-44cb-a3df-61a877d41f79). Don't relay their reports in detail.
**0.4 saves:** 35 of 17,236 lines stop in 157 saves, 30 named on the card (notes/old-saves-0.5.md is the one list; update a row whenever its task lands).
**Laptop:** a3ce11050eb3102a9 does all ssh; our files only in C:\Users\anita\trainworld-timing. Keep tree t5900 (only 0.4.7.4 build with matching data).
**Trees:** swept 12-23 (nine removed, patches in artifacts/trainworld/scratch/treesweep-2026-12-23); the watch names old ones every 12 hours (T-7620, live): start a sweep agent on its `trees:` line. t7336 is only empty folders that `remove` can't clear. t6366 is done with (its patch and note are saved there, compared byte for byte); `remove t6366 --force` was refused by auto mode 12-24, so it waits for her yes; t6846 stays for T-6846's unlanded code, which waits with trips abroad (its hotel sweep is in the main data/work now).
Keep trees: t5900 (only 0.4.7.4 build with matching data), round-bench, t6846, t7336
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (lift on her word). Backup sign-in may expire around 12-26 (notes/backup-403-2026-12-20.md).
**Unchecked:** "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds. **Paused:** T-6838, T-6275.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Disk:** 51 GB free at 01:10 (15.7 GB cleared, notes/T-4088.md); world data told, its next solves can start. On her yes to a-2026-12-24-2: eight old release builds, about 57 GB; delete nothing there before it.
**Task ids:** next free T-7693 (world data shares the range; grep first). **Her words:** artifacts/trainworld/scratch/orchestrator/her-words-orch15-2026-12-22.md and her-words-orch23-2026-12-23.md (asleep since 23:33).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md). No rush: a missing list already reads as empty.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours (artifacts/trainworld/t5885/opus-review.md finding 1;
  Neon's start artifacts/trainworld/t5885/diff.patch). Not urgent.
