# Orchestrator handoff, trainworld

Orchestrator: session a0a286b0-606b-4b2c-9471-0eb71b02477d, name trainworld orchestrator 15, account 1 (app), since 2026-12-26 15:43
Previous: session bee0f665-2711-4543-8060-9d0d267e325d, name trainworld orchestrator 22, handed over 2026-12-26 15:43, finishing in-flight work
Updated: 2026-12-26 16:59

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**0.5.2 is live since 12-26 15:35** (commit ef1135a2e, build my4usnvj, freeze 20261225-120044, website 4ad6e8a, open source 76d525c; all checks of the live page passed; merged back in 250fc89a4). What is left of the release: the end of notes/plan-0.5.2.md. A hotfix is built from ef1135a2e on that freeze, which stays marked as kept until the next release's freeze is chosen. **8800 is on 24c489a6c**, the same game code.
**Anita, 12-26 15:28: "we can prob start on 0.6 stuff in full then".** 0.6 is the new modes and the new long trips together; smaller updates may go out before it. No dates unless she asks.
**Her words:** since 15:43 in artifacts/trainworld/scratch/orchestrator/her-words-orch15-2026-12-26.md; before that artifacts/trainworld/scratch/orchestrator/her-words-orch22-2026-12-24.md (complete to 12-26 15:38; `herwords.py <transcript.jsonl> <utc time>` beside it prints the rest). Short plain messages, no question cards.
**The handover was agreed with her 12-26 15:38.** The agents named below belong to orchestrator 22's session, which lands what it had in flight and then stops; everything else and all new work is the new session's.

**1. In flight, landed by orchestrator 22's landing agent (a1f34e721b68d375f), in this order**
- T-7903 landing 1 (tree t7903, Astra): its play check failed once in the tree (loading card never went away, a new line read "planned" for "running"), master passed; one repeat, a second failure goes back to the builder. Landings 2 to 4 follow (notes/T-7903-plan.md).
- T-7923 (tree t7923): short rows and "Paused" on the board (Anita, 12-26). Look at the board page once after it.
- T-7919 step 1 (tree t7919, Astra; early bubble colors, P1, hers): written; three review faults with one cause (a stored answer must say whether it is an estimate; the rule holds for every purpose). First the opening pair on player-big from the start menu: colors only at the final means it doesn't land. Step 2 of notes/T-7919.md is not to be built without weighing it again.
- T-7906 (t7906, Opus), T-7866 (500 m bus stops, t7866, Sonnet), T-7757 (t7757, Opus): each finishes its last runs, then --full and held saves by the landing agent.
- T-7777 landing 2 (t7777c, Opus): one last round since 15:20. If hover 28:621 doesn't cost less than half of master's 100.78 G, close T-7777 with landings 1 and 3.
- T-7692 (t7692, Astra; the acceleration of each train type), then T-7694 (t7694, written; the switch that hides the new modes until 0.6; its reports are unread in the inbox). T-7692 lands after T-7777 L2 and adds its `motion` field to the CycleRuns literal in cut_off.rs.
- T-7842 landing 2 with lane3.patch, after those.

**2. Next starts, as soon as cores and files are free**
- **T-7931, cores shared by real use (Anita, 12-26): being built since 16:36** (Opus tw-builder, tree t7931). Landing it: parts A (cores.py, .gitignore and the root CLAUDE.md bullets, by hand) and B of notes/T-7931-plan.md, at a moment with no landing and no timing run. The sampler for before and after: artifacts/trainworld/scratch/t7931/. Until it is in, two checks started together can get the same cores: start them some seconds apart.
- T-7924 (monorail drawn): with my landing agent since 16:48 for a last look and a comparison with master. T-7903: landing 2 is on master (334b47ecc); landing 3 and two lines for trainworld/CLAUDE.md wait for Anita's OK (auto mode refused my command, a-2026-12-26-20). My landing agent: a353f07c973646221.
- **T-7790's code is written and reviewed** (tree t7790 = the switch tree, all uncommitted there on purpose). **T-7933, income by region, is being built on top of it since 16:58** (Astra; the domestic session's plan notes/T-7600-income.md). Then H3a and H3b, then F. Only after C's rows exist: a copy of them kept, T-7933's rows, cmp_rows.py ... income, and the changelog's words on Beijing and Shanghai against master. The switch: notes/T-7600-plan.md "### C. The switch", "Run 1, sim and app". Nothing of the switch tree lands before all four steps are in (order: notes/T-7600-joint.md section 4: domestic, holiday places H3, trips abroad F with D). Keep a build of the last commit before the switch, with its freeze. C's rows are made after world data's sync.
- **T-7922** (Astra, P1, hers: the station tool's trip count) once T-7919 has landed or been dropped (both may touch cityBubbles.ts): notes/T-7922-plan.md, checked, fixes in.
- **New modes, after its simplification pass (notes/T-7581-simplify.md):** T-7595, then landing 4 (T-7929, T-7927, T-7928; notes/T-7581-landing4-plan.md) are checked and start one after the other once T-7692 and T-7694 are in (Opus or Astra). T-7929 and T-7928 raise the save level: put master's held-saves result at the top of the plan at launch. T-7930 (boats) comes after T-7928; that session writes its plan then. **T-7883 (cable cars, now a kind of track) also comes after T-7928**, plan to be written then; design notes/T-7883-track-design.md. A saved track piece has room for two more kinds: of cable, rubber-tyred metro and maglev, whichever lands first adds a fourth bit.
- **T-7813** (Neon, its own small tree, 45-60 min) once world data's sync is on master, and before the switch makes its last rows; else it waits.
- T-7920 (bubbles when a second save is opened, planned and checked) after T-7919; T-7921 is on master (759c9d687). The track lead is asked for plans of T-7750 and T-7778, and whether T-7900 and T-7885 are ready to fill a gap.
- New modes (its session, 12-26 15:42): T-7924 (monorail drawn, Astra) first; then T-7883; T-7595 (notes/T-7595-plan.md) once T-7692 and T-7694 are in; landing 4 after T-7595, its plan is being written; cable car prices after T-7883.
- Track order from the track lead: T-7727 L2, T-7750 before T-7760, then T-7782 (its plan first takes in notes/T-7782-check.md section 6), T-7781 (strings to Anita first), T-7783. In a gap: T-7869, T-7819 (need plans), T-7900, T-7885, T-7805, T-7778, and two quick looks that could close T-6838 (`?patch=check` on na640.save) and T-6187 (a very tight curve on 8800).
- Later: T-7669, T-7266; T-7696 round 2, then T-7697; T-7718, T-7720, T-7732, T-7734, T-7827, T-7839, T-7855; T-7838 (top of its plan; her rule: a rare faster train must not lower a place's riders). T-7840's sim half is ours, after the switch.

**3. Dated work**
- **12-26 evening: old backups.** `ssh root@5.161.112.237 "journalctl -u shonei | grep 'old backups'"`. The server only counts them (T-7596, live since 12-25 18:16). At 14:00 on 12-26: 7,989 games looked at, 16,196 backups (1.2 GB) would go, pass not finished, about 500 games an hour. After a "whole pass" line show her the counts and ask to switch deletion on (TRAINWORLD_EXPIRE=on in /opt/shonei/shonei.env and a restart: her second yes). Say with it: a save damaged only inside its track data counts as whole, so its old backups would go too (2 old games in November). The changelog's line about it (c1068) needs rewording if she says no. The server's store reaches its 32 GB alert about January 6 and refuses players at 40 GB, about January 17-29.
- **12-26 evening: crash counts** (`ssh root@5.161.112.237 "cat /opt/shonei/trainworld/{crashes,playtime}.json"` into scratch/orchestrator/crash7628/<date>/): "clock worker start timed out" on computers went from 7 to 25 rows on 12-25; file it if the 26th is like it. Look too for the clock worker running out of memory in 0.5.2: any at all reopens T-7925 (notes/T-7925.md; its 20-line fix is for whoever is in `Pass::search` next). This PC's drive: 72.6 GB free on 12-25, losing 11.7 GB a day; look again.
- **12-27:** judge T-7780's trial (two red masters on 12-25, t7118 at 22:36 and conns_tests t7526 at 23:06; the no-names module run missed the second); the code health review is due and doesn't file itself.
- **12-28:** graphics losses two days after 0.5.2 (T-7628, tools/ops/graphics_losses.py <folder>): 7.3 per 1,000 plays on computers in 0.5.1.1, goal 4. T-7650's reports from players too.
- Player reports: last read 12-24 21:45 (notes/player-bugs-2026-12-24.md). Only Anita answers players.

**4. Sessions, top level, on Opus; she talks to them directly, don't relay their reports in detail.** New modes (T-7581, local_718e044f-6446-4216-9503-d6f55c6fb004), Trips abroad (T-6730, local_2cc28477-83d9-4966-b04d-472df0c75f04), Domestic long trips (T-7600, local_1b8fe9d4-cc0a-4f89-9f81-07c2f47ec267), Track lead (docs/track-lead.md, local_32ce91a2-e999-4563-996c-2614d5aa1fed: new track design goes to it), World data (local_40186b18-e19d-4435-9052-84ee49541103). No standbys (hers, 12-25). They restart from notes/T-7581-state.md, T-6730-state.md ("Hand-over"), T-7600-handover.md.
World data makes a freeze with the new rows (since 15:37, an hour or more), then syncs them to master and sends the id; it also lands T-7898 with T-7909. Ask it for the freeze id before a build.
New modes: landings go to master hidden, on for 8800 at their own address once T-7694 is in. Mine to settle before landing 7: a rule for old games short of cars. Before landing 14: whether street tram upkeep is 10k before or after the 0.6 cut. Landing 6 also reports running costs raised.

**5. To ask her, file each with asks.py first:** the friends plan's two questions (T-3850); wording in notes/T-7469-plan.md; design wishes from Discord (orch15/reports/findings.md section 3); which old map data to purge from R2; removing the half-made tree t7777 (nothing of its own in it, the tool wants --force).
**Owed to her:** Helium against Neon; a daily summary with net lines of game code; how the compaction trial went.
**Held on her word:** T-4335, T-7311, T-7229, T-6873. No AWS run until T-7592. T-7640 needs the player's answer. Riders stuck after edits (Discord 1585593208639856690): not settled.
**Not filed:** DECISIONS.md lines on T-6452 and T-3165 out of date; DECISIONS lines for the `terminal` glossary change and for T-7739 reversing T-7517; three small findings in notes/release-findings.md.

**6. Keep:** trees t5900 (the only 0.4.7.4 build with matching data), round-bench, t7336 (empty folders); artifacts/trainworld/scratch/treesweep-2026-12-23/t6846; scratch/t6730-plan and scratch/t7600; the uncommitted "tourists" entry in served.json. The laptop's files of ours are only in C:\Users\anita\trainworld-timing.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (lift on her word). Backup sign-in may expire around 12-26 (notes/backup-403-2026-12-20.md).
**0.4 saves:** notes/old-saves-0.5.md is the one list; update a row whenever its task lands. **Unchecked:** "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Task ids:** next free T-7934; the track lead, the planning sessions and world data file from the same range, so grep first.

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours (artifacts/trainworld/t5885/opus-review.md finding 1;
  Neon's start artifacts/trainworld/t5885/diff.patch). Not urgent.
