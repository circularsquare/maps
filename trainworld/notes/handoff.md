# Orchestrator handoff, trainworld

Orchestrator: session a0a286b0-606b-4b2c-9471-0eb71b02477d, name trainworld orchestrator 15, account 1 (app), since 2026-12-26 15:43
Updated: 2026-12-27 11:30

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**0.5.2 is live since 12-26 15:35** (commit ef1135a2e, freeze 20261225-120044, kept until the next release's freeze is chosen; a hotfix is built from there). **0.6 = the new modes and the new long trips together**, started in full on Anita's word (12-26 15:28); smaller updates may go out before it, no dates unless she asks. **New modes go first among the sim work** (hers, 12-27 00:06).
**The long trips are on master and checked** (code b9808a32b, rows 1996bff4d, freeze 20261227-104222; smoke 35 of 35, 12,226,116 trips, typical figures equal to the last digit; notes/switch-landing.md, "Going back" in its section 4). Tasks closed, world data and New modes told. 8800 builds from 1996bff4d since 11:11 (orch15/snapbuild7.log); tell Anita when it is up. Freeze 20261226-170549, riders/20261226-170549-before-switch and scratch/t7995/before-switch stay until T-8004 is done.
**Her words:** artifacts/trainworld/scratch/orchestrator/her-words-orch15-2026-12-26.md; before 12-26 15:43 her-words-orch22-2026-12-24.md. Short plain messages, no question cards. Text list for her: artifacts/trainworld/new-text-2026-12-27.txt (add "Flyover speed").

**1. Running (12-27 11:30)**
- **Landing agent** a353f07c973646221 (Opus). In: T-7732, T-8015. One round now: T-7964 (drawn bridges), T-8009 (curve target), T-7869 (passed stations; 1,765 passed each). Then T-8018 (track bar, icons, app only), one smoke for all, then a new 8800. Off the board, finished trees.
- **T-7996** Opus a789cd1a57f0a95cf (station upkeep by riders): done but for the comparison of today's rules: it rebases and runs scratch/t7996/same.js, T-7242's builder runs the same in its tree; pass the figures on, equal is the pass. Then lands.
- **T-8014** Sonnet ad32f0d7bf77a1108 (new train numbers): last tests; clashes with t7996 in trackSpecs.ts and en.json, the second rebases.
- **T-7993** Opus ad8e9b320cfff44ed (line past its waypoints): fix in, full runs, edit-work, picture; no second review if nothing else changed.
- **T-7819** Neon t7819 (longer platform takes the free side): last fixes, full runs; I look over its last diff; lands with --rules-ok (a-2026-12-25-6).
- **T-7653** Opus a31b09ad62426c5cb (needless waiting): counts missed trips on two saves; **its review waits until it reports** (the tool refuses while the builder is open; the t7653 review file of 12-24 is of another landing).
- **T-7242** Sonnet adbaabb6378902c2d (move arrow): one review fix (old refusal kept), full run. **T-7840** Opus a77db2105622f6636 (hotels inside a zone): review runs (orch15/review7840.log), Las Vegas picture for Anita. **T-7674** Sonnet a84ac6166e7381ebc (vehicle text check). **T-6212** Opus aa7f8c748feb316eb (speed view, tree t6212, off the board): three shader fixes, no third review, then lands.
- **T-6730 landing G** (world data's, tree t6730g, tooling only): it sends the tree when ready to land.

**2. Next**
- Up next: T-7998 (after T-8014), T-7987 (after T-7993), T-8006 with T-8003 (after T-7964, T-7993; Opus, 110 min), then T-7966 (notes at the top of its plan), T-7827 (after T-7964, T-7996), T-8016 (after T-7964, T-8014), T-7266 (beside or after T-7653: whichever lands second repeats the day-511 save check), T-7916 (loading card, Opus, 105 min; after t7964, t7996, t7840; its launch command is orch15/launch7916.sh; I run player-big once before it lands, 7 min), T-8013 (after T-7964).
- **New modes order:** T-7996, T-8014 -> T-7998 -> T-7883 (--rules-ok "cable cars: ok"; first step a trial with a hard stop) -> T-7997 (its tram stop section wants a check) -> T-7999 -> T-8002 (send its session the light full-width picture). T-8004 once, after T-7996, T-7997 and T-8014; its runs need a dev server on that master. T-7985 waits for that session's word (notes/T-7581-transit-share.md). Table: notes/T-7581-state.md.
- **Waypoints** (hers: work like stops; notes/T-8011.md): T-7993 -> T-7987 -> T-8011 (A, Sonnet, 2 h, line-edit files to itself) -> T-8017 (B, Opus; one more look at section 2 and the second own_vias while A is built) -> C -> T-7781 -> T-7783, T-7805 (held until then).
- **Track, after those:** T-7973 part B (builder ae08b29b3cf8449f5, without its waypoint item), T-7970 landing 2 (after new modes; ask the track lead about net/cycle.rs and wasm/vias.rs), T-7951, T-7992, T-8000, T-7990, T-7920 (P3), T-8019 to T-8021.
- **World data:** T-7559 (Europe's open borders to 0.10, her yes 12-25) one night, 12-28 to 12-29 at the earliest: about 6 hours with no other writes to data/packs, registry or rows and no pipeline landing; it asks me for the night first. T-7723 (hills) goes with a pack run once its sim half is ready.
- **T-7946, a small update before 0.6** (hers, "absolutely no rush"): notes/plan-0.5.2.1.md, branch from ae2a843f6 on freeze 20261225-120044; offer it in a quiet moment, publishing is a separate yes. T-7989 (files refused on opening a big save, c024) is a candidate.
- **T-7931, cores shared by real use:** measure this evening as before (artifacts/trainworld/scratch/t7931/; before: 10.7 of 16 cores on average). **T-7919** left: the smoke's color limit on a first opening.
- **Mention to Anita when fitting:** other track is always drawn over a busway it crosses; an unnamed group left with one line goes; a station's rider upkeep is paid hour by hour with the fares, one platform's 0.6 counts for the flat part only; with the new train numbers 196 lines set by a train count run over 3% less often and 8 of 2,167 rail lines run a train or more fewer; T-7959's memory run was skipped, memory is measured before 0.6; India-Pakistan 32,643 a day (closed border); Las Vegas' Strip shows 4% holidays until T-7840.

**3. Dated work**
- **12-26 evening: old backups.** `ssh root@5.161.112.237 "journalctl -u shonei | grep 'old backups'"`. The server only counts them (T-7596, live since 12-25 18:16). At 16:50 on 12-26: 9,500 games looked at, 19,207 backups (1.4 GB) would go, pass not finished, about 500 games an hour. After a "whole pass" line show her the counts and ask to switch deletion on (TRAINWORLD_EXPIRE=on in /opt/shonei/shonei.env and a restart: her second yes). Say with it: a save damaged only inside its track data counts as whole, so its old backups would go too (2 old games in November). The changelog's line about it (c1068) needs rewording if she says no. The server's store reaches its 32 GB alert about January 6 and refuses players at 40 GB, about January 17-29.
- Crash counts of 12-26 17:05 (scratch/orchestrator/crash7628/2026-12-26-evening): the clock worker's start timeouts are stalled downloads, filed as T-7937. 0.5.2 so far: 398 plays, 7 rows, all refused graphics, no clock worker out of memory; look again on 12-27 with more plays (any reopens T-7925, notes/T-7925.md). This PC's drive: 51 GB free at 17:05; Neon is looking at what grows (notes/disk-2026-12-26.md).
- **12-27:** T-7780's trial is judged: it stays, reasons in its notes; look again if master goes red once more; the code health review is due and doesn't file itself.
- **12-28:** graphics losses two days after 0.5.2 (T-7628, tools/ops/graphics_losses.py <folder>): 7.3 per 1,000 plays on computers in 0.5.1.1, goal 4. T-7650's reports from players too.
- Player reports: last read 12-24 21:45 (notes/player-bugs-2026-12-24.md). Only Anita answers players.

**4. Sessions, top level, on Opus; she talks to them directly, don't relay their reports in detail.** New modes (T-7581, local_718e044f-6446-4216-9503-d6f55c6fb004), Trips abroad (T-6730, local_2cc28477-83d9-4966-b04d-472df0c75f04), Domestic long trips (T-7600, local_1b8fe9d4-cc0a-4f89-9f81-07c2f47ec267), Track lead (docs/track-lead.md, local_32ce91a2-e999-4563-996c-2614d5aa1fed: new track design goes to it), World data (local_40186b18-e19d-4435-9052-84ee49541103). No standbys (hers, 12-25). They restart from notes/T-7581-state.md, T-6730-state.md ("Hand-over"), T-7600-handover.md.
World data makes a freeze with the new rows (since 15:37, an hour or more), then syncs them to master and sends the id; it also lands T-7898 with T-7909. Ask it for the freeze id before a build.
New modes: landings go to master hidden, on for 8800 at their own address once T-7694 is in. Mine to settle before landing 7: a rule for old games short of cars. Landing 6 also reports running costs raised.

**5. To ask her, file each with asks.py first:** the friends plan's two questions (T-3850); wording in notes/T-7469-plan.md; design wishes from Discord (orch15/reports/findings.md section 3); which old map data to purge from R2; removing the half-made tree t7777 (nothing of its own in it, the tool wants --force).
**Owed to her:** Helium against Neon; a daily summary with net lines of game code; how the compaction trial went.
**Held on her word:** T-4335, T-7311, T-7229, T-6873; T-7985 (ask that session before starting: its plan may change, notes/T-7581-transit-share.md). No AWS run until T-7592. T-7640 needs the player's answer. Riders stuck after edits (Discord 1585593208639856690): not settled.
**Changelog:** T-7866's line is long; shorter: "a stop added to a long bus line costs about a minute and a half at most (was over 4)", with the faster wide-spaced buses kept as its own line or dropped. **Smoke, 12-26 on a first opening:** bubbles after 5.4 s, colors after 49.0 s (T-7919; colors have no limit yet).
**Not filed:** "Account emails say Sign in" (small-fixes, P3: shonei-server noritetsu_password.go lines 459 and 1221 say "log in", noritetsu_site_test.go:58 expects the second; needs a server deploy); DECISIONS.md lines on T-6452 and T-3165 out of date; DECISIONS lines for the `terminal` glossary change and for T-7739 reversing T-7517; three small findings in notes/release-findings.md.

**6. Keep:** trees t5900 (the only 0.4.7.4 build with matching data), round-bench, t7336 (empty folders); artifacts/trainworld/scratch/treesweep-2026-12-23/t6846; scratch/t6730-plan and scratch/t7600; the uncommitted "tourists" entry in served.json. The laptop's files of ours are only in C:\Users\anita\trainworld-timing.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (lift on her word). Backup sign-in may expire around 12-26 (notes/backup-403-2026-12-20.md).
**0.4 saves:** notes/old-saves-0.5.md is the one list; update a row whenever its task lands. **Unchecked:** "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds. trainsworld-sao-paulo-day-925.save: "I5 parted rails" and "I5 drawn gap" on opening, no task yet.

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours (artifacts/trainworld/t5885/opus-review.md finding 1;
  Neon's start artifacts/trainworld/t5885/diff.patch). Not urgent.
