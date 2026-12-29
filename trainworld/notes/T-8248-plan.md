# T-8248 plan: real networks open without capacity alerts or repeated line names

**Call made mid-build, 12-29 10:11 (orchestrator, answering t8248's question 1):** Agreed: don't rebase. Run the full test on your present base and report; I arrange the rebase on T-8256 and a second full run before the landing. Name in your report the lines in realsave.rs where T-8256's store call and its two checks have to end up relative to yours. Question: "agent-tree rebase commits dirty work as WIP contrary to no commits, and rebase is absent from trusted list. Please arrange rebase from orchestrator before full test or confirm leave rebase to landing and run full on current base. I prefer landing handles rebase."

**Call made mid-build, 12-29 10:16 (orchestrator, to t8248):** A small addition from world data, no name you write changes (T-3836 will reuse it at the start of a game). In sim/src/real_finish.rs, in the library beside joined_names.rs under the same feature so the app's build can call them: (1) a pub function ends(net, line) that returns the 'first - last' piece (one station if both are equal, each cut at ' / '), reading names from net, not from realsave's own node_names; your name rule uses it. (2) a pub function letter_of(name), your copy of lineLetter.ts letterOf, separate from the rename. If you have already finished the full tests, make the change and run them once more. No answer needed.

**Call made mid-build, 12-29 10:39 (orchestrator, to t8248):** World data: drop my last addition if you haven't built it (the pub ends(net, line) and letter_of for T-3836). Build exactly as the plan has it. If both are already in, leave them only if your own name rule uses them, and not public beyond that. No answer needed.

**Call made mid-build, 12-29 10:57 (orchestrator, to t8248):** Reviewed by Neon (artifacts/trainworld/review/t8248-T-8248-code-written-20261229105255143328-neon.md): the service, route and capacity parts are right. Fix two things. (1) name_lines must give the same result when run twice: a line that already has a stored symbol from an earlier run is neither renamed nor given another symbol, so 'JC Central' (a ring whose ends are equal) never becomes 'JC Central Central' with bullet J. Tests: run it twice on such a ring, and the skip for a name that already holds ' - '. If hand-built saves can have a line_symbol before the first run, say which and pick the rule that is still right for them. (2) The shared cases for letter_of and lineLetter.ts letterOf that the plan asks for: one small case file both tests read, with the edges (c2c, a 6-character code, lowercase words without digits, 'Line 12345'). Run your new tests, agent_cargo.py check, the typecheck if you add an app test, and the gates. No rebase and no full Rust tests: those come after T-8256 has landed. Report in 8 lines.

**Call made mid-build, 12-29 10:58 (orchestrator, answering t8248's question 1):** Confirmed: no full suite until T-8256 has landed and I have rebased you; the real_finish tests and the other listed checks now; 8 lines plus the end. Question: "The resumed brief says no full Rust tests and 8 lines, automated tail says test --full and 10-30 lines. I propose no full suite until after T-8256, filtered real_finish tests and all other listed checks now, 8 lines plus END. Confirm?"

**Call made mid-build, 12-29 11:21 (orchestrator, answering t8248's question 2):** The ledger works again at 11:21; the computer was at 99% load and the lock timed out for everyone, nothing is stuck. Yes: retry the Rust tests and the other checks, one claim at a time (the compile check can wait until the tests are done). If a claim fails a second time, report with what has run and I finish the rest. Question: "Both the manual claim and Rust test failed after 19 min waiting with cores.json.lock held for 45 s. I retried manual claim and started compile check. Can you check the ledger lock from the orchestrator side? I propose retrying the Rust tests and other outstanding checks once claims work."

**Call made mid-build, 12-29 11:56 (orchestrator, to t8248):** About later_turnbacks_shorten_only_the_detour: the scene is wrong, not reroute. Both laps are 117,000 m, twice the 58,500 m between the stops, before you call anything, because both crossovers stand before the first line is set; the early line has no detour. Give it one more try: first only a far crossover (about 75000), then the early line, then the near crossover the way the real build gets it, by the single-line operation of the late line or by laying the piece on the world without the app's rerouting; assert that the early lap is longer BEFORE calling reroute. If that one try fails, delete this test and say so: the proof is then Melbourne's real build, line 72 1,096 to 291 m and the CBE 68 to 8.4 km past Dandenong, which I run in the comparison. Don't run it a fifth time. Then the compile check and your report.

**Call made mid-build, 12-29 12:08 (orchestrator, to t8248):** T-8256 is on master now (9702efdc6). (1) Rebase your tree yourself: node trainworld/checks/agent-tree.mjs rebase t8248. It stops on one conflict, sim/src/bin/realsave.rs. Settle it as your notes say: store the joins before turnbacks, your check after naming, before encoding, in the build and in the resave path; nothing of T-8256 is lost. Then agent-tree.mjs continue t8248. If either command is refused to you, report at once. (2) The one more try at later_turnbacks_shorten_only_the_detour with the scene of my last message: far crossover at 75000, early line, assert its lap is longer, then the near crossover without the app's rerouting, then reroute. If it fails, delete the test. (3) agent_cargo.py test --full, once, and what your last report lists as pending: the hand-built save scan, typecheck, held saves, pipeline discovery, gates. Report in 12 lines: T-8256's and your tests passing together, counts, anything the merge changed.

**Call made mid-build, 12-29 12:37 (orchestrator, answering t8248's question 1):** Yes, both beside the full suite, one core each. If your time runs out in the queue, report with what has run and what hasn't; I resume you for the rest. The full suite comes first. Question: "Rebased, last fixture failed creating Early and removed as directed, full suite started. Last session you asked for one claim at a time. Queue took 20 min for filtered, about 60 min remain for 4 more claims. Can I queue manual 1-core pipeline discovery and save scan alongside agent_cargo auto claims? I propose yes, both with their own core claims to finish in time."

**Call made mid-build, 12-29 13:08 (orchestrator, answering t8248's question 2):** Yes: into app/src/game, as the sim's tests already read other files there. After the move: agent_cargo.py check, the Rust shared-letter test alone, lineLetter.test.ts, test_freeze_app and the typecheck. No second full run; the landing does one. Question: "Pipeline discovery failed only test_every_path_the_app_and_sim_reach_is_in_their_copy: app copy lacks sim/fixtures/line-letter.tsv. I will move it into app/src/game and point Rust include_str there once the full suite finishes. No behaviour or cases change. I propose running agent_cargo.py check and the app/pipeline checks after that instead of a second full run as brief says once. OK?"

**Call made mid-build, 12-29 15:21 (orchestrator, answering t8248b's question 1):** You don't build Rust and I don't widen that rule: I build realsave from master and put it at artifacts/trainworld/scratch/t8248b/realsave.exe, probably within half an hour (it appears there only when finished; REALSAVE_EXE points to it). The rest: yes. Your own driver script in your scratch folder, worker_copy.py for the inputs, pipeline steps that write only below scratch/t8248b, with the hand-made cities' paths and Toronto's groups redirected in memory; before the first of those runs, check that nothing it opens for writing lies outside your scratch. One claim for the whole run. Distances: yes, from the save's own paths against the rebuilt model where an old save has none. While you wait: copy inputs, write the comparison, prove it on mel, hij and mos from scratch/t8248m. If a command is refused, don't go round it: report it. Question: "The trusted scratch command is described as read-only reproduction only, raw cargo forbidden, but the brief needs a long scratch build and simbin.build like t8248m. Can you authorize running a scratch driver with simbin.build targeting scratch, worker_copy.py for extracts, and scratch-only pipeline builds with hand city out paths and Toronto groups redirected in memory under one manual claim? Also shipped saves lack hop_m. I propose reconstructing distances from save paths against rebuilt models where old snapshots lack them."

**Call made mid-build, 12-29 16:02 (orchestrator, to t8248b):** realsave.exe is there: artifacts/trainworld/scratch/t8248b/realsave.exe, master's sim at 736fa1eff. Start building once your comparison gives the known results on mel, hij and mos.

**Call made mid-build, 12-29 17:04 (orchestrator, to t8248b):** Excellent work, thank you. My reading of your eight held cities: names, joined sides of a stop, newer map data, and airport shuttles that route_drop leaves out on purpose; I ship them. Two last looks in the game, the same way as before, one city after the other, nothing else: (1) Hong Kong, Tokyo and New York from the SHIPPED saves (data/packs/real, read only): how many alerts of each kind at final demand, beside your 13, 1 and 1 for the rebuilt ones, and for Hong Kong the lines and how full, old and new. (2) London and Toronto rebuilt: open, final demand, alerts, one shot each; for Toronto say whether trams still stop at both sides where stops were joined. Report in 10 lines: a small table old against new.

VERDICT: simplest. One pass sets the trains of the lines that stand at a full place, one rule names lines. No list of cities, no save format change.

**Changed since the check (2026-12-29):**
- Trains: no loop. One pass with `Capacity::fill`, equal shares, never fewer trains at high demand than at medium. City Circle keeps 3 trains of 5.
- `pass` no longer needs 0 rows: the report lists them.
- Names: every renamed line's bullet is stored as it shows today. Routes are compared by code, read back from the name. Readers checked.
- Train-km was counted on whole track pieces before. The figures here use the lengths trains really run.
- Done command, budget row and docs heading added.

## Rules
1. **Each line gets the trains for the rate it can run with no place over 90% full.** Lines sharing a full place give up the same share.
2. **Lines that share a name in a city are told apart by their two end stations.** The bullet does not change.

## Cause of the alerts
133 rows in 18 of 42 cities at opening (07:00, high demand); medium 6 cities, low none.
- 99 merges: lines sharing a track are given more trains than fit. `trim_lines` (`realcorridors.py:1268`) trims on an estimate that misses merges, turning and one-track stretches.
- 23 turning: one platform turns 15 trains an hour. 11 one-track stretches: the crossover is over 450 m from the end platform (`throat.rs` `THROAT_MAX_M`).
- The settle cuts each line's rate until its fullest place is exactly full. The trains that no longer fit stay and wait.
- Against 8800: Moscow 26 and Hiroshima 6 agree. Hong Kong 16, here 4: the rest are probably crowded-line rows, which come from riders. This plan doesn't remove those, and fewer trains can add some. Berlin 13, here 15: not explained.

## Fix 1: trains
New `sim/src/real_finish.rs`, called in `realsave.rs` after `allocate_unallocated()`:
1. For each demand level, rate = 0.9 x `fill`(settled rate / 0.9), all lines level. `fill` is used as it is.
2. Set those rates with no train counts, to read the round trips at that load.
3. A line the fill cut gets rate x round trip, rounded down, at least 1 (2, and even, on a ring run both ways), never more than it had. Medium is capped at high, low at medium. Every other line keeps its count.

It has to follow `allocate_unallocated`: before the rates settle, round trips include huge waits (City Circle 282 minutes) and the shares come out wrong. Tried: City Circle fell to 1 train.

**Result, all 42 finished files:** 133 rows to 0, at every level. Real builds of 11 cities (hij ngo hon mel ist chs gua sha ber mos osa) also give 0, with every line running. 7 s at most a city.
- Over the 18 cities: trains 13,928 to 13,203 (-5.2%), train-km an hour at high demand -2.4%. Most lost: Melbourne -8.0%, London -5.9%, Moscow -3.8%, New York -3.6%. Riders not measured.
- **City Circle now:** 5, 3, 1 trains become 3, 2, 1. A tram every 12 minutes at high demand (10 before), 15 at medium (14), 24 at low (the same).
- 354 lines lose trains. The five that lose most run 2 or 3 trains, and rounding down leaves 1:

| Line | Trains | Every (minutes, high demand) |
|---|---|---|
| Osaka NS | 2 to 1 | 6 to 11 |
| Melbourne HBE, one pattern | 3 to 1 | 63 to 121 |
| Moscow Leningradskiy vokzal - Zelenograd-Kryukovo | 3 to 1 | 36 to 69 |
| Moscow Leningradskiy vokzal - Klin | 3 to 1 | 36 to 68 |
| London Southern, one pattern | 3 to 1 | 35 to 66 |

- 26 lines lose over 40%. Two softer ways of rounding leave too many rows, so rounding down stays. Up instead where down takes over a third of a line's trains: none loses over 40% (worst 29%), trains -4.5%, train-km -1.9%, but 33 rows stay in 8 cities (27 at high, 6 at medium, all orange, up to 99.5% at Clapham Junction). To the nearest: 56 rows in 12 cities.
- The build prints the rows left, by the Issues list's own test (`TroubleList.tsx` `itemsOf`: over 100% or holding a train, or 90% with a wait of 2 s), from `TrackApi::markers`. `report` puts them in `auto_<city>.json`.

## Fix 2: names
309 names are shared by 935 of 1,840 lines, in 39 cities: 206 are patterns of one line, 103 are other operators' same code or separate parts of a line.
- **Name** = code, first station - last station (each up to any " / "). A name that already holds " - " stays (21 lines). Where names are still equal, those with fewer stops than the longest get " express". 59 lines still share one: leave them.
- **Bullet:** store as the symbol what `letterOf` (`lineLetter.ts`) gives for the old name: the number of "Line N" or "Bus N"; up to 5 capitals or digits, or 5 letters with a digit ("T3a", "c2c"), whole; else the first letter. Set it on every renamed line. The Rust copy of those three tests and `letterOf` share one list of cases in their tests.
- **Order:** after colours are picked (`line_colour`, `palette_names`) and stations have their final names.

| Now | Then |
|---|---|
| JC, JC (Nagoya) | JC Nakatsugawa - Nagoya; JC Tadachi - Nagoya |
| E, E (Nagoya) | E Kintetsu-Nagoya - Ise-Nakagawa; E Kanayama - Nagoyako |
| L, L (Hiroshima) | L Hiroden-honsha-mae - Miyuki-bashi; L Inari-machi - Kanayama-cho |
| EAL, EAL (Hong Kong) | EAL Lok Ma Chau - Admiralty; EAL Lo Wu - Admiralty |
| 6, 6 (Berlin) | 6 Hauptbahnhof - Hohenstuecken Nord; the same with " express" |

The code stays in the stored name: the Lines tab's search and sort, group hovers and train tables use the name alone. Leaving the code out of the tab's row, beside the bullet, is a separate task in `app/`, not in this landing.

## Readers of names
- `save_service` (`realauto.py:1787`): reads the code back by taking the line's own " first - last" (and " express") off the end, since the file holds its stops. It works on old and new files, at any length. Tried: all 914 renamed lines read back to their code, and no name of today is cut.
- `realsave --resave`: also compare the symbol. Otherwise unchanged.
- `TrainTable.tsx`: another line's row shows its name after the bullet, since the two now differ. "JC" alone becomes the bullet and the full name.
- `cloneNames.ts`: a copy is "JC Nakatsugawa - Nagoya clone 1" (today "JC clone 1"), bullet J1 as today. A rename no longer changes the bullet, because the symbol counts as chosen. The player can still type one.
- `lineGroups.ts`: a new game has no groups. A group a player makes takes its oldest line's long name on its pill until named.

## Tests and done
- Rust, in `real_finish.rs`: two lines given too many trains at a merge end under 90%, with equal shares, whole trains, high never under medium; a line elsewhere keeps its count. Names: the five examples, an equal-ends set, and the bullet cases.
- Python, `pipeline/test_realauto_places.py`: `save_service` reads "Southeastern Cannon Street - Dartford" as Southeastern, and leaves "Detkovo - Povarovo" alone.
- Done command, together with T-8257: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_realauto_places.py`. Both allowed for a Gemini and a Claude worker.
- Budget row: **Trip figures, sim**.
- Docs: `docs/architecture.md` "Real networks".

## Rebuild and shared files
All cities with inputs, once, with T-8256 and T-8257. 14 have none; 6 of those have rows (cho hag lon nyc par tyo). Both steps work on a finished file, so `--resave` calls them behind a flag. One worker builds this and T-8257 on top of T-8256. None of T-8252's files.
