# T-8518 plan: a Terminal wherever a real line ends

Rust in one build program and its library half, one docs sentence. The game itself does not change. Scripts and figures: `artifacts/trainworld/scratch/t8518/`.
Written against master with T-8405, T-8503, T-8508, T-8530 and T-8487 still out.

## Is it still true
Yes, and none of the pending trees changes it. `realsave` gives a Terminal only where at most one piece of track meets the station (`built_ports(n) <= 1`).
A line that ends where another runs on gets none, so its trains share one platform at 4 minutes each: 15 an hour, 13.6 across another line's track.
- In the 63 shipped saves 713 line ends have no Terminal. 396 lines have that end as their limit; 26 of them run under 75% of their data, 90 trains an hour short.
- Barcelona L8 (Moli Nou), Shanghai 1 (Shanghai Railway Station), Bengaluru Green (Peenya Industry): one platform lit, limit 15.0, reason "turning". With the Terminal
  bought as a player buys it, all three light two platforms and turning is no longer the limit.
- **The gain is smaller than 90.** Behind the end the shared double track is the next limit, and lines on it share it in proportion. See "Trial".

## Model
**Every station where a real line's trains turn back at its end has a Terminal.**

This replaces the dead-end rule, it is not added to it. Of the 2,969 Terminals in the 63 saves, 2,957 are at the end of an open line and 576 more stations get one. The other 12:
- Two are where a closed line turns back at its first stop (Dubai's tram at Al Sufouh, Shanghai T2). They keep it. Without it their limit halves, 15 to 7.5.
- Ten lose it: a line only reverses there partway (Fujisawa, Kashiwa and Hanno near Tokyo) or passes (Orly, Happy Valley). A partway reversal keeps to one platform with or without a
  Terminal (T-4178). Taking all ten away in copies of the saves changed no line's limit (`off.mjs`).

`realsave` already lays each line's turnbacks after the Terminals are
given (`cycle_new_line`), and that step already picks two platforms and lays the crossovers at a Terminal. So nothing else has to change.
- Why not only the ends that need it: that takes a first pass for capacity and a second one for track, and the answer changes with every line's trains.
- Why not buy them in the finishing step (`fit_trains`, `--resave --finish`): the lines would be laid for one platform first and mended after.
- Rings (`LoopKind::Circle`) don't turn and get none. A closed line that turns at its first stop is stored as `Balloon` (`lap_kind`), so the test is "not a `Circle`".

Track rules: 0 rows added, 0 removed, 0 reworded. The plan uses E30 and E7 as they are.

## Steps
1. `sim/src/real_finish.rs`, new `give_terminals`: for every live line that isn't a `Circle`, give the station of its first and last stop the Terminal bit, once each. Returns how many it
   gave. Reads stored stops and loop kind only; no mode, size or track count.
2. `sim/src/bin/realsave.rs#main`: the loop over dead ends goes, and calls `give_terminals` at the same place (before `TrackWorld::new`). The log line says "line ends", not "dead-end stations".
3. `docs/architecture.md` "Real networks": "Every dead-end station has a terminal, as real termini turn trains on all their platforms" becomes
   "Every station where a line ends has a terminal, also where another line runs on, as real termini turn trains on all their platforms".

## Readers
What moves is who gets the bit. Owner after the change: `real_finish::give_terminals`. Nothing reads the count except the log line; no script parses it.
- `sim/src/bin/realsave.rs:569` the `built_ports(n) <= 1` test, the only use of `built_ports` in the build: goes
- `sim/src/bin/realsave.rs:567,574,670` the count and its log line
- `docs/architecture.md:1270-1271` the sentence
- Readers of the bit, unchanged, all by station: under `sim/src/track/`, `capacity.rs:434`, `net/turn_end.rs:38,217,595`, `save/migrate_runs.rs:33`, `wasm/crossovers.rs:617`, `wasm/joins.rs:47`,
  `wasm/mend.rs:224`, `wasm/onetrack.rs:29,57,313`, `wasm/platforms.rs:152`, `wasm/turns.rs:1282,1632`, `wasm/upgrades.rs:19-99`

## Deletes
- The dead-end loop in `realsave.rs#main` and its T-3233 comment.
- No old path stays. `--resave --finish` never gave Terminals and still doesn't: it keeps a save's stations as they are.

## Tests
- `real_finish.rs`, extend `new_lines_turn_on_both_platforms_of_a_terminal` (no new test). Fixture: `scenes::straight` with West, Middle and East, as
  `shared_codes_keep_their_bullets_and_distinguish_shorter_patterns` uses. One line West to East, one West to Middle, Terminals from `give_terminals` in place of
  `set_station_upgrade`. It must show two places at both ends of both lines (Middle has one on master's rule).
- Same file, one assertion in `ring_names_survive_a_second_finish`'s scene (`scenes::double_ring`): `give_terminals` returns 0 for a ring.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test real_finish`. No `--full`: no code the game runs changes. No game check, no benchmark.

## Trial
No code was changed for this. On copies of shipped saves, each line end was given a Terminal through the game's own button (`trial.mjs`). Trains were set back to what
the data asks, with and without the Terminals, and both were finished by the existing `realsave --resave --finish` (`fin.py`, `cmp.mjs`).

| City | Line short at a passed end: trains an hour before -> after (asks) | City's trains an hour | Neighbours that lose 0.5 or more |
|---|---|---|---|
| Berlin trams | 21: 3.2 -> 4.1 (4.1); 37: 5.7 -> 8.9 (9.5); 67: 4.2 -> 9.0 (9.3); M2: 12.2 -> 15.4 (16.5) | 796.0 -> 808.5 | none |
| London, Metropolitan from Aldgate | Uxbridge 7.6 -> 8.9 (9.6); Watford 2.8 -> 5.1 (5.3); Amersham 1.5 -> 2.7 (3.1); Chesham 0.9 -> 1.7 (2) | 582.4 -> 587.8 | none |
| Moscow trams | 4: 7.5 -> 8.7 (9.3); 7: 5.6 -> 8.9 (9.1); 47: 2.4 -> 3.5 (3.3) | 826.9 -> 833.2 | 50, 32 and the other 4, 0.5-0.7 each |
| St Petersburg trams | 7: 7.5 -> 8.8 (9.3); 23: 5.6 -> 8.7 (9.1) | 726.9 -> 729.3 | A 9.1 -> 8.1, 27 9.2 -> 8.7 |
| Melbourne trams from the University | 64 short 1.0 -> 1.3 (1.5); 67: 4.7 -> 5.5 (6); 67 short 2.1 -> 2.8 (3.3); 5: 2.7 -> 5.8 (6.3); 72: 2.1 -> 4.7 (4.8) | 347.1 -> 356.2 | Glen Waverley 5.5 -> 4.9 |
| Tokyo, Joban local | 13.0 -> 17.6 (18) | 1643.3 -> 1647.7 | none |
| Bengaluru, Green (Peenya Industry) | 13.1 -> 18.3 (21.3) | 92.8 -> 95.7 | Green from Madavara 10.5 -> 8.3 |
| Delhi, RMGL | 12.6 -> 15.1 (18.8) | 218.1 -> 220.9 | none |
| Shenzhen, 2 | 11.9 -> 14.3 (17.3) | 317.9 -> 318.5 | 2&8's two patterns, 1.0 and 0.7 |
| Suzhou, 3 | 12.0 -> 13.7 (16.3) | 234.5 -> 234.5 | 11's two patterns, 1.1 and 0.7 |
| Barcelona, L8 | 11.9 -> 11.9 (19) | 246.3 -> 246.3 | none |
| Changsha, 3 | 13.2 -> 13.2 (18.5) | 134.9 -> 134.9 | none |
| Shanghai, 1 (Shanghai Railway Station) | 13.1 -> 12.8 (18.3) | 346.6 -> 345.2 | 1 from Fujin Road 14.6 -> 13.5 |

- All 26 lines go from 180.1 to 231.4 of the 268.4 trains an hour they ask for: 88 short becomes 37. 23 of them reach 75%. After their neighbours' losses the 13 cities gain 45 trains an hour.
- Barcelona L8, Changsha 3 and Shanghai 1 stay short. Their end no longer limits them, the merge onto shared track does. Shanghai's two patterns ask 35 trains an hour of one double
  track that carries about 30. That is the game's rule working, not something this task can fix.

- Paris and New York, run as a control for lines not on the list: 781.4 -> 781.4 and 430.9 -> 431.1 trains an hour, no line changed by 0.5.
- No Terminal was refused, no line stopped, no capacity warning at any level, before or after.
- In 17 cities where it was counted, 214 line ends got a Terminal and 211 light two platforms. Three stay on one: Guangzhou's Shenzhen Airport - Zhuliao at Zhuliao, Rome's 19 express at Gerani, Melbourne's WIL at Newport. They run
  as today. So level track at these ends (T-8508 gives it to dead ends only) is not what holds them back, and this plan leaves `reallevels.py` alone.
- The trial buys Terminals after the turnbacks are laid. The build gives them before. Same platform pick, but the figures may differ a little.
- Not tried: the other 48 cities' trains an hour, and the pending trees' code (the trial ran a master program of 12-30).

## Orchestrator's run before landing (workers can't run realsave)
Build `realsave` from the tree and from its base, then `python ab.py <base exe> <tree exe> ben suz ned chs shz bar sha ber` in the scratch folder (kept plans, one core; Bengaluru and Suzhou take
1 and 3 s a build). Land when, against the base in the same run:
- no line is GONE (Shanghai's T2 keeps its trains), no more turnbacks are refused, no more capacity rows;
- Delhi's RMGL, Bengaluru Green (Peenya Industry) and Suzhou 3 run more trains than on the base.
A line that shares track with one of those may lose trains. That is the sharing rule, and not a reason to stop.

## What the player will see
In a new game on a real network, more stations have a Terminal: every one where a line ends. Lines that end partway along another run more often, and some lines sharing their track a little less. Ten stations where trains only reverse partway or pass lose a Terminal that did nothing.
Each Terminal has its usual upkeep, 0.2% of its price a day: US$75k on a tram stop at grade (real networks lay normal tram track), US$75k at grade, US$240k at level -2. Running games don't change.

## Not asked for
Nothing.

## Edit time, derived state, goals
Edit time: nothing runs in the game. Derived state: none, the bit is stored on the station as before. Goals: none further away; no refusal or undone edit is added.

## Order
- **On master first: T-8405** (tree t8405). It edits the same two files (`keep_sides` in `real_finish.rs`, its call in `realsave.rs#main` 30 lines below the loop this plan replaces) and the same docs section.
- Before the 63 are rebuilt, in any order with this one: T-8503 (which platforms a new end picks), T-8530 (a very short line with Terminals gets one crossover per end; more
  Terminals would mean more such lines), T-8487, T-8508. No shared files with this plan except the `docs/architecture.md` section.
- T-8515's comparison will show lines that lose trains to a neighbour. Expect the ones in the table.

## Production files
- `trainworld/sim/src/real_finish.rs#give_terminals#new_lines_turn_on_both_platforms_of_a_terminal#ring_names_survive_a_second_finish` (`give_terminals` is new)
- `trainworld/sim/src/bin/realsave.rs#main`
- `trainworld/docs/architecture.md`

## Estimate and builder
35 minutes: 15 for code, test and sentence, 20 for the build and the test run on a busy machine. The orchestrator's run adds about 10. Gemini Neon.

VERDICT: simplest
