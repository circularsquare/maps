# 0.4 saves on 0.5: every known loss, and what happens to it

Anita, 12-22: "we should keep track of progress on these and make sure not to let any just drop unintentionally."
This is the one list. A row closes only when its lines run in a survey rerun, or Anita has said to leave it. When a task
here lands, write the commit and the lines still stopped in its row. New cases go in as new rows. The orchestrator keeps
it; T-7506 (the rerun before 0.5.1) can't close while a row is open.

Line ids are the survey's (save, line). Causes: notes/T-7494.md. Survey: notes/T-7491.md.

## Lines that stop: 178 of the 17,236 that ran in 0.4, in 53 of 157 saves (survey finished 12-22)

102 were traced first (the first 54 saves). T-7506 read the other 74 and the ten that
were not explained again on 12-23 with T-7500 to T-7503 in (track build 20c6c495c180, taken as dfb04ba51): 48 run and 36
still stop, each with a cause in the table. Traces: notes/T-7506.md. C02 L445 was found by hand.

**Final count for 0.5.1 (12-23 14:40, all 157 saves in 0.4.7.4 and on 8800's build cd7def8e7): 35 lines stop, in 23 saves; 30 are named on
the card, 5 are not (iz9i9rnp L51, k9sj7wvk L39, qmdm82q3 L4, 4eg8fxpm L3 L17).** All 35 have a row below, every save opened. 9 lines in 2 saves
lose over half their trains, on the card. Survey: artifacts/trainworld/scratch/t7491/survey-a0377ef5d719-bf095b6f751b.json.

| Cause | Lines | Which | Task | State |
|---|---|---|---|---|
| 1. The check refuses a good route | 33 | C22 L59 L61 L62 L63 L66 L67 L68 L69 L70 L93 L94 L113; C14 L53 L54 L59 L60 L86 L87 L122 L123 L124; S19 L19 L25 L26; C15 L97; S35 L73, and S35 L58 to L64 (need T-7502 too) | T-7500 | landed 9453b76c9 (12-22): 26 of its 27 run, no running line worse, 29 more crossovers in 5 saves. Still stopped: S21 L41 (T-7508). Of the seven that needed T-7502 too, S35 L58 runs since. L59 and L61 run since e1eb0ac20 (T-7530, 12-23) |
| 1. The same, but the return never passes a listed stop | 1 | S21 L41 | T-7508 | landed 8dde295d2 (12-23): it runs, with one crossover added; no other line of S21, S31, S35 or C22 changed |
| 2. Sent to an extra platform | 19 | C15 L1 L3 L17 L18 L26 L28 L65 L76 L83 L96 L101 L122 L128; C22 L92 L123; S20 L170; S13, S16 and S17 L3 | T-7502 | landed 0a360cb70 (12-23): 15 of its 19 run, and S35 L58 (cause 1); no running line stops. T-7503's survey confirms all 16 on the later build. C15 L122 runs since T-7503 (46d6a390a (12-23)), its detour gone with T-7526 (86 km each way, 9.5 trains an hour as in 0.4). S13, S16 and S17 L3 run since e1eb0ac20 (T-7530, 12-23) |
| 2. The same, other half not listed | 2 | C15 L12 L105 | T-7526 | both run since T-7503 (46d6a390a (12-23)), with 0.4's stops, and at 0.4's distance with T-7526 (km each way: L12 35.5, L105 27) |
| 2. Sent to a stand-in platform at Akashi | 2 | yyq5ymt3 L1 L6 | T-7526 | both run with T-7526, at 0.4's distance and trains an hour |
| 3. Needs a crossover partway | 11 | C06 L250; C09 L61; C14 L76; C15 L22 L70 L71; C19 L4 L12 L27; S19 L10; S31 L9 | T-7503 | landed 46d6a390a (12-23): all 11 run, no running line changed. C15 L22's detour is gone since T-7530 (50 km each way) |
| 4. Not tried again once the joins settle | 9, and C02 L445 | C06 L376; C19 L19 L38 L42 L50; C20 L19; S23 L22; S29 L29; S33 L48 | T-7501 | landed 46d6a390a (12-23): all 10 run. S23 L22's detour is gone since T-7530 (12 km each way). Long detour one way still (km out and back), named on the save update card since T-7558: C19 L19 21 and 86, C19 L42 21 and 53, S29 L29 260 and 647 |
| 5. 0.4 skipped a listed platform | 4 | C15 L78 to L81 | T-7526 | L79 and L81 run since T-7503 (46d6a390a (12-23)), and at 0.4's distance with T-7526 (38 km each way). L78 and L80 run with T-7526 (36.5 km each way, as in 0.4) |
| 6. Junction with no link, no crossover fits | 7 | C14 L56; S29 L52; S23 L16; C19 L55; dz7ycnuc L66 L92; C13 L60 | none: the player adds a link; the card names the line | closes with the rerun |
| 6 and 9 together: a junction with no link, and no turn at the last station | 2 | kg7ixe2w L55; C01 L222 | none for the link; T-7497 for the turn | the card names both |
| 7. Turns at a bare track end | 3 | S10 L11 L12; C16 L27 | T-7503 (loading half of T-7460) | landed 46d6a390a (12-23): all 3 run. T-7460 stays open for lines a player draws |
| 8. Reversed where no turn fits | 2 | C21 L18 L23 | none: the player changes the line; the card names it | closes with the rerun |
| 9. No crossover room at the last station | 8 | C13 L30; S36 L21; 8ng66bk6 L32 L33 L34; whigy6j9 L45; C01 L37 L173 | T-7497 | set aside by Anita, 12-22, to look at again if more lines need it: 6 more do; 12-26: C13 L30 is another case, it doesn't run even with its whole route both ways, cause not traced |
| 9. No crossover room at a station partway where the line reverses | 7 | S21 L33; C22 L117 L118; 2rxa7mzv L9; ifh2gg37 L2 L19; sb5dg8cm L171 | none: the player moves the stop or adds track; the card names the line | closes with the rerun |
| 10. Repaired onto platforms or track not built | 4 | C14 L95; 4eg8fxpm L3 L17; iz9i9rnp L51 | T-7526 (C14 L95); T-7508 (the other three) | all four run (C14 L95 since 0.5.1; the others with T-7508, for the update after) |
| 11. 0.4 ran the built part of a line that was partly planned | 4 | S30 L148; k9sj7wvk L32 L39; qmdm82q3 L4 | none | open, Anita's call: trim to the built part, or leave planned and say what to construct. L39 had no trains in 0.4 |
| 12. A loop whose track goes around only one way, set Both ways | 7 | C15 L23 L24; S31 L125 L151 L152; C01 L658 L659 | T-7553 | all 7 run: loading sets them One way and the card says so |
| 13. The route search gives up too early | 1 | C06 L415 | T-7554 | done: runs on January 1 master, 264 km and 4 trains, none of the 433 lines of the save broken; probably the higher search limit of T-7618 (8409dc2c1), not traced (notes/T-8285-plan.md) |
| 14. Repair taken back because a neighbour then breaks | 1 | j8nvmwsa L7 (the neighbour is L3) | T-7554 | both run, already so in the 12-23 survey; checked again 12-24 |
| 15. Route is fine, timetable refuses it over one stop | 1 | dz7ycnuc L52 | T-7554 | runs and earns once T-7554 lands (notes/T-7554.md) |

### Listed as not traced, and running on 20c6c495c180 (48 lines)

- C01: L208 L252 L331 L455 L510 L511 L791 L827 L828
- yyq5ymt3: L3 L4 L5 L11 L12. msfexau5: L34 L35 L39 L40 L52. gyvahn9m: L74 L77 L78 L79
- C03: L251 L260 L621. efvqsrw8: L14 L15 L16. p8wmu5fz: L31 L35 L38
- dz7ycnuc: L50 L69. 7f9muenw: L52 L57. h9rxxgyr: L16 L17. i3nadw9s: L3 L4
- 54wwcscq L114; C10 L73; bvbyphpx L28; kg7ixe2w L136; sb5dg8cm L43; u9c5z5y6 L102; uf9iyu57 L2; uzxkzg2x L47
- C02 L128 runs since T-7503.

## Everything else a save loses

| Loss | How many (all 157 saves) | Task | State |
|---|---|---|---|
| Route over 5% longer | 23 lines | T-7493, named on the card | planned |
| A stop 0.4 served one way is now served both ways, and T-7526's rule doesn't cover it (the stops read on S35 and C22 are on track that runs both ways; the other saves' weren't read) | S35 L59 to L64; C22 L108 L111 L112; S19 L20; C14 L64; S31 L23; S33 L35. Over 5% longer one way: S35 L62 (out 14.8 to 22.3 km) and L64 (out 16.6 to 24.6, back 28 to 17.6) | T-7526 for S35 L62 | open, not traced further |
| Over half its trains and more than 2 | 7 lines: S22 L53 L66; S36 L25; C03 L361 L542; C13 L38 L73 | T-7493, named on the card | planned |
| Round trip over 5% slower, route the same | about 700 lines | none | Anita, 12-22: "leave it out" of the card |
| Stopped but not named on the card | 6 lines in 5 saves in the 12-22 survey (S20 L170 one of them). In the 34 saves read 12-23: 2 lines left, qmdm82q3 L4 and k9sj7wvk L39 (T-7508 made 4eg8fxpm L3 L17 and iz9i9rnp L51 run). Both load as planned. L4 is missed because its save has no usable record of which lines ran, and then only broken lines are named. L39 had no trains in 0.4 | T-7506 | open |
| Stops lost | 14 in S10 | T-7506, not traced | open |
| Stops gained | 87 in 16 saves (S21 L18) | T-7502 for the added return stops; T-7506 counts what is left | open |
| Passing tracks, split stations, profit, stop order | see T-7491 | none | Anita, 12-22: "dont care" |
| Converting takes minutes on big saves | CPU seconds, master to T-7511 part A: C13 99 to 41, C06 195 to 182, S33 349 to 269, C08 785 to 594. Clock seconds before it: C15 49, S31 390, C01 721. Once per save | T-7511 part A landed 2672f8eb1 (12-23), same routes | No further work planned for 0.5.1 (Anita, 12-22: not a big issue, it happens once). T-7511 closed 12-26: C08 opens in about 187 s on 8800 with nothing else running. T-7512 is P3 |
| Trams sharing streets take longer around once the stopped ones run again | C22 L112: 5,753 s in 0.4, 4,081 on master, 8,225 with T-7500; 32 trams longer in 3 saves | T-7506, not traced | open |
| Round trip 9 to 16% slower with the same route after T-7502 | C15 L125, C22 L80 L81 L82 | T-7506, not traced | open |
| Round trip about 21% longer with the same route on one build before T-7503 landed; the same as before on the last build | C16 L2, waiting where L27 runs again | none | accepted by the orchestrator, 12-23 |
| Lines set by their number of trains run up to three times less often, waiting whole headways at their ends for faster trains (0.5 saves opened in 0.6) | 17 lines in 2 of 18 saves counted: 8ng66bk6 L36 L42 L48 L49 L80 L81 L87 L89 L101 L102 L103 L119 L122 L124 L125 L126, 2zx44bbq L112 | T-8683 | at most 1 in 10 of a line's trains wait; all 17 run more trips than before (1,860 -> 2,459 a day). Some trains still come too late for their next departure: L126 misses 13% of its trips, L103 12%, L125 11%, L87 9%, the rest 6% or fewer; accepted by the orchestrator for 0.6, 01-01. A save below level 139 works its waits out again once on load (notes/T-8683.md) |
| Trips take longer to calculate after opening | C13 147 s against 75 s in 0.4, one run each | T-6260, on the laptop (T-7507) | open |
