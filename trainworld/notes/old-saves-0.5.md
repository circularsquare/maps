# 0.4 saves on 0.5: every known loss, and what happens to it

Anita, 12-22: "we should keep track of progress on these and make sure not to let any just drop unintentionally."
This is the one list. A row closes only when its lines run in a survey rerun, or Anita has said to leave it. When a task
here lands, write the commit and the lines still stopped in its row. New cases go in as new rows. The orchestrator keeps
it; T-7506 (the rerun before 0.5.1) can't close while a row is open.

Line ids are the survey's (save, line). Causes: notes/T-7494.md. Survey: notes/T-7491.md.

## Lines that stop: 178 of the 17,236 that ran in 0.4, in 53 of 157 saves (survey finished 12-22)

102 are traced (the first 54 saves), in the table here. The other 75 are listed under it, and C02 L445 was found by hand.

| Cause | Lines | Which | Task | State |
|---|---|---|---|---|
| 1. The check refuses a good route | 33 | C22 L59 L61 L62 L63 L66 L67 L68 L69 L70 L93 L94 L113; C14 L53 L54 L59 L60 L86 L87 L122 L123 L124; S19 L19 L25 L26; C15 L97; S35 L73, and S35 L58 to L64 (need T-7502 too) | T-7500 | landed 9453b76c9 (12-22): 26 of its 27 run, no running line worse, 29 more crossovers in 5 saves. Still stopped: S21 L41 (T-7508). Of the seven that needed T-7502 too, S35 L58 runs since; L59 and L61 still stop (T-7530) |
| 1. The same, but the return never passes a listed stop | 1 | S21 L41 | T-7508 | landed 8dde295d2 (12-23): it runs, with one crossover added; no other line of S21, S31, S35 or C22 changed |
| 2. Sent to an extra platform | 19 | C15 L1 L3 L17 L18 L26 L28 L65 L76 L83 L96 L101 L122 L128; C22 L92 L123; S20 L170; S13, S16 and S17 L3 | T-7502 | landed 0a360cb70 (12-23): 15 of its 19 run, and S35 L58 (cause 1); no running line stops. T-7503's survey confirms all 16 on the later build. C15 L122 runs since T-7503 (46d6a390a (12-23)), long detour one way (86 km out, 233 back): T-7526. Still stopped: S13, S16 and S17 L3 (T-7530) |
| 2. The same, other half not listed | 2 | C15 L12 L105 | T-7526 | both run since T-7503 (46d6a390a (12-23)), with 0.4's stops, but a long detour one way (km out and back: L12 35 and 190, L105 27 and 98) |
| 3. Needs a crossover partway | 11 | C06 L250; C09 L61; C14 L76; C15 L22 L70 L71; C19 L4 L12 L27; S19 L10; S31 L9 | T-7503 | landed 46d6a390a (12-23): all 11 run, no running line changed. C15 L22 takes a long detour one way (50 km out, 108 back): T-7526 |
| 4. Not tried again once the joins settle | 9, and C02 L445 | C06 L376; C19 L19 L38 L42 L50; C20 L19; S23 L22; S29 L29; S33 L48 | T-7501 | landed 46d6a390a (12-23): all 10 run. Long detour one way (km out and back), T-7526: C19 L19 21 and 85, C19 L42 21 and 52, S23 L22 31 and 12, S29 L29 257 and 641 |
| 5. 0.4 skipped a listed platform | 4 | C15 L78 to L81 | T-7508 (L78 L80); T-7526 (L79 L81) | L79 and L81 run since T-7503 (46d6a390a (12-23)), long detour one way (38 km out, 130 back). L78 and L80 still stopped |
| 6. Junction with no link, no crossover fits | 4 | C14 L56; S29 L52; S23 L16; C19 L55 | none: the player adds a link; the card names the line | closes with the rerun |
| 7. Turns at a bare track end | 3 | S10 L11 L12; C16 L27 | T-7503 (loading half of T-7460) | landed 46d6a390a (12-23): all 3 run. T-7460 stays open for lines a player draws |
| 8. Reversed where no turn fits | 2 | C21 L18 L23 | none: the player changes the line; the card names it | closes with the rerun |
| 9. No crossover room at the last station | 2 | C13 L30; S36 L21 | T-7497 | set aside by Anita, 12-22 |
| 10. Repaired onto platforms or track not built | 2 | C14 L95; S30 L148 | T-7508 | open |
| Not explained | 10 | C15 L23 L24; S31 L125 L151 L152; C22 L117 L118; S21 L33; C06 L415; C13 L60 | T-7506. Lead for C15 L23: look at the one-way single track on its loop first (notes/T-7504.md) | open |

### Stopped, not traced yet (74 lines, 28 saves; C02 L128 runs since T-7503)

Task T-7506. Rerun these saves with T-7500, T-7501 and T-7502 in, then trace only what still stops. A line leaves this list
when it runs, or moves into the table with its cause.

- C01 (14): L37 L173 L208 L222 L252 L331 L455 L510 L511 L658 L659 L791 L827 L828
- yyq5ymt3 (7): L1 L3 L4 L5 L6 L11 L12
- dz7ycnuc (5): L50 L52 L66 L69 L92. msfexau5 (5): L34 L35 L39 L40 L52
- gyvahn9m (4): L74 L77 L78 L79
- 8ng66bk6: L32 L33 L34. C03: L251 L260 L621. efvqsrw8: L14 L15 L16. p8wmu5fz: L31 L35 L38
- 4eg8fxpm: L3 L17. 7f9muenw: L52 L57. h9rxxgyr: L16 L17. i3nadw9s: L3 L4. ifh2gg37: L2 L19. k9sj7wvk: L32 L39.
  kg7ixe2w: L55 L136. sb5dg8cm: L43 L171
- 2rxa7mzv L9; 54wwcscq L114; C10 L73; bvbyphpx L28; iz9i9rnp L51; j8nvmwsa L7; qmdm82q3 L4; u9c5z5y6 L102;
  uf9iyu57 L2; uzxkzg2x L47; whigy6j9 L45

## Everything else a save loses

| Loss | How many (all 157 saves) | Task | State |
|---|---|---|---|
| Route over 5% longer | 23 lines | T-7493, named on the card | planned |
| Over half its trains and more than 2 | 7 lines: S22 L53 L66; S36 L25; C03 L361 L542; C13 L38 L73 | T-7493, named on the card | planned |
| Round trip over 5% slower, route the same | about 700 lines | none | Anita, 12-22: "leave it out" of the card |
| Stopped but not named on the card | 6 lines in 5 saves (S20 L170 one of them) | T-7506: name them, or they run by then | open |
| Stops lost | 14 in S10 | T-7506, not traced | open |
| Stops gained | 87 in 16 saves (S21 L18) | T-7502 for the added return stops; T-7506 counts what is left | open |
| Passing tracks, split stations, profit, stop order | see T-7491 | none | Anita, 12-22: "dont care" |
| Converting takes minutes on big saves | CPU seconds, master to T-7511 part A: C13 99 to 41, C06 195 to 182, S33 349 to 269, C08 785 to 594. Clock seconds before it: C15 49, S31 390, C01 721. Once per save | T-7511 part A landed 2672f8eb1 (12-23), same routes | No further work planned for 0.5.1 (Anita, 12-22: not a big issue, it happens once). T-7511 part B and T-7512 are P3 |
| Trams sharing streets take longer around once the stopped ones run again | C22 L112: 5,753 s in 0.4, 4,081 on master, 8,225 with T-7500; 32 trams longer in 3 saves | T-7506, not traced | open |
| Round trip 9 to 16% slower with the same route after T-7502 | C15 L125, C22 L80 L81 L82 | T-7506, not traced | open |
| Round trip about 21% longer with the same route on one build before T-7503 landed; the same as before on the last build | C16 L2, waiting where L27 runs again | none | accepted by the orchestrator, 12-23 |
| Trips take longer to calculate after opening | C13 147 s against 75 s in 0.4, one run each | T-6260, on the laptop (T-7507) | open |
