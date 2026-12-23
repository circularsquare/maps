# 0.4 saves on 0.5: every known loss, and what happens to it

Anita, 12-22: "we should keep track of progress on these and make sure not to let any just drop unintentionally."
This is the one list. A row closes only when its lines run in a survey rerun, or Anita has said to leave it. When a task
here lands, write the commit and the lines still stopped in its row. New cases go in as new rows. The orchestrator keeps
it; T-7506 (the rerun before 0.5.1) can't close while a row is open.

Line ids are the survey's (save, line). Causes: notes/T-7494.md. Survey: notes/T-7491.md.

## Lines that stop (102 traced, in 54 saves)

| Cause | Lines | Which | Task | State |
|---|---|---|---|---|
| 1. The check refuses a good route | 34 | C22 L59 L61 L62 L63 L66 L67 L68 L69 L70 L93 L94 L113; C14 L53 L54 L59 L60 L86 L87 L122 L123 L124; S19 L19 L25 L26; C15 L97; S21 L41; S35 L73, and S35 L58 to L64 (need T-7502 too) | T-7500 | building 12-22 |
| 2. Sent to an extra platform | 19 | C15 L1 L3 L17 L18 L26 L28 L65 L76 L83 L96 L101 L122 L128; C22 L92 L123; S20 L170; S13, S16 and S17 L3 | T-7502 | planned, waits for Anita |
| 2. The same, other half not listed | 2 | C15 L12 L105 | T-7508 | open |
| 3. Needs a crossover partway | 11 | C06 L250; C09 L61; C14 L76; C15 L22 L70 L71; C19 L4 L12 L27; S19 L10; S31 L9 | T-7503 | open, after T-7501 |
| 4. Not tried again once the joins settle | 9, and C02 L445 | C06 L376; C19 L19 L38 L42 L50; C20 L19; S23 L22; S29 L29; S33 L48 | T-7501 | planned |
| 5. 0.4 skipped a listed platform | 4 | C15 L78 to L81 | T-7508 | open |
| 6. Junction with no link, no crossover fits | 4 | C14 L56; S29 L52; S23 L16; C19 L55 | none: the player adds a link; the card names the line | closes with the rerun |
| 7. Turns at a bare track end | 3 | S10 L11 L12; C16 L27 | T-7460 | open |
| 8. Reversed where no turn fits | 2 | C21 L18 L23 | none: the player changes the line; the card names it | closes with the rerun |
| 9. No crossover room at the last station | 2 | C13 L30; S36 L21 | T-7497 | set aside by Anita, 12-22 |
| 10. Repaired onto platforms or track not built | 2 | C14 L95; S30 L148 | T-7508 | open |
| Not explained | 10 | C15 L23 L24; S31 L125 L151 L152; C22 L117 L118; S21 L33; C06 L415; C13 L60 | T-7506 | open |

The survey has read more saves since (its newest three stopped lines aren't traced): add them when it ends.

## Everything else a save loses

| Loss | How many (124 of 157 saves read) | Task | State |
|---|---|---|---|
| Route over 5% longer | 16 lines | T-7493, named on the card | planned |
| Over half its trains and more than 2 | 7 lines: S22 L53 L66; S36 L25; C03 L361 L542; C13 L38 L73 | T-7493, named on the card | planned |
| Round trip over 5% slower, route the same | about 336 lines | none | asked Anita whether the card lists them; I'd leave them out |
| Passing tracks, split stations, profit, stop order | see T-7491 | none | Anita, 12-22: "dont care" |
| Converting takes minutes on big saves | S31 349 s, C08 past 190 s, S33 132 s, C06 125 s (optimised build) | T-7504 | measuring |
| Trips take longer to calculate after opening | C13 147 s against 75 s in 0.4, one run each | T-6260, on the laptop (T-7507) | open |
