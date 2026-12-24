# T-7581 plan: train types and new track kinds from two tables, and how a mode is picked

**Draft, 12-24. Not checked, not agreed as a whole, nothing built.** Written by the planning session from her calls
(the table at the top of notes/T-7581.md, in her words) and the code survey
(artifacts/trainworld/scratch/t7581/survey/findings.md, read 12-23; six of its claims checked by the planner, the rest
its reading). Every figure is in artifacts/trainworld/scratch/t7581/modes-sheet.txt, made by `modes_sheet.py` beside
it; the picture of it is `modes-sheet.png`. Nothing here was run in the game. New modes come after 0.5.1.

## Decided 12-24 (her answers to my eight picks; her words are in notes/T-7581.md)

A1. Metro, train and intercity are picked on the line, as icon buttons in the line panel; the track bar holds track
    kinds only. "yeah"
A2. Metro and intercity count as trains in statistics and in showing and hiding modes. "yeah, though might want to
    change this in the future": so the type stays a field of its own, never folded into "train" in the data.
A3. One pool of 20 m cars at $2.5M for metro, train and intercity; switching a line's type is free and at once.
    "yeah". With it she asked for the Money tab's fleet list redone (landing 17).
A4. The guessed rows hold ("seems fine to me"), with metro's acceleration at 1.2 for room to raise it later, and
    monorail's 130 (195) kept above the tram's.
A5. Station upkeep by riders is in ("ok sure"). The other kinds' figures are my proposal and wait for her (below).
A6. The new train and high-speed numbers are measured on the two player saves first ("yes"), and the new modes are
    measured later for whether they are ever competitive in practice (landing 18).
A7. The weaker train and high speed release together with the first new modes. "yes definitely"
A8. Buses keep their rule (the street's speed and a fixed time a stop); 1.2 is only what the sheet shows. "yes sure"

Also hers, 12-24: a tram stop costs twice today's ($4M at ground; "a bit too cheap"); a cable car station $10M, not
$8M ("its a new mode so we wanna err on the bad side").

**Waiting for her**: upkeep by riders at the other kinds (proposed: $10 a rider wherever there is a building, $2 at
a platform with a shelter; the flat part a fifth of today's: underground station $40k + $10, port and cable car
station $2k + $10, tram stop and bus station $1k + $2, street bus stops free as now); whether a bus station follows
the tram stop to $4M (her 11-21 call priced it as a tram stop); the Vehicles sketch.

## Simplest model and the invariant

A line has a **train type**; a stretch of track has a **track kind**. A type is one row of one table (top speed,
acceleration, stop dwell, riders a car, longest train, running cost, fare, icon, colour); a kind is one row of
`TRACK_SPECS`, as now. Nothing about a type is stored on a line but which type it is: stop dwell stops being a
per-line saved number (no player can set it today) and is read from the type. Metro, train and intercity share one
fleet, so a type switch converts nothing.

**Invariant**: every number a player sees about a mode comes from one of those two tables. The pickers, the Modes
sheet, the hovers, the load bars and the wiki read them; no second copy by hand (today: 320 and 160 written into four
hovers, the tram's two room numbers, three copies of the stroke flags, the clock's fleet list of 8).

Dropped as worse: a fleet per type (a conversion on every switch and on every old save); keeping stop dwell on the
line (every switch, `fit_kind` and the retype copy must then set it, and old high-speed lines need a load step); a
new track kind for metro (her 12-23: they share track and switch easily).

## The numbers (hers, or my guesses she accepted 12-24: A4)

| Type or kind | Runs on | Top km/h | Accel. | Dwell | Riders a car | Longest | Notes |
|---|---|---|---|---|---|---|---|
| Metro | regular track | 100 (guess) | 1.2 | 25 s | 160 / 240 (guess) | 12 cars | a stop adds 51 s; ahead of the train with stops under 2.55 km apart |
| Train | regular track | 140 | 1.0 | 30 s | 150 / 225 | 20 | today 160 km/h, 160 / 240 |
| Intercity | regular track | 160 | 0.9 (guess) | 60 s | 140 / 210 (guess) | 20 | |
| High speed | high-speed track; regular at 160 | 320 | 0.8 | 60 s (a leaning) | 140 / 210 | 20 | today 1.0, 30 s, 160 / 240; turning stays 3 min |
| Tram | streets, tram, regular | 75 | 1.0 | 30 s | 120 / 180 | 4 sections | curve 15 m (18 today), ramp 75 m |
| Monorail | its beam, ground and up | 80 | 1.0 | 30 s | 130 / 195 (guess) | 6 | ramp 86 m (100 today) |
| Rubber-tyred metro (all guess) | its own track | 80 | 1.4 | 25 s | 160 / 240 | 10 | ramp 60 m |
| Maglev | its own guideway | 600 | 1.4 (guess) | 90 s | 100 / 150 (guess) | 16 (guess) | track 3x high speed's; curves by the speed rule |
| Cable car | its own cable | 21.6 | 1.0 | 40 s | 6.7 / 10 a cabin | 1 cabin | the 11-27 design, notes/T-4334.md |

A level becomes 6 m (8 today), ramps keep their lengths unless listed above, so trains read 5%, trams and busways 8%,
monorail 7%, rubber-tyred 10%. Upkeep by use: every km of track $20k a day under today's rate plus $50 a passing train
($25 a tram); stations with train platforms $10k + $10 a rider (A5); the other kinds' figures are not worked out.

## Landings, in order

Minutes are one builder's, from the monorail landings (T-4483 to T-4485: about 20 each after a 6 to 11 minute plan)
and the medians in notes/agent-tokens.jsonl (sim 24, app logic 13, text and CSS 8). Sim work that moves trip figures
or money goes to Opus or Astra; app lists and text to Sonnet. Each landing is its own task with its own plan check.

| # | Landing | Needs | Minutes | Moves old games |
|---|---|---|---|---|
| 1 | **Train-type table** in `params.rs` with today's two rows, read for top speed, dwell, riders, longest train and running cost, exported to the app like `trackSpecs.ts`. Wiki markers follow the moved constants. | - | 45 | no |
| 2 | **One room number for a tram section** in the trip model, boarding and the app (T-7581's sibling task); `riders_scale` used or deleted. | 1 | 30 | tram figures |
| 3 | **The acceleration number** passed beside braking through the run code, every type at 1.0. | 1 | 45 | no |
| 4 | **The type on a line**: save block and level, `set_line_type`, dwell from the type, running cost by type on the one pool (A3); metro and intercity exist in the sim. Old lines are Train or High speed. | 1, 3 | two runs of 40 | no |
| 5 | **The line panel's picker** (A1): four icon buttons, the type's figures in hovers and load bars, the first-load offer to turn close-stop lines into Metro (hers, optional), strings. | 4 | 45, then a text pass | no |
| 6 | **The measurement** (A6): the two player saves with the new train and high-speed rows in a tree; total rides and profit before and after, the lines that move most. A benchmark worker's job. | 4 | 40 | - |
| 7 | **The new numbers**: Train 140 and 150 / 225, High speed 60 s, 0.8, 140 / 210. Alone, because old games change. | 6, her yes on its figures | 30 | yes |
| 8 | **A level at 6 m**, the ramps and the tram curve above. First a read of how heights are saved (they are held in metres). | - | read 20, build 45 | heights shown |
| 9 | **App lists from the tables**: the track bar draws one icon per enabled kind, monorail's tools (T-4335 M4, M5), the clock's fleet list, mode order; the Choose modes gear comes back (T-6597), since "enabled" is what the bar shows. | 1 | two runs of 40 | no |
| 10 | **Monorail on the map** (M6) and train track no longer snapping to real monorails. First an answer for the stroke flags, which are full. | 9 | read 20, build 50 | no |
| 11 | **Rubber-tyred metro**: one spec, fleet and save row, list rows, icon, text. | 3, 9, 10 | 40 | no |
| 12 | **Maglev**: the same, plus speeds over 320 (design speeds, the speed view's colours, hovers). | 11 | 60 | no |
| 13 | **Cable car**: T-4334's C1 to C8, with C7 enlarged (a cabin is not a bus by its size; no fans; its own flag). | 9 | about eight of 30 | no |
| 14 | **Upkeep by use**: stations by riders as a sum beside upkeep (A5), then track by trains, shown as upkeep (hers). | - | two of 45 | yes |
| 15 | **The Modes sheet**: the table in the game, from the two tables, opened from the track bar; the wiki's mode pages from the same. | 9 | 45, then a text pass | no |
| 16 | **Real starts rebuilt once**: subway and light rail lines as Metro, the rest Train; monorails on monorail track. | 4, 10 | 60 and the rebuild's machine time | starts only |
| 17 | **The Money tab's "Trains" becomes "Vehicles"** (hers, 12-24): one row a kind, a bar split into in use (the mode's colour), not in use (faded) and spare (tan), the counts in the hover. First a read of whether the game knows how many cars run at the demand level in force. Sketch: `vehicles-sketch.png` in the scratch folder. | 4 for the shared row | read 15, build 30, a text pass | no |
| 18 | **Are the new modes ever worth building** (hers, 12-24): after 10 to 13, one test network a kind beside the mode it competes with (monorail and rubber-tyred metro against metro on a city line, maglev beside high speed on a 1,000 to 1,500 km corridor, as the world data session suggested), reading rides and profit. A benchmark worker's job; its figures come back to her. | 10 to 13 | 60 | - |

About 17 hours of builder time in about 33 runs, before plan checks, reviews and translations (16 languages, through
`checks/l10n.mjs`). 7 and 14 release together with 5 and at least one new kind (A7).

## Old games

- Every line loads as Train or High speed and still runs (goal Saves 1). After 7 a full train line carries 6% less a
  train and a high-speed line is slower at stops; some will need more trains. What a load does when a line's own
  trains no longer cover its headway was not checked: landing 7's plan has to say.
- The first-load offer lists lines with stops under 2.75 km apart on average and 12 cars or fewer.
- Stop dwell leaves the line record in 4; old values are dropped on load (trams' and trains' are the defaults today).
- 8 changes every height shown in metres; whether saved heights are metres or level steps decides how much it is.

## What the player will see

A type row in the line panel (5). New numbers on trains and high speed (7). Depths and grades at 6 m a level (8). One
icon per enabled track kind in the track bar, the modes gear back, three new track kinds over time (9 to 12). A Cable
car button beside Bus and Ferry (13). Upkeep that follows trains and riders (14). A Modes sheet (15). Tram stops at
twice the price. A "Vehicles" list with bars in the Money tab (17). All of it is a
big design: one ack for the picker and sheet, one for the numbers and upkeep.

## Not asked for

The modes gear returning with 9 (her 12-02 call hid it for 0.5; T-6597 is hers to time). Nothing else beyond her
calls.

## Edit time and derived state

No new scan per edit. A type switch is one line's retime, as `set_line_fast` is today. Derived state added: none in
the track model. Station upkeep by riders must not mark every station changed when riders settle (`wasm/kept.rs`
keeps each station's figure): it is a separate sum, added as running costs are.

## Looked up before building (none done)

1. How heights are saved and where `LEVEL_H` is copied (app `map/markData.ts` `LEVEL_M`), for 8.
2. A look for a new track kind with every stroke flag used (`map/networkTypes.ts`, `strokeSlots.ts`), for 10 to 12.
3. Whether worked-out run times are kept by speed limit alone (`timing.rs`, `net/cycle.rs`), for 3.
4. What a load does with too few trains, for 7.
5. Whether OSM marks rubber-tyred lines, for 16.
6. Speeds over 320: `V_HSR`, `DESIGN_SPEEDS`, `DESIGN_MAX`, `SPEED_STOPS` (the world data session's list, not full).

## Follow-ups found on the way (the orchestrator's to file; not this plan's)

The monorail fleet never reaches the page (`workers/clockMoney.ts` unpacks 8 of 9); `docs/localization.md` says 9
languages, the game has 16; high-speed track's 1.5x upkeep has no real basis (research/upkeep-france.md).

## Done when

The design: she agreed A1 to A8 and the guessed rows on 12-24; this file has passed docs/orchestrator/plan-check.md
(not yet); the three things under "Waiting for her" are answered.
Each landing sets its own exit before its first run; 7's is set from 6's figures.
