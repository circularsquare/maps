# T-7581 plan: train types and new track kinds from two tables, and how a mode is picked

**Third draft, 12-24, after two plan checks** (reports: artifacts/trainworld/scratch/t7581/check/plan-check.md
and plan-check-2.md). The second reads "VERDICT: simplest" and "CHECK: FAIL (only for the unanswered Track 4
ask)"; she answered that ask the same day and the orchestrator has it to record; its text fixes B1 to B7 are folded
in below. A third, short read (plan-check-3.md) reads "CHECK: PASS WITH FIXES"; its fixes C1 to C6 are under
"From the third check" below. The orchestrator ran its own check as well (notes/T-7581-check3.md, pass with fixes);
its three points are in. Nothing built.

Written by the planning session from her calls (the table at the top of notes/T-7581.md, in her
words), the code survey (artifacts/trainworld/scratch/t7581/survey/findings.md, 12-23) and the check's reading of the
code (12-24; I re-read five of its findings in the code and they held). Every figure is in
artifacts/trainworld/scratch/t7581/modes-sheet.txt, made by `modes_sheet.py` beside it; the picture is
`modes-sheet.png`. Nothing here was run in the game. New modes come after 0.5.1. Each landing is its own task with its
own plan and check; this file is the design they share. It folds in T-2201 (maglev), T-6101 (upkeep by traffic),
T-7595 (tram room), T-4335 M4 to M8, T-4336 and T-6597.

## Decided 12-24 (her answers to my eight picks; her words are in notes/T-7581.md)

A1. Metro, train and intercity are picked on the line, as icon buttons in the line panel; the track bar holds track
    kinds only. "yeah"
A2. **Changed 12-27.** Metro, train and intercity are told apart in the Lines tab's filter (T-8068) and in statistics:
    share bars, trip explorer, station departures (T-8070). Hers: "we should be able to filter in lines view exact mode
    though, like metro vs intercity and stuff as well", then "would be nice to get these split for statistics too. how
    hard would it be?" The map's Show modes still counts all three as trains, as does the pool of cars (A3). Before
    (12-24) they counted as trains everywhere: "yeah, though might want to change this in the future". The type is a
    field of its own, never folded into "train" in the data.
A3. One pool of 20 m cars at $2.5M for metro, train and intercity. "yeah". A switch converts nothing and costs
    nothing itself; a line kept to a headway that switches to a slower type needs more trains and pays for those, as
    switching to high speed does today.
A4. The guessed rows hold ("seems fine to me"), with metro's acceleration at 1.2 and monorail's 130 (195) kept above
    the tram's.
A5. Station upkeep by riders is in ("ok sure").
A6. The new train and high-speed numbers are measured on the two player saves first ("yes"), and the new modes are
    measured later for whether they are ever competitive in practice (landing 18).
A7. The weaker train and high speed release together with the first new modes. "yes definitely"
A8. Buses keep their rule; 1.2 is only what the sheet shows. "yes sure"

Also hers, 12-24: a tram stop costs twice today's ($4M at ground); a cable car station $10M, not $8M.

**Waiting for her**: nothing.

**Hers, later on 12-24**
- An old game short of cars after landing 7 is out of this plan's scope ("thats otuof scope just let main orch
  know"): the orchestrator settles what a load does (see "Old games"); told 12-24.
- Shorter ramps being slower is known and meant.
- Monorail below ground is a refusal, and each new kind's stations go on its own track ("monorail below ground is a
  refusal yeah. and each new kinds go on its own track i guess."): the two lines for GOALS.md Track 4 and Track 9. Her
  answer is given; recording it against the goals is the orchestrator's (`asks.py`), told 12-24.
- A bus station stays at $2M ("i think we can leave bus station low").
- The rider and train parts of upkeep follow a country's prices, as running costs do ("yes upkeep per rider and per
  train should fllow country prices").
- The rider and train parts of upkeep are shown in day money, with a slash before the icon: "$10k + $10 /" and a
  person, "$15k + $50 /" and a train (her second answer that day; see "How it is shown").

## Simplest model and the invariant

**The rule**: a line has a train type, a stretch of track has a kind, and the type sets how the train runs.
- A **type** is one row of one table: top speed, acceleration, stop dwell, turning at the ends, riders a car, longest
  train, fleet, running cost, fare, icon, colour. Rows: metro, train, intercity, high speed, tram, monorail,
  rubber-tyred metro, maglev.
- A **kind** is one row of `TRACK_SPECS`, as now: prices by level, curve, ramp, the speed the track allows, which
  types may run on it.
- The type follows a line's stops, as the train a line runs does today: at train stations it is the player's pick of
  four (the picker); at tram stops, monorail, rubber-tyred or maglev stations it is that kind's one type, with no
  picker. A tram line stays a tram line on regular track.
- Buses, boats and cabins have no train type; their numbers stay in their fleet rows (`FLEET_ROWS`, the bus
  constants, `ferry::Boat`), the third and last source.

**Invariant**: every number a player sees about a mode comes from the type table, the kind table or a fleet row, and
one function answers dwell and turning for any line (the type's, the bus constant, or the boat's by size). It
takes a line's data, since route search asks about lines not yet saved. The bus figures (30 and 120 s) exist only in
the app today (`game/newLine.ts`) and move to the sim. Nothing about how a train runs is stored on the line but its
type.

**Deleted with it** (in landing 4 unless named): `line_fast` and the app's `.fast` (about 45 lines), the save block
`LHS1` except as a read for old saves; stop dwell and turnaround stored on each line, with `fit_kind`'s dwell moves,
their hard-coded copy in `wasm/rebuild.rs` and `bump_tram_dwell`; `TrackSpec.dwell_s`,
`.turnaround_s`, `CarSpec` and `FAMILY_CAR` (landing 1); the 320 and 160 written into `LineTopSpeed.tsx` and four
hovers (landing 5); the tram's second room number (landing 2); the app's hand-written copies of a level's height
(landing 8); the clock's fleet list of 8 (landing 9).

Dropped as worse: a fleet per type (a conversion on every switch and every old save); dwell kept on the line; a new
track kind for metro (her 12-23: they share track and switch easily); `fast` kept beside the type (two fields to keep
in step).

The train's 140 km/h is the type's top speed only: the track's cap and `V_TOP` stay 160, since they set the curve
limits of track already laid (her 12-23).

## The numbers (hers, or my guesses she accepted 12-24: A4)

| Type or kind | Runs on | Top km/h | Accel. | Dwell | Riders a car | Longest | Notes |
|---|---|---|---|---|---|---|---|
| Metro | regular track | 100 (guess) | 1.2 | 25 s | 160 / 240 (guess) | 12 cars | a stop adds 51 s; ahead of the train with stops under 2.55 km apart |
| Train | regular track | 140 | 1.0 | 30 s | 150 / 225 | 20 | today 160 km/h, 160 / 240 |
| Intercity | regular track | 160 | 0.9 (guess) | 60 s | 140 / 210 (guess) | 20 | |
| High speed | high-speed track; regular at 160 | 320 | 0.8 | 60 s (a leaning) | 140 / 210 | 20 | today 1.0, 30 s, 160 / 240 |
| Tram | streets, tram, regular | 75 | 1.0 | 30 s | 120 / 180 | 4 sections | curve 15 m (18 today); stop $4M at ground, $18M elevated, $25M underground (a fifth of a train station's there; hers 12-24) |
| Monorail | its beam, ground and up | 80 | 1.0 | 30 s | 130 / 195 (guess) | 6 | |
| Rubber-tyred metro (all guess) | its own track | 80 | 1.4 | 25 s | 160 / 240 | 10 | dearer to run than a metro (hers, 12-24; "maybe a bit modest" at $3, 12-27): $4 a train + $3.50 a car, 34% over a 10-car metro |
| Maglev | its own guideway | 600 | 1.4 (guess) | 90 s | 100 / 150 (guess) | 16 (guess) | track 3x high speed's; curves by the speed rule |
| Cable car | its own cable | 21.6 | 1.0 | 30 s (40 before 12-27) | 6.7 / 10 a cabin | 1 cabin | the 11-27 design, notes/T-4334.md; station $10M |

Turning at the ends stays as today for every type (3 minutes; trams 2).

**A level is 6 m** (8 today). Heights are saved as fifths of a level, so old games keep their shapes and need no save
step. The old default ramp, 200 m a level, is pinned as a plain 200 (today it is worked out from the 8 m and would
shrink to 150 m, re-laying old ramps and dropping their speed limit).

| Kind | Shortest ramp a level | Reads as | Speed on the shortest ramp | Today |
|---|---|---|---|---|
| Train, high speed, maglev | 120 m | 5% | 96 km/h | 120 m, 6.7%, 96 km/h |
| Tram, busway | 75 m | 8% | 60 km/h | 80 m, 10%, 64 km/h |
| Monorail | 86 m | 7% | 69 km/h | 100 m, 8%, 80 km/h |
| Rubber-tyred metro | 60 m | 10% | 48 km/h | - |

A ramp allows 0.8 km/h for each metre of its length a level, so the shortest ramps are slow ones; the length the
tools aim for where there is room stays (100 m trams, 135 m monorail). Loosened limits and what they held: the tram
curve of 18 m was the one every common low-floor tram takes (T-2997; the Combino takes 15, old networks 11 to 13); the
ramp floors keep a ramp's speed from falling too far.

The 15 m tram curve is where two players' asks land (from T-6306, closed 12-24 with "this will be in the modes
update", her words as the orchestrator passed them): tighter corners for Vienna (report 1796614894) and loops of
about 14 m (request g263). It is landing 8, for both tram kinds, a table value under the switch, so it reaches players
with 0.6. A corner at 15 m is taken at about 15 km/h (16 at 18 m). The loop ask is met only nearly: a 14 m loop still
won't draw. 15 is her number (12-24); going to 14 later is one value in the kind table.

**Upkeep by use.** Figures in day money.
- Track: a kind's flat rate drops by its cut, at every level, and single track takes its usual share of the result:
  (the kind's rate minus the kind's cut) times the track share. The cut is $20k a km for regular, high-speed,
  monorail, rubber-tyred and maglev track and $10k for tram track. The cut comes after a kind's own factors: street tram track is $35k x 0.6 = $21k today and
  becomes $21k - $10k = $11k (not $35k - $10k, then x 0.6); tram track off the street is $35k - $10k = $25k. Busways keep $35k and
  bus lanes $21k: not worked out, and the bus lane's rate is worked out from the ground rate in the code
  (`UPKEEP_BRT_KM`), so it must be held where it is. Each line then pays for the train-km it runs: $50, a tram $25, a
  maglev $10. Listed under upkeep (hers: shown as upkeep).
- Stations: $10k + $10 for each boarding and each disembarking, riders changing trains counted. Each boarding or
  disembarking already belongs to one line, so nothing has to be shared out. Bus riders at a train station pay
  nothing there, as buses pay no station share today; cities not yet active stay free. The other kinds (hers 12-24:
  "seem ok", with the tram stop raised): underground station $40k + $10, port and cable car station $2k + $10, tram
  stop $2k + $5 ("they are quite fast and good overall"), bus station $1k + $2, street bus stops free as now.
- Where it is charged: one function per line, worked out in the clock worker beside the line's fare income
  (boardings and disembarkings by stop already arrive there), added to the flat figure the sim gives and drained
  evenly through the day; the day's profit, its by-region twin and each line's upkeep figure read the same function
  (`workers/clockMoney.ts` `settle`, `unsettleAfter`; `game/profitEstimate.ts`).
- Country prices (hers, 12-24): all of upkeep, the flat part and the rider and train parts, is multiplied by the
  country's running-cost factor, its income per head over the US's to the power 0.5 (`game/income.ts` `runScale`:
  France 0.74, China 0.39, India 0.17), as running costs are. So what is paid every day follows the country, and what
  is bought once (track, stations, vehicles) stays at world prices. One exception, hers: maglev's running cost stays
  at world prices everywhere (its cost is mostly energy and parts). Upkeep's factor is pinned to France, where its
  figures come from (hers, 12-24): the country's factor over France's 0.74, so France pays today's upkeep, the US
  about a third more, China about half. Her income floor of 0.02 of the US's (a factor of 0.14 at the least) applies
  here as everywhere; it reaches into demand, so the world data session and the orchestrator have it.

**How it is shown** (hers, 12-24, her second answer that day): in day money throughout, "$15k + $50 /" and a train,
"$10k + $10 /" and a person, so one cell holds one money and trains or riders a day times the rate give the day's
figure. Her first answer had the use parts in fare money ($0.50, $0.10), because $10 a rider looks large beside a
$2.50 fare to a player who does not know a game day counts 100 days; that worry stands and has no fix here.

**Buses**: no change. She asked for a bus to move as fast as the car (`streets.rs` `BUS_SHARE` 0.85 to 1.0) and
withdrew it the same day, for more thought later. What it would do is in the calls table in notes/T-7581.md.

**Boats** (hers, 12-24: small ferries seem to speed up too slowly). My 0.4 and 0.25 had no source and are
withdrawn. Measured from public vessel tracking (artifacts/trainworld/scratch/t7581/ferry/ferry-acceleration.md):
real ferries average 0.08-0.15 m/s² from a stop when small, 0.07-0.11 when medium and 0.035-0.055 when large, so
today's 0.15 is at the top of real for small and medium and about three times real for large. Her call after seeing
it, 12-24: small 0.25, medium 0.2, large 0.15 as today ("just so that theyre a bit mroe viable feeling"), above real
on purpose. A value change, so under the switch.

## Landings, in order

Minutes are one builder's, from the monorail landings (T-4483 to T-4485: about 20 each after a 6 to 11 minute plan)
and the medians in notes/agent-tokens.jsonl (sim 24, app logic 13, text and CSS 8). Sim work that moves trip figures
or money goes to Opus or Astra; app lists and text to Sonnet.
Owners: 1 to 4, 7, 8, 14 a sim builder (Opus or Astra); 5, 9, 15 an app builder (Sonnet, with a Neon text pass); 10 to
13 a sim builder then an app builder each; 6 and 18 a benchmark worker (Helium); 16 a pipeline builder (Opus).

| # | Landing | Needs | Minutes | Moves old games |
|---|---|---|---|---|
| 1 | **The type table** in `params.rs` with today's values for train, high speed, tram and monorail, read for top speed, dwell, turning, riders, longest train, fleet and running cost, exported to the app like `trackSpecs.ts`. `TrackSpec`'s copies, `CarSpec` and `FAMILY_CAR` go. Wiki markers follow the moved constants. | - | 60 | no |
| 2 | **Landed 12-26 (a8bab86f3).** **One room number for a tram section** in the trip model, boarding and the app (T-7595). When the app's `vehicleCarCapacity` changes, the second multiply by 0.75 in `service.rs` goes with it (the orchestrator's check). | 1 | 30 | tram figures |
| 3 | **The acceleration number** passed beside braking through the run code and into route search (`CycleInput`), every type at 1.0; the tram's braking stays 0.9. | 1 | 45 | no |
| 4 | **The type on a line** (T-7929, T-7927, T-7928; notes/T-7581-landing4-plan.md, which keeps `LHS1` for high-speed lines, and shortens older tram lines' turns from 3 minutes to the 2 new ones have): save block and level; `set_line_type`; dwell and turning from one function (the type's, the bus constant, the boat's by size) and no longer stored; running cost by type on the one pool; `line_fast`, `LHS1` writing and the app's `.fast` go. A type switch or a load keeps the line's route; only a new search uses the new numbers. | 1, 3 | three runs of 40 | no |
| 5 | **The line panel's picker** (A1): four icon buttons on lines at train stations, the type's figures in hovers and load bars, the first-load offer to turn close-stop lines into Metro (hers, optional), strings. | 4 | 45, then a text pass | no |
| 6 | **The measurement** (A6): the two player saves with the new rows in a tree: total rides and profit before and after, the lines that move most, the cars each save falls short by and their price, and any high-speed trains cut at stations (a 60 s dwell holds a platform longer). Also the same saves with running costs raised (her 12-24: "we could probably raise running costs a bit", to be judged on these figures; today's are a quarter to a half of real ones). A benchmark worker's job; figures to her. | 4 | 40 | - |
| 7 | **The new numbers**: Train 140 and 150 / 225, High speed 60 s, 0.8, 140 / 210, alone in T-8014 (the tram stop's $4M is in T-7997, the missing cars in T-8016). Alone, because old games change. | 6, her yes on its figures | 40 | yes |
| 8 | **A level at 6 m**: the number exported once from the sim (the app has about nine hand-written 8s), the default ramp pinned at 200 m, the ramp floors and the tram curve above. **T-7887** (12-26, notes/T-7887-plan.md) makes the app's copies one `LEVEL_M`; what is left here: `heightOf` in map/trackDraw.ts, which still writes 8 three times, and `LEVEL_M` generated from the sim's `LEVEL_H`. | - | 60 | depths and grades shown |
| 9 | **App lists from the tables**: the track bar draws one icon per enabled kind, the Build tab's buttons show their mode's icon, buses and boats get an icon a size, the clock's fleet list, mode order. The gear is landing 15's (12-26). Monorail joins the bar in 10. **Run 1 is T-7882** (landed 12-26: one row per kind, nothing visible); T-7887 makes a missing mode or station kind a type error; run 2 has what a player sees, after T-7694. The clock's fleet list moves to 10, its first user. | 1 | two runs of 40 | no |
| 10 | **Monorail on the map** and in the bar (T-4335 M4 to M6), train track no longer snapping to real monorails. The stroke flags are full; reading the high-speed, tram and busway bits as one number frees four looks. **First part: T-7924** (12-26, notes/T-7924-plan.md: how monorail track is drawn; nothing a player can reach, waits for nothing). The second part (bar, stations, lists, snapping) starts from landing B of notes/T-4486-plan.md, with `nextRules()` for its switch, after T-7694. | 9 | read 20, build 60 | no |
| 11 | **Rubber-tyred metro**: one spec, type, fleet and save row, list rows, icon, text. | 3, 9, 10 | 40 | no |
| 12 | **Maglev** (T-2201): the same, plus speeds over 320 (design speeds, the speed view's colours, hovers). The save field has room for two more track kinds (6 and 7). The cable car takes the first; whichever of cable, rubber-tyred and maglev lands third adds a fourth bit (notes/T-7883-track-design.md). | 11 | 60 | no |
| 13 | **Cable car** (T-4336): built as a kind of track with a cabin as a train type (her leaning, 12-26), not as a ferry route: **notes/T-7883-track-design.md**, six stages, the first (T-7883) after landing 4. **It is double track on a real level** (12-26, after her question): one way on each of two cables, +1 and up, starting at +3 (hers, 12-27), picked in the bar as for train track; it can't cross other track on its own level, and the ramp switch takes it over. The station is $10M; no fans. **The tool (hers, a leaning, 12-26):** Cable car is an icon in the bar over the map with the track kinds (hers, 12-26), and draws cable as the track tool draws track, a tower at each click. Stations are placed after, with the station tool (key 2) as rail stations are; on a cable it snaps slightly to a tower, else goes in where clicked. No click makes a station by itself. A cable with fewer than two stations stays and doesn't run; cabins run between its first and last station. **Towers:** at most 300 m apart on any ground, 1 km over water; a longer stretch gets towers in between by itself, evenly spaced, worked out from the cable and never saved. Each tower costs (hers, 12-26). My numbers, for her to see on the sheet: $7M a km of cable and $0.8M a tower, about $10M a km as before. The cable's price doesn't rise with the ground, which is what favours it in mountains, where track gets dear. A tower that bends the cable more than 7 degrees is an angle station: slow and dearer. | 4, and 9 for the button | about six of 40 | no |
| 14 | **Upkeep by use** (T-6101): stations by riders as a sum beside upkeep, then track by trains per line; the app's own upkeep copies (region money, the profit view, track and blueprint prices, the station and track panels). | 7 for the release | three of 45 | yes |
| 15 | **The Modes sheet, opened by the gear** (hers, 12-26: Choose modes and the sheet are one thing). A gear sits in the bar over the map right after the last mode icon, as if it were one more mode. It opens the sheet: the table from the three sources, with a checkbox for each mode that can be turned off. The small popover from T-4480 (`ModesGear` in BuildTab.tsx, `SHOW_MODES_GEAR`) goes; its saved choices (`saved.build.modes`) stay and gain the new modes. **Checkboxes:** one each for high speed (hers, 12-26: "can also be disableable"), tram, monorail, rubber-tyred metro, maglev and cable car, one for all buses, one for all ferries, in the game's own checkbox style (the `check` class; hers). Metro, train and intercity have none and always show. High speed off hides its track icon and its button in the line panel. **In a new game** the modes on are today's (hers: "just bus and ferry enabled in new game as current"): high speed, tram, bus and ferry; monorail, rubber-tyred metro, maglev and cable car start off. A mode the game already has some of stays on, its box ticked and off limits (T-4334 1.1). **Part 1** (bar, gear, sheet, checkboxes; closes T-6597) comes with the first new icon, monorail's; the columns come from the tables, so later landings fill them in. **Part 2**, after 14: upkeep by use, the wiki's mode pages. On a phone the table scrolls sideways with the names held still. Sketch: artifacts/trainworld/scratch/t7581/mode-picker.png. | part 1: 9, 4; part 2: 7, 14 | two of 45, then a text pass | no |
| 16 | **Real starts rebuilt once**: subway and light rail lines as Metro, the rest Train; monorails on monorail track. | 4, 7, 8, 10 (11 if rubber-tyred lines are listed) | 60 and the rebuild's machine time | starts only |
| 17 | **The Money tab's "Trains" becomes "Vehicles"**: not this plan's. Her 12-24: out of this session's scope; passed to the orchestrator the same day with her words and the sketch (`vehicles-sketch.png`). It only needs the shared "Train cars" row to match landing 4. | - | - | - |
| 18 | **Are the new modes ever worth building** (hers, 12-24): after 10 to 13, one test network a kind beside the mode it competes with (monorail and rubber-tyred metro against metro on a city line; maglev beside high speed on a 1,000 to 1,500 km corridor), reading rides and profit. A benchmark worker's job; figures to her. | 10 to 13 | 60 | - |
| 19 | **The balance for 0.6** (hers, 12-25): the player saves on the new long trips, with today's rules and with the new ones. See "Judged on the new long trips". A benchmark worker's job; figures to her. | 2, 7, 8's table half, 14, the long trips switch | 60 | - |

About 19 hours of builder time in about 36 runs, before plan checks, reviews and translations (16 languages, through
`checks/l10n.mjs`). 7 and 14 release together with 5 and at least one new kind (A7).

## Hidden until 0.6 (hers, 12-24, through the orchestrator)

**The switch goes early (hers, 12-27 19:26):** "also i think we maybe dont need to hold 0.6 stuff behind a flag. since we dont plan on publishing another minor update before 0.6 i think." The plan is notes/T-7795-plan.md: one landing, after T-7883 and before T-7999. From then on the new rules are the only ones on master and on 8800's ordinary page, and a repair for live players is built from commit 56ff0943c. The rest of this section is how it works until that landing.

Her words, in the orchestrator's chat: "this is obviously an extremely high player impact change so i think it'd go
out as 0.6 and before its ready (which may take a while of balancing) we can just hide the new modes part so that
people cant actually build any of this stuff". Landings go to master as built; updates before 0.6 publish with the
new part hidden; she balances on 8800.

**What each landing is to a player before 0.6**
- Nobody can notice: 1, 3, 4 (4 adds a save level, as any update may).
- Only needs no button: 5 (the picker and the first-load offer), 9 to 13 (track kinds, the bar's icons, Cable car's
  among them), 15 (the gear and the Modes sheet).
- Changes games people have, whatever is hidden: 2 (a tram section's room in boarding drops from 160 to 120, so
  crowded trams leave more riders behind), 7 (train and high-speed numbers, the $4M tram stop), 8 (the 6 m level, ramp
  floors, the tram curve), 14 (upkeep by use and by country), 16 (real starts).

**One switch: the rules set**, chosen once at start, `today` or `next`. Published builds run `today`, and so does
the ordinary 8800 build, so she tests every 0.5.x update under the rules players have and her ordinary saves keep
opening in published builds (the orchestrator's change, 12-24). The `next` rules have their own address on 8800, or
a query the build reads at start. A `next` game is a new game or a copy of a save, never her save converted in
place. The set is a value the app passes to the sim at start, so it is one binary.
- The type table, the kind table (ramp floors, tram curve, prices) and the upkeep numbers hold two sets of values.
  One code path reads the chosen set. In `today` the new types take the train's row, the tram keeps its two room
  numbers, and upkeep's cut, its rider and train parts and its country scaling are zero or one, so the new upkeep rule
  gives today's bill.
- The same switch shows or hides everything in the second group above.
- Not under the switch, held as the last landings of 0.6: the level's height itself (8's first half: a constant read
  in about 15 sim files; nothing needs it to balance, since ramps are set in metres) and 16 (the starts bake in the
  final numbers). 8's ramp floors and tram curve are table values and go under the switch.
- Deleted at 0.6, in one named landing: the `today` set and the switch.
- Chosen over holding 7, 8, 14 and 16 back to the end: that leaves her nothing to balance on until one large late
  landing, and it is the same code either way; the second set costs one more value per changed number.

**Saves**
- A save records the set it was written under. A build on `today` refuses a save written under `next`, as an older
  build refuses a newer save today: such a save can hold metro lines, new track kinds, 75 m tram ramps and 15 m
  curves that `today` would run on the wrong numbers.
- A save from a published build before 0.6 is a `today` save: every line a Train, High speed or Tram, no new kinds.
  It loads in 0.6 with nothing lost and takes the new numbers then, as "Old games" describes. A dev build loads it
  the same way, which is how old games are tried on 8800.
- Saves made under `next` on 8800 load in 0.6.
- A build on `today` never offers a `next` save for the account, a board or a shared network: one check where a save
  leaves the browser, part of landing S (the orchestrator's, 12-24).

**Order**: 1, then the switch (a new landing, S: the second set, the start value, the save's set and the refusal),
3 and 4 at any time; after S, in any order and each visible on 8800 only: 2, 5, 8's table half, 9 to 13, 14, 15, with
6 before 7 and 18 after 10 to 13; then the long trips switch (notes/T-7600-joint.md, section 4: after 0.5.2 is out,
close to 0.6) and 19 after it; at 0.6, last: 8's level height, 16, then the deletion.

## Judged on the new long trips (hers, 12-25)

Landing 19, T-8004. Checked 12-27 (notes/T-8004-check.md): the simplest way, with fixes; they are folded in. A measurement: nothing lands but notes, and every number that comes out of it goes to Anita as a proposal.

0.6 also carries the long trips changes (domestic, trips abroad, holiday places; notes/T-7600-joint.md). Her hope: "maintenance cost reductions for quiet lines will make most things easier so people wont complain about losing demand in some spots". So the upkeep numbers of T-7996 (stations by riders) and T-7997 (track by trains), and whether running costs go up, are settled here, on trips after that switch.

**Landing 7's train and high-speed numbers are settled before this**, by her yes on T-7995's figures, and are not turned here: riders depend on them, so each change would need every game run again. If the first step below shows them costing lines much more than T-7995 did, that is told to her as a question of its own.

**Trips are never tuned here**, neither inside a country nor abroad. They were settled against real figures; what this can change is what lines cost.

**The question**: how many of the lines that lose riders to the new trips earn as much as before under the new rules, and which lines and players are worse off?

**Five runs a save**, an ordinary weekday, by T-7995's probe and tables:

| Run | Trips | Rules | When |
|---|---|---|---|
| A | old | today's | **before the trips switch lands**; with T-7995's builder since 12-27 |
| B | new | today's | with C, from one build |
| C | new | next | when the switch, landing 7, T-7996 and T-7997 are on master |
| D | new | next, with the lines switched that the load question offers | in the same page as C, right after it |
| E | new | next, D and close-stop High speed lines switched too | in the same page as D, right after it |

**D, added 12-27.** Hers: "comparisons not very useful until everything (converting track to metro, new running costs, new demand to some extent) is swapepd out". By one `lineType` edit a line under T-7985's rule (its plan, step 2: Train lines, 12 cars or fewer, stops under 2.55 km apart on average), without waiting for T-7985, which is held for Anita's answer; then wait for the final figures and probe again. It shows riders, share of trips by rail and profit when a player takes the offer (notes/T-7581-transit-share.md). D changes nothing in the comparison of B and C below, and the numbers are still turned on C.

**E, added 12-27**, for the question Anita hasn't answered yet (does the offer take High speed lines too): High speed lines with stops under 2.55 km apart and 12 cars or fewer go to Metro, the rest under 8 km to Train. Same figures as D, High speed lines on their own. A save without such lines skips it. In D and E a line whose edit is refused is left as it is and listed with the reason.

**A can't be made afterwards.** The probe reads the game's own modules, which only a dev server serves, so a kept production build of the old game doesn't answer it, and a dev server on the old commit would read today's shared packs. If a landing between A and the switch moves trips (its figure diff says so), A is run again just before the switch.

**The saves**, small ones first and the big one last, so the small ones give an early reading:

| Save | What | Why |
|---|---|---|
| `d5j8wq9b-r1`, `kc6i23y5-r1` | 10 lines on day 277, 15 lines on day 164 | small and early; the others are all big and rich |
| `z9ibe6hi-r18` | Lisbon, 67 lines | each of its 33 rail lines runs under 400 trains a day, both ways together: where her hope is tested |
| `t4andbrb-r1` | 74 lines in Japan, Korea and China | in the new rows Japan-Korea falls by half (198 to 96 thousand a day), China-Japan by 59% |
| typical, big | `checks/player-saves.json` | the ones we judge on; the typical one has two busy US lines |
| `54wwcscq-r1` | 128 lines, Vietnam to Taiwan and the US | spare: A only. It gets B and C if `t4andbrb` loses under 5% of its boardings on longer trips from A to B |

The Community saves are in `artifacts/trainworld/scratch/t7491/community/`. They were picked by reading them, no game run.

**The probe** takes the save's name, the run's letter and the folder, and gives each line its boardings on longer trips (`dv.purposes.get("longer")`, holidays included). Fares aren't kept by purpose, so long trips are told apart in riders only. Before C:
- **Its upkeep check stays on the flat part.** `m.upkeep.total` is flat upkeep before and after T-7996 and T-7997, so adding the new parts to that sum would stop the probe for good. It records beside it the riders' part (`income.use`) and the trains' part (T-7997's wear), for the network and each line.
- Its profit check takes both: fares minus running costs minus flat, riders' and trains' upkeep is `dayProfit`.
- It records each piece's cut (`upkeepCut`) and each station's. In C the cut is already off, and tables.py takes it off again as it stands.

The scripts are in `notes/T-7995-tools/`; a worker copies them to its scratch folder to run them. A's JSONs stay in `artifacts/trainworld/scratch/t7995/before-switch/`, never in git. **Nobody clears that folder until T-8004 is done.**

**C against B, one cause at a time**, in tables.py. B and C are the same track, so B's JSON has each piece's upkeep under today's rules:
1. C's riders, fares and running costs with B's upkeep: the new train, tram and boat numbers alone.
2. The same with upkeep by country.
3. And stations by riders.
4. And track by trains. This must come to C's own profit; if it doesn't, the steps are wrong.

**Figures**, for each save:
- Rides, boardings on longer trips, fares, running costs, upkeep in its four parts (track flat, track by trains, stations flat, stations by riders), and profit in A, B, the four steps.
- **Her hope as a number**: of the lines that lost riders from A to B, how many earn at least as much in C as in A.
- The 10 lines whose profit falls most from A to C and the 10 where it rises most: trains a day, riders, longer trips, country. Profit by country.
- **The first day of 0.6 for an old game**: cars short by pool, their price and the save's cash; trains newly held at stations; lines set by a headway or by hand; lines that go from profit to loss and from loss to profit, and those that stop running, by name.

**What to expect**, from T-7995's first runs (old trips, landing 7 not in): upkeep by riders is by far the largest number. In the big save stations go from 176 to 684 million a day under the next rules, 632 of it the $10 a rider, while track falls from 430 to 332. Profit still ends 6% above today's, because upkeep by country takes off half of today's bill there. Against today's prices in the US, at 1.35 times, a line is dearer to keep from about 220 trains or 2,700 riders a day. So quiet lines gain and busy ones pay, and a busy line that also loses long trips is hit twice.

**Turning the numbers**, all in tables.py from C's JSON, no more games. In this order, stopping at the first setting that isn't too hard:
1. C as it is.
2. The $10 a rider lower, to $7.50, then $5. It is the largest part, so it is softened first.
3. The $50 a train-km lower, to $40, then $30.
4. The track cut higher, so quiet track costs less.
Upkeep by country stays as it is. Running costs go up only if every save earns more in C than in A with the setting found, by 10% and then 20%, and only while the lines below still hold (her 12-24: "we could probably raise running costs a bit").

**Domestic long trips in B to E are a sixth below what 0.6 will have** (the orchestrator, 12-27; a step left out by mistake, put in by T-8086 around the night of 12-28). Trips abroad and short trips are right. B, C, D and E share the fault, so they compare soundly with each other. Every comparison with A is a little too dark for lines with domestic long trips, which would push towards softer numbers. So each count against A is read twice from the same JSONs: as measured, and with every line's fares raised by a fifth of its share of boardings on longer trips. That second reading is a rough upper end: it raises trips abroad too, but counts by boardings, while a long trip pays more than a short one. If both give the same setting, no game is run again. If they differ, the saves that decide it are counted again after T-8086, before any figure goes to Anita as a proposal.

**Too hard** means any of these. They are my guesses to stop on, not limits of the game, and she sees them with the figures:
- fewer than half of the lines that lost riders earn as much as in A. **Changed 12-27 after the first four saves:** only lines that lost over 1% of their riders from A to B count, and a save with fewer than five such lines says nothing here. As first written it counted losses of a few riders in a hundred thousand, and by those alone it called $10 a rider too hard in Italy (2 of 9) and Asia (0 of 1);
- a save's profit falls by more than a quarter from A, or a save goes to a loss;
- a small save can't pay for the cars it is short of. No upkeep number mends that one: it goes to the orchestrator's rule for old games short of cars (landing 7).

**The first four saves, 12-27** (Italy, US, Lisbon, Japan-Korea-China; the worker's note is T-8004.md): profit from A to C is -5.7%, -9.9%, +12.8% and -10.2%. One line in all four lost over 1% of its riders to the new trips, so they can't answer her hope; typical and big have to. By the other two limits C passes as it is, with the $10 a rider she called "pretty reasonable" (12-24), so nothing is softened on these four. Raising fares for the missing long trips changes no count and at most 0.2% of a save's profit, so none of them is run again. High speed lines with close stops, switched (E, 3 lines): riders 1.60 to 2.47 million and their profit 184 to 333 million, the network's -0.2%. Taking the Metro offer costs a save up to 5% of its profit or earns it 1.5%, for 1.5 to 5% more riders on those lines.

**The typical save, 12-27**: C is 7.7% below A; no line lost over 1% of its riders to the new trips, so it can't answer her hope either. Of 50 rail lines 35 earn at least as much in C as in A, and the best lines pay for it. **The proposal tells her this with both lines' profit, not only the total** (the orchestrator's point):

| US High speed line | Riders, A to C | Fares | Running | Upkeep | Profit | Fares over costs |
|---|---|---|---|---|---|---|
| 42 km, 13 stops | 1.88M to 1.75M | 754.6M to 703.4M | 104.3M to 85.2M | 4.4M to 52.3M | 646.0M to 565.8M (-12%) | 695% to 511% |
| 10 km, 8 stops | 1.03M to 0.91M | 177.9M to 158.4M | 23.8M to 18.6M | 1.0M to 25.7M | 153.1M to 114.1M (-25%) | 717% to 357% |

Upkeep looks 12 and 25 times higher because today a line pays almost nothing for its riders. The rider part (47.3M and 24.6M) is 7% and 16% of their fares: the shorter the trip, the larger. About as much again is lost in fares, as the new High speed numbers cost them 7% and 12% of their riders. Both have close stops, so run E gives those riders back (1.91M as Train, 1.07M as Metro), with profit at 568.5M and 124.3M. That is a reason of its own for a yes to question 5. The Tokaido Shinkansen, with stops far apart, goes from 13.7M to 43.0M.

**All six saves, and the proposal (12-28; answered the same day: 1 yes, 2 no).** Change from A:

| Save | Rides, C | Profit, C | at $7.50 a rider | at $5 | Rail lines earning at least as much, C | Rides with every offer taken | Profit with it |
|---|---|---|---|---|---|---|---|
| typical, 50 rail lines | -2.0% | -7.7% | -5.2% | -2.6% | 34 | +1.8% (E) | -9.3% |
| big, 330 | -3.8% | -0.9% | +4.1% | +9.1% | 171 | not run | not run |
| Italy, 10 | 0 | -5.7% | -0.3% | +5.2% | 2 | +4.0% (D) | -10.6% |
| US, 15 | -0.8% | -9.9% | -7.2% | -4.6% | 0 | +4.2% (D) | -8.5% |
| Lisbon, 67 | -0.1% | +12.8% | +16.2% | +19.7% | 54 | +1.0% (D) | +10.1% |
| Asia, 74 | -0.5% | -10.2% | -7.0% | -3.8% | 15 | +1.1% (E) | -12.2% |

1. **Every number stays**: $10 a rider, $50 a train-km, the track cut. No limit is broken, and read a second time with the missing domestic long trips the same holds, so no save is run again after T-8086. Running costs don't go up: no setting has every save earning more than in A.
2. **High speed lines with close stops join the load question** (question 5). In the big save its 23 High speed lines with stops under 8 km go from 5.9 to 4.8 million riders and from 282 to 221 million in profit; the 25 with stops farther apart earn more (663 to 809). Where E was run, those lines get more riders than they have today and more profit than without the switch. **Her answer 12-28: no, a notice instead** (notes/T-7985-plan.md).
3. **Boarding stays at 2 + 2 minutes.** It was for a transit share still down after this, and with the offers taken rides are above today's in all five saves where that was run.

Her hope holds for quiet lines in Lisbon and the big save (lines at a loss 67 to 23), and not for the small US save, where all 15 lines earn less. Whether lines that lose long trips earn as much can't be told: five lines in six saves lost over 1% of their riders to the new trips.
D and E on the big save are not needed for any of this. T-8004 can close.

If step 4 is still too hard, the proposal says so and shows her the closest setting.

**The answer for her**: one short table a save, one setting proposed, and what a player with a quiet line, a busy line and a small game would notice.

**Running it**: every run from one commit, in a tree of its own, whatever lands meanwhile. As T-7995-plan.md steps 1 and 2 (`dev-nowatch.mjs <port>`, `play.mjs start <save> --port <port> --timeout 170`, `--query channel=next` for C and nothing for B, `do 'wait.final()'` asked again until it answers, the probe, `play.mjs stop`; `--banner-task` if a save opens with a banner). One game at a time on 3 cores. B and C are 12 games, a bit over an hour, half of it the big save. The probe's changes and the tables 60 minutes, Sonnet.

**Before trusting it**: the two checks above hold in every run, step 4 comes to C's profit, and riders in B and C differ only on lines the new train, tram and boat numbers touch, or on lines that share riders with one.

**Order**: before 8's level height, 16 and 0.6 itself. The switch's deletion (T-7795) may land in between: B needs the switch, and T-8004's tree has it. That tree stays until T-8004 is closed, and a game counted again runs there, with T-8086 taken in.

## Old games

- Every line at train stations loads as Train or High speed, by `LHS1`, and lines at tram stops as Tram; all still
  run (goal Saves 1). Heights do not move. A line saved with a complete route keeps it; others, 0.4 saves among
  them, are routed at load as today, so landing 7 also runs `checks/held-saves.mjs`. `fleet_tests.rs` asserts that
  `LHS1` is written and changes in 4.
- After 7 a full train line carries 6% less a train and a high-speed line is slower at stops. Lines set by a train
  count keep their trains and run less often. Lines set by a headway are recounted at load and need more cars than
  the game owns; today nothing buys them at load, and the player's next edit of any sort is charged for the whole
  network's missing cars and refused if cash is short (`world/history.rs` `commit_edit`). So 7 needs a rule:
  **Settled 12-27 (hers: "it can just charge them money to be consistent", "they can go negative?"):** the game buys the missing cars as it opens, whatever its cash, notes/T-8016-plan.md. Free cars (notes/T-7581-short-of-cars.md) are dropped.
- At first load a Train line whose stops are so close that a Metro is faster (12 cars or fewer) is offered the switch; a High speed line whose stops are so close that an Intercity is faster gets a notice, never an offer (hers, 12-28). Judged stop by stop from the type table: notes/T-7985-plan.md.

## What the player will see

A type row in the line panel (5). New numbers on trains and high speed, tram stops at twice the price (7). Depths and
grades at 6 m a level, tighter tram curves (8). One icon per enabled track kind in the track bar, icons on the Build
tab's buttons, three new track kinds over time (9 to 12). Cable car as one more icon in the bar (13). Upkeep that follows trains and riders (14). A gear in the bar that opens the Modes sheet, where modes are turned on and off (15). All of it is a big design: one ack for the picker and the sheet, one for the numbers and upkeep.

## Not asked for

Nothing beyond her calls. The gear came back on her yes (12-26: "yes the choose modes gear"), inside landing 15.

## Edit time and derived state

No new scan per edit. A type switch is one line's retime, as `set_line_fast` is today; the type is read once per
line outside search loops. Derived state: one, each line's upkeep by use in the clock worker, refreshed where its
fare income is. Track by trains is worked out per line when asked, as running cost
is, never added to the kept per-stretch upkeep (`wasm/kept.rs`), so a train-count edit marks no track as changed.
Station upkeep by riders is a separate sum, so riders settling mark no station as changed.

## How the new kinds look on the map (my proposal; her 12-24: "ok looks fine to me", with the width rule below)

Sketch: artifacts/trainworld/scratch/t7581/map-looks.png. Hers: they should be told apart at a glance, cable car and
maglev most of all, rubber-tyred metro slightly. Monorail: one thin beam with a dot at each pillar. Rubber-tyred
metro: regular track with a dark middle, where high speed has a white one. Maglev: hollow, two thin edges at normal
width. Nothing is drawn wider than regular track (hers, 12-24: lines side by side and the traffic view rely on one
width); thinner is allowed.
Cable car: a hairline with a dot at each tower and cabins as small squircles (her 11-25). Three track looks fit the
four combinations the stroke flags leave free; the cable car is drawn apart from track, as ferries are. Maglev's
colour is a slightly dark periwinkle (hers; `#7481d6` in the sheet).

## From the third check (12-24; for landing 14's plan unless named)

- The country factor needs one copy of its rule: `upkeepScale(country)` = the country's running-cost factor over
  France's, in `game/income.ts`, applied in the clock worker where the flat total is already split by region
  (`game/regionRules.ts` `upkeepSharesFor`); the train part by a line's run shares, the rider part by each stop's
  country. It does not go into the sim, which has no countries.
- Upkeep shown must match upkeep charged: the day's total, each line's figure, the track and station panels, bus
  routes in the blueprint, upgrade upkeep, and a "0.53x here" line in the rate hovers, as running costs have. A line
  across a border shows a slightly approximate figure; what is charged is right.
- Where there is no country the factor is 1, not 1 over France's.
- At a load the split by region is empty until trip figures arrive, so a network in a poorer country would pay
  several times too much until then: fill it at load for every game, and correct earlier charges by the ledger, as
  running costs are.
- With $20k off at every level, high-speed track's upkeep is no longer 1.5 times regular track's (2.2x at ground),
  so the hovers that say 1.5x change.
- Maglev's world-price running cost is a column of the type row read by one function (a line's cost factor is
  worked out in three places today); maglev's upkeep does follow the country.
- Landing 6 also estimates landing 14 on the same saves, since both release together and 14 about halves upkeep in
  China; the raised running costs it reports are 1.5x and 2x.

## Looked up before building

Done by the check, 12-24: how heights are saved (fifths of a level); what a load does with too few cars; that run
times are not kept by speed limit alone; that running cost has one reader in the sim (`wasm/money.rs`
`line_run_rates`), so the survey's point about the kept line key is wrong.
Still to do, each in its landing's plan: the look for a new kind on the map (10); whether OSM marks rubber-tyred lines (16); the full list of 320 km/h
limits (12: `V_HSR`, `DESIGN_SPEEDS`, `DESIGN_MAX`, `SPEED_STOPS`, `LineTopSpeed.tsx`).

## Follow-ups found on the way (the orchestrator's to file; not this plan's)

`docs/localization.md` says 9 languages, the game has 16. High-speed track's 1.5x upkeep has no real basis
(research/upkeep-france.md). The modes gear hides a mode even when the game holds some, against T-4334 1.1.

## Done when

The design: she agreed A1 to A8 and the guessed rows on 12-24; nothing waits for her;
this file passes docs/orchestrator/plan-check.md (third read, 12-24: simplest, PASS WITH FIXES, the fixes listed
above). Each landing sets its own exit before its first
run; 7's is set from 6's figures.
