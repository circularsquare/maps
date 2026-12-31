# Games saved by 0.5.2.1, opened in 0.6 (2026-12-31)

Scripts and outputs: `artifacts/trainworld/scratch/live-saves/`. 0.5.2.1's WASM is `publish/20261225-120044-v0.5.2.1/dist/assets/sim_bg-QPrpatqZ.wasm`
(-r2 is 0.5.2); 0.6 is 8800's (dbbcc52b7, `wasm-new/`). Older saves were opened in 0.5.2.1, saved there (level 118, `in/*.track`), and that opened in 0.6.
No terrain, water or trips are loaded, as in held-saves.

## The line that stops

- **Repeat:** `node probe.mjs in/w995skpk-r3.track 118 50 rel new` in that folder: 0.5.2.1 runs it, 0.6 says `LinePath`, broken. The source is a player's
  Community save, `scratch/t7363/community/w995skpk-r3.save` (level 41); `cause.mjs`, `where4.mjs`, `card.mjs`, `edit.mjs` print the rest.
- **Line:** id 50, Toyokawa Line local, 6 stops, 7.2 km each way, 2 trains, round trip 26 min. No piece on its way has a player-set direction (`edge_way` 0).
- **Place:** pieces 1109 and 1120 are single tracks. Both join the same track of piece 1112, 49 m of the double main line of lines 34-37 and 60
  (nodes 1129 and 1138, no station). Out, trains run that track its own way; back, they run against it, from one single track to the other.
- **Change:** T-8370 (c20035e68, R121). A run against a track's direction must now have a single track or crossover at exactly one end
  (`Way::Crossed` can't go onto a single: `stubturn.rs` `Way::single`, `ways_hold`, from `validate.rs` `path_runs`). Before, `stubs_use_single` asked for at least one.
  Builds of 12-30 03:06 and earlier run it, from 12-30 08:34 on it breaks. The date and the rule fit; no build of the commit alone was tried.
- **On opening:** `route_broken_lines` (`wasm/mend.rs`, saves below level 133) looks for another way on the track there is and lays nothing. Here there is none, so
  the line stays broken. Nothing about the line is wrong in the file; 118 differs from 41 only in what 0.5.2.1's own opening did (crossover 2507 laid, which isn't the cause).
- **The level 41 file opened straight in 0.6** runs, but badly: the older steps (`relay_detours` below 116, crossovers for old cycles) send it round 55 km a lap
  instead of 14.3, 53 min instead of 26. So a 0.4 game has the same fault in another form, and the card calls it a longer route.
- **What the player sees:** the card names nothing: `openSave` passes an empty list of lines that ran for a 0.5 save (`load_changes([])` gives no row, `load_changes([50])` gives "stopped").
  The line only shows as broken in Issues. Taking out any stop and adding it back, then finishing, runs it again: the game lays a crossover for US$9.9M and the
  round trip is 52.5 min, so it needs twice the trains for the same service. Editing nothing leaves it broken.

**The rule that should hold:** a line that ran in the build that saved it runs after opening, on a way about as long, at no cost; if it can't, the card names it.

Ways to break it, by reading:
1. R121, a stretch against a track between two single tracks, as here: a single line that joins a double line and leaves it again on the same track.
2. R121, the same between two crossovers, or a crossover and a single track.
3. R121, a stretch against a track with neither at its ends (T-8370's level file names it).
4. R123 (T-8418): the only way is over an hour longer than the quickest track. Polska L29 is one; no build or repair helps that line, only the card.
5. Any of these where another way exists but is far longer: it runs, and the player loses trains. `route_broken_lines` has no limit on the length it accepts but R123's.

**Possible fixes:** (a) in `route_broken_lines`, when no way is found or it is much longer, lay the crossover an edit would lay, free, as opening does for older saves; it keeps this line
running, but at 52 min. (b) Let a stored way that breaks only R121 stand until the line is next edited; it keeps 26 min, but the check needs a mark per line, a small old model beside the new one.
(c) Let R121 pass a short stretch between two single tracks (here 49 m); no save step at all, but it changes a rule Anita approved. Whichever: give 0.5 saves the list of lines that ran.

## Fix proposal: the opening card names a line that stopped, for 0.5 saves too

- **Can the file tell which lines ran?** Not from the track: it stores no broken mark (`load_changes` says so), and a line's stored way is judged by today's rules, so L50 looks
  like a line the player broke. The header's `lineDays` (fares and running cost per line per day) can, to a day: a line that runs has an entry for the save's own day.
  A line the player broke earlier has none. One broken on the save's last day or the day before would still be named.
- **Files:** `workers/clockSaveOpen.ts` `openSave`: `h.running ?? (legacy ? ranInV04(..) : [])` becomes the same call for every save without `running`. `workers/ranInV04.ts`: an entry
  from the save's newest day or the day before for a 0.5 save (0.4 keeps its 7 days), and with no record, no lines (0.4 keeps its guess). Its name and `ranInV04.test.ts` follow.
  `load_changes`, `clockMain.ts` `restart`, the card (`ui/ToolNotes.tsx` `changeRows`) and its strings stay. Files saved by 0.6 carry `running`.
- **Counts** (`ran.mjs`, `rs2.py`; every save opened at level 118 with its own day record): today 0 cards.
  | saves | lines | 7 days as for 0.4: named | 1 day: named | of those, ran in 0.5.2.1 |
  |---|---|---|---|---|
  | 6 really saved at level 118 | 693 | 3 in 1 save, all wrong (na-875, last ran 4 days before) | 0 | 0 |
  | 79 from levels 42-117 | 5,682 | 45 in 16 | 45 in 16 | 0; 44 already broken once 0.5.2.1 opened them |
  | 163 from 0.4 and older | 19,946 | 35 in 22 | 35 in 22 | 1 (L50); 31 already broken once 0.5.2.1 opened them |
- **Reading it:** the last two rows overstate it. Their day record is from before 0.5.2.1 opened them, so it still says "ran today" of lines 0.5.2.1 itself can't run. Once played in 0.5.2.1 those
  lines get no new entries and drop out. In a save that skipped 0.5.2 they'd be named, rightly if they ran until then (22 are in `her-1354`, level 110); I can't tell that from a line broken that day.
- **Limits:** a weekday-only line saved on a Sunday isn't named. `asianita-day-678` (0.5.1.1) has no entry after day 663 for 265 lines that ran, cause unknown: such a file names too few, never too many.

## Lines, all networks (0.5.2.1 against 0.6)
- 289 networks (41 real ones of 0.5.2, 6 saves written at level 118, 242 older ones passed through 0.5.2.1), 27,637 running lines: 1 stopped, no rail lost. Many saves are the same company on other days.
- 2,006 lines have over 3% fewer trains an hour, 955 over 3% more. Same route and train count, longer round trip: high-speed trains stand 60 s (was 30) and pull away slower
  (up to 22% fewer on close stops, typical save's line 18), ordinary trains run at 140 km/h, not 160. One line's route changed length by over 1% (ja9wz3fm L342, shorter).
- Trains bought on opening in Normal mode: at most about 4% of cash. The two companies below buy none.

## A day's money (`econ.sh`, `econ.py`, `econ2.py`; US$M, the game's own ledger)

Both saves are real 0.5.2.1 files. Each was opened in the page of 0.5.2.1 and of 0.6 (8800's build 18593), trips final, clock run at speed 2. Cash on opening is the same in both.

| | San Francisco, day 1387, whole | San Francisco, rest of day 1386 (weekend, last 16.4 hours) | Typical (Nagoya), rest of day 1061 (weekday, last 20 of 24 hours) |
|---|---|---|---|
| Fares | 1,843.7 -> 1,864.4 (+1%) | 1,267.4 -> 1,301.1 (+3%) | 2,557.8 -> 2,571.6 (+1%) |
| Running cost | 1,014.8 -> 1,111.7 (+10%) | 826.0 -> 908.6 (+10%) | 587.5 -> 664.6 (+13%) |
| Upkeep | 289.1 -> 439.5 (+52%) | 197.2 -> 305.3 (+55%) | 161.5 -> 289.9 (+80%) |
| Profit (no wages in either) | 539.8 -> 313.2 (-42%) | 244.2 -> 87.2 (-64%) | 1,808.8 -> 1,617.1 (-11%) |

- **Running cost:** car-km US$2 to 2.50, high-speed 3 to 3.50 (T-8182; docs/track-and-service.md "Running cost"), partly offset by fewer trains an hour. Buses unchanged.
- **Upkeep:** the flat part falls (San Francisco 289.1 to 243.0 a day, typical 194.5 to 105.0): cheaper stations and track, then the country factor (US 1.35, Japan about 0.85; T-7983, T-7996,
  T-7997). On top come US$10 per rider boarding or disembarking and US$50 a train-km: about 197 a day in San Francisco, about 200 in the typical save's 20 hours. That is the whole rise.
- **A loss day:** San Francisco's day 1386 made +60.8 in 0.5.2.1. All of it at 0.6's costs would be about -130 (estimate: the hours before the save were charged by 0.5.2.1). The week stays in profit.
- **Who goes to a loss:** costs rose by 13% of fares in San Francisco and 7% in the typical save, so a company that kept less than about that in 0.5. None of the 40 Normal-mode saves
  above level 41 with a week of ledger does (`margin.py`; many are one company on several days): San Francisco is the thinnest at 25% over its last week.
- **Lines:** before upkeep, losing lines go 104 to 107 of 185 (San Francisco, day 1387), 2 to 3 of 50 (typical). The typical save's line 6, high-speed, earns 7% less fares.
- **Limits:** two rich, late companies; no early company with little cash was tried. Elevation tiles were blocked in the page.
