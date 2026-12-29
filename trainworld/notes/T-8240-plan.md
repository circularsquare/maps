# T-8240 plan: trams that run kilometres round between neighbouring stops

Written 2026-12-29. The cause and how it was found: `notes/T-8240.md`. No code is changed yet. The design below was tried on a patched copy of `realshared.py`, on all 18 cities it touches and the seven hand-made ones, from the networks of
`artifacts/trainworld/scratch/t8193/out` (the hand-made ones: their last networks at hand, corridors step only). Nobody has looked at the result drawn in the game. `scratch/` below is `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/`.

**Settled by the coordinator:** Melbourne and St Petersburg ship with what they have. The check only reports. The fix is general, at junctions, never a list of cities. The tree is called `t8240`. The plan check's points (`notes/T-8240-check.md`) are in.
**Order of work:** the check, which measures the fix, then the junctions, then the rebuild.
## What players see
The new builds, worst or clearest hop of a city:
| City | Line | From, to | Straight | The tram runs |
|---|---|---|---|---|
| Hiroshima | 8 | Tera-machi, Tokaichi-machi | 428 m | 1,750 m |
| Berlin | 92 and 96 (Potsdam) | Alter Markt/Landtag, Platz der Einheit/West | 432 m | 6,008 m |
| Moscow | 32 | Lefortovskiy most, Krasnokazarmennaya ploshchad | 431 m | 8,285 m |
| Hong Kong | 705 | Tin Yiu, Tin Shui Wai | 315 m | 6,125 m |
| St Petersburg | 51 | prospekt Nauki, ulitsa Rustaveli 29 | 361 m | 18,333 m |

**In the shipped folder (`data/packs/real`) now**, counted on the files: St Petersburg 6 such hops (all of the new build's), Melbourne 3 (lines 75, 72, 64), Berlin M6 and 12 (21 and 3.5 km), Hong Kong 751 and 761P (6 and 11.5 km).
Hiroshima's and Moscow's have none, so those two get worse if a new build ships before the fix.
## The rule
**A line that runs through a junction leaves it by another side than it came in. It reverses only where the real line does.**

`track_model` gives every junction two sides and puts the two ends of each line's move on opposite ones. With three arms and lines between all three pairs, two arms share a side and one line reverses. The save
writer then lays it a real place to turn, kilometres on. 100 junctions in 18 cities are like that (3 to 11 arms).

**New:** where the arms can't be put on two sides, build the junction arm by arm.
- Each arm gets a junction node on its own track, facing along the arm: half a platform + 30 m (`TURN_CLEAR`) from the middle, or 40 m (`LINK_OFF`) where nobody stops.
- Each pair of arms with a line gets its own track between those two nodes. Where lines stop, its platform is halfway, pulled towards the junction's middle (0.25 A + 0.5 middle + 0.25 B). Where nobody stops it is one plain track.
- **A line that ends at the junction, or turns back at the stop on one arm, gets a track of its own** straight on from that arm: a dead end, its station node a platform + 30 m from the arm's node, 30 m more where `farther` names the line end.
  It turns there as at any line's end, and the writer gives it a terminal. Two of the 100 junctions need it: Budapest 51 at Jokai Mor utca / Hatar ut, St Petersburg 100 at Ruchi. Both run in the trial.
- **Platforms by load, as today:** the same code sizes and shares them (dwell, passing, turn, the section's own time, `PLAT_LOAD`, a move's lines on one platform), while both arms have ports left. Platforms side by side carry `beside`.
  In the five cities measured (Hiroshima, Berlin, Prague, Moscow, St Petersburg) the busiest of the new tracks is at 0.66 of its load, so each has one platform; two were tried in the test only.
- **Short blocks:** an arm's node never stands farther out than 0.4 of the piece it is on, so the two ends of a short block can't cross. This is all short blocks need: the shortest arms are 12 m (Vienna) and 25 to 30 m
  (St Petersburg), 32 of 397 are under 60 m, and no line was refused. Such a platform lacks its usual clearance, which is counted, as today.
- **Turning back on one's own arm is no failure.** A move from an arm to itself, or to the other pair of the same piece, doesn't count when the arms are tried on two sides. London, Paris, Tokyo, Toronto and New York have such lines (Redhill,
  Orly, Hoboken) and keep today's junctions; counted as failures, they would be rebuilt.
- An arm with 8 tracks or more, or a line that changes pair and turns at such a junction, keeps today's build and is counted. No city has either (most tracks on an arm: 5).
- Every other junction comes out as today: Zhengzhou and Sendai, which have none of these, gave the same model with and without the patch. None of the other hand-made cities has one either.
## What the trial gave
The figures are the second version's, with every rule above; the first version's were the same. "Flagged" is the check below. No city lost a line: all run, none refused, and every line keeps its name and stops, in all 18.

| City | Junctions rebuilt | Lines running, before and after | Flagged before | After | Left |
|---|---|---|---|---|---|
| Hiroshima | 3 | 17, 17 | 2 | 0 | |
| Berlin | 10 | 122, 122 | 7 | 0 | |
| Prague | 18 | 56, 56 | 15 | 1 | 23 |
| Moscow | 12 | 103, 103 | 6 | 0 | |
| Hong Kong | 5 | 37, 37 | 2 | 0 | |
| St Petersburg | 15 | 89, 89 | 6 | 1 | T1 |
| Melbourne | 2 | 108, 108 | 3 | 1 | 72 |
| Munich | 3 | 58, 58 | 5 | 3 | N20, S3, S5 |
| Budapest | 3 | 126, 126 | 3 | 1 | N19 |
| Vienna, Warsaw, Amsterdam, Milan, Brussels, Chicago | 5, 9, 4, 3, 3, 1 | the same (67, 63, 31, 58, 37, 36) | 4, 4, 2, 2, 1, 1 | 0 | |
| Kyiv, Manchester, Bucharest | 1, 1, 2 | the same (29, 23, 33) | 0 | 0 | |

**Left on purpose:**
- N20, S3 and S5 (Munich) and N19 (Budapest) are on lines that really turn back at a stop. The writer lays no crossover in mid-line (`mend.rs:380`).
- Prague 23, Melbourne 72 and Stockholm 40 (not one of the 18) have no reversal in the model. Not followed.
- St Petersburg T1's first hop is **new on the list**: 1,726 m against 1,017 in the model. It was 1,519 m before, just under the limit. The cause wasn't followed.
## Changes, file by file
1. **`trainworld/pipeline/realauto.py`, the check.** New `detours(city)`, called by `report` (:1629): for each line and hop, its length in `<city>_real.save` against the same hop in `<city>_real_corridors.json`; listed when over 300 m more and
   over 1.5 times. Save lines are the model's lines in order, those the model left out skipped (true for all 2,171 lines of the 61 builds). Written to `auto_<city>.json` as `detours`: line, from, to, metres in the save, in the model. One printed
   line a city, then the hops. `pass` doesn't read it. `cmd_ship` (:1743) prints the list beside the lost routes and stations, also for a city that ships; a file without the key prints "detours not checked".
   The save's lengths are in the map's projection: multiply by the cosine of the stations' latitude, from `<city>_real.json`, which `report` has open (`readsave` skips the save's origin). Working code: `scratch/t8240/mh.py` (model),
   `scratch/t8193/look/hops.py` (save).
2. **`trainworld/pipeline/realshared.py`, the junctions.** In `track_model`'s loop over junctions (:322): the two-side colouring (:330-349) becomes one function that also says whether it worked (`colour`), and the platform sharing (:390-403) another (`share`);
   both ways of building use them. Where the colouring fails, the arm-by-arm build runs in place of the rest of the loop. Station edges (:515), `piece_edge` (:537) and the path writing (:571-627) read an arm's own heading, a line's own platform and its track.
   The working trial is `scratch/t8240/patch.py`; it writes the whole changed file to `scratch/t8240/fix/realshared.py`. Rewrite the module's opening text to match.
3. **`trainworld/docs/architecture.md`** (:1117, how real networks share track): one sentence with the rule.
`reallevels.py`, `realcorridors.py` and `realsave.rs` need no change. No new save format, no in-game strings.
## Deletes
**The turn-back stubs go** (`stub_sides`, `stub_of`, `STUB_CLEAR`, :376, :429-450, :533, :603-619, and their lines in the module's opening text). With the patch none of the 18 cities and none of the seven hand-made ones lays one. The other 43
builds, Japan's among them, and the six more with a corridors file at hand laid none before. Seven shipped ones have no inputs at hand (cai cho hag qin shy sin tia); their saves hold no dead end without a station, which is what a stub leaves.
## Risks
- **Waiting at busy junctions.** Trains now wait for each other instead of driving round. Summed over lines at high demand, waits rose in Hiroshima (85 to 126 min) and Moscow (1,082 to 1,165), and a little in Warsaw and Budapest; they fell in
  Berlin (1,118 to 790), Prague (924 to 745), St Petersburg, Hong Kong, Vienna and Chicago. Hiroshima's lines 1, 2, 6 and L take about 10 min more each at high demand; without waits none is slower. Read `held_high` before and after.
- **Looks.** Three or more short tracks cross at the stop. They are separate tracks to the game, so nothing is held at the crossing. Look at it before the other cities are built.
- **Track faults.** Of the eight cities run both ways, the writer's own count falls in seven and rises in Hong Kong (13 to 16). Its "Geom" kind (bends, slopes) rises by 2 or 3 in Berlin, Hong Kong and Vienna. A few of the new tracks
  turn over 120 degrees (Prague 4; Berlin, Hong Kong, Bucharest 1 each).
## Production files
- `trainworld/pipeline/realauto.py#report`, `#cmd_ship`, `#detours`
- `trainworld/pipeline/realshared.py#*`, `trainworld/pipeline/test_realcorridors.py#*`, `trainworld/docs/architecture.md#*`
## Tests and done
- One test in `test_realcorridors.py`, its docstring naming `docs/architecture.md`, "Real networks". Three pieces meet at a stop: with lines A-B, A-C and B-C none reverses (today B-C does); a line ending there too stops on a node with one edge;
  with only A-B and A-C, and with a line that turns back on A, today's two-sided node stays. Written and tried: `scratch/t8240/test_arms.py`.
- From the tree's root, on Hiroshima (`hij`), Berlin (`ber`), Prague (`pra`) and Budapest (`bud`), which should give the table's figures; both scripts run the code of the folder they are given:
  `venv/Scripts/python.exe C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8240/trial.py trainworld/pipeline hij`
  `venv/Scripts/python.exe C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8240/lost2.py trainworld/pipeline` (lines and stops against the old builds)
  The first line printed must name the tree's `trainworld/pipeline` twice. Python by the spelling the tree's brief gives. 1 to 4 minutes a city, so run them in the background.
- In the game, on the saves these write: `node trainworld/checks/play.mjs start C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8240/tree_hij/hij_real.save --port <yours>`, one screenshot of Tokaichi-machi; the same with
  `tree_ber/ber_real.save`, one of Platz der Einheit in Potsdam.
## Which cities to rebuild
All 18; only the corridors and save steps change. **In the game:** Hiroshima, Berlin, Hong Kong, Moscow first, then Melbourne and St Petersburg when they are next built. **Not in it yet:** Prague, Munich, Vienna, Warsaw, Budapest,
Amsterdam, Milan, Brussels, Chicago, Bucharest, Kyiv, Manchester. That is 12, not the diagnosis's 10: it left out the last three, which have no detour, and had Stockholm, which this doesn't change. The two steps took 1 to 4 minutes a city.
