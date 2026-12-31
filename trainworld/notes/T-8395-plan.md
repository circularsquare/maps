# T-8395: realauto.py in six files, lines left out by hand, and Fukuoka's wrong line name

**Call made mid-build, 12-30 18:01 (orchestrator, answering t8395's question 1):** Yes: use shared_lock.replace_atomic on the same part file in cmd_extract, with the same JSON bytes. The move check may then also print CHANGED cmd_extract, beside cut, cmd_build and cmd_ship. If the gate asks the same of another moved os.replace, do the same there and list each one in your report. Question: "T-8395 landing 1: gates.mjs rejects os.replace in moved realextract.cmd_extract. I recommend shared_lock.replace_atomic on the same part file, keeping JSON bytes identical. This adds CHANGED cmd_extract to the three changes allowed in the plan for the world data movecheck. Approve this extra definition change for the proof, or stop and leave for orchestrator?"

**Call made mid-build, 12-30 20:02 (orchestrator, to t8395b):** The code review (Neon) passed everything but one finding, which I checked against the code and agree with. Fix it, then report again: own_lines tests the shared stop per route, so where the two directions of a line use different platform nodes only one direction moves to the new master and the other stays under the old one. Group all candidate routes by (master, kind, ref) first; a group counts as another line's when any of its routes shares a stop with that line; where two or more groups of a master count, move every route of each counting group to -min(ids). Key the groups by kind and ref, not ref alone. In test_a_master_over_other_lines_is_split give the two directions of one line different stop nodes, with only one direction sharing a node with the other line; keep the case of a distant city's same number. Change the sentence in docs/architecture.md to match. World data runs the extract proof again after this. Nothing else changes.

**World data orchestrator, 12-30:** split first, then the features, as planned. The two comments in `app/src/map/realStations.ts` are left out (app/ isn't world data's to edit): the report names the lines and their new file, and the trainworld orchestrator takes them. The builder doesn't run the proof scripts; world data does, before each landing.

**From the check (Neon, T-8395-check.md), 12-30; these win over the text below:**
- **Landing 1 is on master (dfb6dd674, 12-30). This run builds landing 2 only.** The code tried for it is in `scratch/t8395plan/new2/`; the two `own_lines` points below change it.
- Landing 1: `realauto.json`'s note cites `realside.running_side` instead of `realauto.running_side`. `realtracks.py`'s readers are at 631, 637 and 656. `sim/src/bin/realsave.rs:5` names `side` too: like realStations.ts, only listed in the report.
- Landing 1, mid-build: `cmd_extract` replaces its file with `shared_lock.replace_atomic` (the gate refuses `os.replace` in a new file), same bytes. So the move check may print `CHANGED cmd_extract` too, and the same for any other moved `os.replace` the report lists.
- Landing 2, `own_lines`: a line counts as "other" only if it shares a stop with the route being split, so another city's line 3 or 4 never splits Delhi's Blue Line in a whole-country network. A test case covers it.
- Landing 2, `cut`: call `own_lines` before `masters` and `routes` are filled, so no later step still sees the old master.

**Invariant:** each part of an automatic real network has one file (settings, names, stops, side, extract, build), imports go one way,
and whatever the map says about a route, or we say about it, is applied in one place: the extract.

**Two landings: 1. the split (no city changes by a byte), 2. the two small features.** Neither touches a save, a pack or another live data file.

## Which first
The file is 1,944 lines after T-8472, so 56 are free. The features here take about 25 and T-8405 about 10, so **they would fit without the
split**. Japan (T-8425) and Britain (T-8347) would not. The split goes first all the same: it has to come before Japan anyway, nobody else
edits the file between T-8472 and T-8405's pipeline part, and each later change is then written once, where it stays.
If the rebuild of all 63 is waiting and landing 1 is held up, landing 2 can go first unchanged; only its file names differ.

A trial of both, made from t8472's version, is in `artifacts/trainworld/scratch/t8395plan/`: `new/` (the split), `new2/` (with the features).

## Landing 1: the split
| File | Holds | Lines | Imports |
|---|---|---:|---|
| `realconfig.py` new | `HERE ROOT MAPS shared_path NORI_PROC LIST OUT KINDS MOSTLY PLACE_M configuration listed entry stated registry region_of metres line_key farther_path` | 70 | checkout |
| `reallabels.py` new | `HANZI_REGIONS latin CYR translit LATIN_TAGS _NUMBER PLATFORM BARE PLATFORMED unplatformed place_names pick_name ARROW line_name pick_ref fold label_of` | 140 | realconfig |
| `realstops.py` new | which stops a route has and their order: `track_ways` to `name_unnamed`, `ORDER_NEAR_M` to `oriented`, `_passes` to `chain`, `UNOPENED`, `SKIPS_STOPS` | 650 | realconfig, reallabels |
| `realside.py` replaced | `SIDE_M SIDE_STEP_M SIDE_KINDS line_side running_side side` | 65 | realconfig |
| `realextract.py` new | `load_region coords airports_near route_drop route_name finish_routes cut relations_re stated_rows extract_region cmd_extract` and their constants | 440 | the four above |
| `realauto.py` | the commands, `keep`, `drop`, build, report, ship | 550 | all |

`split.py` in the trial folder has the full list by name. The part of the top docstring about the extract moves to `realextract.py`.
`line_key` and `farther_path` sit in `realconfig.py` because `realcorridors.py` reads them too; then no pipeline file imports `realauto.py`. (Today
`python realauto.py` loads itself a second time through `realcountry.py`.)

**Start** from `new/`: copy the four new files with `tools/worker_copy.py`, then put `HERE` in `realconfig.py` back to `__file__` (the trial has a fixed path) and
write the docstrings. Edit `realauto.py` and `realside.py` in place. `realauto.py` keeps its `sys.path.insert` above the sibling imports (`python -I`).

**Readers to change** (by grep; all others only name the file in text)
- `realcountry.py:8` LIST, MOSTLY, metres -> realconfig. `realcolour.py:23`, `realtracks.py:36` shared_path -> realconfig.
- `realtracks.py:631, 645` pick_name, line_name -> reallabels.
- `realcorridors.py:57, 595, 602` farther_path, line_key -> realconfig.
- `realnet.py:310-315, 1561-1580` entry, registry, listed, region_of -> realconfig (its only use of realauto).
- `real_names.py` (14 places): fold, unplatformed, latin, pick_name, line_name, ARROW -> reallabels; PLACE_M, NORI_PROC -> realconfig.
- `tools/release/riders_check.py:36` entry -> realconfig. `tools/worker_allowlist.py:55` stays.
- `test_realauto_places.py`, `test_realauto_rates.py`: names follow their file. A `mock.patch.object` goes to the file that **uses** the name: `airports_near`,
  `stated`, `load_region`, `region_of` -> realextract; `listed` -> realconfig; `OUT` -> realextract for `cmd_extract`, else realauto; `side`, `report` -> realauto.
- Text only: `docs/architecture.md` "Real networks" (`place_names`, `read_roles`, `running_side`), `docs/code-map.md:602-603`, `docs/code-tour.md:138`.

### Deletes
- `realside.py` as it is: it turns only TWT4-6 files and refuses today's; no code calls it.
- `cmd_tracklines`, its branch and its mention in `realauto.json`: every city's extract already holds the same lists (`track_lines`, `track_refused_lines`).
- The repeated `sys.path.insert(0, HERE)` in `cut`, `cmd_build`, `cmd_ship` and the `keep` branch.

### How "the same to the byte" is shown
1. For all 63 cities at once: `movecheck.py <master's realauto.py> <tree's pipeline>` compares every definition as parsed code and checks that every name a file uses is
   there. It must print only `GONE cmd_tracklines` and `CHANGED` for `cut`, `cmd_build` and `cmd_ship`; any other line stops the landing. A few seconds.
2. As a spot check, master's code and the tree's each extract riy, lis, bru, rom, fuk and tw into two scratch folders, run `net`, and `drop` and `report` on copied Riyadh files; `cmp` finds nothing but
   the folder's name in `<id>_real.json`. About 5 minutes on one core, from noritetsu's files on disk. The trial passed: 11 extracts the same (those six, osa, ber, sai, mel, hon), 5 networks, Riyadh's drop and report.
Workers may not run scratch scripts or `realauto.py extract`, so **world data runs both before landing**.

**Tests:** the 55 in the two test files, no expected result changed (they pass on the trial). No new ones. Worker: `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_real*.py"`.
**Time:** 40 minutes, plus 10 for world data's proof.

## Landing 2: the features
**1. Lines left out by hand.** An entry in `realauto.json` gets `"leave_out": {"<OSM id>": "<why>"}`, the id of a route or its route master. `cut` drops them in its first loop
under the reason "left out by hand", beside its other reasons, so everything after never sees them and the report lists them. An id that matches no route stops the
extract, as a stated rate does. OSM ids, because the line keys in T-8073.md hold every stop, and Rome's `m-1` is a number we make up that moves when another line joins.
- riy `8857390` university shuttle. rom `2611148`, `2613237` duplicate FL6; `2611150` false reversal. lis `19672509` duplicate, reversed label. bru `7389117` S4 cut straight.
- Trial: the four networks have the same lines, stops and trains as the ones shipped with the hand drops (6, 40, 25, 36 lines).
  Two stations each in Rome and Lisbon and one in Brussels take another of their map points, at most 70 m away. Brussels' P line is listed Burst to Aalst.
- `auto_<id>_drop.json` stays for lines a build finds it can't run: those are found again each time.

**2. `build` always makes the extract first.** Today it keeps an old one, so a change to `leave_out`, `tph` or `tracks` is silently ignored. Drop the `need` test in `cmd_build`.
Costs 2 to 110 s a city (Berlin), about half an hour for all 63 on one core. Scratch runners that call `build_one` on copied extracts still work (T-8474's do).

**3. A route master that is no one line.** 12103631 "JR Nagasaki Main Line" has no ref and holds JH, JB (Hakata - Arao) and JA (Hakata - Mojiko) trains. Rule: **a route master
without a ref, whose routes carry the refs of two or more other lines in the network, is not a line; the routes of each such ref get a master of their own.** Numbers of
four or more digits are train numbers, as in `route_name`, and don't count. New `own_lines(rels, keep, master)` in `realextract.py`, called in `cut` after `fast_patterns`.
- One ref is not enough: Kobe Electric Railway writes KB on all its lines, and four Osaka masters would come apart. A master with its own ref is left alone (Melbourne, Brussels, Mumbai).
- Trial on all 63: **only Fukuoka changes.** Over whole countries it would also split Iyo Railway's trams 1, 2, 5, 6 (Japan) and Gdansk's S1 and S2, both right. Britain and Taiwan: none.
- Fukuoka goes from 37 to 36 lines, same stations. Hakata - Mojiko was there twice and is one JA (5.75 trains an hour at the peak; 8.5 as two). The two rapid patterns become JB (5.75 together; 2.88 before, when they shared with JA).

**Tests**, new: in `test_realauto_rates.py`, `test_routes_left_out_by_hand` (by route id, by master id, and an id that isn't there stops); `test_a_master_over_other_lines_is_split` (two refs of other lines: split, both
directions together; one such ref, or train numbers: not). They name `docs/architecture.md` "Real networks". **Docs:** both rules there, one sentence each.
**Before landing (world data):** extract all 63 with master's code and the tree's; only fuk, riy, rom, lis, bru may differ. About an hour on one core.
**Time:** 35 minutes, plus that hour.

## What the player will see
Nothing at either landing. After the next rebuild Fukuoka has JA and JB where it said JR Nagasaki Main Line. Games already started keep their lines. No changelog item until then.

## Risks
- **Fukuoka's ship gate** will say it loses the route "JR Nagasaki Main Line": read the list, then `--force`. Its three "JR Nagasaki Main Line ..." rows in `real_names.json` go at that rebuild, not before: the shipped save still needs them.
- **Fukuoka is tried only up to its network file.** If a new JB line has no room to turn back, the build leaves it out and says so.
- **T-8474** also edits `realnet.py#auto_city`, `realcorridors.py` and `realauto.json`, on other lines; the second to land rebases. Its `kinds` table is read through `realconfig.configuration()`.
- **T-8405's pipeline part** then goes in `realside.py` and `realauto.py#build_one`; its Production files need those names.

Edit time: none, no game code. Derived state: none. Track rules: no rows. Goals: none touched.

## Production files
Landing 1:
- trainworld/pipeline/realconfig.py (new)
- trainworld/pipeline/reallabels.py (new)
- trainworld/pipeline/realstops.py (new)
- trainworld/pipeline/realextract.py (new)
- trainworld/pipeline/realside.py
- trainworld/pipeline/realauto.py
- trainworld/pipeline/realcountry.py
- trainworld/pipeline/realcolour.py
- trainworld/pipeline/realtracks.py
- trainworld/pipeline/realcorridors.py
- trainworld/pipeline/realnet.py
- trainworld/pipeline/real_names.py
- trainworld/pipeline/test_realauto_places.py
- trainworld/tools/release/riders_check.py
- trainworld/docs/code-map.md
- trainworld/docs/code-tour.md

Both (landing 2 also edits realextract.py and realauto.py):
- trainworld/pipeline/realauto.json
- trainworld/pipeline/test_realauto_rates.py
- trainworld/docs/architecture.md

VERDICT: simplest
