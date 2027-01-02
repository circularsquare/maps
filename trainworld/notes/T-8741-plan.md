# T-8741 plan: satellite tiles for one country, made on this computer

**Call made mid-build, 01-02 01:57 (orchestrator, to satellite):** Opus reviewed the program: artifacts/trainworld/review/satellite-T-8741-final-20270102015419327843-opus.md, read it whole, all findings, the last ones too. All are to be fixed as it says; 1 to 6 first, since I run this against somebody else's public server: after them it must be impossible to leave the host, to take in more than was asked for, to fetch the same bytes twice, or to pass 480 MB in a day for one country whichever commands are run (keep the count with its date in the country folder). 4 matters most for the size: one list of needed blocks, used for the printed MB and for the read alike. 7: pairs share a side and have at least 3,000 land pixels, one function for the program and check; for two map grids, the same test on the real outlines. 9: fail when nothing was tested. Each fix gets a test that fails without it, against the local test server only. Then ruff, gates, test_satellite.py, and check. The report gives: what each test shows, check's figures, the MB plan HK now works out for small, years and cells apart, and everything that changed against the plan. Still no request to any outside server.

**Call made mid-build, 01-02 02:23 (orchestrator, to satellite):** Second Opus review: artifacts/trainworld/review/satellite-T-8741-final-20270102022020954748-opus.md, read it whole. Ten of the sixteen are mended; the rest and the new ones are to be fixed as it says. Two things are behind most of it, so settle those first. (A) 'not fetched' and 'no data' must be different things in the code: a hole is only a pixel without data inside a block that was fetched, and only the blocks that hold such pixels are fetched from another year. (B) Blocks are worked out once, on each file's own grid, after small has read its header, and stored; years prints the MB of exactly the blocks cells will read, fills included as far as they can be known, and cells refuses to read anything that is not on the stored list. Then the day's count is written before a request goes out and corrected after it, and one lock covers a whole network command. Write each test so that it fails on the code as it is now (run it before the fix and say so in the report, test by test): the redirect test with a second local server that must see no request; the year and block tests with noisy pictures that don't fit in the first 64 KB. Also give a test that runs small, years and cells for a made-up country with sea on two sides and compares the bytes the local server sent with what years printed: equal. No request to any outside server.

**Call made mid-build, 01-02 02:40 (orchestrator, to satellite):** Third Opus review: artifacts/trainworld/review/satellite-T-8741-final-20270102023724948222-opus.md, read it whole. Most is mended; what is left goes as it says, and its two plan changes are approved by me. One definition, in one function that years, cells and compose_square all call: a hole is a pixel without data, inside a fetched block, on planned land; the blocks to fill from are chosen from the hole after it is widened by 200 m; fill pixels outside fetched blocks are never used or mixed in. What years can only see at 80 m it prints as such, with a line that says cells may add up to N MB for smaller holes, and cells stops with a message before it goes past that N. One lock for the server, fixed name and place (artifacts/trainworld/satellite/), whatever the country, the --dir or the checkout; the day's count also moves there, one for all folders and countries, 480 MB a day for everything. Tests: as it says in finding 4 (19,600 m square, a south edge, the lock with a second process and no request seen while it is held), a hole 100 m from a block edge, and a coast block with empty sea (no request for another year). Each seen to fail on the code as it is. plan world: read and cut sea and land per cell; time it on one continent's zones and give the seconds. Write the changed definition into notes/T-8741-plan.md too. No request to any outside server.

**Call made mid-build, 01-02 03:10 (orchestrator, to satellite):** Opus clears small, years and cells for Hong Kong. Three small things are left, in artifacts/trainworld/review/satellite-T-8741-final-20270102030816980800-opus.md under Findings: put all three in as it says. (1) The lock test holds the lock until the second process prints its waiting line, then checks for no request; the older lock test goes. (2) The empty-sea test's land in block (2, 2), and a case for the extra-hole limit. (3) The extra bytes used are stored in the country folder before each request and reset by years. Show for (2) and (3) that the test fails without the mend. Then the 25 tests, Ruff, gates. Nothing else is changed, no outside request. At most 8 lines.

**Call made mid-build, 01-02 04:09 (orchestrator, to satfix):** The quality, --offline and what you found out about Hong Kong are right. But Opus shows that both changed checks now let real faults through (artifacts/trainworld/review/satfix-T-8741-final-20270102040720805399-opus.md), and every later country has no accepted sample at all. All four findings approved, build them as it writes: (1) check 4 compares each pair at the edge with nearby pairs in the same row or column and takes the median of the excess along the edge; its +30 step test with calm ground on one side and rough on the other must fail. (2) the main colour check builds the expected picture from the stored 80 m copies with the chosen years, the same fills and blend weights, and compares the tiles with it in every country; the Hong Kong sample stays as an extra on 49QHE. Test: one shifted square that isn't 49QHE fails. (3) the extra one asks only for 49QHE's year. (4) check fails on a cell whose stored hash isn't the expected one, and low stores a hash of all cell hashes which check compares. Set each limit from what Hong Kong measures, with room, and write in the note what shift in levels would be caught. No request to any server. At the end check HK passes on your copy, all tests pass, gates, report. Write the changed rules into notes/T-8741-plan.md where the old ones stand.

**Call made mid-build, 01-02 04:24 (orchestrator, to satfix):** You built the four as written, and Opus now shows that judging a whole country at once is the wrong unit (artifacts/trainworld/review/satfix-T-8741-final-20270102042149081588-opus.md): one bad square passes, good small countries can never pass, and Germany would need 16 GB a square. Don't patch its findings one by one: the plan has one rule that covers them, 'The two picture checks, one rule' at the end of C:/Users/anita/projects/maps/trainworld/notes/T-8741-plan.md (main checkout; take that section over into your tree's copy). Its tests first, seen to fail. No request to any server. Give for each of Hong Kong's five squares the numbers of both checks, and the memory and seconds of check HK. Then ruff, the tests, gates, report.

**Call made mid-build, 01-02 04:46 (orchestrator, to satfix):** Opus: the rule is followed and the limits are honest. Two things are left, fix both as it writes them, with the test it names seen to fail first (artifacts/trainworld/review/satfix-T-8741-final-20270102044417128724-opus.md): (1) the real planned land is always saved, in its own file when it is large, the bounding box stand-in goes, and check refuses a plan without it. (2) a cell's pictures live and die with its row: removing or remaking a cell deletes its zoom 11 to 14 tiles in the same transaction, and low clears zooms 0 to 10 before it writes. Of its notes take two: check 4 fails only when none of the expected pairs is measured, and the plan's older lines get the limits 8.0, 2.0 and 4.0. Nothing else. No request to any server. Ruff, the tests, check HK once, gates, report. Then it lands, without another review.

Written 2027-01-02. The rule, the seams and the samples are in [T-8741.md](T-8741.md). Nothing was built or downloaded for this plan. 73 file sizes were asked of source.coop (answers without a body), so the MB below are real.

**Country: Hong Kong.** One landing, about 90 minutes of worker time, then one run of about half an hour.
No goal in GOALS.md is touched and no track rule row is added or removed. Players see nothing new.

## Model

**A finished tile depends only on the plan, the year chosen for each square and the bytes kept from the server. Each of the three is written once and then only read.**

So a stopped run carries on by doing what isn't there yet, and the same code serves one country or the world.
Simpler would be one script that holds everything in memory, as the samples do. That can't carry on after a stop, and the world doesn't fit in memory.

## Why Hong Kong

| | Land, zone and 10 km ring | 10 m blocks with land | One year at 10 m | Every year, every block, plus small copies | Squares |
|---|---|---|---|---|---|
| **Hong Kong** | 1,136 km2 | 226 | 102 to 123 MB | **442 MB** | 6, in two map grids |
| Trinidad and Tobago | 5,166 | 348 | 151 to 167 | 536 | 5, one grid |
| Puerto Rico | 8,931 | 656 | 329 to 341 | 1,122 | 8, two grids |
| Cyprus | 9,261 | 547 | 260 to 384 | 1,079 | 5, one grid |

- Coast, hills to 957 m, a dense city, and a border between two of Earth Genome's map grids (114 degrees east) through the middle of it. Squares there meet at an angle, which no sample tested closely.
- It is the only one of the four that can't pass 500 MB whatever the rule picks. Expected: **about 200 to 260 MB**.
- It has hard spots seen before (grey sea, black holes by the harbour) and a picture Anita has accepted, so the result can be compared.
- **Not covered**: whether two neighbours pick different years there is unknown until the small copies are in. Different years are therefore checked on the Johannesburg, Mumbai, Sao Paulo and Chengdu samples. A country with several zones isn't covered either.
- **Puerto Rico second, before any rented machine**, same program: five zones, clouds, hills. Expected 450 to 520 MB, so two sessions under the cap. Not part of this landing.

## What is downloaded

From `https://data.source.coop/earthgenome/`, the file `TCI.tif` of squares 49QGE, 49QGF, 49QHE, 49QHF, 50QKK, 50QKL. Nothing else.

| Step | What | MB |
|---|---|---|
| 1 | The 80 m copy inside each file, 2025-26 and 2023, whole squares | about 70 |
| 2 | 10 m blocks with land, in the year chosen for the square | 102 to 123 |
| 3 | 10 m blocks of the other year where a hole or haze is filled | 0 to 60 expected |
| 4 | 2022, 80 m and then 10 m, only for 2023 squares with holes or cloud | 0 to 60 expected |

Step 1 settles the rest, so the program then prints the exact MB before it fetches a single 10 m block. `--cap` is 480 MB for a session, counted in bytes received, and it stops before the request that would pass it.

**Pace: one request at a time, a new one at most every half second, at most 2 MB a second on average.** That is about 5 minutes for Hong Kong. source.coop states no limit, asks for no sign-in, and its robots.txt allows reading; the samples ran like this without one refusal.
- 429 or 503: wait what `Retry-After` says, else 60 seconds, doubled each time. The fourth in a row ends the run.
- 401 or 403: end the run at once. No other address is tried.
- User-Agent `tile-maker/1.0`. No name, email, project or referrer in any request.

## Steps from source to tiles

Two files: `satellite_look.py` holds the rule as functions on arrays and never touches disk or web. `satellite.py` holds the commands.

1. **`plan <country>`**: zones from the newest frozen `packs/outlines.json`, a 10 km ring that is in no other zone, minus the sea in `data/water-polygons-split-4326`. Out: squares, blocks, tiles and cells. A cell is one zoom 11 tile's ground, 64 tiles at zoom 14.
2. **`small`**: step 1's copies, with each square's score, flagged blocks and colour step to every neighbour. A neighbour in another map grid is bent onto this one's first.
3. **`years`**: every square starts with its own choice. One square, or two neighbours together, change while the total cost falls (cost as in T-8741.md "Seams"). This replaces trying every combination, which only works for a dozen squares, and needs no solver. Then 2022 where needed.
4. **`cells`**: for each cell, read its blocks, bend them to zoom 14, fill, blend the shared strips, clear the sea, cut tiles as WebP quality 85 (quality 75 stays as the checks' reference bound). Zooms 13 to 11 come from the same pixels, not from packed tiles. Each cell is made with a margin, so neighbours agree at the edge.
5. **`low`**: zoom 10 and up to 0 from each cell's zoom 11 picture, which is kept without loss.
6. **`report`** and **`sheet`**.

**The sea is clear, not painted.** The drawn map, water included, already lies under the imagery (`docs/ui-map.md` "Satellite"), so the game's own water shows there in whatever colour it has. A tile that is all sea is not written. The review sheets put T-8741's sea colour behind it. Rivers stay as photographed.

Tiles go in one SQLite file. Cutting it into one file per zone waits for the format T-8740 settles for hills: one format for both.

## Reused from the samples

| From `artifacts/trainworld/scratch/standalone2/` | Becomes |
|---|---|
| `seam_num.py` `med`, `parts`, `score` | score, in `satellite_look.py` |
| `seam_build.py` `tone`, `match`, `soft`, `plan`, `fill`, `edge`, `join` | fill and blend |
| `eg_rule.py` `sign`, and its rule 4 (2022, then 2025-26) | the filling of a 2023 square |
| `seam_step.py` `strip`, `seam_pickyear.py` `choose` | steps and years |
| `country_exact.py`, `country_lib.py` | `plan` |

- Lengths are in metres, not pixels: the samples used 40 and 80 m a pixel, the tiles about 9.
- 2023 squares: a hole, hazy block or white cloud is filled from 2022 if that is clear there, else from 2025-26. The samples did either one or the other, never both, so this join is new.
- Before the worker starts, the orchestrator copies `eg40`, `egold`, `egrule-16`, `eg160` and `eg40s` (about 640 MB) to `artifacts/trainworld/satellite/samples/`, so a clean-up of scratch can't take the check away.

## Stopping and going on

- **Bytes**: each answer is added to one file per square and year, with a line saying which range it is. The reader looks there first, so no range is asked for twice. The line is written after the bytes; a half-written tail is cut at the next start.
- **Changed files**: the server's ETag is kept. If it differs later, the run stops and says so.
- **Cells**: a cell's tiles and its "done" mark go into SQLite in one transaction.
- **A changed choice**: each cell's mark holds a short hash of the program's rule version and the years it used. Another hash means it is made again, from bytes already here.
- `--tidy` deletes a square's bytes when all its cells are done. Off for Hong Kong, needed for the world.
- Everything lives in `artifacts/trainworld/satellite/HK/`. Disk: under 1 GB.

## Measuring, so the world can be worked out

`report.json` has, for each step: bytes received, requests, seconds waiting on the server, seconds of pacing, CPU seconds, and how many units it did (blocks unpacked, million pixels bent, tiles packed). Tiles and bytes are listed by zoom, split into coast and inland.
`satellite.py world` multiplies those rates by the world's own counts from the same `plan` code. It prints a low and a high figure.
- **Time** carries over from Hong Kong. Waiting time doesn't, since we set the pace: for the world it is bytes over an assumed speed, printed as assumed.
- **Size doesn't carry over**: Hong Kong is a dense coast. The world's tile size stays the random sample's (34 places, 2.9 KB at zoom 14, +-13%). Hong Kong gives what the sample couldn't: coast tiles and the share of the low zooms. A `--sample 100` run, about 40 MB more, would bring the error to about +-8%.
- **The 2.4 TB in T-8741.md is likely too high.** It counted blocks that are only sea, and a margin round each zone. Leaving those out takes Puerto Rico from 2,466 blocks to 656. `plan world` gives the right number without any download.

## "Looks like the samples", as a check

`satellite.py check` needs no internet and prints pass or fail for each:
1. **Same years**: on the 40 city samples the code picks what `egrule-16` used, 40 of 40, and for the four seam cities what T-8741.md lists.
2. **Same pictures**: on all 44, the middle colour of each 640 m block differs from the accepted picture by no more than saving that same picture as WebP 75 changes it. The accepted pictures set the limit, not a number of mine. The snow and white cloud parts of the rule came after the 40 pictures; if a city fails only because of them, name it and go on.

`satellite.py check <country>`, after the run:
3. **Nothing missing or stale**: every planned land tile exists and opens; no land pixel is clear or black where any of the three years has a picture; every planned cell's stored hash matches `_cell_hash` (which includes rule version, WebP quality and chosen years), and `low`'s stored `low_hash` matches the hash of all expected cell hashes.
4. **No line at a square's edge**: each edge 640 m block pair is compared with nearby pairs (`±4` blocks) in the same row (west/east) or column (north/south), and the median excess along the edge is at most `8.0` (measured HK max judged `+2.00`; edges with `< 8` pairs are too short to judge).
5. **Colour matches the expected picture**: for every country, build the expected picture per square from the stored 80 m copies (`small/<square>_<year>.png`) with the chosen years, fills and `blend_weights` on planned land only, and compare 640 m land-block means against the z12 tiles (`med <= 2.0, p95 <= 4.0`; measured HK `0.62–0.65 / 1.30–1.41`). For Hong Kong, an extra check (`5b`) compares z14 tiles against `Hong Kong_rule.png` on `49QHE >= 70%` blocks (excluding an 80 m strip along either coast) when `49QHE` is 2025-26.

Then one picture for eyes, `C:\Users\anita\projects\maps\artifacts\trainworld\review\satellite-hongkong.png`: Kowloon, the 114 degree border and Lantau's hills, at zoom 12 and 14. The left column is the accepted sample at zoom 12; zoom 14 has no older picture of ours to stand beside it.

## Licence and credit

- Both collections are CC BY 4.0 [read, T-8741.md]: sharing changed copies, sold too, is fine with credit and a note that they were changed.
- Credit: **"Earth Genome (CC BY 4.0), changed. Contains modified Copernicus Sentinel data 2022-2026."** With links to earthgenome.org and the licence.
- It goes in `docs/data-register.md` and in the SQLite file's own notes now. The in-game line comes with the task that shows these tiles (T-8772) and is listed for Anita there.
- Water shapes: OpenStreetMap, ODbL. They only decide which pixels are clear; the register line says so.

## On a rented machine later

Same: both files, the commands, the rule, the SQLite file, the checks, carrying on after a stop.
Different, all by option: `--workers`, `--tidy`, the pace, and `--base` for the public bucket instead of the web address.
- Above latitude 50 a cell stops at zoom 13 and reads the 20 m copy, a quarter of the bytes. In the code from the start, tested on made-up squares; Hong Kong doesn't use it.
- To copy over: the outlines file, the water shapes (1.3 GB), Python with numpy, scipy, rasterio, pyogrio, pyproj, shapely and Pillow.
- **The pace for the world is whatever Earth Genome answers.** 2.4 TB in a day is about 28 MB a second, far beyond the pace here. No world run before their answer and Anita's yes to renting.

## Readers, state, deletes

- Readers: none. All code files are new; no game or pipeline file changes. Edit time untouched. Kept in sync: nothing.

## Deletes

- The 20-odd one-off scripts in `standalone2` that this replaces (`eg_*`, `seam_*`, `rule2.py`, `rand_sheet.py`, `water_mask.py`, `country_*`), by the orchestrator once `check` passes on master. They are not in git.
- `eg80r`, `eg80r2` and their sheets with them.

## What the player will see

Nothing yet.

## Fixes from the check (they win over the text above)
1. **Inputs.** The water shapes are `trainworld/data/raw/osmdata/water-polygons-split-4326.fgb`. `plan` also reads `game/registry.json` from the newest frozen data folder (country to zone ids) and Earth Genome's list of squares, `artifacts/trainworld/satellite/v7names.json` (copied there). Both belong to the list for a rented machine.
2. **Bytes received.** They go in one SQLite file per source, a row per range (address, first byte, length, bytes), written in one transaction. No hand-made record format. `plan` and `years` are written to a temp file and renamed; the low zoom tiles are written in one transaction.
3. **A washed-out 2023** is not used at all, not for holes either, as notes/T-8741.md says; `seam_build.py` still did. The line check at square edges takes the median jump along the edge, not the largest block.
4. **Holes and fill blocks (approved 2027-01-02).** One definition (`satellite_look.hole_mask`), shared by `years`, `cells` and `compose_square`: a hole is a pixel without data, inside a fetched block, **on planned land** (empty sea or outside-country pixels are never holes). Fill blocks are chosen from the hole after it is widened by 200 m (plus soft blur reach), and fill pixels outside fetched blocks are never used or mixed in. `years` prints the exact uncached MB visible at 80 m plus an extra-hole cap (`--extra-hole-mb`, default 30 MB) for smaller 10 m-only holes, and `cells` stops before exceeding that cap.
5. **One server lock and one daily cap (approved 2027-01-02).** One fixed lock (`satellite-server`) and one daily byte ledger (`daily_bytes.json`, 480 MB/day across all countries, `--dir`s and checkouts) live in `artifacts/trainworld/satellite/`. Requested bytes are recorded before sending and corrected on clean HTTP error responses or shorter EOF ranges.

## Production files

- trainworld/tools/satellite_look.py (new)
- trainworld/tools/satellite.py (new)
- trainworld/tools/test_satellite.py (new)
- trainworld/docs/code-map.md
- trainworld/docs/data-register.md

`code-map.md`: one line under "Benches, deploy and tables". `data-register.md`: one entry under "Every country: the world plan".

## Tests and done

`test_satellite.py` needs neither internet nor the samples: made-up squares served by a small server inside the test. Its comments cite the code-map heading. It must show:
- A run stopped in the middle and started again asks for no range twice and ends with the same tiles as one that wasn't stopped.
- A 429 waits as told, a fourth ends the run, a 403 ends it at once. The cap stops before the request that would pass it.
- Two squares of different brightness in two map grids join without a jump, and the tiles of two neighbouring cells agree along their edge.
- The one-or-two-at-a-time choice finds the same years as trying all combinations on small groups.
- Sea is clear, an all-sea tile isn't written, and a hole is filled from 2022 before 2025-26.
- Above latitude 50 no zoom 14 tile is made.

Worker's done: `venv/Scripts/python.exe trainworld/tools/test_satellite.py`, `venv/Scripts/python.exe trainworld/tools/satellite.py check`, and ruff on the three files. One core, no game run, no benchmark. No command on master to compare with: all new.
**The worker fetches nothing.** The orchestrator runs Hong Kong after landing, one core claimed, then `check HK` and the sheet.
Stop rule: if `check` 1 or 2 fails and two fixes don't mend it, stop and report the cities and the numbers. Don't loosen it.

## Estimate and builder

- About 90 minutes: 30 for the rule, 40 for the commands, 20 for tests [my guess, no similar task in landings.jsonl]. If it runs over, the cut is after `check` passes: the rule lands first, the commands second.
- Run: 5 to 10 minutes of fetching, 10 to 20 of work on one core [guess from the sample timings].
- **Gemini Neon.** The rule is settled, the code to copy works, and `check` says plainly whether the copy is right. Astra could do it too. The worker tool allows both commands for Gemini and Claude [checked].

Nothing to ask Anita before building. Hong Kong is within her yes to Earth Genome samples.

VERDICT: simplest

## The two picture checks, one rule (orchestrator, 01-02 04:30, after two reviews of the changed checks; wins over what stands above on checks 4 and 5)
**The unit judged is a square, never the country.** For each square: the expected picture over that square's ground alone (its own 80 m copy, its neighbours only where the blend needs them), on planned land only (the mask `cells` itself uses, for the holes and for the comparison), and the limits are applied there. That also keeps the memory to one square and its neighbours.
- **What should be there is counted from the plan** (planned land and sea shapes), not from the tiles. Blocks or edge pairs expected and none measured: fail. None expected (a country on one square has no inner edge, an atoll no full block): "nothing to judge here", printed, no fail.
- **An edge needs enough pairs** to have a median: a least number, chosen so that one snow line or shore can't decide it. Shorter edges are printed as too short to judge and left to the colour check.
- **Limits come from Hong Kong's squares measured this way.** 49QHF alone is 2.74 and 12.48 today: explain it first (planned ground only, holes filled on planned land only), with a picture if a real difference is left. No limit is raised over an unexplained number.
- Old rows of cells no longer in the plan are removed by `cells`.
Tests: a country on one square and a small atoll pass; one pair across a snow line doesn't fail, a full edge with a +30 step does; thirty squares with one small one at +20 fails; ground beyond the border that only one square covers isn't compared; all zoom 12 tiles deleted fails. 49QHE's year test must fail with the old rule.
