# T-6292 plan: the commute fit board

Her 12-12: one number (or a few) per country, model and real, on scatter plots against country traits, so obviously
bad fits don't ship, and clear enough that she can follow it. Her answers of 12-12 (a-2026-12-12-30, -31): "yes, these
three numbers are good, with over 100km added when we can"; "only held if one of the numbers lands more than 40% off"
(the option she picked was "newly misses"). Revised 12-12 after the plan check (notes/T-6292-check.md, PASS WITH FIXES).
2026-12-13: landing 3 (the hold) redesigned after two failed reviews of its build: a job's hold now comes from the
countries it changed under the packs lock, measured by the job itself, and exit 4 goes.

Mockup: `artifacts/trainworld/scratch/t6292/board/index.html` (served now as `twfit`), data from
`artifacts/trainworld/scratch/t6292/measure.py`; screenshot `artifacts/trainworld/scratch/t6292/twfit-now-gdp.png`.

## The simplest model

**Invariant: every figure on the board is computed by one script from stored inputs (survey rows, raw census pairs, the
live packs) into one file, and each input is stored once with nothing derived baked in.** The census side stores raw
pairs and whether the census counts people at home that day at their workplace (`counts_home_workers`); the reader
takes the work pack's share off. A country's hold is not stored either: it is worked out from two stored measures.

Why not simpler: copying figures from notes by hand is what the board replaces; a target with the share baked in
goes stale whenever work_from_home.json changes (it already left England's nine metros 27% low on the census side);
a stored hold flag would need clearing in step with the numbers.

## The numbers

| number | real figure | comparable how |
|---|---|---|
| **Trips a person makes a day** (all distances, average day) | the survey rows that tile every distance | NL, England, Germany, France all ages, all modes; Japan ages 5+ scaled to all; Italy leaves out walks under 5 minutes and ages outside 14-80 (game 1.27x) |
| **Share of trips over 10 km** | the same rows from 10 km up | 10 km straight (13 km route) is a class edge in every survey; France 10-100 and Italy 10+ are wide classes |
| **Commuters to another zone, per 100 people** | the census's raw pairs between the area's packs, less the work pack's share where the census counts home workers | Germany a lower bound (ten largest flows per town); England and Italy 2011, year shown beside the number; NL counts jobs |
| Trips over 100 km (later) | the 100 km rows | added as a fourth entry in fit_board's number list once trips abroad are counted apart (notes/T-5548.md section J); not in these landings |

**Off** means the game's figure more than 40% from the real one (game/real under 0.6 or over 1.4); for Germany's lower
bound only under 0.6 counts. Left out on purpose: mean or median trip length (open top class, France's and Italy's
0-10 km band), a per-band worst miss (depends on how many bands a survey has).

## Census targets: raw pairs and a flag (check finding 1)

`pipeline/census_targets/<cc>.json`, one per census: source, year, `counts_home_workers`, `area` (the unit prefixes
it covers), the packs it was mapped on, and `pairs` {"home>work": raw census count}. Written by
`pipeline/census_targets/write.py <cc>` (m0_targets.py moved, Japan's writer from border-plan/t5548_stage_a.py
`jp_target` folded in); read by `census_targets.between(cc, packs)` only.

| census | flag | why (its source) |
|---|---|---|
| Japan 2020 table 4 | true | teleworkers count at their usual workplace; people whose workplace is their home are a "home" row the writer already drops |
| France MOBPRO 2022 | true | commune of the usual workplace; teleworkers count there |
| Germany Pendleratlas 2024 | true | registers by place of work (the employer's site) |
| Netherlands CBS 85481NED 2024 | true | employee jobs at the workplace |
| Italy 2011 matrix | false | counts only people who travel to work daily |
| England and Wales 2011 WU01EW | false | "mainly at or from home" is its own workplace code, never a pair (england.py `wu01ew`) |

**The share the reader takes off** (`census_targets.away_share(id)`, one function): the work pack's share as its
commuters were solved, so the board compares like with like before and after T-6307's step: the pack header's
`commute.region_share`, which T-6307's step sets to `work_from_home.share(cfg)`; for a config with `at_home` (Japan) its
`telework` (0.15 Tokyo, 0.098 Osaka, 0.078 Nagoya, 0.067 the rest), since its census already leaves out people who work
where they live. Config by id: `build_city.CITIES`, as work_from_home.scale_pack reads it.

**GB's baked-in factor is undone by writing GB again from its download**, raw: nothing is divided back out. Check:
each country's raw between-pack total over the old file's own packs equals the old file's `between_packs_raw` (GB
3,115,672, which the old file stored as 2,743,287 after its 0.27 metros; JP 835,185; FR 2,113,181; DE 3,431,993;
IT 1,138,512; NL 1,928,300).

**No scratch paths**: downloads move from `scratch/t5548-m0/dl/` to `data/raw/census/<cc>/` (GB's WU01EW zip and
Japan's flows are already in data/raw/tier0); the members come from the registry's `country`, not units_check.json;
the paths are module constants under the tree root, and the maps root comes from the tree as in survey_targets.py.
The reader refuses a target whose pack set differs from the country's registered packs ("write.py <cc> again").

## The survey side (check finding 5)

- **Japan's row**: `jp-pt-10-up`, band [10, None], within, straight 10+ km = route 13+ km, MLIT 2015 by the jp-pt
  rows' method (0.4 of the 10-15 km class, 15-20, 20+; unknown spread by share; 246 weekdays, 119 other days; x0.961 for
  ages 5+), its value and steps written once in the row.
- **Tiling**: `survey_targets.tiling(rows)`: from 0, at each edge the `within` row starting there, else a floor; it must
  reach the open top with no gap or overlap, or it refuses. JP: 0-2, 2-5, 5-10, 10-up (jp-pt-10-20, jp-ir-100-300 and
  jp-ir-300-up drop out); FR: 0-10, 10-100, 100-up; GB the seven NTS rows; IT 0-10, 10-up. The prototype's 300+ filter
  goes.
- **test_survey_targets.py**: the Compare test's fixed counts move with the new row (24 lines to 28, jp-ir-100-300 from
  line 16 to 20, jp-ir-300-up from 20 to 24) and it checks the jp-pt-10-up line.
- **England's packs**: there is no region field (the registry has country GB, realm uk-ie). The NTS source card gets
  `area` ITL3 prefixes TLC-TLK; the board's England packs are the GB packs whose units all start with one. Units by
  `census_targets.pack_units(id, iso)`: the plan row's `units`, else the pack's `data/raw/tier0/<id>_itl3.geojson`
  (as m0_targets.gb). WU01EW's `area` is TLC-TLL (England and Wales); commuters are counted between England packs only.

## When it is measured, and the hold (check findings 2, 3)

**Where**: at the start of `freeze.freeze()` (pipeline/freeze.py), the one place every publishable state passes. The
world run reaches it through `Run.freeze` after its market step on all four paths (`run_rows` after `join`,
`join_only`, `market_only`, `reseam_only`), and skips it when the market step failed; the queue's own packs jobs reach
it through rebuildq `finish_data`. So the board is measured once, after the market and before the freeze, on the live
packs (solve has already swapped them in). Not after the freeze, and not on a stage (there is none after the market).

**What**: `fit_board.measure_stale()`: each country on the board whose packs changed since its record (their files'
size and modified time, the shape the freeze manifest already keeps, or a pack added or gone) is measured again:
trip_bands on its packs (built as simbin builds a sim bin; the run's frozen sim when under a run), the census pairs, its
market rows. About 1-3 min a country; a Europe re-solve adds about 15 min to its 12-15 h; an unchanged country nothing.

**The hold, worked out, never stored**: each record keeps `live` (this measure) and `accepted` (the last measure that
passed or that she said yes to). A country is held while a number is off in `live` and was not off in `accepted`. A
measure with nothing newly off makes `accepted` = `live`. A number already off stays as it is and holds nothing (Italy's
commuters at 1.66x, then about 1.9x). A country's first record is made by hand when it joins the board, never held. A
measure that fails holds its country with the error as the reason (a gate that passes on an error is worse).

**What a hold does**:
- The freeze still happens (so 8800, commits and later runs keep moving, as carried zones do). Its manifest records
  `fit_held` {country: the numbers off}, and `freeze.publishable` refuses it, naming them: "Italy held by the fit board
  (http://localhost:8800/twfit/): commuters to another zone 1.9x". A later freeze while she hasn't answered is refused
  the same way, because the hold is still worked out from fit.json.
- The run: `freeze` returns `fit_held`; `Run.freeze` puts it in the report; `Run.end` exits **4** (held by the fit board)
  when nothing worse happened (2 fault, 3 or 1 not done take precedence). The report line names the yes command.
- The queue: rebuildq maps exit 4, and a `finish_data` freeze result with `fit_held`, to a new finished status
  **`fit held`** (in FINISHED; no STOP; the backup kept, since only a clean end prunes it; no `again` needed). `job_status`
  reads fit.json: once no country it held is held any more, the job counts as done, so its `after` jobs start. Nothing
  else to keep in step: fit.json is the one owner.
- Her yes: `venv\Scripts\python.exe trainworld/pipeline/fit_board.py yes <cc>` sets `accepted` = `live` and freezes
  (or the next run's freeze does it, when a run is live). Her no: the orchestrator undoes from the job's backup (a
  `--rebuild` prints its undo); the next measure finds nothing newly off and the hold is gone.

**Candidate states** ("Next" on the board): `fit_board.py measure <cc> --root <stage or scratch root> --label "..."`
writes a candidate record, shown and never judged.

## Storage

`trainworld/tools/fitboard/fit.json` (checked in, added to run_commit's tracked outputs so a run's measure is
committed with its game json) and `index.html` (the mockup page, reading fit.json; the 40% bar read from fit.json's
`bar`, written by fit_board.py, its one copy). `serve.py add twfit` points at this folder. One record per country and
state: {country, state live|candidate, label, measured, packs {id: [size, mtime]}, live, accepted, traits}; each
number {real, model, source, year, lower_bound}. Traits: GDP per person (World Bank, data/raw/t562/), people in dense
areas (share of residents in 2 km zones of 1,500+ a km², from the packs), cars per 1,000 (Eurostat 2019, Europe only).

## Landings (each one task, finding 6)

Estimates from similar builds, launch to landing (launches.jsonl, landings.jsonl): T-5976 survey reader 45 min, T-5975
trip_bands scopes 62, T-5736 world_run exit codes 27, T-5705 freeze stages 18-25, T-5883 world_run gating 68.

1. **Census targets stored raw** (new task, line borders, after T-6307 lands; Opus: source flags and joins, ~70 min).
   - `pipeline/census_targets/write.py#jp#fr#nl#it#de#gb#write` (moved and raw), `pipeline/census_targets/__init__.py#between#away_share#pack_units#load`,
     `pipeline/census_targets/{jp,fr,nl,it,de,gb}.json`, `pipeline/test_census_targets.py` (flag on takes the work pack's
     share off, off takes nothing; Japan's at_home pack takes telework only; a stale pack set is refused; the six raw
     totals equal the old files' `between_packs_raw` above), docs/data-register.md (the six census cells),
     docs/code-map.md (pipeline list).
   - Done: `venv\Scripts\python.exe -m unittest pipeline.test_census_targets` (from trainworld), then
     `node trainworld/checks/gates.mjs --change tooling`.
2. **The board** (T-6292 itself, after landing 1; Sonnet, the mockup is the pattern, ~90 min).
   - `pipeline/fit_board.py#measure#measure_stale#records#off#held#yes#main`, `pipeline/survey_targets.py#tiling`,
     `pipeline/survey_targets.json` (jp-pt-10-up; NTS card `area`), `pipeline/test_survey_targets.py` (Compare counts;
     tiling of the four shapes above and a gap refused), `pipeline/test_fit_board.py` (off at 0.6/1.4; lower bound below
     only; held when newly off; not held when already off; a clean measure moves accepted), `tools/fitboard/index.html`,
     `tools/fitboard/fit.json` (six countries, live from shipped packs; Next from T-6263's roots as candidates),
     `served.json` via `serve.py add twfit`, docs/world-run.md (what the board is, the yes command), docs/code-map.md.
   - Done: unittest on test_fit_board, test_survey_targets, test_census_targets; one screenshot of 8800/twfit/; gates
     `--change tooling`.
3. **The hold** (T-6326, after landing 2; Opus: run and queue states). Redesigned 12-13 after two Opus reviews of the
   first build failed (artifacts/trainworld/review/t6326-review.md, t6326-rereview.md); the rework is in tree t6326,
   about 70 min. Where this differs from "When it is measured, and the hold" above, this landing wins.

   **The simplest model**: a job's hold is worked out from its own countries and the board, never from which freeze
   happened to notice a change. Its own countries are the board countries whose packs changed while it held the packs
   lock. At the end of that stretch it measures exactly those, whether or not its freeze then happens, and it is held
   for those of them the board holds. Freezes only refresh the board and judge publishing; they attribute nothing.

   **Invariant**: job J is held for country X exactly when X's registered packs changed (size or modified time of a
   pack's .json, .bin or .market.json, or a pack added or gone) inside J's packs-lock window and X is held on the board
   after J measured it; J stays held until X is not held. No freeze, skipped, refused or forced, changes either set.
   Adds: one window helper and one `settle` command. Removes: exit 4 and all that carries it (chain.py, light_pass,
   Run.end, stalled.py), the "refreshed in this freeze" attribution (`fit_held_here`), the queue reading freeze
   manifests for holds, `yes` calling into the queue, and `reference_error`.

   **The window** is where the job holds the packs lock with no gate under way, so nothing else writes packs:
   - world_run: the four `with self.held("packs", ...): self.wait_gates()` blocks (run_rows' join, join_only,
     market_only, reseam_only) become `with self.packs_window(what):`, which takes the lock, waits for gates, then
     writes `<logs>/fit-before.json` (`fit_board.write_stamps`).
   - light_pass: its whole `held("packs")` block, before-stamps at its start.
   - rebuildq, a job under the queue's packs lock (`owned`): from just after the lock is taken to the end of
     finish_data, before-stamps beside its log (`<log stem>.fit-before.json`).

   **When its countries are measured: at the window's end, by the job itself** (not "the next freeze", not "the queue
   at job end"). It is the one moment the job's packs are exactly what it left and nothing else can write them, so the
   measure is its own even while another run is live. The next freeze can be hours away behind a long run, or never
   come (a --no-join run never freezes; a queue whose only other jobs are the held job's `after`s would wait for
   ever), and the queue alone never sees hand runs. So there is no pending state.
   - `fit_board.settle(root, before)`: own = live board countries whose `country_stamps` (stamps of
     `census.registered(cc)`) differ from `before`; `measure_stale(root, only=own)`; returns own and
     `sorted(own & held(root))`. CLI `fit_board.py settle --before FILE` (registry lock around the save) prints
     `RESULT {"fit_measured": [...], "fit_held_job": [...]}`.
   - world_run: `Run.freeze` runs settle as a step (`self.step("fit_board", ["settle", "--before", ...], self.logs /
     "fit.log", threads=1)`, so trip_bands builds from the run's frozen sim) before its freeze decision. Settle is
     skipped only when the market step failed (the reason that skips the freeze); another live run does not skip it.
     Its held countries join `report["fit_held"]` and print once on stdout as `run_report.fit_line(...)`. A failed
     settle step is a problem (exit 1).
   - light_pass: after its last step, still inside the lock, a `fit` step runs settle; light_pass prints its fit line.
   - rebuildq.finish_data (owned jobs): settle as a subprocess with the job's env, stdout to the job log, then the
     freeze as now.
   - Settle runs before the freeze, so the freeze's measure_stale finds those countries fresh and measures only packs
     changed outside any window (a --no-join run's gated packs, hand edits): that keeps the publishable verdict true.

   **Exit codes**: no exit 4. A held run shipped what it was asked, so it exits 0 (T-5736); the report line
   `fit held: IT (after approval run python trainworld/pipeline/fit_board.py yes <cc>)` and the RESULT line carry the
   hold. chain.py again stops at the first nonzero step; light_pass never exits 4 and docs/world-run.md stops saying so.

   **The queue**: a job that wrote packs and exited 0 is `fit held` when its log has fit lines (the union of
   `fit_held_job` over every RESULT line: a run, each chain step, a light pass, or the queue's own settle), else done.
   Order: faulted, failed, not frozen, fit held, done. The state keeps `fit_held` (those countries); `recorded_status`
   works out `fit_held` ∩ `fit_board.held()` at read time, done once empty; `sweep_dead` latches the release (status
   done, backup pruned as on a clean end). Nothing reads exit codes or freeze manifests for holds.

   **Publishable**: unchanged from the build. A freeze's manifest `fit_held` is every held board country, and any one
   makes it unpublishable. `fit_held_here` goes. **Forced while a run is live** (`forced_live`): `_freeze` skips
   measure_stale and records `fit_held` from the board as it stands, never refreshing or accepting (such a freeze is
   unpublishable anyway).

   **Zero reference**: a real figure of 0 or none makes that one number unavailable (`off()` False). An error still
   holds, and so does "no survey" on a first switch. **First records** (orchestrator 12-13): a first record already on
   no cut is judged on its bars (`accepted_chosen` False), replacing "never held" above.

   **Her yes**: `fit_board.py yes <cc>` accepts under the registry lock and freezes only when no run is live and the
   packs lock is free, else says the next freeze takes it up; it never waits and never touches the queue (the next
   sweep releases jobs). **fit.json `held`**: kept, a copy for the page only, rewritten from reasons() by every save
   and read by no code, so the rule has one copy.

   **Known edge**: a market step that rewrites a held country's .market.json (heal_market) makes that country the
   job's, so the job waits on the same yes.

   **Tree t6326, by `path#function`** (stays = keep as built):
   - `pipeline/fit_board.py`: stays off, accept, update (less its reference_error branch), yes, geography, numbers,
     measure, traits, trip_bands, describe (less its zero branch), main's measure under the registry lock. Changes
     reasons (no reference_error return), save (only sets `held`), measure_stale(root, only=None) (no `refreshed`, no
     `fit_held_here`, no reference dirtying; returns every held country's reasons in words, as `held_words(rows)`),
     main's yes (no rebuildq, no waiting). New write_stamps, country_stamps, settle, held_words, CLI `settle`. Goes
     reference_error.
   - `pipeline/freeze.py`: stays publishable and the import. Changes _freeze (forced_live skips measure_stale and
     records `held_words(records(root))`; manifest `fit_held` only; RESULT back to `carried` alone).
   - `pipeline/world_run.py`: new Run.packs_window. Changes Run.freeze (settle step, `fit_held` union, fit line; no
     `fit_held_here`). Run.end back to master except the undo line printed when held. Module docstring drops "4 a fit
     hold alone". Restores the docstrings of shared, run_commit, simbin_mod, Run.end and Run.freeze the build deleted.
     Stays: step's use of run_report.step_result.
   - `pipeline/run_report.py`: stays results, step_result, fit_message, text's fit line. Changes fit_result to
     fit_line (key `fit_held_job`), fit_countries reads that key. Goes exit_if_held, end_body's code 4 branch.
   - `pipeline/light_pass.py`: go (before-stamps, `fit` step, fit line); freeze back to master; `self.fit_held` goes.
   - `pipeline/run_commit.py`, `tools/ops/nightly_backup.py`, `tools/fitboard/fit.json`, `tools/fitboard/index.html`:
     stay.
   - `tools/chain.py`: main and its docstring back to master; command stays (rebuildq.job_rows uses it).
   - `tools/rebuildq.py`: stays FINISHED/ENDED, end_record, ended_from_logs, recorded_status, job_status,
     release_fits, sweep_dead, has_backup, prune_backup, folded jobs, job_rows, the env copy. Changes exec_job (no rc 4
     path; owned jobs write before-stamps after the lock; `fit_held` read from the log when rc is 0 and the job writes
     packs), finish_data (owned: settle first; returns the freeze error only), the module docstring.
   - `tools/stalled.py`: tries' fit-held rc override goes; job_reason stays.
   - `docs/world-run.md`: the hold paragraphs and the exit-code line say this.
   - `app/src/game/market-rows.json`, `registry.json`: the main tree's live copies, which every tree gets; not this
     task's. Leave them alone (no revert: agent-tree.mjs treats them as copies and never lands them).

   **Tests** (temporary roots; no game, no real measure):
   - `pipeline/test_fit_board.py`: settle holds only its window's countries: CH and LU held (no survey); a Tunisia
     window that changed no board pack gives []; run A's window changing IT's packs measures IT (measure patched,
     newly off) and gives [IT]; run B's window, its before-stamps taken after A's change, gives [] while IT stays held.
     A zero census figure: never off; a row error still holds; an unsurveyed first switch still holds "no survey";
     save keeps the error. The yes test: no freeze while a run is live or the packs lock is held, no rebuildq import.
     The first-switch, first-record, unsurveyed, candidate, unchanged-packs and failed-refresh tests stay.
   - `pipeline/test_freeze_carry.py`: a held freeze keeps its verdict (no `fit_held_here`); a forced_live freeze
     calls no measure_stale and records the board's holds.
   - `pipeline/test_run_done.py`: Run.freeze with another batch lock live: settle runs, the freeze step does not,
     `fit_held` is [IT], end exits 0 and prints the fit line once; settle giving [] leaves no `fit_held` (Tunisia); a
     failed market step runs neither. light_pass prints its fit step's countries. The exit 4 tests go.
   - `tools/test_rebuildq.py`: a Tunisia job (exit 0, no fit lines) is done while the board holds CH and LU, its
     `after` ready; a chain job whose log has fit lines for IT and CH is `fit held` [CH, IT], survives log recovery and
     is done once the board clears; finish_data runs settle before the freeze for an owned job and none for an
     own-lock one; the shared-backup test stays; a yes is released by the next sweep without yes calling the queue.
     The exit 4 and chain tests go.
   - Done: those four test files, then `node trainworld/checks/gates.mjs --change tooling`.

Total about 235 min; landing 3 must be in before Europe's re-solve ships for that ship to be judged by it.

## Deletes

The prototype's hand lists (NOT_ENGLAND, the per-country file table, the 300+ filter, survey_jp), the scratch targets'
`telework_by_work_pack`, `between_packs_less_telework` and `top_pairs_less_telework`, the mockup's 20% band (0.8/1.2 in
index.html, becomes fit.json's `bar` 0.4), and the old plan's second measure after the freeze. Scratch copies
(t5548-m0/targets, dl/, border-plan/jp_target.json) go once landing 1 is in.

## Edit time and derived state

Offline pipeline and tooling only; nothing in app/ or sim/ changes, no edit or preview path. Derived state: fit.json is
derived from the packs and targets, its staleness told by the packs' sizes and times and the reader's pack-set check;
the hold is worked out from `live` and `accepted`, never stored.

## What the player will see

Nothing in the game: no control, panel or text. The board is an internal page for Anita at
http://localhost:8800/twfit/, and a rebuild that newly misses her 40% bar waits for her yes before it can be published.

## Page text (mockup, for her review)

Title "Commute fit board"; line "Each country's survey or census figure beside the game's, one number per plot";
switches "Game: Now, Next rebuild" and "Across: Income, Dense areas, Cars"; key "survey or census", "game", "within
40%", "more than 40% off"; plots "Trips a person makes a day", "Trips over 10 km" (share of all trips), "Commuters to
another zone" (a day per 100 people, between zones of the same country); axis labels "GDP per person (PPP, thousand
$)", "people in dense areas (1,500+ a km²)", "cars per 1,000 people"; table "game / real", "Game, next rebuild",
"pending", "game pending", "or more" (Germany's lower bound); new: "held, waiting for a yes" beside a held country;
seven source notes under the table.

## The check's findings, settled

1 raw pairs and the flag: above, GB rewritten from its download. 2 one measure at the start of freeze, exit 4 and
`fit held` in the queue. 3 her 40% newly-off rule replaces "40% or 0.1 further". 4 her three numbers, the fourth later.
5 jp-pt-10-up and its test counts, the tiling reader, England by ITL3 prefixes, no scratch paths, done commands.
6 three landings, each under 150 min. 7 kept.

VERDICT: simplest
