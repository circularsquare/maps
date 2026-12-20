# T-7282 plan: the plan state's gap land split by today's rule (Cardston County's strip)

Planner t7282plan, 12-20, read-only, written against master 610aaec5b. Measurements and scripts:
`artifacts/trainworld/scratch/t7282plan/` (cardston_parts.txt, cardston_extra.txt, world_resplit*.txt/json,
summary.txt). Nothing in the pipeline, data or packs was written. Neon's check (notes/T-7282-check.md, simplest,
pass with fixes) is folded in: the stamp in build()'s dict, `units_near` rebuilt, the lock kept, a scratch `--out`.

## What the fault is
- geoBoundaries' Cardston County is clean: the file's unit is 3,491 km2, -113.83 to -112.41 (cardston_parts.txt).
- The strip comes from **state.pkl's gap fill**. The state was written 12-08, when `fill_gaps` gave each whole piece of
  land no unit covers to the unit with the longest border. Canada's 1,787 km2 sliver between geoBoundaries' and Natural
  Earth's 49th parallel (-122.77 to -95.16, 6,187 GHSL people) went whole to Cardston. Its stored people (12,136) count
  them too.
- T-6853 (12-17) changed `fill_gaps` to the nearest split and bumped `GB_CACHE`. Countries read fresh got the new rule.
  The 48 `plan_units` countries build on the stored state (`units_of_state`) and kept the old fill (DECISIONS.md:634).
  The 47 countries with no zone rule are planned on the state too (plan_zones.py:1619), though their builds read fresh.
- Same fault elsewhere in Canada: Lake Ontario whole to Prince Edward County (7,213 km2, 69,795 shore people), Lake
  Huron to The Archipelago, Lake Erie to Norfolk County, Lake Superior to Thunder Bay Unorganized. Abroad: Lake Titicaca to
  Copacabana (BO), Issyk Kul (KG), Sevan (AM), Izabal (GT), Kivu (RW, 286,900 people).
- Not a spike (T-4722's boundary_spikes.py works on pack outlines, after the build) and not a stray part: the strip is
  glued to Cardston's main polygon, so a rule on polygon parts never sees it.

## Simplest model and invariant
- **Invariant: every geoBoundaries unit in the plan state is its file's outline plus the uncovered land nearest it
  (`fill_gaps`, T-6853), as a fresh state would hold it. The state records the `GB_CACHE` it was filled under, and
  `load_state` refuses a state filled under another, naming the command that fixes it.**
- The fix is stored once: `world_plan.py refill` runs today's `fill_gaps` again on the stored units, cut back to their
  drawn outlines, and writes the state. No new rule, no new constant; `fill_gaps` itself is unchanged.
- Why nothing simpler works:
  - **One-unit fix** (cut Cardston's strip by hand): leaves the lakes and about 9,000 other stale pieces. The strip
    would be in no unit (6,187 people unzoned) or need a hand owner.
  - **Clip each unit to its first-level parent**: the strip keeps Alberta's 4 degrees of border, and the lakes lie
    inside their provinces. It also needs the ADM1 files at every read.
  - **Drop `plan_units` for Canada** (Lebanon's way, T-6853): one country at a time. `gb_source`'s fresh path has no
    `corridor_units`, so Canada's corridor rows (`~r` ids) would stop building. 47 other countries keep the fault.
  - **`world_plan.py --fresh`**: rebuilds every country's state under every rule since 12-08 (hours), with T-5776's
    refusal risk, far past this fault.
  - **Re-split at read time**, as `de_facto` and `absorb` already are: needs each file read and split at every build
    read (155 s for Canada here), repairing the same derived data again and again.
- The stamp check exists because the state lagging a rule change has happened before: T-897 (de facto lines), T-2965
  (ABSORB), T-2695/T-3660 (lost units), now T-6853. Each was patched at read time. With the stamp, the next `GB_CACHE`
  bump refuses until `refill` runs.

## Places that change
- **pipeline/plan_sources.py**
  - `refill_state(st, jobs)` (new, beside `fill_gaps`): for each country whose `st["sources"]` kind is geoBoundaries:
    - read the files at the state's levels with `gb_file_units`. A unit the file gives another side (`gb_read`'s
      `given`), or with no drawn unit (Hengqin's hand unit), is left as stored and out of the fill, as `country_units`
      does (:1027-1028).
    - cut each stored unit to its drawn outline, which keeps the state's own de facto and finer-file cuts.
    - run `fill_gaps` on those, plus the file's units the state lacks (`state_lost`'s), so their land is not gap land.
      Write back only the state's units.
    - for each unit whose shape changed: `pop`, and `px` when it was set, from `Pop.inside`. Clear and recompute
      `share`/`pshare` with `world_plan.shares` (st["ms"], st["packs"] values), then rebuild every `m["units_near"]`
      on st["ms"] from the shares, as `build()` does (world_plan.py:533-538); `assign()` reads it (:411).
    - set `st["gb_cache"] = GB_CACHE`. Log per country: units moved 5 km2 or more, people moved, seconds.
    - countries are independent: a `Pool(jobs)` by country, as world_resplit.py does.
  - `STATE = WORK / "state.pkl"`, read at call time by `load_state` and world_plan's `main` (:971), so a driver can
    point a process at a scratch state in-process, as run_replan.py already patches plan_zones in-process.
  - `load_state(check=True)`: refuse when `st.get("gb_cache") != GB_CACHE`: "plan state filled under <x>, code is
    <GB_CACHE>: run world_plan.py refill". `refill` passes check=False.
  - `state_units` docstring: drop the T-1239 Great Lakes and 90-minute clause, which is now false.
- **pipeline/world_plan.py**
  - `main`: a `refill [--jobs N] [--out PATH]` subcommand. It reads STATE and writes PATH (default STATE) with
    `shared_lock.write_atomic` as :981; when PATH is STATE it backs up first to `data/work/pre-T7282/state.pkl`.
    It keeps the outer "plan" lock (:1012-1015), whatever PATH is: world runs and builds read state.pkl, so a refill
    must never run beside them (orchestrator's call, against Neon's suggestion to exempt it).
  - `build()`: `"gb_cache": GB_CACHE` goes in its return dict (:539), not onto `st` in `main`, since
    test_atomic_writes.py (:365-382) checks main(["--fresh"])'s pickle for exact equality with build()'s.
- **pipeline/plan_zones.py** `plan_zones` :1617-1618: drop the T-1191 Great Lakes clause (the state holds them too).
- **pipeline/country_rules.py** `ZONE_RULES` LBN comment (:91-92): drop "the plan state's units predate fill_gaps'
  nearest split" (no longer true). Lebanon stays fresh-read: its rows were built that way.
- **docs/world-run.md** :669 "Units": one sentence: the plan state is filled by the same rule, stamped with
  `GB_CACHE`, and `world_plan.py refill` brings it up to date after a bump.
- **DECISIONS.md** :634: rewrite the tail "plan_units countries keep their stored units" to say the state was
  refilled 12-2x (T-7282), and shipped rows in those countries change along lakes, coasts and borders at their next build.
- **notes/T-6995.md** "Blockers": the Cardston and ring bullets resolved, with the dry replan's result.

## Readers of the plan state's unit shapes (grep)
| Reader | What it uses | Owner, change? |
|---|---|---|
| plan_sources.py:784 `units_of_state`, :776 `state_units` | shapes on the de facto lines for builds | world plan; none |
| osm_units.py:118 `gb_source`, :150 `plan_units`, :166 `row_extents`, :387 `build`, :696, :718 | build outlines, extents | builds; none |
| intercity.py:337, checks/country_preflight.py:166 | `row_extents` | preflight, intercity; none |
| plan_zones.py:1597, :1614-1646 | replan shapes, `de_facto`, `state_lost`, ABSORB | zones; comment only |
| plan_sources.py:525 `taken_units` | DE_FACTO_TAKE units as drawn | untouched: given units are skipped |
| plan_sources.py:743 `state_lost` | lost-unit test against stored shapes | none; lost units join the fill as land, not gap |
| plan_sources.py:799 `unresolved` | ids only | none |
| world_plan.py:544 `plan`, :699 | `pop`, `share`, `pshare` for metro planning | recomputed by refill |
| tools/zonediff/build.py:79, :88, :322 | shapes, people | zonediff; none |
| checks/split_zones.py:113-114, checks/zone_new_origins.py:30-32 | unpickle directly, shapes | checks; none (no stamp check, read-only) |
| notes/T-3688/kit/plan_edit.py:48-60, :138, :246 | own unpickle: shapes for bbox and extracts, `pop` for row people | T-4686 kit; none: refilled shapes and pop |
| artifacts/.../t6995prep: run_replan.py, editsdry.py, check_rows.py, closure.py | the Canada job's dry run | T-6995: re-dry after refill |

## Deletes
- plan_sources.py `state_units` docstring: the T-1239 clause (Great Lakes, 90 minutes a row).
- plan_zones.py:1617-1618: the T-1191 Great Lakes clause.
- country_rules.py LBN comment: the "predate fill_gaps' nearest split" reason.
- DECISIONS.md:634: "plan_units countries keep their stored units".
- No script, switch or probe is added to delete later: `refill` is the supported way to bring the state up to date.

## What the player will see
Nothing now: no UI, no text, no changelog item. Packs change only at their next build or replan:
- **Canada (t6995-ca):** Lethbridge's lth comes out Alberta-sized: no strip along BC, Saskatchewan and Manitoba, so no
  US or prairie extracts. Lake Ontario, Erie, Huron and Superior are split among the shore zones nearest them, with
  their shore people (69,795 off Prince Edward County, 25,017 off Norfolk County).
- **Other plan_units countries' shipped zones**, at their next build: 2,082 units move 5 km2 or more, 349 move 100 km2
  or more, and 1.37M people change unit, mostly to a neighbour in the same zone. Biggest: Brazil Santo Antonio do Ica
  to Tabatinga (41,087), Ecuador Santa Rosa to Arenillas (32,052), Turkey Akcakale to Suruc (64,606), Bolivia's Lake
  Titicaca and Salar de Uyuni, Kyrgyzstan's Issyk Kul.
- **No-rule countries** (Africa, Japan, Yemen, Myanmar and others): only their next replan sees it. Their builds
  already read fresh.
- **Countries with a zone rule but no plan_units** (China, India, Iran and others): nothing. Zones and builds read
  fresh; only plan_edit and metro planning read their state.

## Counts (world_resplit*.txt; moved = lost plus gained land, against the stored shape)
| Group | Countries | Units | Move 0.05+ km2 | 5+ km2 | 100+ km2 | People changing unit |
|---|---|---|---|---|---|---|
| plan_units (builds read the state) | 48 | 37,747 | 3,761 | 2,082 | 349 | 1.37M |
| no zone rule (replans read the state) | 47 | 19,969 | 2,472 | 1,674 | 265 | 4.18M |
| zone rule, read fresh (no zone use) | 37 | 28,672 | 2,932 | 1,727 | 165 | 4.28M |
Canada alone: 775 / 414 / 98; Cardston 5,283 to 3,550 km2, 6,187 people off. Gains slightly overcount (lost units left out).

## Edit time
None: pipeline only. The game and its edits are untouched.

## Derived state
- state.pkl is the derived store. The refill re-derives its fill once with the rule that `--fresh` uses. The stamp
  ties it to `GB_CACHE`, so it can't silently lag again. `fill_gaps` stays the one owner of the rule.
- Not folded: `de_facto`, `absorb`, `state_lost` still apply at read (`taken_units` needs drawn shapes).

## Production files
- trainworld/pipeline/plan_sources.py#refill_state#load_state#state_units (and its STATE constant)
- trainworld/pipeline/world_plan.py#main#build
- trainworld/pipeline/plan_zones.py#plan_zones
- trainworld/pipeline/country_rules.py#ZONE_RULES
- trainworld/docs/world-run.md
- trainworld/DECISIONS.md
- trainworld/notes/T-6995.md

## Done command and tests
The builder never writes the live state.pkl: trees share `data/`, and a world run may be reading it. Everything below
runs against a scratch copy, `<scratch>` = `artifacts/trainworld/scratch/t7282/` (logs there too).
1. Claim 3 cores, then detached:
   `venv\Scripts\python.exe -I trainworld\pipeline\world_plan.py refill --jobs 3 --out <scratch>\state.pkl`
   (about 12 min on 2 cores here, plus people and the 920 MB write; it waits on the "plan" lock). Its per-country
   counts should match world_resplit*.txt within the lost-unit overcount.
2. One scratch driver (`<scratch>\dry.py`, like run_replan.py) sets `plan_sources.STATE` and the kit's
   `plan_edit.STATE` (notes/T-3688/kit/plan_edit.py:42) to `<scratch>\state.pkl`, then:
   - Cardston in it: about 3,550 km2, bounds [-113.83, 48.99, -112.41, 49.66] (cardston.py's check, on that path);
   - Canada's dry replan as run_replan.py does, to `<scratch>\replan3.json` (about 30 min, 1 core). Its log must
     have no "ring left: Coutts wraps Castlegar";
   - editsdry.py's edits (notes/T-5059/CAN.json, kit/CAN-edm.json) on it, then `check_rows.py
     <scratch>\replan3.edits.json` must exit 0: lth no wider than Alberta (-114.1 to -110.0 at most), every extract in
     Canada. Report lth's bbox, extracts and people. If a ring stays, it is not the strip: report it and stop.
3. `cd trainworld\pipeline; ..\..\venv\Scripts\python.exe -m unittest test_nearest_split test_osm_units_cut_packs test_atomic_writes`
4. `node trainworld/checks/gates.mjs --change fix`
- No new unit test: `fill_gaps` has test_nearest_split; refill is glue checked by step 1's counts and step 2.
- Budget: no game run, no benchmark (pipeline data).
- **Live refill, the orchestrator's step after landing**, when no world run is live: `world_plan.py refill --jobs 3`
  (default path, with its backup). Until it runs, the stamp check refuses state readers, naming the command. Then
  T-6995's kit is dried again on the refilled state (rowlist, CAN-retire.json's expected rows, closure): T-6995's step.

## Estimate
- Similar finished work: T-3660 (the state's lost Egyptian units, Opus) 56 min; T-4722 (spiky outlines, a scan plus a
  pipeline fix, Sonnet) 33 min. T-7282's own guess of 45 min was for a one-unit fix.
- About 70 lines of code and four comment or doc edits. About 45 min of runs (refill about 15, dry replan 30).
- **About 90-100 min. Builder: Claude Opus.** It writes the world's plan state, and a quiet mistake would survive:
  given units filled, lost units' land swallowed as gap, `pop` and `share` left stale.

VERDICT: simplest
