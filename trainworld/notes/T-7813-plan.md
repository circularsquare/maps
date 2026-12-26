# T-7813: the unused near-line fade is gone from the commute solve

Written 2026-12-26 by the orchestrator, from notes/T-7709-plan.md "Follow-up B" and the code on master 5f26574df. One landing, Neon, 45 to 60 min.
It lands before the switch's last rows (notes/T-7600-joint.md section 4, step 5), since every row is made again after it.

## Simplest model

Inside a country the joint solve has one rule: a commute's pull depends on distance and the country's reach, and a line between two packs of
one country changes nothing. That is already what happens: `borders.json` has a default reach, so `line_factor` is 1 for every country, and the fade
only applies where it is under 1. So this is a delete with nothing in its place. The factor between two countries (`border_pairs`) stays exactly as it is.

## The change

1. `sim/src/demand/joint_solve.rs`: `DEFAULT_TAPER_KM`, `TaperTable`, `taper_factor`, `taper_enabled`, `taper_eligible`, the `--taper-km` and `--admin1` options, the
   `taper_km` fields it writes, the "domestic commute taper" log line, `nearest_in_grid` (only `TaperTable::build` calls it) and the fade's six tests.
   Pairs in one country take the factor 1, but for the pairs listed by hand in `pipeline/border_pairs.json` and packs held fixed in a partial solve, both as today.
2. `sim/src/demand/cross.rs`: `line_factor`. Its test `commute_reach_sets_the_domestic_line_factor` goes with it; first look at what else that test and the
   ones round lines 805-821 assert (a country's reach), and keep those parts.
3. `sim/src/bin/joint_gravity.rs`: the two options in the usage text, and lines 34 and 46, which speak of the country's line factor.
4. `pipeline/borders.json`: `domestic_taper_km`, `domestic_taper_off` and the sentence about them in the note. Nothing else in that file: world runs write to it.
   If a per-country line factor is left there that only `line_factor` read, name it in the report before deleting it.
5. Text: `docs/demand-worldwide.md` (the paragraph "An optional near-line domestic commute taper"), `docs/zones.md`, and a grep for `taper_km`,
   `line_factor`, `admin1` and `domestic_taper` over `trainworld/` outside `notes/`, `ARCHIVE*` and `changelog/`. The outings' 40-80 km taper is another
   rule and stays. `DECISIONS.md` is the orchestrator's: name the line in the report.

## Production files

- trainworld/sim/src/demand/joint_solve.rs
- trainworld/sim/src/demand/cross.rs
- trainworld/sim/src/bin/joint_gravity.rs
- trainworld/pipeline/borders.json
- trainworld/docs/demand-worldwide.md
- trainworld/docs/zones.md

## Readers

Packs solved before this keep `taper_km` in `gravity.joint`; by grep nothing in pipeline, tools, checks or app reads it. Check that once more.

## Proof

- `agent_cargo.py test --demand`.
- One small solve with `--dry --report` on master and on the tree: the reports are equal but for `taper_km`. A worker may not run it: don't try. The orchestrator runs it, the commands are
  in notes/T-7813-check.md, fix 3. The builder runs `agent_cargo.py check` and `test --demand`, and reports `Fate: left: the two solves compared`.

Old saves: nothing (no save field). Player text and changelog: none. Track rules: none. Goals: none further away.
limits: ok. No limit or stop rule changes.
Done when: no code, setting or text of the fade is left, and the two reports are equal.

VERDICT: simplest
