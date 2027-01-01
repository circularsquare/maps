# T-5848 plan: a joint solve starts from the factors its packs already hold

Read-only plan, 2027-01-01. Worth doing, because it is small (about 10 lines of Rust, no new file) and batches 5 to 8 are
still ahead. Its first reason is gone: Yekaterinburg falls in a unit of about 3 minutes of rounds once Russia is split (T-5933).
Scripts and figures: `artifacts/trainworld/scratch/t5848/` (`rows.json`, `batches.json`, `warm-waj.txt`).

## What was measured
"Rounds" below is the whole `joint_gravity` program; by T-1981 and T-4680 about 98% of it is the fixed-point rounds on a big unit.

| Unit | Zones in it | Run | Rounds (min) | Everyday trips | Before and after (jobs, merge, snapshot) | Re-gate |
|---|---|---|---|---|---|---|
| Russia, whole | 175 | 12-24, 4 cores | 56 (94 steps) | 2 | 4 | 4 |
| Italy | 56 | 12-30, 4 cores | 15.5 (72) | 1 | 4 | 1 |
| Germany | 74 | 12-30, 4 cores | 14 (27) | 2 | 3.5 | 1 |
| Thailand | 67 | 12-31, 4 cores | 13 (65) | 1 | 2 | 1 |
| Sichuan | 40 | 12-30, 2 cores | 16 (38) | 3 | 2 | 1 |

- **Whole runs:** rounds were 145 of batch 3's 423 minutes, 35 of batch 4's 146, 255 of China's 616 (2 cores).
- **One-zone rebuilds:** Munich and Dusseldorf on 12-24 took 108 minutes: Germany's solve 20, finding the units 7, market rows 19,
  routed drives 10, the two builds with their reads and gates about 35. Hong Kong and Singapore took 121, with 1 minute of rounds.
- **Batches 5 to 8 (estimate).** Seconds a step fitted to 37 solves at 4 cores (the middle 80% within -27% and +38%), times each
  unit's last step count. Pakistan 73 minutes, Maharashtra 38, Canada 31, Turkey 27, Madhya Pradesh 24, Argentina 23.
  Russia is about 33 in ten units (Central 11, Volga 9, Ural with Yekaterinburg about 3) instead of 50 to 56 in one.

## Does a warm start work? (a trial on one small unit)
The unit `waj` (26 zones of Papua and around, 24,922 squares, no fixed neighbors), the rounds of `joint_balance.rs` redone in numpy on
copies, pairs cut at 60 km. Real jobs from before and after T-791. Cold took 59 steps there, 65 in the real solve.

| Start | Steps | Zone's own trips, mean distance from a near-exact solve |
|---|---|---|
| Cold, as now | 59 | 0.19% |
| Every zone got new jobs (a batch) | 25 | 0.10% |
| One zone got new jobs, factors kept | 11 | 0.11% |
| One zone without factors (rebuilt) | 20 to 22 | 0.10 to 0.12% |
| Nothing changed | 8 | 0.17% |

Longer memory in the mixing (20 or 30 steps) or a lighter damping did not help a cold start (59 to 73 steps).

## What it saves
- **Batches 5 to 8: about 5 hours of 22 to 30** (9.6 hours of rounds, 56% fewer steps; 3.8 hours if big units gain only 40%).
  By batch: 156, 28, 64 and 75 minutes. It has to land before batch 5 to get them.
- **One zone rebuilt: about two thirds of the rounds.** Pakistan 73 to about 25 minutes, Germany 14 to 5, Yekaterinburg 3 to 1. The
  middle zone sits in a unit of about 8 minutes, so it saves 5 or 6, about 5% of a 108-minute job. About 30% of zones are in units
  where it saves over 8.

## Model and invariant
**Every solved pack already holds its last factors: `zone_row` and `zone_col`, which the game needs, with a `joint` block in the
header when a joint solve wrote them.** The solver loads them and today starts from the jobs instead. So nothing is saved, sent or
kept in sync. 4,912 of 4,950 registered zones have them; the other 38 have never been in a joint solve.

- Start of a solved pack **with** a `joint` block: its `zone_col`. `tier0 --jobs` leaves it in place, and the res-9 copy has it too.
- Start of a pack **without** one (new, or built in full): its jobs times the other packs' jobs-weighted mean of column over jobs. The
  factors of its own build are on another scale, so they aren't used. No pack with a block: its jobs, today's start to the bit.
- **If a warm group ends at or over `--tol`, it is solved again from its jobs.** A bad start costs time and never an answer.
- Only the start moves. Reach, far share (`LONG_SHARE`), pull cap and border factors are read from files and constants; the solve
  refits none, so there is nothing to bias. The stop rule stays: 0.5% on every column, rows exact.

| Case | What happens |
|---|---|
| Cells or squares changed, denser centers | Full build: no `joint` block, so the mean start. `tier0 --jobs`: squares stay, factors kept |
| New zone | Mean start |
| borders.json, border_pairs.json, net_commuting.json changed | Old factors are only a start; the rounds run on the new inputs |
| Factors missing, or their count is not the zone count | The pack counts as having no block |

**Not chosen:** solving only the changed zone against fixed neighbors. `--fixed` can do it, but the neighbors' own totals then no longer
add up, and the steps saved are already most of it. Tuning the mixing: tried above, no gain.

## The one cost
The same inputs can give slightly different figures after a different history, always inside the 0.5%. T-297 turned this down when
solves were short, and T-1981 left it as Anita's call. So it needs her yes:
**Ask Anita:** may a country's commute solve start from its last answer? It saves about 5 of the 22 to 30 hours still to run. Commutes stay
within the half percent you set, but solving the same country twice may differ in the last half percent.

## What the player will see
Nothing. No track rule rows, no edit-time work, no derived state.

## Production files
- `trainworld/sim/src/demand/joint_solve.rs#solve#warm_start_reaches_the_cold_answer` (the start, the second try, `--init` removed; the test is new)
- `trainworld/sim/src/bin/joint_gravity.rs#*` (header text only)
- `trainworld/docs/zones.md` ("The balance": where it starts; it still says 1e-8, the limit is 0.5% since T-5817)
- `trainworld/docs/demand-runtime.md` ("Balance": one sentence)

## Deletes
`--init` and its map in `solve` (no caller in pipeline, tools or checks). The hold report then reads each pack's own factors.

## Done when
1. Rust test: packs solved twice end under the tolerance in fewer steps the second time, with the flows of a tight cold solve; a pack
   stripped of its block still settles; packs with no block give today's factors to the bit. Fixture: `listed_commute_reach_sets_pair_and_written_curves`.
2. **One middle unit with the real program, by the orchestrator:** Romania (21 zones, 45 fixed, 50 steps), a scratch root with the
   packs of `data/undo/T-791` (the res-9 copy where there is one), one member swapped for today's with its `joint` block removed. Three `--dry --dump` runs: master at
   0.5%, the new one at 0.5%, master at 1e-4. Pass: the new one takes fewer steps, and its mean distance from the 1e-4 run (trips each
   zone keeps, commuters between packs) is no more than master's. About 30 minutes at 4 cores.
3. The first unit of batch 5 settles and passes its re-gate; its step count is compared with the last one (`joint_report.json`).

Estimate: 40 minutes for the builder (Opus: a wrong start is quiet), then step 2. It touches `sim/`, so the trainworld orchestrator
builds and lands it. Market rows are all worked out once more after it (7 minutes; batches 3 and 4 both did that anyway).

VERDICT: simplest
