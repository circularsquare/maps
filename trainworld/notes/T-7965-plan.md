# T-7965 — Nearby trips between islands count the sea

**Split into two landings.** Count first, as Anita asked. The evidence does not yet justify choosing a worldwide reduction. Both landings wait until after 0.6 and the switch’s market rows have settled (`trainworld/TASKS.md:156–159`).

## Simplest model

**Invariant.** A nearby trip uses the same stored land connection that already decides whether a car can make the journey.

The game already knows which places have a fixed connection. It also knows which parts of a place are separate islands. A second map of crossings, a coastline intersection calculation or a list of exceptional islands would duplicate that information.

The remaining question is how much the absence of a road should change the number of trips. Measure that before choosing a rule.

Track rules added 0, removed 0. No goal becomes less true (`trainworld/GOALS.md:3–58`).

## What master actually shows

I counted the committed market rows at `c4b1a2bd1`, excluding unrelated working-tree changes.

| Measure | Count |
|---|---:|
| Places | 4,949 |
| Distinct nearby place pairs with different stored landmasses | 1,493 |
| Domestic | 1,140 |
| International | 353 |
| Direct matches to individual place pairs in the existing survey tables | 2 |

Both directions of all 1,493 pairs are present and agree. These are candidates, including island-to-mainland journeys. They are **not 1,493 demonstrated errors**.

The two survey matches are Honolulu–Hawaii County and Honolulu–Kauai. Both have a problem with their distance cutoff.

- `trainworld/pipeline/survey_pairs/us_nextgen_2022.json:823–824` counts journeys over 150 route miles. Its notes also report the larger totals at every distance.
- `trainworld/pipeline/pair_counts.py:43,170–174,216` confirms that cutoff.
- `trainworld/notes/T-7600-list.md:73,86` includes Maui in Hawaii County and gives the separate airline comparisons.
- `trainworld/docs/demand-worldwide.md:482–493` explains why ferry passengers and cars carried on ferries matter.

I cannot establish how many pairs are four times too high from the existing survey matches alone.

## Landing 1 — Count and establish the evidence

**Done when.** Every candidate has a classification, the report gives the number with comparable observations, the number about four times too high, and the number still unknown. It answers whether a player would see obviously excessive demand.

1. Read the settled market rows once. Visit their existing nearby entries, count each unordered pair once, and separate domestic and international pairs.
2. Use the stored road groups. Identify mixed-island places separately where the place-level comparison misses a crossing between zones.
3. Match the existing survey pairs. Preserve their geographic coverage, modes, purposes, distance limits and year.
4. Investigate available published passenger counts for additional crossings, including ferry-heavy crossings. Count both directions on an average day. Keep partial-mode figures as lower bounds on real travel.
5. Compare the game’s average-day trips with the corresponding observed journeys. Show the ratios and the cumulative count at four times real, alongside both original Hawaii examples.
6. Separate confirmed excesses, comparisons using incomplete counts, and pairs without evidence. Report coverage by pair count and share of candidate trips.
7. Compare the results with ordinary connected pairs already judged sensible. State whether the evidence supports one worldwide rule, or whether it is insufficient.

The existing average-day calculator uses place-level touristiness. T-7968 owns correcting that approximation (`trainworld/TASKS.md:160–163`). Use its corrected calculation if landed. Otherwise label the approximation and leave borderline conclusions open.

Do not treat the domestic fit’s removal of the gameplay multiplier as the player’s actual trip count (`trainworld/pipeline/survey_targets.py:172–175`).

## Readers and owners

No production field moves or changes in this landing. These are the existing owners and relevant readers found by search. All paths below are relative to `trainworld/`.

| Information | Owner and readers |
|---|---|
| Place landmass | `pipeline/market_zones.py:558–562` owns selection. `sim/src/demand/intercity/build.rs:854` exports it. `sim/src/demand/intercity.rs:901–909` reads it for driving. |
| Zone landmass | `sim/src/demand/intercity.rs:314–325,949–980` owns the representation. `sim/src/demand/intercity/market.rs:360–368` applies it. |
| Nearby classification | `sim/src/demand/intercity.rs:864–874` owns the cutoff. `sim/src/demand/intercity/build.rs:520,846` reads it. |
| Trip amount | `sim/src/demand/intercity/market.rs:371–379` owns the directed calculation. `sim/src/demand/intercity/build.rs:513–533` adds the zone pairs. |
| Packed nearby totals | `sim/src/demand/intercity/build.rs:396–398,846,865` reads and exports them. `pipeline/longtrip_fit.py:85–103,146–159` reads them for comparisons. |
| Survey observations | `pipeline/survey_targets.py:101–146` owns loading, coverage and bounds. `pipeline/longtrip_fit.py:235–246` consumes them. |

## Deletes

Nothing in production. Discard the scratch calculation after recording its method and results. No new market field, parallel demand model, save conversion or compatibility path.

## What the player will see

Nothing changes in the counting landing. A later correction should reduce implausibly large numbers of people wanting to travel across water, wherever the counts establish that problem.

## Not asked for

None. No crossing controls, new map markings or changes to ferry service.

## Edit time and derived state

Edit time unchanged. The offline count walks existing nearby entries once. No world scan per stop, line, edit or preview. No cache bypass.

Derived state none in the game. The report records the market revision used.

Temporary calculation only, outside production, in `artifacts/trainworld/scratch/t7965/count.py`.

## Production files

- `trainworld/notes/T-7965.md` — new investigation report.

## Done command, fixtures and budget

`C:/Users/anita/projects/maps/venv/Scripts/python.exe C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7965/count.py`

I verified the command against the worker permission rules for both runners using the read-only environment’s configured temporary-directory path.

- Copy the real Hawaii examples from `trainworld/app/src/game/market-rows.json:370–371,4544` at the reviewed revision.
- Use `trainworld/pipeline/test_longtrip_fit.py:13–20,30–41` for the existing nearby-pair counting convention.
- Check that reversing a pair leaves its total unchanged, self-pairs disappear, and each candidate occurs once.
- Confirm the survey reader preserves the two Hawaii distance restrictions.
- Independently count the candidate pairs on the same master revision. Stop and explain any disagreement with that count.
- If the Hawaii comparison cannot be reproduced after two attempts, report the missing input or difference in day, geography or market revision.

Investigation only. No game run, benchmark, standing check, pack rebuild or new permanent test. The master counts above are the comparison baseline.

## Landing 2 — Correct nearby demand

Write its build plan after the count. Keep the existing land connection as the single source of truth. If the evidence supports one reduction, apply it where nearby demand is calculated and regenerate the affected totals from that calculation.

**On the edge.** A single reduction may be too crude where frequent car ferries make a crossing much like an ordinary road. The existing worldwide demand notes explicitly identify that uncertainty. There is no evidence yet for a second classification or a special ferry model.

The build must demonstrate improvement on the measured crossings and preservation of connected pairs, faraway trips and existing border rules. It must cover packed and open-market calculations together. No choice of reduction is approved by this investigation.

## Estimate

**70–85 minutes, Gemini Neon**, for the counting landing with available evidence. A wider collection of missing passenger statistics would be separate research.

Comparable elapsed launch-to-landing times were about 48 minutes for T-6846 H1 and 33 minutes for T-7797 (`trainworld/notes/launches.jsonl:2402,2469`, `trainworld/notes/landings.jsonl:1763,1816`). The additional time allows for checking whether the observations actually measure the same journeys.

No repository files changed.

VERDICT: simplest
