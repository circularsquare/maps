# T-7968 — Count touristiness by zone in long-trip comparisons

**Worth doing now, before the next demand fit.** Players will see no change. Without it, we judge the game's trips against real figures using the wrong average day. Beijing–Shanghai came out at 24,200 trips instead of 22,100 in the December comparison. Eight of ten pairs were 3–12% high (`trainworld/notes/T-7600-pairs.md:3-4,32-44`).

**One part of the brief is obsolete.** Master's `--check` has no numerical fit limits left to reset. It checks registry agreement and positive trips for every survey pair (`trainworld/pipeline/longtrip_fit.py:235-247`). Keep those checks. Do not invent replacement limits.

Read against master `bc9f51ba9`. No files changed.

## Simplest model and invariant

**Every comparison counts the average day by weighting each zone's touristiness by the weekday trips that actually use that zone, with both places open.**

- The game already owns the rule, in `trainworld/sim/src/demand/intercity/market.rs:159-184,190-239`.
- The two ends' contributions add. For distant places, four weighted means per place suffice. Departing ground trips use `g`, departing faraway trips use population, arriving ground trips use `a`, and arriving faraway trips use `ta`.
- Apply those means to each direction and each trip kind before adding them. One mean per place cannot represent all four distributions.
- Nearby places use each zone pair's own distance and the game's minimum-trip rule. Reuse the existing calculation in `trainworld/pipeline/border_fit.py:204-245`.
- Assign each attraction once to the nearest eligible site across the two open places. Include annual holiday visits in their stored zone. The existing whole-place calculation can count an attraction twice (`trainworld/pipeline/longtrip_fit.py:56-79`).
- Keep the game's existing day factors and touristiness constants as the source of their values (`trainworld/pipeline/longtrip_fit.py:35-53`).

**On the edge** — the December scratch calculation is a useful fixture, but it uses population for both departure kinds. Current master gives ground departures their own zone normalisers (`trainworld/sim/src/demand/intercity/build.rs:289-299`). Copying that scratch calculation literally would leave an error.

Track rules added **0**, removed **0**. No track, stop, waypoint, save or goal changes.

## What the player will see

Nothing. The game's riders, map, panels, fares and saved networks stay as they are. The survey comparison tools will report different average-day figures. No player text or changelog item.

## Scope and landings

I would split this into **two landings**. The shared calculation has more readers than the task description suggests.

### Landing 1 — Shared zone weights and survey comparisons

**Builder — Gemini Neon, 70–85 minutes.**

- `longtrip_fit.py`, replace `place_tour` and `Market.tour` with zone-level calculations using the existing market packs, attraction list and holiday fields.
- Move `border_fit.py`'s `zone_sides` calculation into the shared module. Extend it to supply the four weights from the same site data. Keep its existing border calculations equivalent.
- Match the game's income, density, holiday and departure weights (`trainworld/sim/src/demand/intercity/build.rs:210-247,289-299`).
- `Market.average_pair`, calculate the directed weighted contributions separately. For nearby pairs use the shared zone calculation, preserving the packed weekday total and the existing domestic comparison convention.
- Keep `Market.both_ways`, `legs` and `rates` weekday accounting unchanged.
- `border_fit.py`, `pair_legs`, use the shared average-day calculation with the supplied trial border numbers. Preserve the distinction between those numbers and the registry's.
- Keep the existing floor policy. `SURVEY_FLOORS` is off on master (`trainworld/pipeline/border_fit.py:77,467-471`).

### Landing 2 — Remaining comparison readers and deletion

**Builder — Gemini Neon, 40–55 minutes.** Depends on landing 1.

- `tools/demandview/helper.py`, `Explorer.aggregate`, apply the shared weights to directed trip components before accumulating the histograms and retained pairs. Keep resident comparisons untilted.
- `tools/gtmdview_plan.py`, `place_trips`, apply the same weights before combining opposite directions. Keep foreign visitor accounting unchanged.
- Use the same calculation for individual pairs and bulk comparisons. Avoid a Python loop over every distant zone pair.
- Remove the superseded whole-place calculation and its remaining callers in this landing.

## Readers, from a repository search

Paths below are relative to `trainworld/`.

| Thing | Readers | Single owner after the change |
|---|---|---|
| `place_tour`, `_tours`, attraction loading | `pipeline/longtrip_fit.py:104,134-140`, `pipeline/test_longtrip_fit.py:22,58` | `pipeline/longtrip_fit.py` |
| `tour`, `average_day` | `pipeline/longtrip_fit.py:159`, `pipeline/border_fit.py:487`, `tools/demandview/helper.py:152,180`, `tools/gtmdview_plan.py:88,90` | `pipeline/longtrip_fit.py` |
| `average_pair` | `pipeline/longtrip_fit.py:167`, `tools/demandview/helper.py:220` | `pipeline/longtrip_fit.py` |
| `parts`, `pair` | `pipeline/longtrip_fit.py:174,243`, `pipeline/test_longtrip_fit.py:46` | `pipeline/longtrip_fit.py` |
| `zone_sides` | `pipeline/border_fit.py:323`, `pipeline/test_border_fit.py:163` | `pipeline/longtrip_fit.py` |
| `near_trips` | `pipeline/border_fit.py:286,348,482`, `pipeline/test_border_fit.py:143` | Shared zone arithmetic in `pipeline/longtrip_fit.py`, country aggregation in `pipeline/border_fit.py` |
| `pair_legs`, `survey_trips` | `pipeline/border_fit.py:467,471,495` | `pipeline/border_fit.py` |
| Historical calculation | `notes/T-6712-tools/pairs_today.py:6,35` | Historical scratch only, identified as such in `notes/T-6712.md:17` |

The historical script already duplicates the calculation. Retire its obsolete comparison calls when removing the old API. No compatibility wrapper for scratch work.

## Deletes

- Landing 1 removes the duplicate zone-side calculation from `border_fit.py`.
- Landing 2 removes `place_tour`, the scalar touristiness cache, the whole-place calls in both bulk tools and the obsolete test cache injections.
- Retain the existing day-factor reader and the game's touristiness constants.
- No save conversion, new packed fields, registry changes or permanent second model.

## Edit time and derived state

**Edit time OK.** Entirely offline. No additional work on game edits, previews or loading.

Cache the zone inputs for the lifetime of the comparison's `Market`. Preserve vectorised distant comparisons and bounded nearby calculations. Do not rescan all attractions or reopen market files inside the pair loop.

Derived state is confined to that process. No persistent cache to invalidate after a pack rebuild.

**Uncertainty:** overlapping attraction catchments depend on which packs are open. A single independently cached touristiness per place cannot resolve that correctly. Cache the candidate sites and distances, then resolve shared attractions for the compared pair. Check that the bulk tools remain practical before landing.

## Production files

### Landing 1

- `trainworld/pipeline/longtrip_fit.py` — `Market.average_pair`, shared zone weights and nearby arithmetic (new)
- `trainworld/pipeline/border_fit.py` — `zone_sides`, `near_trips`, `Inputs.read_near`, `pair_legs`
- `trainworld/pipeline/test_longtrip_fit.py` — `tiny_market`, `two_country_market`, `StopRule`, zone-weight tests (new)
- `trainworld/pipeline/test_border_fit.py` — `Zones`
- `trainworld/docs/code-map.md` — long-trip comparison description

### Landing 2

- `trainworld/pipeline/longtrip_fit.py` — remove obsolete scalar API
- `trainworld/tools/demandview/helper.py` — `Explorer.aggregate`
- `trainworld/tools/gtmdview_plan.py` — `place_trips`
- `trainworld/pipeline/test_longtrip_fit.py` — bulk and individual comparison agreement (new)
- `trainworld/notes/T-6712-tools/pairs_today.py` — retire obsolete calls

## Done commands, fixtures and stop rules

Run from the repository root, in the worker's tree.

```text
venv/Scripts/python.exe -m unittest trainworld/pipeline/test_longtrip_fit.py trainworld/pipeline/test_border_fit.py
venv/Scripts/python.exe trainworld/pipeline/longtrip_fit.py --check
node trainworld/checks/gates.mjs --change tooling
```

**Fixtures**

- Extend `tiny_market` and `two_country_market` (`trainworld/pipeline/test_longtrip_fit.py:17-26,53-59`).
- Reuse `Zones` (`trainworld/pipeline/test_border_fit.py:131-168`).
- Copy the real ten-pair comparison from `artifacts/trainworld/scratch/t7600/s3/ten/real_avg.py:8-35`, adapting it to master's current weights.
- New test comments cite `trainworld/docs/demand-market.md:88-111`, “A superholiday's lean and the zone pairs”.

**Done when**

1. The weighted result agrees with explicitly summing the fixture's zone pairs, including unequal departure and arrival weights, holiday visits and a shared attraction.
2. Nearby pairs preserve the game's minimum-trip selection. Distant pairs retain both directional factors.
3. The existing weekday, domestic-multiplier and border tests pass. National resident rates agree with master on the same inputs.
4. Bulk and individual comparisons agree for the same pair and open places.
5. `--check` passes. Report all ten comparisons before and after using the same current rows. The December figures are historical evidence, not acceptance thresholds.

Stop on a failed agreement test. Do not adjust survey targets, border numbers or fit limits to obtain a pass.

**Budget:** tooling only. No game run, benchmark, WASM build or figure diff. No existing game check needs a master result.

**Verification gap:** I did not run the tests. The worker permission checker failed because this read-only environment has no usable temporary directory (`trainworld/tools/gemini_agent.py:136,168`). The source lists the Python forms in `trainworld/tools/worker_allowlist.py:59,67-72,282-284`. Exact worker permission remains unverified.

## Estimate

Comparable holiday-market work took about 48 and 31 minutes from launch to landing (`trainworld/notes/launches.jsonl:2402,2474`, `trainworld/notes/landings.jsonl:1763,1822`). This change also has two bulk readers, directional weights and attraction ownership to verify.

**Total estimated builder time: 110–140 minutes across two landings.** I would not promise the complete change in one 90-minute run.

VERDICT: simplest
