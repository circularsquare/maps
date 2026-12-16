# T-6732 plan: the long-trip rate as one smooth curve over distance, with levels per country

**Call made mid-build, 12-16 15:24 (orchestrator, to t6732):** review findings: artifacts/trainworld/claude-reviews/t6732-code-written.md (Opus, 3 small fixes, no plan changes); fix them, run your full tests (agent_cargo.py test --full, the wasm build, t1148 parity, the pipeline unit tests, typecheck, wiki_build --check, gates) and report. Ask before changing a test's expected result, loosening a check or changing a rule; everything else, fix and carry on.

**Call made mid-build, 12-16 15:27 (orchestrator, answering t6732's question 1):** A is fine: switch test_scope to DE, same assertion. Two more things first. (1) Rebase your tree before adding the row (node trainworld/checks/agent-tree.mjs rebase t6732): T-6742 stage 0 landed survey_targets.json changes on master at 15:16 (new by_purpose and purpose_shares lists, a purpose filter in survey_targets.py, more tests), so add your row on top of that. (2) Stage 0 read France's EMP 2019 microdata and found domestic 300 km+ legs at 0.00861 a person a day, 0.00805 without commuting (straight-line km, the by_purpose rows' card has the steps). Your 0.0073 comes from T-6732's plan; check it is the same unit and scope as those, and in notes/T-6732.md say which figure the row uses and why. Don't change the value the plan's after-check uses without asking. Question: "Adding domestic fr-emp-dom-300-up (0.0073) to survey_targets.json per review finding 1 breaks test_survey_targets.py Refusals.test_scope, which called ST.rows(FR, domestic) expecting Mismatch because FR previously had only both-scope rows. Options: (A) switch test_scope to DE (de-mid-0-2, which has only both-scope rows) keeping the exact same scope-refusal assertion, or (B) keep FR in test_scope by passing a filtered data dict of only FR both-scope rows (like test_a_floor_of_fewer_modes_than_the_caller does). I would pick A because DE is a real both-only country in survey_targets.json and test"

**Call made mid-build, 12-16 18:25 (orchestrator, to t6732):** Her call 12-16 ~17:45: Brazil takes the 'everywhere else' blend (0.856/1.917) instead of its own 0.687/1.028 ('its a bit weird to have brazil be significantly lower than the rest of the world'). Remove Brazil's own entry from longhaul.json's domestic levels so it falls to the default, and every copy that names Brazil's levels (tests, t1148's parity block, docs, wiki, notes/T-6732.md, the plan's after-check expectations for Brazil). Rerun the parts of the done command this touches (agent_cargo.py test --full, wasm, t1148-market-rule.mjs, the pipeline unit tests, wiki_build --check, gates) and report. Ask before any other change.

Her 12-16 calls (all in notes/T-5960-level-plan.md, bottom): "yes S curve"; resort boosts "its own thing", big-city
pulls dropped, Poland's too ("it's the same thing as big city"); domestic trips only (trips abroad are T-6730); "separate
multipliers per country", higher for Europe; the US and Japan "keep their figures as is"; every other country the
US-Japan blend ("yeah blend seems fine"); and whether 300-700 km, "picked kinda arbitrarily", could be lower or shorter.
Planners t6732p, then t6732q. Plan check notes/T-6732-check.md (its five fixes are in the build). Read-only estimates
through T-6716's scenario method (tree t5960l): artifacts/trainworld/scratch/t6732q/ (smooth5.py, fit6.py, plot6.py;
logs fit6a.log, fit6b.log), building on t6732p/smooth2.py.

## Simplest model

**Invariant:** a resident's domestic long-trip chance falls with distance along one curve with no step, corner or dip
the surveys don't show; the ground and far parts keep their own destination weighting; a country's two levels (kR on
the ground part, kT on the far part) change how many domestic trips its residents make, never where they go, and never
trips abroad.

- **Two parts, one smooth handover.** Both power laws everywhere overfills the US past 700 km (the fit wants a far
  level of -0.94); one curve with one weighting overfills too and loses the far part's draw to big, rich places
  (T-376). So the far part's share rises as a smoothstep in log distance (3x^2 - 2x^3) in place of today's straight
  ramp, which puts a sharp corner at 700 km.
- **Levels per country, stored once,** multiplying each pair's weight after the normalisers, so no zone file holds
  them (T-5960-level-plan.md "Model 1"). A complicating factor added to demand: an ack, approved in principle.
- **The pull:** the big-city part goes everywhere, Poland's near pull with it. The beach and resort boost stays as its
  own far-part factor, unchanged from the plan before: resort excess `1.5 x min(1, resort towns' people / its people /
  0.1)`, times `exp(0.6 x excess)` within a country and `exp(0.25 x excess)` across a border, none for residents of the
  US, Japan, Britain, Korea, Russia and Turkey (without that list New York gets 0.93 from its seaside towns); no fade of
  its own. 319 places in 64 countries keep it.
- Cost: one landing plus the one 2.3 h market-only pass that dropping the pull needs anyway.

## The levels (window 300-700 km; figures a resident a day, domestic)

| Who | kR, kT | How |
|---|---|---|
| US | **0.910, 2.001** | own pair: `us-nhts-100-300` 0.0321 and `us-nextgen-300-up` 0.0142 met, 1.000 each |
| Japan | **0.802, 1.833** | own pair: `jp-ir-100-300` 0.0189 and `jp-ir-300-up` 0.0072 met, 1.000 each |
| Every other country | **0.856, 1.917** | the US-Japan blend (mean of the two). On it the US would sit at 0.94x and 0.95x, Japan 1.07x and 1.05x |
| Europe (32 countries) | **1.149, 3.899** | France's EMP domestic 300 km+ (0.0073) and Europe's three all-mode pairs met |
| Brazil | **0.687, 1.028** | partway: sqrt(blend x its own 0.551 from its 2 pairs); unchanged, since the blend is |

All four US and Japan rows are floors (`"bound": "floor"`, as every row from 100 km is); her 12:15 call keeps them
as the target, so the 2.2 she floated is not used. **Own pairs (demand settings she approved in principle):** the US,
Japan, Brazil, and Europe as one group, which is the rule's `open_area` list (the list longtrip_fit's Europe group
already reads): AT BE BG CH CY CZ DE DK EE ES FI FR GB GR HR HU IE IS IT LI LT LU LV MT NL NO PL PT RO SE SI SK. The
western Balkans, Ukraine, Belarus and Moldova take the blend, as does everyone else.

**Europe: one pair, not one per country.** Only France has both bands from a recent survey; Britain, Germany and the
Netherlands have one row each, Spain and Italy only pairs. France alone (both EMP long-distance bands) wants kR 0.55,
kT 8.5, which leaves Britain's NTS row at 0.56x and the pairs at 0.67x: the long-distance module undercounts 100-300 km
(day trips of 80-150 km get forgotten, T-3254 point 2; EMP's all-trips module has about twice as many). So the pair is
fitted to France's 300 km+ and the pairs; every other row is a check. At 1.149, 3.899:
- France: 100-300 km 0.0305 (2.08x the long-distance module's 0.0147; 0.96x the all-trips module's 0.0317, trips abroad
  in), 300 km+ 0.0073 (1.00x; 0.0036 the hard floor). Today 0.0251 and 0.0064.
- Pairs, counts over game: Madrid - Barcelona 0.84, Madrid - Valencia 1.26, Milan - Rome 1.05; summed 1.00 (today
  1.27, blend 1.68). Britain: NTS 2019 100 km+ 0.0337 against 0.0315, **1.07x, floor met** (blend 0.79x, today 0.92x).
- Germany: MiD 2017 50 km+ (abroad in) 0.94x (blend 0.73x); INVERMO 2002 300 km+ 0.74x (old, read by eye). The
  Netherlands: ODiN 50 km+ 0.58x (mostly 50-100 km). Spain 300 km+ 0.0090 against 0.0078-0.0102 (T-3254-national.md).
- Poland (Europe's pair, no near pull): Warsaw - Kraków 5.8k a day all modes against 7.2k by rail (0.81x; today 7.0k);
  Warsaw - Tricity 5.3k against 5.2k (today 6.7k). Rail counts are floors.
- The rest of the world on Europe's pair (not chosen): Korea 1.34x more trips 100-300 km and 1.37x past 300 km.

## The handover window

**Where 300 and 700 came from:** T-376 (October) fixed the far part's onset at 300-700 km by hand ("NHTS Northeast air
trips are near 0 under 500 km"; notes/archive/t0001-0499/T-376.md); T-1603 (10-27) faded the ground out over the same
window so it added no constant (notes/archive/t1500-1999/T-1603.md). Neither was fitted. Tested now, each window with
its own refitted pairs (smooth5.py, fit6.py; turn = how much the rule-alone curve's log-log slope changes within 1% of
distance, at the US's pair; arrivals = the most any of the US's top 100 receivers' share of 100-300 km arrivals moves):

| Window (km) | US own | Japan own | Blend's miss on US, Japan 300 km+ | Europe pair | Britain 100 km+ | Arrivals | Turn |
|---|---|---|---|---|---|---|---|
| **300-700** | 0.91, 2.00 | 0.80, 1.83 | -5%, +5% | 1.15, 3.90 | 1.07x | 0 | **0.16** |
| 300-600 | 0.91, 2.22 | 0.80, 1.73 | -9%, +13% | 1.42, 2.99 | 1.30x | 0 | 0.27 |
| 300-500 | 0.91, 2.51 | 0.80, 1.60 | -15%, +24% | 1.90, 2.26 | 1.71x | 0 | 0.61 |
| 250-600 | 0.91, 2.52 | 0.80, 1.65 | -14%, +23% | 1.89, 2.47 | 1.69x | 3.6% | 0.17 |
| 250-500 | 0.91, 2.81 | 0.80, 1.60 | -19%, +34% | 2.85, 1.68 | 2.50x | 6.2% | 0.31 |
| 250-450 | 0.92, 2.99 | 0.80, 1.58 | -21%, +41% | 4.28, 0.63 | 3.68x | 8.8% | 0.50 |
| 200-500 | 0.94, 3.05 | 0.79, 1.67 | -21%, +39% | 4.47, 1.35 | 3.75x | 15.7% | 0.19 |
| 200-400 | 0.95, 3.36 | 0.79, 1.72 | -24%, +46% | none (kT below 0) | - | 25.5% | 0.44 |

- **Starting below 300 km** hands part of 100-300 km to the far part, which favours big, rich places: Boston gains 4%
  of the US's 100-300 km arrivals at 250-600 and 26% at 200-400, Houston loses up to 13%. The big-city pull by another road.
- **Ending before 700 km** bends the curve harder and pulls the US and Japan apart, so the blend misses both by more.
- **Europe needs the long handover:** Madrid - Valencia (302 km) is ground, Madrid - Barcelona, Milan - Rome (about 500
  km) and most of France's 300 km+ trips sit mid-handover. A short window turns those all-far, and only a big ground
  level then meets France and the pairs, overfilling 100-300 km (Britain 1.7-3.8x its NTS row).
- **Recommendation: keep 300-700 km.** The only window where the blend misses the US and Japan by 5% or less, Europe's
  pair lands near the world's, nothing moves under 300 km, and the bend is smallest. If she wants it shorter, 300-600 is
  the shortest that still works (turn 0.27, blend misses -9% and +13%, Europe 1.42, 2.99).
- **What the two multipliers cover:** the short one (kR) is every trip under 300 km, plus the ground part fading out by
  700 km; the long one (kT) is every trip past 700 km, plus the far part from 300 km (1/6 of trips at 370 km, half at
  460, 5/6 at 570). Trips past 300 km against today: US x1.23, Japan x1.36, France x1.14, Britain x1.36, Brazil x0.70.

## Km a person a day (domestic trips 25 km+, each at its centre-to-centre km; 300 km+ in brackets)

| | Today | The plan | Trips 100-300 / 300 km+, today -> the plan |
|---|---|---|---|
| US | 17.3 (10.3) | 23.3 (17.0) | 0.0353 / 0.0115 -> 0.0321 / 0.0142 |
| Japan | 7.8 (2.8) | 8.1 (4.1) | 0.0236 / 0.0053 -> 0.0189 / 0.0072 |
| France | 8.2 (2.8) | 10.0 (3.4) | 0.0251 / 0.0064 -> 0.0305 / 0.0073 |
| Britain | 8.1 (1.0) | 9.5 (1.4) | 0.0264 / 0.0025 -> 0.0303 / 0.0034 |
| Brazil | 7.4 (4.8) | 5.7 (3.7) | 0.0109 / 0.0061 -> 0.0087 / 0.0043 |

"Today" has the big-city pull on; these sums run above curve.json's (bins to 3,000 km, bin middles). Trips abroad move a
little from the pull drop and the new far normaliser (US -2%, Japan -2%, France -6%, Brazil 0.0004 to 0.0008); T-6730.
Plot: artifacts/trainworld/scratch/t6732q/out/plan-300-700.png (five countries and the rule alone; today, the plan, and
France and Britain also on the blend).

## Done when (stated before the pass; judged on the pass's own output)

1. The US's and Japan's four rows each within 3% at their own pairs (estimate 1.000 each).
2. Europe: France's domestic 300 km+ within 10% of 0.0073 (estimate 0.0073); the three pairs summed 0.85-1.15 of their
   counts (1.00); Britain's NTS 100 km+ at or over 0.0315 (0.0337). France's 100-300 km stated, not gated (0.0305).
3. The rule alone at every pair in use: the log-log slope turns by at most 0.25 within 1% of distance past 60 km
   (estimate 0.16 US, 0.16 blend, 0.11 Europe; today 20.5 at 700 km), and the total never rises with distance.
4. Nothing odd for a player: no place's share of 100-300 km arrivals moves over 1% (estimate 0); the 319 resort
   places keep their excess; no other place gains attraction.
5. Reported, not gated: Japan's pairs (0.81), the two Warsaw pairs, Brazil's two pairs, km and trips abroad per country.

## The build (one landing, after T-6716 lands)

**Levels multiply each pair's weight after the normalisers** (inside `Field.normalisers` a level would cancel itself on
domestic trips and invert on trips abroad): today's one `b` per pair becomes a ground and a far factor, both today's
`b` across a border and the origin country's [kR, kT] within it. Near totals come from `market_pack` through
`intercity::world_rows`, so they follow. `Field.normalisers`' ground sum still leaves out the handover; the S curve
changes only the far sum's share (`ont`), which gains the resort factor (unfaded) in place of the faded pull.
**Stored once:** `pipeline/longhaul.json` gains `domestic` {"default": [0.856, 1.917], "US": [0.910, 2.001], "JP":
[0.802, 1.833], "BR": [0.687, 1.028], "open_area": [1.149, 3.899]}; `market_zones.assign_places` flattens it into
`registry.market.rule` as `domestic` (the default) and `domestic_by_country` (every open-area code listed), so Rust
and TS read one pair per country with no region logic. `tail_onset_km` stays [300, 700].

**The plan check's five fixes (notes/T-6732-check.md), all in:**
1. **"Elsewhere":** `build.rs` (near 256, 466) sets `zz.dep`, `pl.dep` from the unscaled `rule.r * sg + rule.rt * st`,
   while `leaving_by` (market.rs near 527), `away_z` (selection.rs near 366, 635) and `place_elsewhere_split` (api.rs
   201-245) subtract trips that carry the levels. Scale `dep`'s domestic part by the origin country's pair (the
   domestic share of `ng`, `nt` from `Field.normalisers`, written in the pass), or far-heavy places clamp to 0 and
   ground-heavy ones leak 14-31% of domestic ground trips to "elsewhere" (`fit_board.py measure` reads it too).
2. **`intercity/t4632.rs`** (near 100, 138, 180, 194) reads `pr(...).b`: move it to (`bg`, `bt`).
3. **`corridor_file.rs`:** `TripPrep::factors` hard-codes `if same { 1. }` (127-131), `trip_by` passes
   `rule.pull_on(km)` (163): `TripPrep` carries each origin country's (`bg`, `bt`) and drops `pull_on`.
4. **Defaults:** `domestic` [1.0, 1.0] and `domestic_by_country` empty when absent, in intercity.rs and marketRule.ts
   (not `longhaul_defaults()`, which would move the pinned `RULE` tests); `t1148-market-rule.mjs` gains a block reading
   longhaul.json's levels (flattened as `assign_places` does) to hold TS and sim together before the pass.
5. **Wiki:** `wiki/between-cities.md` (near 34) cites `pull_w`, which goes; the done command runs `wiki_build.py`
   before `wiki_build.py --check`.

| Where | What happens |
|---|---|
| `sim/src/demand/intercity.rs` | `Rule::tail_on` the S curve; `Rule` gains `domestic`, `domestic_by_country` (fix 4); loses `pull_phase_km`, `pull_country_gamma`, `pull_near_gamma`, `pull_on`, `pull_near_gamma_of`; keeps `pull_gamma`, `pull_gamma_x`, `pull_off`, `pull_gamma_of` for the resort factor; `PairRule` `b` -> (`bg`, `bt`), `pull_near` gone; `px` on `ZoneIn`, `Row`, `Place` kept (now the resort excess) |
| `intercity/market.rs` | `directed_by`, `directed_with`, `eachway_with`: ground x `bg`, far x `bt` x (1 + resort); `pull_w` gone; `zone_row_each`, `closed_places`, `ClosedPlace::Far` carry both factors; `leaving_by` per fix 1 |
| `intercity/borders.rs` | `rule_b`, `near_scale`, `eachway_rule`, `place_eachway_rule`, `zone_place_eachway_rule`: two factors, no `pull_near` |
| `intercity/selection.rs` | the `pull_w` and `r.b` readers near 1296 and 1336: two factors, resort on the far part; `away_z` per fix 1 |
| `intercity/build.rs`, `api.rs` | `px` kept (resort excess); `zz.dep`, `pl.dep`, `place_elsewhere_split` per fix 1 |
| `intercity/corridor_file.rs` | fix 3; domestic and abroad resort arrays (`pull_home`, `pull_abroad`) kept, `pull_near_home` gone |
| `intercity/t4632.rs` | fix 2 |
| `intercity/tests.rs` | `r.b` readers, the longhaul.json load, `long_trip_pull_by_destination_excess` becomes a resort test (far part only, no fade); one test that a country's pair moves only its residents' domestic trips |
| `app/src/game/marketRule.ts` | `Rule` (fix 4), `tailOn`, `directed`, `nearScale`, `Across.pullX`, `acrossOf`, `workSums`: the same changes |
| `checks/t1148-market-rule.mjs` | reads the rule from the registry only (no market_pull.json fallback); fix 4's block |
| `pipeline/longhaul.json` | `domestic` as above |
| `pipeline/market_pull.json`, `market_pull.py` | slimmed to the resort factor: `gamma`, `gamma_x`, `off`, `resorts`, `places` (resort excess only); `table` loses its rank part |
| `pipeline/market_resorts.py`, `market_resorts.json` | kept; docstring says resort factor, not pull |
| `pipeline/market_zones.py` | one `handover(d, rule)` helper; `Field.normalisers` as above, writing the domestic shares fix 1 needs; `_set_rule` keeps only the far resort weights; `assign_places` flattens `domestic` (near 778); `pull_rule()`, `build()` (near 620) copy the slimmed fields |
| `pipeline/longtrip_fit.py` | imports the helper; `Scenario` levels per country in the pair factor, read from longhaul.json's `domestic`; `fit_level` reports each country's own pair, the blend and Europe's (France's 300 km+ and the pairs); the pull knobs and gamma fits retire; `rates` adds km a person a day |
| `pipeline/test_longtrip_fit.py` | `Field(ex=...)` kept; pull tests become resort and level tests (levels (1, 1) give master; a country's levels leave trips abroad and other countries unchanged); the invariant test: the rule alone turns by under 0.25 per 1% and never rises |
| `pipeline/longhaul_fit.py` | writes `tail_onset_km`: check its rule stays valid |
| `tools/worker_allowlist.py` | `market_pull.py --dry` kept |
| docs | regional.md 5.1 (S curve, levels per country, "The long-trip pull" becomes the resort factor, Poland's line goes); demand-worldwide.md (the rule near 1296, the pull near 1305); demand-market.md (T-1603's fade); code-map.md (608-609); wiki/between-cities.md ("Big cities draw more than their size" becomes resort towns; its `{{pipeline/market_pull.json:...}}` fields must still exist); demand-plain.md (recheck); DECISIONS.md (S curve over the proposal, with the -0.94; resort list kept, with New York's 0.93; 300-700 kept, with the window table; levels per country and Europe as the open area); notes/rule-history.md |

**Deleted:** the big-city pull (scalerank fit, cap 3, the trim's 300 km and 0.5M-5M, the two hand entries, the fade's
two ends `phase_km`, China's `country_gamma` 0.6) and **Poland's near pull** (`near_gamma` {"PL": 0.2} in
market_pull.json; `pull_near_gamma`, `pull_near_gamma_of`, `PairRule.pull_near`, `pull_near_home` and their TS twins).
Copies of the handover after the build: three (Rust, TS held by t1148, one Python helper), from four.

**Order:** T-6716 lands -> this build in its own tree -> done command -> one market-only pass (`market_zones --full`,
about 2.3 h on 4 cores, a world job) -> after-check -> code and pass output land together; NYC figure diff beside it.
**Done command:** `npm run check --prefix trainworld/app`; `agent_cargo.py test --full`; `agent_cargo.py wasm`, then
`node trainworld/checks/t1148-market-rule.mjs`; `-m unittest` on `pipeline/test_longtrip_fit.py` and
`pipeline/test_survey_targets.py`; `tools/wiki_build.py`, then `wiki_build.py --check`; `checks/gates.mjs --change feature`.
**After-check (the pass's output):** `longtrip_fit.py --fit --levels --out DIR` (pairs, the four rows, France's bands,
Britain's row, the pairs, km, trips abroad); `fit_board.py measure US`, `JP`, `FR`, `GB`, `BR`; the rule-alone test;
`market_pull.py --dry` (319 places). A row outside the done-when goes to her with the numbers; no second pass planned.
**Changelog** (one raw item): fewer trips of 100-300 km in the US, Japan and Brazil, more in Europe; more past 300 km in
the US, Japan and Europe, fewer in Brazil; big cities no longer draw extra long trips; beach and resort towns still do.
