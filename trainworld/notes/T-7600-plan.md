# NOT AGREED. A DRAFT. DO NOT BUILD OR SCHEDULE.

Her words, 12-23 21:10: "this plan does not feel settled to me ta all. please stop sending it." The hand-over to the
world data orchestrator is withdrawn. The text below passed its plan check as a piece of engineering, but the design
is not hers yet: it undershoots reality in named places (notes/T-7600.md, "Where the plan undershoots reality, and
why"), and she has not said the design is settled.

# T-7600 plan: a country's domestic trips over 300 km from one rule

Third writing, 12-23 21:00, by the T-7600 planning session; its second check passed with fixes, which are in
(notes/T-7600-check.md). The first draft also moved shorter long trips (withdrawn
on her 20:40 message); the second failed its plan check (notes/T-7600-check.md) because the computed level was
undefined or in the thousands in about twenty countries. This one caps the level. Her calls: the table at the top of
notes/T-7600.md. Findings and figures: the same file, "Planning session, 12-23". Scripts and outputs:
artifacts/trainworld/scratch/t7600/ (farlevel.py and cap.py are this plan's table; reviewers' runs in check2/ and
plancheck/; the code inventory in build/report.md). Everything was worked out at the place centres from the rows on
master; no solve, no rows build and no game run was made for this plan.

Unit: one-way domestic trips over 300 km, straight line between place centres, all modes, per 1,000 residents on the
average day, the holiday tilt in.

## Decided (her words, 12-23; full rows in notes/T-7600.md)

- The fit should not be shaped by the US and Japan setups: "we should maybe rework some of these things completely".
- The game need not match real travel where people can't travel but would with trains everywhere.
- "yeah i meant a coutnrys domestic total doesn't depend on trips abroad."
- Crowding must not scale a country's total: "we should make the crowding effect not able to scale the total amt of
  domestic long trips tho within a country".
- A country's trips over 300 km = a world number x income factor x far share, with "a flat 1.2x on all this": "in
  concept this looks great to me".
- The far kind takes the whole change, the near kind is left as it is ("ok.", 20:25): "i dont wanna introduce full
  extra degrees of freedom if we can avoid it".
- Shorter long trips are **not** moved wholly inside the country (20:40: "i dont think we want that"); only trips
  over 300 km change ("ok.", 20:55, to that question).
- Holiday places (Jeju, Florida, Gold Coast) are a later piece. Income by region: a lean against; out.
- She does not mind the curve-smoothness limit: "idrc about smoothness".

Not hers yet (asked 12-23 21:05): the cap, which means no country rises; and whether this is published with the
trips abroad switch or before it. Not in this plan: any change to trips of 25-300 km (an idea for its own task is
written up in notes/T-7600.md, "Does the system have her property").

## The fault, checked in code

Today (docs/regional.md 23-52; `sim/src/demand/intercity/market.rs:374-378`; `pipeline/market_zones.py:319-342`):

    near = kR x g_i x near_curve(d) x a_j
    far  = kT x (1 + pull_j) x t_i x far_curve(d) x ta_j x rel      t_i = sum of pop x Rt x s x u^0.503 / 1.2413 / zone_nt

1. `zone_nt` is a sum over the whole world, foreign places in at a border weight, so the part of a resident's far
   budget that stays in the country depends on what lies abroad: France keeps 12%, Japan 40%, the US 72%.
2. The far budget carries the home cell's crowding (u^0.503): Japan's is 1.81 times an equal-income country's.
3. `kT` (`pipeline/longhaul.json:32-44`) repairs both with hand-fitted numbers: 2.001 (US), 1.833 (Japan), 3.899
   (Europe's open area), 1.917 for everyone else (the US-Japan average), and tonight's interim 1.3 for seven countries
   and 1.2 for Japan (commit 506280699). A country nobody fitted inherits two other countries' geography.
4. Against real figures: China 10.2 against 5.3, Japan 8.4 against 4.8, India 5.6 against about 2.2, Turkey 8.3
   against 3.8, Mexico 7.4 against about 3.0.

## Simplest model and the invariant

Nothing in the game's formula changes. The far level `kT` stops being fitted by hand and is worked out for every
country from one rule, with a cap:

    far share F_c  = people-weighted mean, over the country's residents, of the share of fellow residents past the edge
                     (place centres; own place counted in the denominator; edge soft from 240 to 360 km)
    rule total     = 14.4 x s_c x F_c per 1,000 residents a day      (s_c: the people-weighted income factor)
    kT_c           = min(2, max(0, rule total - near part) / far part at level 1)     and 2 where the far part is 0

Near part and far part are the country's domestic trips over 300 km of each kind, summed over its place pairs at the
centres (the game computes pairs over 250 km there, `market.rs:436-443`), each pair with its tilt, the near kind at
its level from longhaul.json, the far kind at level 1. The near kind keeps today's sharing and its four levels (0.856,
0.910 US, 0.802 Japan, 1.149 Europe's open area).

**Why a cap, and why 2.** Where today's sharing sends nearly all of a country's far trips abroad, or its far pairs sit
just past 300 km where the far kind is barely switched on (`market_zones.py:124-128`: the handover is 0 at 300 km and
0.02 at 320), reaching the rule would take a level of 100 (Sweden), 917 (Norway), 2,374 (Czechia), 8,171 (Taiwan), or
a division by zero (Switzerland, Ireland, Slovakia, Croatia). Such a level puts thousands of trips on the one pair
that happens to be far enough (Taipei-Kinmen 557 to 17,693 a day), and in Australia and Canada it puts 2 to 5 times
the counted trips on trunk pairs (Sydney-Brisbane 26.0 thousand against 10.4 counted; Toronto-Montreal 17 to 82
thousand) because the game holds those countries' far trips on few pairs. 2 is about today's default (1.917) and just
above what the best-measured large countries need (US 1.66, Russia 1.95). With it no country rises by more than 4%.

**Invariants.** (1) For every country whose computed level is under the cap (24 of the 99 countries over 3M people,
with 5.3 of the 6.6 billion people in them), domestic trips over 300 km equal 14.4 x s_c x F_c; that total does not
depend on trips abroad, a border weight, or crowding. (2) A capped country is below its rule total and within 4% of
0.5.1 before the dampening, except Europe's open area, which loses its 3.899 (France -15%, Italy -16%). (3) Trips
abroad do not move (a level acts only where both ends are in one country, `intercity.rs:175-177`). Pairs of places
250-300 km apart hold no far kind. Pairs under 250 km are summed zone by zone (`build.rs:547-570`) and hold a trace of
far kind from zone pairs over 300 km: at level 2 at most 0.015 trips per 1,000 (Uruguay; Saudi Arabia 0.008, the
rest 0.003 or less), and this landing changes it by at most 0.0006 (the second check's leak2.py; China, India, the US,
Indonesia, Pakistan and Russia not run).

**The rule a player could follow:** a country's long trips over 300 km are set by its income and by how much of it
lies far from its people. Exceptions: (a) the cap: keep, it is what stops the cases above. (b) where the near kind
alone is over the rule the total stays over (Greece 5.3 against 3.2; Paraguay, Honduras): keep, cutting them needs a
second number. (c) the four fitted far levels and the eight interim ones: drop, in this landing.

Why this is the simplest that works (each alternative was run; T-7600.md has the tables):
- A home-only far kind with no normaliser, or with its own: the same country totals and nearly the same pairs (0.4% of
  far trips on a different pair in Poland, 2.7% China, 3.8% US, 5.8% Japan), but new row fields and game code in
  about ten places. A level is a plain multiplier after the sharing, so a computed level does the same with none.
- Solving only where the far kind is switched on enough (the check's suggestion: people-weighted handover at least
  0.2) stops the division by zero and the thousands, but leaves Austria at 112, Sweden at 121, Canada at 9.6 with the
  pair rises above. The cap covers both causes with one number.
- One number per country on every trip over 300 km of both kinds; a distance falloff in the far share; income by
  region; crowding dropped at the origin; the near kind moved inside the country: each out, T-7600.md.

VERDICT: simplest

## What gets re-tuned

| Constant | Now | After | From |
|---|---|---|---|
| far level | 1.917, 2.001 (US), 1.833 (Japan), 3.899 (Europe's open area); interim 1.3 (seven countries), 1.2 (Japan) | none by hand; kT_c per country from the rule, at most 2 | the rule |
| world number | none | 14.4 per 1,000 a day | 12 on twelve countries with a real figure (11.6 at the plain fit, far.py), x her 1.2 |
| edge of "far" | none | soft, 240 to 360 km | check2: Korea's far share is 0.20 at 270 km and 0.02 at 330 with a hard edge |
| cap | none | 2 | above |
| near levels, R, Rt, curves, income power 0.7, crowding powers, tilt, resort factor, border factors | | unchanged | |

## What it does (farlevel.py, cap.py; the after-check holds the real figures)

On the rule (level under the cap):

| | real | 0.5.1 before the dampening | after | far level (was) |
|---|---|---|---|---|
| China | 5.3 (4.6-6.3) | 10.2 | 6.1 | 0.76 (1.917; 1.3 tonight) |
| India | about 2.2, a guess | 5.6 | 3.1 | 0.72 (1.917; 1.3) |
| US | 10.2-14.2 | 15.0 | 13.6 | 1.66 (2.001) |
| Indonesia | about 1.6, a guess | 5.3 | 3.7 | 1.16 (1.917; 1.3) |
| Pakistan | about 1.5, a guess | 3.8 | 1.5 | 0.46 (1.917; 1.3) |
| Brazil | about 2.6, a guess | 6.8 | 5.1 | 1.15 (1.917) |
| Russia | 4.2 | 8.7 | 8.7 | 1.95 (1.917) |
| Japan | 4.8 | 8.4 | 6.1 | 1.15 (1.833; 1.2) |
| Mexico | about 3.0, a guess | 7.4 | 4.5 | 0.74 (1.917) |
| Egypt | none | 4.0 | 1.6 | 0.45 (1.917; 1.3) |
| Turkey | 3.8 | 8.3 | 6.4 | 0.93 (1.917) |
| Germany | 6.5 | 7.9 | 6.5 | 1.14 (3.899) |
| Britain | 2.4 | 3.9 | 3.3 | 1.63 (3.899) |
| Spain | 7.0 | 10.7 | 7.9 | 0.34 (3.899) |
| Colombia | none | 4.9 | 3.2 | 0.71 (1.917) |

Also on the rule: Bangladesh -31%, Philippines -25%, Afghanistan -22%, Peru -14%, Iran -12%, Vietnam, Iraq, Morocco
about 0.

Capped (the rule asks for more; the level is 2):

| | real | 0.5.1 before the dampening | after | the rule | level the rule would take (was) |
|---|---|---|---|---|---|
| France | 7.3-8.6 | 8.7 | 7.4 | 7.8 | 2.52 (3.899) |
| Italy | none | 6.3 | 5.3 | 6.9 | 5.11 (3.899) |
| Korea | 2.2 without Jeju | 1.6 | 1.6 | 1.7 | 2.48 (1.917) |
| Canada | 5.0 | 3.9 | 4.0 | 9.5 | 9.58 (1.917) |
| Australia | 8.2 | 3.6 | 3.7 | 9.5 | 6.89 (1.917) |
| Thailand | none | 2.8 | 2.8 | 3.8 | 3.83 (1.917) |
| Poland | none | 3.7 | 3.6 | 4.1 | 14.2 (3.899) |
| Sweden | none | 2.7 | 2.6 | 5.8 | 121 (3.899) |
| Norway | none | 2.2 | 2.2 | 6.7 | 917 (3.899) |
| Greece (level 0, not capped) | none | 5.3 | 5.3 | 3.2 | 0 (3.899) |

75 of the 99 countries over 3M people are capped (1.27 billion people): all within +4% and -4% of 0.5.1 before the
dampening but France and Italy. By distance: China 4.0 at 300-700 km and 2.1 past 700 km (real x 1.2: 3.7 and 2.6);
Japan 4.8 and 1.3 (4.2 and 1.6). Beijing-Shanghai about 21 thousand a day both ways (real about 50, of which 23.6 by
air is published; about 37 in 0.5.1 tonight).

## Known weak points

- Australia stays at under half its real figure (3.7 against 8.2) and its counted pairs at 0.6-0.7 of real;
  Canada at 4.0 against 5.0. The rule alone would overshoot their pairs 2 to 5 times. Their far trips sit on too few
  pairs in the game; that is the holiday-places piece's ground, not a level's.
- The rule sits above real in Russia and Turkey (and the guesses for Indonesia, Brazil, Mexico). Her 12-23 reminder
  covers that.
- All of a country's cut lands on the far kind: China ends 8% over her target at 300-700 km and about 20% under past
  700 km; trunk pairs between China's biggest cities come out at 30-80% of real (hers to accept, asked 20:07).
- The far share depends on the edge in mid-size countries (Britain, Germany); the soft edge takes the worst out.
- kT_c of an uncapped country moves when a border weight moves (its total does not).

## The tie to trips abroad (T-6730)

`pipeline/border_fit.py:223-226` reads `[kR, kT]` from the registry's rule and uses kT in `lift_room` (156-164) and in
today's legs at home (239). A computed kT_c must reach neither. The trips abroad session's answer (12-23 20:50): its
fit keeps today's four far numbers as its own stored numbers, which its landing A1 (T-7577) does anyway. **So T-7577
lands first, and it pins `self.kT` where border_fit.py reads it from the registry (line 226), which covers every
use (`lift_room`, and lines 239, 379, 494).** T-7577's brief and T-6730-plan.md:103 should say so. If it is not in when L1 is briefed, L1 stops
and reports. Master's fit already reads tonight's interim 1.3 and 1.2 (506280699 did not touch border_fit.py), which
T-7577 also undoes. Nothing else ties the two plans: no game code here, so no dependence on T-6730's landing E; its
landing F checks domestic trips against the tree just before F. Publishing: asked of her (same update as the trips
abroad switch, her 18:35 words, or earlier on its own now that neither fit reads the other's numbers).

## Landing (one, its own task under T-7600)

| | Owner | What | After | Builder minutes | Runs |
|---|---|---|---|---|---|
| L1 | world data | `pipeline/far_rule.py` (new) writes `pipeline/far_levels.json`; `market_zones.domestic_rule` reads it; the four fitted far levels and the eight interim ones go; tests, docs; then rows, corridor file, demand WASM, freeze | T-7577 | 120, then about 30 for the after-check | far_rule.py a few minutes on one core; every row 7-8 min on 2 cores; corridor file 10 s; a freeze |

Opus. One player-facing change.

### L1 in detail
- **`pipeline/far_rule.py`**, the one writer of **`pipeline/far_levels.json`**: `{"world": 14.4, "edge_km": [240, 360],
  "cap": 2, "made_from": <hash of the rows' level-free columns, the near levels and attractions.json>, "countries": {cc: {"income",
  "far_share", "rule", "near", "far_at_1", "level", "capped"}}}`. It uses `longtrip_fit.Market` (rows, distances,
  `directed`, `m.tilt`, `m.tour`) with the far level set to 1 and the near levels from longhaul.json, never from the
  registry (a level of 0 in the registry must not feed a division). It needs only the rows' level-free columns (`g`,
  `t`, `a`, `ta`, `inc`, `px`, `pop`), which a rows build with unchanged zone files does not alter.
- `far_rule.py --check` recomputes and reports drift against the stored file (any country's level off by more than
  1%); `longtrip_fit.py --check` (573-578) stays a plain comparison of registry and config files. The world data
  orchestrator runs `far_rule.py` and then the rows after any run that rebuilds zone files (`register.py --market`,
  `light_pass`, a world run's heal step); a partial rows build keeps working because the rule's hash changes only
  when the stored file does (`market_zones.py:709-765` `plan_rows`).
- `pipeline/market_zones.py:131-140` `domestic_rule` writes `domestic_by_country[c] = [near level of c, level of c]`
  for every country in far_levels.json, the open area's near level with the cap for an open-area country without rows
  (Liechtenstein), and `domestic = [0.856, 2]` (the near default and the cap) for any other. No
  import of far_rule or longtrip_fit into market_zones: it reads the json.
- `pipeline/longhaul.json` `domestic`: near levels only (`default` 0.856, `US` 0.910, `JP` 0.802, `open_area` 1.149
  with its country list); the eight interim entries go. Readers to change with it: `market_zones.domestic_rule`;
  `sim/src/demand/intercity/tests.rs:913-935` (its own flattening into `[f64; 2]`: it reads the registry's rule or
  builds the pairs from near level and far_levels.json); `checks/t1148-market-rule.mjs:102-115` (its third compare
  takes made-up levels, one of them 0 and one 2, so it still tests that levels act alike in app and sim: 4 PASS
  lines). The skip lists at `market_zones.py:803`, `longtrip_fit.py:573`, `test_longtrip_fit.py:22` need no new key:
  nothing is added to longhaul.json.
- Output for her: `artifacts/trainworld/review/t7600-far-rule.csv`, every country: people, income factor, far share,
  rule total, total on master, near part, far part, level, capped or not.
- Tests (`pipeline/test_far_rule.py`): the far share of a two-place toy country; the soft edge at 240, 300, 360 km; level
  0 when the near part is over the rule; the cap when the far part is 0 or tiny; invariant (1) on China, the US and
  Japan from the rows; a changed border weight in a toy field changes an uncapped level and leaves the total.
- Docs in the same change: docs/regional.md 23-52 and 82, docs/demand-worldwide.md 1325-1352, docs/demand-plain.md
  50-70, docs/code-map.md 624 and 630-632, docs/world-run.md (the market step: run `far_rule.py` before the rows), wiki/between-cities.md lines 5 and 34 and its built copy (player text, hers
  to review; draft below), DECISIONS.md (a new line: the rule sets a country's domestic total over 300 km up to the
  cap, superseding 12-09's "floors, never ceilings" for these trips; 506280699's interim levels are gone), a
  changelog item (draft below).

Who runs what: the builder runs the unittest line, `longtrip_fit.py --check`, `agent_cargo.py test --demand`, t1148,
market_check.py, `border_fit.py --dry`. `tools/worker_allowlist.py` refuses a worker `far_rule.py` (the landing adds
its line), `market_zones.py --rows`, `freeze.py`, `checks/smoke.mjs` and `purpose_fit.py`: the world data
orchestrator runs those, and the builder's tests run `far_rule` as a module on the rows on master.

## Deletes (all in L1)

- `longhaul.json`: the far numbers of `default`, `US`, `JP`, `open_area`, and the eight interim entries.
- `pipeline/longtrip_fit.py`: `fit_level`, `europe_pair`, `fit_levels` (405-531) and what only they use: `--fit`,
  `level_table`, `level_groups`, `domestic_by_group`, `national_rows`, `band_parts`, `group_rates`, `as_total`,
  `spread`, `at`, `group_of`, `members`, `LEVEL_BANDS`, `TRUST`, `SIDES`, `MIN_DAY`, `MIN_VOTES`, `VOTE_KM`, their
  docstring lines, and `--fit` in `tools/worker_allowlist.py:61`. The builder
  greps each name first and keeps any with another reader, naming it in the report.
- `test_longtrip_fit.py:154-177` (`fit_made_at` and the two tests after it). Lines 60-153 (`StopRule`, `Levels`) stay.
- `test_longtrip_fit.py:180-206` `CurveInvariant`. What it held up: T-6732's promise that each fitted level pair keeps
  the 300-700 km handover smooth on the US's mean row (log slope turning under 0.25 per 1% of distance; [0.856, 1.2]
  already failed it at 0.268). Computed far levels from 0 to 2 beside near levels near 0.9 cannot all hold it, and
  her 12-23 "idrc about smoothness" covers the limit. The handover itself stays in the curves. Invariant (1) as a
  test takes its place.
- `pipeline/longhaul_fit.py` stays: `tools/demandview/helper.py:14, 18, 136` and `test_survey_targets.py:298-317` read it.

## What the player will see

- Fewer domestic trips over 300 km in China (-40% against 0.5.1 before the dampening), India (-44%), Pakistan and
  Egypt (-60%), Mexico (-39%), Colombia (-35%), Indonesia (-31%), Japan and Spain (-27%), Brazil and the Philippines
  (-25%), Turkey (-23%), Germany (-18%), Italy (-16%), Britain and France (-15%), the US (-10%).
- Against the game as it is tonight (with the dampening), the eight dampened countries move less: China 8.0 to 6.1,
  Japan about 6.2 to 6.1, India about 4.4 to 3.1.
- Also lower: Bangladesh (-31%), Afghanistan (-22%), Peru (-14%), Iran (-12%). Every other country within about 4% of
  where it is (Austria -4.2%, Oman +4.3% of almost nothing). Nothing else moves: trips under 300 km, trips abroad,
  local demand.
- Draft for wiki/between-cities.md line 5 (hers to reword): "How many long trips a country makes inside its borders
  depends on its income and on how far apart its people live."
- Draft changelog item: "China, India, Japan, Mexico and some other countries have fewer long trips over 300 km inside
  the country."

## Not asked for

Nothing is added to the interface. The csv is a review file, not in the game.

## Edit time and derived state

- Edit time: ok. No game code changes; the numbers act where rows and the corridor file are built.
- Derived state: `pipeline/far_levels.json`, one writer (`far_rule.py`), worked out from the rows' level-free
  columns, the near levels and attractions.json (the tilt). It must be rewritten when a country's zones are rebuilt,
  when a border weight inside `zone_nt` moves, or when attractions.json moves; `far_rule.py --check` reports drift
  and the world data orchestrator's rows step runs it. Storing it (as border_factors.json is stored) is simpler than
  recomputing inside the rows build, which would read the rows from before the change and force every row on each
  market step.

## Limits

Removed: `CurveInvariant` (above, with what it held). No stop rule uses a fixed speed or memory number. No track rule,
refusal or penalty is touched.

## Goals

The task is tagged D6 ("Commutes and everyday trips across a border match real counts where they exist"), which this
plan does not touch (it stays open, held by T-7577 and T-6730); no goal in GOALS.md's demand list names domestic long
trips. Goals: none further away (D2's hover figures move with the trips; D3, D5 untouched).

## Done when (set before the first run)

On the rebuilt rows, with master's figure beside each in the same run (`far_rule.py --report` prints 1-3 and 7 from
the rows it is given; the builder writes that flag):
1. For every uncapped country with a level above 0, domestic trips over 300 km (tilt in) equal 14.4 x s_c x F_c
   within 1%.
2. In every country, legs abroad equal master's within 0.01%, and domestic trips of 25-100 km and 100-300 km equal
   master's within 0.1% (`longtrip_fit` `rates`; the trace of far kind in near pairs changes by at most 0.0006 per
   1,000).
3. No capped country's domestic trips over 300 km are more than 5% above master's before the dampening
   (506280699's parent levels), and the csv matches this plan's two tables within 5% on the totals and 10% on the
   levels (farlevel.py used the same definitions).
4. Every level is finite, between 0 and 2 (`Rule::ok`); `far_rule.py --check` reports no drift;
   `longtrip_fit.py --check` passes.
5. `test_far_rule`, `test_longtrip_fit` (what is left), `test_border_fit`, `test_survey_targets`; the demand Rust tests;
   `checks/t1148-market-rule.mjs` with 4 PASS lines; `checks/market_check.py` 0 problems; `checks/smoke.mjs`
   (orchestrator). Master's result for each existing check is recorded by the builder before its first edit.
6. `border_fit.py --dry` gives the same tables before and after the landing, both runs with T-7577 in (its output
   also prints timings: compare the tables only).
7. Reported, not a gate: Japan's 67 MLIT pairs and the US's 985 NextGen pairs of 300 km+, weighted miss against
   master's (0.50 and 0.98 by dist.py's method); Sydney-Brisbane, Melbourne-Sydney, Toronto-Montreal, Taipei-Kinmen,
   Vienna-Innsbruck, Beijing-Shanghai before and after; `purpose_fit.py`'s Japan gate (orchestrator; it read 0.75 on
   the interim levels).
8. The orchestrator's figure diff on the real NYC save at landing (CLAUDE.md's budget row "Trip figures, sim"),
   beside the landing, not blocking it.
9. Before the freeze: her look at `t7600-far-rule.csv`.

Commands (from C:\Users\anita\projects\maps):

    venv/Scripts/python.exe -m unittest test_far_rule test_longtrip_fit test_border_fit test_survey_targets   (in trainworld/pipeline)
    venv/Scripts/python.exe trainworld/pipeline/longtrip_fit.py --check
    venv/Scripts/python.exe trainworld/pipeline/border_fit.py --dry
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand
    node trainworld/checks/t1148-market-rule.mjs
    venv/Scripts/python.exe trainworld/checks/market_check.py
    venv/Scripts/python.exe trainworld/pipeline/far_rule.py            (orchestrator, or the builder once allowlisted; --check, --report)
    venv/Scripts/python.exe trainworld/pipeline/market_zones.py --rows          (world data orchestrator, 2 cores)
    node trainworld/tools/corridor_file.mjs

Fixture: the tests use the rows on master and toy fields built in the test; no scene or save is needed. If
invariant (1) does not hold within 1% on the rows in 2 runs, stop and report the country and the three sums.

## Acks due to her

1. The cap: no country rises; Australia and Canada stay where they are, below their real figures. Her "okay yeah."
   21:05. Still to tell her: in the 75 capped countries (1.27 billion people) the domestic total over 300 km keeps
   depending on trips abroad as it does today; her rule that it should not holds in the 24 on the rule (5.3 billion).
2. Publish order against the trips abroad switch: not this plan's question (her 21:05); the orchestrators' and hers.
3. Beijing-Shanghai at about 21 thousand a day (asked 20:07; open).
4. France -15% and Italy -16%: Europe's fitted 3.899 goes and the cap is 2.
5. DECISIONS.md: the rule sets a country's domestic total over 300 km, replacing 12-09's "floors, never ceilings" for
   these trips.
6. The wiki line and the changelog item, as drafts for her to reword.
7. The task's goal tag (D6) does not fit; the orchestrator's to fix.

## Production files

New: `pipeline/far_rule.py`, `pipeline/far_levels.json`, `pipeline/test_far_rule.py`. Changed: `pipeline/longhaul.json`,
`pipeline/market_zones.py`, `pipeline/longtrip_fit.py`, `pipeline/test_longtrip_fit.py`,
`sim/src/demand/intercity/tests.rs`, `checks/t1148-market-rule.mjs`, `tools/worker_allowlist.py`,
`app/src/game/registry.json`, `app/src/game/market-rows.json`, the docs and wiki files named above, `DECISIONS.md`.
Shared with T-6730's landings A1 and G: `border_fit.py` (read only here), `longtrip_fit.py`, `market_zones.py`, the
docs: one writer at a time.

## Estimate and builder

One landing: 120 builder minutes plus about 30 for the after-check, Opus, world data. Runs: `far_rule.py` a few
minutes on one core; every row 7-8 minutes on 2 cores (tonight's figure); the corridor file; the demand WASM
(longhaul.json is compiled in for the open area and border defaults); a freeze.
