# T-5960 plan: the long-trip pull and the open-area border floor refitted on all-mode counts

**Held by her, 12-15 ~22:48** (a-2026-12-15-49): "i'd rather hold off on landing 0.72 ... itd be good to have the
starting reference point be what's on live ... we might actually want to effectively lower intercity travel in some
places." Nothing lands; more pairs first (research/intercity-pair-counts.md), and a fit rule that can lower trips too.

**Mid-build call, world data orch 22, 12-15 ~22:40 (t5960v):** write what `longtrip_fit.py --fit` gives on today's
code, gamma 0.72 and open_area_border 0.55. Her 12-12 yes (a-2026-12-12-80) approved the fit's rule and its result,
which was 0.74 on 12-12's code; the same rule now gives 0.72 (pass 2), a slightly smaller shift. Her 12-15 ~22:45:
"i think we can do 0.72." (then held, above) Only the two named
Rust tests' expected values change in sim/ (trainworld orch 20's OK); any other sim/ test that moves is reported.

Planner plan-t5960, 2026-12-11, read-only, against master 3d80e02b2. Nothing was run except log reads and six web
searches. World-data demand fitting: config values and target rows. No new controls. Revised the same day after
Neon's check (notes/T-5960-check.md, PASS WITH FIXES): all five fixes are taken, none disputed.

## Her answers (12-11)
1. **Tokyo - Osaka as an anchor?** Her 12-11: "i think leaving japan out since it fits is fine." So no: Paris - Lyon
   and Madrid - Barcelona set gamma; Tokyo - Osaka and Beijing - Shanghai are checks only.
2. **The exemption lists** (US, JP, GB, KR, RU, TR off; China 0.6; Poland 0.2): her 12-11 lean, "update other places
   like the US or korea or whatever when we do an entire US or korea refit": keep all of them here; each country's
   own refit revisits its entry. Dropping them is the one simpler model. Under floors-only their reason is gone, and
   US, Russian and Turkish far pairs would rise.

## Read first: the brief's rule is out of date
The brief says "the 11-12 at-or-under rule stays unless she changes it". She changed it on 12-09, for long trips
(DECISIONS.md, the three 12-09 lines on T-5957, T-5960 and T-5975/T-5976):
- national surveys and pair counts are **floors for long trips, never ceilings**;
- the pull is **fitted on corridors with fast rail** (Tokyo - Osaka, Paris - Lyon, Madrid - Barcelona, Beijing -
  Shanghai) and applied everywhere;
- **domestic trips only**: trips abroad stay as they are; China's level is left alone;
- and from the 12-09 handoff: no cut to long-trip totals until she decides.
Her 12-11 ("run beside") adds the cross-border pairs for the open-area floor, so trips abroad inside the open area
may rise; nothing here lowers them. This plan follows 12-09 plus 12-11. survey_targets.json already says the same
for France: `fr-emp-300-up` is stored as a floor (EMP counts voyages from 500 km), so France no longer caps gamma as it
did in T-3240 7.3.

## Simplest model and invariant
- **Invariant: every published long-trip figure is stored once, in `pipeline/survey_targets.json`, with its modes,
  day, scope and bound. A fit reads it only through `survey_targets.py`, and a row anchors a fit only when it counts
  all modes.** T-5976 already built this for band rows (`rows()` refuses a partial-mode row unless it is a floor).
  T-5960 adds pair rows to the same file and reader. No second targets table; T-3254-pairs.md becomes evidence only.
- **The fit, one sentence per knob:**
  - **gamma** is the least value at which every fast-rail corridor with an all-mode count sits at or above it.
  - **The window** stays 300-700 km unless that gamma would need more than the cap allows. It never starts under
    250 km (`near_km`): near pairs come from zone pairs that only a market rebuild recomputes.
  - **open_area_border** is the least value at which every open-area cross-border pair with a count sits at or
    above it.
  - Partial-mode rows are floors that are reported, never anchors.
- **Why nothing simpler works.** The knobs are already one number each. The only simpler move is dropping the
  exemption lists, which is open question 2 at the top (default: keep them). With the lists kept, Tokyo - Osaka and
  Beijing - Shanghai are checks only (China untouched).
- **Lost tools.** T-3240's fit scripts (scen.py, sc2.py, fit2.py, fr24fit.py) lived in scratch and are gone, which is
  why this task costs a rebuild. The evaluator is kept this time as `pipeline/longtrip_fit.py`.

## Which target rows are partial-mode (floors only, never anchors)
From T-3240 7.4-7.5, research/intercity/T-3254-pairs.md and the T-5957 sweep:
- **Rail only:** Berlin - Hamburg (a line count), Warsaw - Kraków, Warsaw - Tricity, Paris - Brussels,
  Amsterdam - Brussels.
- **Rail and air:** Berlin - Munich, Moscow - St Petersburg.
- **Rail, air and coach:** Madrid - Barcelona 30,650 and Madrid - Valencia 15,730 (CNMC observed; no car).
- **Air only:** Madrid - Lisbon, Copenhagen - Stockholm, Singapore - Kuala Lumpur.
- **Partial or estimated in other ways:**
  - Paris - Lyon: rail + 20%.
  - Istanbul - Ankara: high-speed rail + air.
  - Beijing - Shanghai: air plus a guessed rail share.
  - Hamburg - Munich: air x 2, a guess.
- **Dropped (no count at all):** Hechi - Nanning (seats on a timetable), Zurich - Milan 4,000 (a guess).
- **National rates:** China, Russia and Turkey (rail + air + a judged car share), and Poland (GUS overnight trips only).
- **Also floors:** the long-haul tail's FR24 air pairs (×0.6).
- **All-mode rows (can anchor):**
  - Rome - Naples (Cascetta 2010), Milan - Rome (rail ÷ 0.69), London - Paris (about 26k a weekday, T-809).
  - New York - Boston and New York - Washington (NEC FUTURE).
  - Madrid - Valencia 32,450: CNMC's modelled all-mode figure. The car share is modelled, so it gets medium
    confidence.
  - The survey band rows already in survey_targets.json.
- **Day:** every pair row is stored on the average day, both ways. T-3254's table compared the game's weekday with
  annual/365, which made the old ceilings about 17% loose. The evaluator converts with the sim's own day factor
  (`trip_bands --day average`), never a hand 1.17.

## Where all-mode counts come from (car is the hard part)
- **Fast-rail corridors (the gamma anchors):**
  - **Madrid - Barcelona and Madrid - Valencia:** CNMC INF/DTSP/269/25 has modelled all-mode totals per relation
    (Valencia's 32,450 is already cited; Barcelona's is in the same tables). Measured all-mode figures come from
    MITMA's phone OD (data.mitma.gob.es, district level, open). That is a large download: her yes first, or hand her
    the URL.
  - **Paris - Lyon:** the LGV POCL traffic study (Setec for RFF, 2011, the PDF T-3254 cites) models every mode. Its
    all-mode Paris - Lyon table is the anchor. Rail + 20% stays a floor.
  - **Tokyo - Osaka:** MLIT's inter-regional survey (Kanto - Kinki, all modes). A check, or an anchor if Japan's
    exemption goes.
  - **Beijing - Shanghai:** check only (China untouched).
- **Cross-border (the floor):**
  - **London - Paris:** about 26k a weekday all modes (T-809).
  - **Paris - Brussels** (rail 12-13k a day) and **Amsterdam - Brussels** (rail 4-7k): floors.
  - **Munich - Vienna:** ÖBB Railjet plus FR24 air, a floor.
  - **Zurich - Milan:** the Swiss ARE/BFS alpine and cross-border passenger survey (A+GQPV) counts every mode across
    the Alps. BFS publishes road crossings by country pair (74,300 people a day over the main ridge, 2021).
    All-mode, low-medium confidence.
  - **Country-pair floors:** Eurostat tourism demand gives overnight trips abroad by destination country, all modes.
- **Ruled out:**
  - **Copenhagen - Malmö:** too short for the market (the ground starts at 25-50 km). Øresund's 20,692 road crossings
    a day in 2024 are mostly commuters, which borders.json's 0.07 and the Europe plan's T-5549 check cover.
  - **ETISplus:** searched; no public NUTS-3 all-mode OD matrix was found. ESPON's matrix is country to country and
    has no car.
  - **German VP2030 Kreis matrices:** all-mode but from 2010. Whether they can be downloaded is unconfirmed.
- **Smallest test first:** CNMC's modelled Madrid - Barcelona and Madrid - Valencia, plus POCL's Paris - Lyon, against
  master's figures on the average day. Three rows, no new download. They show whether gamma has to move at all, and
  by roughly how much, before any cross-border research.

## Order of the refit
1. **Store the pair rows** (survey_targets.json, with source cards), each with `modes`, `day: average`, `scope`
   (domestic or international), `bound: floor` and `steps`. survey_targets.py gains a `pairs()` reader with the same
   refusals. A pair row anchors only when its modes are all.
2. **Evaluator, checked against master.** At master's own rule it must reproduce master's pair figures to the trip:
   the far pairs from market-rows.json and the rule at the place centres, and the near pairs from the rows' near lists.
   - Start from notes/T-3240/compare.py's `directed`, but it is out of date (Neon check):
     - It hardcodes 0.5 and ignores `border_floors` and closed borders. Take the border from `pipeline/borders.py`
       `long_factor` with borders.json (the one Python owner of the rule) instead.
     - It leaves out `near_gamma`, Poland's unfaded near pull (market_zones.py:252-253; sim corridor_file.rs:95-100).
       Add it as the sim does, or Polish pairs such as Warsaw - Gdańsk miss the 1.000 stop rule.
   - **A scenario figure** is master's figure times the scenario's place-level normaliser ratio. That is T-809's
     method, with each origin's departures kept.
   - **National domestic rates** are trip_bands' domestic output on master times the same ratios.
   - Stop rule: master's own rule must give ratio 1.000 on every row.
3. **gamma.** Find the least gamma that puts every anchor at or above its row. Only if the cap of 3 binds, try a window
   start between 250 and 300 km. China's factor (0.6), Poland's near pull (0.2) and the off list stay.
4. **open_area_border,** after gamma. Find the least value that puts every open-area cross-border row at or above it.
   Use the pairs under 300 km (no pull there) first, then the 300-700 km ones. gamma_x stays at 0.25: it comes from a
   home-against-abroad slope fit, which is relative, and abroad is otherwise untouched.
5. **Recheck once.** A higher floor sends some of each European origin's trips abroad, so its domestic pairs drop a
   little. Fit gamma again once with the new floor. If the second pass moves gamma, report both passes and stop. No
   third pass.
6. **The tail: not in this task.** Its fit is refused by survey_targets until the NHTS average-day rows exist (moved
   here from T-5976, which needs `nhts_long.py` run on the raw NHTS zip). Refitting it also moves trips abroad, which
   she wants left alone. That goes in a separate task, filed after this one: "long-haul tail on the average day, FR24
   pairs as floors".

## Which countries and pairs move (estimates from T-3240's tables, not run)
- **Paris - Lyon** (389 km) gets only 22% of the pull at the current window start. Lifting it from about 12-15k a day
  to the POCL all-mode level likely needs gamma about 0.8-1.0, or the window starting at 250 km.
- **Gamma reaches every non-exempt country's 300-700 km pairs:** Germany, France, Spain, Italy, Poland, India, Brazil,
  China (at 0.6 of gamma), and the rest.
  - Typical rise: about 1.3-2x on pairs with a big-city end.
  - Berlin - Munich: 9.1k to about 15-25k.
  - Madrid - Barcelona: about 28k to 35-45k.
  - Brazil's and India's 300 km+ rates rise unchecked (T-3240 7.5 flagged them).
  - Pairs under 300 km don't move (Berlin - Hamburg, Rome - Naples).
- **open_area_border:** Paris - Brussels (about 8k a weekday) against rail's 12-13k a day suggests 0.5 -> about
  0.65-0.7. That raises every long trip between two open-area countries by about 30-40%. London - Paris goes over its
  all-mode figure, which floors allow. Domestic long trips in Europe dip a few percent.
- **Unchanged:** the US, Japan, the UK, Korea, Russia and Turkey (exempt), and every trip under 250 km.

## What is hers
- **The size of the shift:**
  - gamma about 0.6 -> 0.8-1.0, or the window start moving: a big figure shift on every non-exempt country's
    250-700 km pairs.
  - The floor 0.5 -> about 0.65-0.7.
  - She sees a before/after table (pairs, each country's domestic 300 km+ and 100-300 km rates, trips abroad) before
    the world pass.
- **The anchors and the exemption lists:** open questions 1 and 2 at the top, built on their defaults until she
  answers.
- **The 12-11 brief's "at-or-under rule stays".** The orchestrator should confirm that 12-09's floors-only rule
  replaces it for long trips, as DECISIONS.md already says.

## The places that change
- `pipeline/survey_targets.json`: pair rows and their source cards.
- `pipeline/survey_targets.py#pairs#rows`: one reader for pair rows, with the same refusals for modes, day and scope.
- `pipeline/test_survey_targets.py`: a partial-mode pair row is refused as an anchor and read as a floor; every pair
  row cites a card.
- `pipeline/longtrip_fit.py` (new, kept): the evaluator and the fit of steps 2-5. It reads market-rows.json, the
  registry rule, trip_bands output and survey_targets pairs. `--write` sets the values below.
- `pipeline/market_pull.json`: `gamma`, perhaps `phase_km`. `pipeline/longhaul.json`: `open_area_border`.
- Tests that read longhaul.json and pin 0.5 move to the new value:
  - `pipeline/test_crossunit_borders.py#test_longhaul_open_area_and_border_floors` (its asserts at :281-285 and the
    matrix check at :294).
  - `sim/src/demand/intercity/tests.rs#pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed#legacy_registry_rule_without_open_area_keeps_eu_floor`.
  - `border_floors_override_open_area_in_rule_and_trip_prep` uses the test file's own `RULE` constant, not
    longhaul.json, so it stays.
- **Docs:**
  - docs/regional.md 5.1: the pull paragraph and the `b` line.
  - docs/demand-worldwide.md "The world market's long trips": the fitted-to sentence becomes floors and fast-rail
    corridors.
  - docs/demand-plain.md:66-67, written in words: "to half inside the EU, Schengen and the UK (London - Paris about
    30,000 a weekday)". Both the wording and the figure change.
  - The DECISIONS.md line, on her OK.
  - docs/data-register.md cells for the sources used or ruled out.
  - wiki/between-cities.md, written in prose with no template. ":7" has "about six times as readily" (exp(0.6 x 3))
    and ":11" has "Inside the open-border area it keeps half". Both get the new values, or a `{{...}}` template.
    Then rebuild wiki/read/between-cities.md with `wiki_build.py`.

## Readers (grep, master 3d80e02b2), one owner each
| Thing | Readers | Owner |
|---|---|---|
| `market_pull.json` gamma, phase_km | pipeline/market_zones.py:67, :128, :246-250, :252-253, :277; pipeline/market_pull.py:30; checks/t1148-market-rule.mjs:94-95; through registry `market.rule`: sim/src/demand/intercity.rs:79-83, sim/src/demand/intercity/corridor_file.rs:95-100, app/src/game/marketRule.ts:445, :450, :531, :566; prose: wiki/between-cities.md:7 | market_pull.json |
| `longhaul.json` open_area_border | pipeline/borders.py:70, :92 (`long_floor_matrix`, used by market_zones.py:240); sim/src/demand/intercity.rs:97-119, :235; app/src/game/marketRule.ts:60, :417; checks/t1148-market-rule.mjs:102-104; tests: test_crossunit_borders.py:281-285, :294, intercity/tests.rs:912-926, :955-967; prose: wiki/between-cities.md:11, docs/demand-plain.md:66-67 | longhaul.json |
| `survey_targets.json` | pipeline/survey_targets.py:14 (the one reader); pipeline/longhaul_fit.py:29; pipeline/test_survey_targets.py:9 | survey_targets.py |

## Deletes
- research/intercity/T-3254-pairs.md stops being a target table. A header line points to survey_targets.json, and the
  file stays as evidence.
- notes/T-3240/compare.py: its `directed` moves into longtrip_fit.py, and the notes copy goes.
- One-off scripts stay in the worker's scratchpad.

## What the player will see
Once the world pass ships:
- More long trips between big cities 300-700 km apart in most countries outside the US, Japan, the UK, Korea, Russia
  and Turkey (about 1.3-2x on pairs with a big-city end, more if she picks a stronger anchor).
- About a third more long trips between two European open-area countries.
- Nothing changes under 250 km. No new controls or text.
- One changelog item at the pass: "More long trips between big cities 300-700 km apart, and between European
  countries."

## Edit time and derived state
- **Edit time:** nothing changes. The values are config the market already reads, and nothing new runs per edit,
  preview or stop.
- **Derived state:** every zone file's normalisers are made from the rule, and the game reads the rule from the
  registry. The new values must therefore reach every zone file in the same freeze as the registry rule. If only
  Europe's join carries them, only European zone files are rewritten and the world mixes two rules (regional.md 5.1:
  "never mix"). So they ride Europe's final join only if that join's market step runs `--full`. Otherwise one
  market-only pass follows it.

## Cost of the worldwide market-only pass (measured)
- **The job:** `world_run.py step light_pass run --steps backup,market,trips,freeze`, the shape of the queued
  t4065-pull job.
- **Measured times:**
  - The market step (`market_zones --full`, every zone file) took 5,912 s on 4 jobs
    (artifacts/trainworld/light_pass/20261128-165803/done.json).
  - Local trips took 1,955 s (20261129-013616), and the freeze about 1 min.
  - Total: **about 2.3 h on 4 cores**, with no gate (the packs themselves don't change).
- **For comparison:** a country's `join --market-only` took 42 min for Japan's 41 ids and 63 min for Spain's 74.
- **Fold t4065-pull into the same pass.** Its hold ("light_pass skips packs with no res-9 copy") looks stale for these
  steps: `light_pass.Run.market` passes `--full` when no `--ids` are given, and `id_lists` feeds only the through,
  cross and gate steps. Neon's check confirmed it (light_pass.py:118-134, :167-172, :217-218), so the hold can be lifted
  for this pass.

## Landings, builders, estimates
1. **T-5960 L1, pair rows and sources** (Opus; about 60-70 min, like T-5547's 64-min count fetch). Store the pair rows
   and cards and add the `pairs()` reader and its test. Run the smallest test (three rows against master's figures),
   then the cross-border rows.
2. **T-5960 L2, the fit** (Opus: a plausible wrong answer survives quietly here; about 80-90 min).
   - Build longtrip_fit.py and pass the stop rule.
   - Fit gamma, then the floor, then one recheck.
   - Write the before/after table to `artifacts/trainworld/t5960/`.
   - Update the config, the three pinned tests (one Python, two Rust), the docs and the wiki prose.
   - Done command: `venv/Scripts/python.exe -I trainworld/pipeline/longtrip_fit.py --check` passes at master's rule,
     then `--write`.
   - Tests: `venv/Scripts/python.exe -m pytest trainworld/pipeline/test_survey_targets.py
     trainworld/pipeline/test_crossunit_borders.py`, and `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
     --demand`.
   - Fixture: master's market-rows.json and registry. No game runs.
3. **Her look at the table.** Then the world pass: the orchestrator's queue job, about 2.3 h on 4 cores, after
   Europe's join.
4. **Separate task, filed later:** the long-haul tail on the average day, with the NHTS rows and the FR24 pairs as
   floors.

VERDICT: simplest. It adds pair rows to the survey-targets file and reader T-5976 built, and fits each knob as the
least value meeting all-mode floors. The one simpler model, a single pull with no country lists, is hers to choose.
