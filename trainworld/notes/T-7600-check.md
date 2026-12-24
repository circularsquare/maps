# T-7600 plan checks

## First check, 12-23 20:55, on the second writing of the plan (commit a30db4798): CHECK: FAIL

A fresh reviewer following docs/orchestrator/plan-check.md. Its report, unchanged, follows. The third writing of the plan (21:00) answers its twelve fixes: the level is capped at 2 (fix 1, by a cap in place of its suggested threshold, because the threshold left Austria at 112, Sweden at 121 and Canada at 9.6 with pair rises of 4 to 10 times); the levels live in pipeline/far_levels.json with one writer and a drift check (2); invariant and done-when reworded (3); the missed readers, the narrowed deletes, t1148, the method, the border fit's dry run, who runs each command, the corrected counts and the pair figures, the release order as a question to her, and 120 minutes (4-12).

# Plan check: T-7600 (notes/T-7600-plan.md)

Read-only, 12-23, on master a30db4798. Paths are relative to trainworld/. My scripts and outputs are beside this file
(small.py, leak.py, soft.py, hand.py; each under 20 s, one core, nothing written to the repo). leak.py's output is
quoted below; it was not saved. My runs leave the tourist tilt out unless said; the levels marked "farlevel" are the
planner's own (farlevel.json, tilt in).

## 1. Simplest

simpler exists: keep the rule, but store the computed levels in one generated file that `domestic_rule` reads, as
border_factors.json already does for borders. Do not work them out inside every rows build.

No simpler game-side model found: a far level is a plain multiplier and needs no game code. True on master:
- `sim/src/demand/intercity/market.rs:374-378` (`bt * ... * tail`), `intercity.rs:175-177`, `Rule::ok` 158-172 (finite, >= 0,
  no upper limit); `marketRule.ts:477`.
- `g`, `t` hold no level: `build.rs:322-337`. Levels are in `dep` (`build.rs:269`) and in `near` (`build.rs:547-570`).

Why working it out inside `assign_places` is worse than storing it:
- **It reads the old rows.** `assign_places` runs at `market_zones.py:992`; zone files are written after it (1010-1016), rows
  after that (1023-1042). `Market()` loads market-rows.json and the registry at construction (`longtrip_fit.py:112-128`).
  For `--rows` with unchanged zone files this is fine: the level-free columns are the same before and after, so there is
  no circularity and one build is enough. For any run that rebuilds zone files (`register.py --market`, `light_pass`,
  the world run's heal step) the levels come from the rows before the change, and a new zone or country is missing.
  "There is no second place to refresh" is then false: it takes a second rows build.
- **It ends the partial rows build.** `plan_rows` hashes the whole rule (712) and redoes every row when it changes (726).
  Any rebuilt zone moves its country's `g`, `t` or `pop`, so its kT_c, so the hash. Each world-run market step
  (`world_run.py:1408-1424`) would redo every row (7-8 min) where today it redoes only the reachable ones (T-929),
  plus the minutes far_rule.py needs, mostly `place_tour` parsing every zone file.
- **Import loop.** market_zones -> far_rule -> longtrip_fit -> market_zones (`longtrip_fit.py:32`). Run as a script,
  market_zones is `__main__`, so a second copy of the module loads.
- **`longtrip_fit.py --check`** compares the registry with `domestic_rule(RULE)` (573-578), so it would run the whole
  far rule each time.

Rule: "a country's long trips over 300 km are set by its income and by how much of it lies far from its people".
Exceptions: (a) near kind already over the rule, stays over: keep. (b) old levels: drop. (c) **missing from the plan:**
countries that only just reach past 300 km (question 6, A).

Old system: the four fitted and eight interim levels are deleted in the landing. Good, apart from the 1.917 noted in 6 D.

## 2. Edit time

edit time ok. No game code changes; the levels act in the rows and the corridor file.

## 3. Derived state

derived state: the far levels per country, which must be refreshed when any zone of that country is rebuilt, when a
border weight in `zone_nt` moves, or when attractions.json moves (the tilt). Stored in a generated file with one writer
and a drift check, this is manageable. Recomputed inside the rows build it is stale by one run and forces full rebuilds
(question 1).

## 4. What the player sees

visible: large rises the plan does not list, some of them silly, and phantom "elsewhere" trips.

Trips over 300 km, farlevel.json, rule over 0.5.1 before the dampening, countries the plan's "What the player will see"
leaves out: Oman x130, Taiwan x25, Czechia x4.4, Hungary x3.9, Austria x3.4, Cuba x3.2, Kazakhstan x3.1, Turkmenistan x2.6,
Laos x2.5, Portugal x2.5, Bulgaria x2.4, Nigeria x2.4, Malaysia x2.3, Uzbekistan x1.9.

Pairs, both ways a day, levels in the registry now -> plan (soft.txt, no tilt):

| Pair | km | now | plan |
|---|---|---|---|
| Taipei - Jincheng (Kinmen island) | 320 | 557 | 17,693 |
| Lisbon - Madeira | 969 | 148 | 5,748 |
| Muscat (As Seeb) - Salalah | 852 | 33 | 4,436 |
| Vienna - Innsbruck | 420 | 1,543 | 13,574 |
| Stockholm - Skane | 476 | 1,999 | 19,894 |
| Toronto - Montreal | 506 | 17,380 | 82,418 |
| Melbourne - Sydney | 702 | 18,849 | 72,836 |
| Sydney - Brisbane (counted 10.4k, all modes) | 730 | 6,732 | 26,012 |
| Melbourne - Brisbane (counted 6.8k, all modes) | 1,372 | 3,764 | 14,545 |

The two counts are from notes/T-7600.md, "Pairs against counts". So Australia's total comes near its real figure while
these two counted pairs go to 2.1-2.5 times theirs. The acks name the national rises, not this.

"Elsewhere" is shown to the player (`app/src/ui/inspector/CityInspector.tsx:79`; `market.rs:520`, `selection.rs:403`: `dep` minus
known trips). `dep` scales the zone's whole domestic far share by kT_c (`build.rs:269`), including cells with no zone.
Nicaragua's departures go 19.5 -> 26.0 per 1,000 a day, Taiwan's 101.1 -> 103.9 when the rule asks for 0.74 more.

## 5. Limits

limits: ok. `CurveInvariant` is removed and the plan says what it held; her "idrc about smoothness" covers it. No fixed
speed or memory number, no track rule, no refusal.

## 6. Gaps

gaps: A to I.

**A. kT_c is not well defined for every country, and explodes in many.** The rule total counts people from 240 km (soft
edge). The far part exists only past 300 km and starts at zero there (`market_zones.py:124-128`: handover 0 at 300 km,
0.02 at 320). So a country whose far pairs sit just past 300 km gets a rule total and almost nothing to scale.
- Division by zero, rule total above 0: Slovakia 0.60 per 1,000, Croatia 0.42, Ireland 0.13, Georgia 0.10, Uruguay 0.10,
  Latvia 0.10, Switzerland 0.05, Dominican Republic 0.01, plus Estonia and East Timor (near 0). The plan gives these
  the default 1.917, so kT_c > 0 while the total is 0: **done-when 1 fails as written**.
- Exploding (farlevel.json, not in the plan, which gives "0 to 917" as the range at line 189): Nicaragua 14,546, Taiwan
  8,171, Hungary 4,155, Serbia 2,875, Czechia 2,374, Guatemala 1,355, Panama 738, Bulgaria 437, Netherlands 342, Tajikistan 302.
  Under 3M people, which farlevel.py skipped: Guyana about 7,900.
- "In 64 of 138 countries nobody lives 300 km from a fellow resident: nothing changes there" is wrong. The 64 are
  countries with a far share under 0.02 (notes, "Small countries"), which includes Guatemala and the Netherlands above.
- Counting near and far trips with the same soft weight (soft.txt, column B) gives 0 in Guatemala, Nicaragua, Paraguay and
  Honduras but still 1,993 in Taiwan and 2,174 in Czechia, so it is not enough alone.
- What separates them is how much of the far kind is switched on: the people-weighted handover over a country's pairs of
  300 km+ (hand.py). Nicaragua 0.01, Guatemala 0.02, Taiwan 0.02, Tajikistan 0.04, Panama 0.05, Honduras 0.06, Korea
  0.06, Czechia 0.06, Serbia 0.06, Cambodia 0.08, Hungary 0.10, Bulgaria 0.11, Tunisia 0.12, Azerbaijan 0.14, Kyrgyzstan
  0.17, Bangladesh 0.18, Ecuador 0.18; then Belarus 0.20, Greece 0.21, Romania 0.23, Austria 0.24, Poland 0.29.

**B. "Trips under 300 km untouched, to the last digit" is false.** Pairs of places under 250 km apart are summed zone by zone
at the zones' own distance (`build.rs:547-570`; `market.rs` `eachway` uses `zone_km` when near), so zone pairs over 300 km inside
them carry the far kind, and it is baked into the stored `near` rows. At normal levels it is nothing (0.0000-0.0003 per
1,000). At the computed ones (leak.py, 0.01-trip cutoff applied): Nicaragua 0.248 per 1,000 against the 0.10 the rule asks
of its far kind, Hungary 0.015, Bulgaria 0.010, Guatemala 0.008, Sweden 0.008, Taiwan 0.007, Norway 0.006, Austria 0.003;
Germany-sized levels none. **Done-when 2 (0.1%) fails in Nicaragua.** Fixing A removes nearly all of it. Trips abroad do not
move: the level applies only where the countries match (`longtrip_fit.py:162-163`, `intercity.rs:175`). Pairs of 250-300 km hold no
far kind (handover 0).

**C. Pairs over 250 km at place centres: true.** `place_eachway` (`market.rs:436-443`) uses `r.km` and place `g, t, a, ta` for any
pair that is not near; near is centres under `near_km` 250. The script's sums match, apart from the 0.01-trip cutoff.

**D. Readers of `domestic` the plan misses.**
- `sim/src/demand/intercity/tests.rs:913-935` flattens longhaul.json's `domestic` itself into `Rule` (`[f64; 2]`). With near
  numbers only it fails to parse and the demand Rust tests go red. A fourth copy of `domestic_rule`, not in the plan.
- A new `far_rule` key is copied into the registry's `market.rule`: the skip list ("task", "date", "form", "notes", "domestic") is
  written out in `market_zones.py:803`, `longtrip_fit.py:573` and `test_longtrip_fit.py:22`. Harmless to Rust (no
  deny_unknown_fields), but it is a stray copy in the rule.
- The plan deletes the far number of `default` and keeps `domestic = [0.856, 1.917]`: 1.917 then has no home.
- `border_fit.py:223-226` reads the registry (question E). demandview/helper.py and gtmdview_plan.py read the registry's
  rule through `Market`: safe.
- `longhaul_fit.py` **has** readers: `tools/demandview/helper.py:14, 18, 136` (BANDS, REGIONS, region_of) and
  `test_survey_targets.py:298-317`. It cannot be deleted as it stands.
- longhaul.json is compiled into the demand WASM: true (`intercity.rs:109-111`, `tools/snap_wasm.py:57`), for the open area and
  border defaults only. It is also imported by the app (`marketRule.ts:23`), same fields.

**E. T-7577.** Holds. Today `border_fit.py` reads `[kR, kT]` from the registry rule (223-226), not longhaul.json, and uses kT in
two places: `lift_room` (156-164) and today's legs at home (239), which feed the home ratio. Without the pin the computed
levels reach both. Commit 506280699 did not touch border_fit.py, so master's fit already reads the interim 1.3 and 1.2.
T-6730-plan.md:103-107 has the pin. It must cover line 239 too, or done-when 6 fails on a real rerun while A2 (which drops
the home ratio) is not in. Done-when 6 as written proves nothing: nobody reruns the fit in this landing, so the file
cannot change.

**F. Deletes too wide.** `test_longtrip_fit.py:60-177` holds `StopRule` (from line 60: `--check`'s own test, legs, the resort
factor) and `Levels.test_one_one_is_master...` (levels leave trips abroad alone). Only `fit_made_at` and the two tests after
it (154-177) test the deleted functions. In longtrip_fit.py the functions named leave behind `--fit`, `level_table`,
`level_groups`, `domestic_by_group`, `national_rows`, `band_parts`, `group_rates`, `as_total`, `spread`, `at`, LEVEL_BANDS and the
docstring, and `--fit` in `tools/worker_allowlist.py:61`.

**G. t1148.** With its block reading the registry's rule, the third compare repeats the first (`compare('')` already runs on the
registry's rule). Either delete the block (3 PASS lines, not 4) or give it made-up levels, one of them large.

**H. farlevel.py's method breaks on its own output.** It gets the far part as `t / kT` with kT from the registry. After this
landing Greece's is 0, so the next run divides 0 by 0. Set the far level to 1 and take the near levels from
longhaul.json, not the registry.

**I. Commands** (`tools/worker_allowlist.py`, Claude worker): allowed: the unittest line, `longtrip_fit.py --check`,
`agent_cargo.py test --demand`, t1148, market_check.py, corridor_file.mjs, `border_fit.py --dry`. Refused: `pipeline/far_rule.py`
(needs an allowlist line), `market_zones.py --rows`, `freeze.py`, smoke.mjs, `purpose_fit.py`. The plan marks only the rows build
as the orchestrator's. Done-when 1, 2, 3 and 7 have no command. Master's result is not given for the existing checks.

**Size.** One landing is right: levels, rows and deletes cannot land apart. 90 minutes is tight with the Rust test, the
generated file, the longtrip_fit clean-out and six docs; 120 is safer (my judgement, no matched past run found).

**Release order.** The plan says it "does not wait for the rest of T-6730". Her row of 12-23 ~18:35 says "land it all at once in
some future update", and T-6730-plan.md:100-102 says both go out in the same update. Landing apart is fine; publishing
apart is not what she said.

Docs not listed: docs/regional.md:82, docs/code-map.md:624, wiki/between-cities.md line 34 (says longhaul.json holds the
levels).

## Goals

goal D6: untouched by this plan, still open; held by T-7577 and T-6730. The tag on T-7600 is wrong, as the plan says.
goals: none further away. D2 (GOALS.md:51, the hover's inter-city trips) still holds; its figures move.

## Fixes needed

1. Say what happens where the far kind is barely switched on, and test it. Suggested: solve kT_c only where the
   people-weighted handover over the country's 300 km+ pairs is at least 0.2; elsewhere (and where the far part is 0)
   leave the far level at the default. List those countries. Limit invariant 1 and done-when 1 to solved countries.
2. Move the computed levels to a generated file (say `pipeline/far_levels.json`) written only by `far_rule.py`, read by
   `domestic_rule`; a check compares it with the rows and reports drift. Rewrite "Edit time and derived state" to match.
3. Reword invariant 2 and done-when 2 (B), with the measured size after fix 1.
4. Add tests.rs:913-935 and the three skip lists; say where 1.917 lives.
5. Keep longhaul_fit.py. Narrow the test deletion to 154-177. List the longtrip_fit leftovers and the allowlist line.
6. t1148: 3 PASS lines, or made-up levels.
7. Far part at level 1, near levels from longhaul.json.
8. Done-when 6: `border_fit.py --dry` before and after, same output; the pin covers line 239.
9. Mark who runs each refused command; add far_rule.py to the allowlist; give commands for done-when 1, 2, 3, 7.
10. Correct "64 of 138" and "0 to 917"; add the missing countries and the Australian and Canadian pairs to "What the
    player will see" and to the acks.
11. State that it is published in the same update as T-6730's switch, or ask her.
12. Estimate 120 minutes.

CHECK: FAIL

The idea stands. It fails because, as written, the level is undefined or in the thousands in about 20 countries, done-when
1 and 2 cannot pass, and the levels are worked out in a place where they go stale. Fixes 1 and 2 need a short second look;
the rest are edits.

## Second check, 12-23 21:10, on the third writing (commit 50ab0e382): CHECK: PASS WITH FIXES

The same reviewer. Its nine fixes are applied in the plan (planfix.py in the scratch folder): the lower countries missing from the player list; the note for her that capped countries still depend on trips abroad; the wiki and changelog drafts without "one rule everywhere"; the trace's real size and the change in it; the Australian pairs at 0.6-0.7 of real; the border fit's tables compared with T-7577 in both runs; T-7577 pinning self.kT at border_fit.py:226; docs/world-run.md and attractions.json; the longtrip_fit leftovers and Liechtenstein. Its report, unchanged, follows.

# Plan check 2: T-7600 (notes/T-7600-plan.md, third writing, commit 50ab0e382)

Read-only, 12-23. Paths are relative to trainworld/. My runs: cap_all.py (output cap_all.txt, levels.json) and leak2.py (output
leak2.json), one core. leak2.py took three runs of 51-71 s, a little over the 60 s asked. Countries over 3M use
farlevel.json (tilt in); smaller ones were worked out here without the tilt.

## 1. Simplest

VERDICT: simplest

rule: a country's long trips over 300 km are set by its income and by how much of it lies far from its people, up to a cap;
exceptions: (a) the cap, keep; (b) near kind already over the rule, keep; (c) the old hand-set levels, drop.

- The cap is the right tool. One number removes the division by zero, the thousands and the trunk-pair rises. My 0.2 threshold
  left Austria, Sweden and Canada, as the plan says.
- Nothing silly is left at level 2. Every level now lies in 0-2; today's go up to 3.899. From 1.917 no far trip can rise by
  more than 4.3%.
- The stored file: `domestic_rule` has two callers (`market_zones.py:804`, `longtrip_fit.py:574`) and both work with a json read.
  No import of far_rule or longtrip_fit is needed. A partial rows build keeps working: `plan_rows` hashes the registry's rule
  (712) and redoes everything only when it differs (726), and the rule then changes only with the file. The first rows build
  after each rewrite is a full one (7-8 min).

The claims, on my numbers:

| Claim | Result |
|---|---|
| 24 on the rule, 75 capped, over 3M people | True: 5.31 and 1.27 billion people |
| No country rises over 4% | Holds to rounding: Oman 4.3% (of 0.01 trips per 1,000), Nigeria 3.8%, Australia 2.8%, South Africa 2.2%. The same against tonight's levels |
| Capped countries within 4% but France, Italy | Holds to rounding: Austria -4.2%. The Netherlands halves, from about 0 |
| Countries under 3M | Only Guyana has trips over 300 km (0.61 before and after) |
| Taipei-Kinmen | 689 now, 689 after (tilt in) |
| Sydney-Brisbane, Melbourne-Brisbane, Melbourne-Sydney, Toronto-Montreal | 7,126 > 7,434; 3,910 > 4,079; 20,683 > 21,579; 18,988 > 19,680 |
| Vienna-Innsbruck, Stockholm-Skane, Lisbon-Madeira | 1,985 > 1,790; 2,383 > 2,114; 178 > 92 |
| "Elsewhere" | No phantom: `dep` scales by the same level (`build.rs:269`), so its far part rises at most 4.3% |

**Trace of far kind in near pairs**, 137 of 143 countries (not run: China, India, the US, Indonesia, Pakistan, Russia; all but
Russia get lower levels). At level 2, before the 0.01-trip cutoff: Uruguay 0.015, Saudi Arabia 0.008, Argentina 0.003,
Paraguay and Peru 0.002, the rest 0.001 or less. So "0.0000-0.0003 at levels up to 2" (line 80) and "under 0.001" (line 283)
are wrong as sizes. The **change** against tonight is what done-when 2 tests, and that is at most 0.0006 (Uruguay), so
done-when 2 should pass.

## 2. Edit time

edit time ok.

## 3. Derived state

derived state: `pipeline/far_levels.json`, one writer; refresh when a country's zones, a border weight or attractions.json change.
Stored for good reason, with a drift check. Two holes: `made_from` hashes the rows and near levels but not attractions.json,
which line 259 names as an input; and the step (far_rule.py, then rows, after a run that rebuilds zones) is in no doc the
plan lists. It belongs in docs/world-run.md, where the data runs' rules are.

## 4. What the player sees

visible: as asked, once she has answered on the cap. The plan lists it as open. Two things to put right first:

- Line 245, "Every other country within 4% of where it is", is false by the plan's own line 131: Bangladesh -31%, Afghanistan
  -22%, Peru -14%, Iran -12%.
- **The cap leaves her decided property untrue in 75 of 99 countries (1.27 billion people).** "a coutnrys domestic total doesn't
  depend on trips abroad" holds only where the level is solved. In a capped country both kinds are still shared over the whole
  world (`market_zones.py:319-342`) with a fixed level, so its total still moves with what lies abroad and with crowding.
  Invariant 1 says this by omission; ack 1 only says "no country rises". She should be told.
- For the same reason the wiki draft ("follow one rule everywhere") and the changelog draft ("follow one rule") are not true.

## 5. Limits

limits: ok.

## 6. Gaps

gaps: small.

- Line 156: the Australian counted pairs are at 0.71 (Sydney-Brisbane) and 0.60 (Melbourne-Brisbane) of real, not 0.55-0.65.
- Done-when 6: `border_fit.py` prints elapsed seconds (242, 260), so two runs never match as text. Compare the tables only.
  "Before" must be taken with T-7577 in.
- T-7577's pin: setting `self.kT` (226) from the fit's own numbers covers all its uses: 239, 379 and the report line 494.
  T-6730-plan.md:103-107 says "never read from longhaul.json", but the fit reads the registry (223-226). That line and
  T-7577's brief need to say so, or L1 stops on arrival.
- Deletes: `group_of`, `members`, TRUST, SIDES, MIN_DAY, MIN_VOTES and VOTE_KM are also left over in longtrip_fit.py. The
  builder's grep would find them; the list should name them.
- Liechtenstein is the one open-area country with no rows, so `[0.856, 2]` would replace its near 1.149. No trips today; write
  the near level for every open-area country and it cannot matter.
- Commands: the unittest line with test_survey_targets and t1148 are allowed for a worker.

Fixes 1-12 of the first check: 1 answered by the cap, 2 done, 3 done but for the figure above, 4-7 done, 8 needs the timing
note, 9 done, 10 done but for line 245, 11 asked of her, 12 done.

## Goals

goal D6 still untrue: border trips against real counts; held by T-7577 and T-6730.
goals: none further away.

## Fixes needed (all edits)

1. Line 245: add Bangladesh, Afghanistan, Peru, Iran.
2. Ack 1 and the question to her: 75 countries stay off the rule, and their totals still depend on trips abroad.
3. Wiki and changelog drafts: drop "one rule everywhere", or say most smaller countries barely change.
4. Invariant 3 and done-when 2: state the change (at most 0.0006 per 1,000), not the size.
5. Line 156: 0.6-0.7.
6. Done-when 6: compare tables, not timings, both runs with T-7577 in.
7. T-7577's brief and T-6730-plan.md:103: pin `self.kT`, which is read from the registry.
8. Add docs/world-run.md to the docs, attractions.json to `made_from`.
9. Name the extra leftovers in longtrip_fit.py; near level for Liechtenstein.

CHECK: PASS WITH FIXES
