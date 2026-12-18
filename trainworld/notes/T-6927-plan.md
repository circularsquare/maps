# T-6927 plan: countryside zone size scales with land area

Written 12-17 against master 8c51c2e55 (T-6853 landed: 284d6e1a6; her call recorded: a9c7cfe58). Paths are under
`trainworld/pipeline/` unless they say otherwise. Evidence: artifacts/trainworld/scratch/zone-sizes/findings.md, which
holds the dry-run harness (capture.py, variants.py) and the pickled merge inputs this plan's done check reuses.

**Calls made before the build (orch 18, 12-17 ~21:40; they override the plan below):**
- **The zone cap stays 3x the floor.** Her "actually lets just drop the cap" was about the attractions list (T-6922).
- **A zone's biggest travel partner is picked among the zones it may join** (her: "lets have it merge with its biggest
  partner among the countryside zones"). Metro rows, which countryside zones never join, are skipped when the merge
  rule picks the biggest partner, so a zone beside a metro (the Chouf beside Beirut; As-Salt, Madaba, Shuna beside
  Amman; Talbiseh beside Homs) joins its biggest countryside partner. This moves the "Not asked for" metro question
  into the build; drop that question. The done check's expected counts change with it: report the new counts for
  LB, SY, JO, PT, EG (Lebanon likely 3), and with the old flat rule and old partner pick still today's 6, 19, 9, 8, 65.

## Simplest model and invariant
- **Invariant: a zone's people floor and cap come from one function of the zone's own land, read as the zone grows.**
  - The curve: floor(km2) = 324,000 + 1,176,000 / (1 + km2 / 2,579)^0.601. The cap is 3x the floor of the joined land.
  - It passes within 4% of her five points: 0 km2 1.50M (hers 1.5); 3,483 km2 1.03M (1.0); 10,450 km2 0.77M (0.8);
    52,250 km2 0.51M (0.5); 261,250 km2 0.40M (0.4).
  - Each merge test reads `floor(zone's land)` and `cap(land of both zones)`. A zone stops growing once its people reach
    the floor for the land it has so far.
- **One owner: `plan_zones.zone_size(rule)`.** It returns the pair (floor of km2, cap of km2) and the dead-keep people.
  - A rule with its own `floor` and `cap` (China, Taiwan, India: 1M and 2.5M) gets flat functions. That is today's behaviour, unchanged.
  - Every other country gets the curve.
  - Dead-keep people (a unit under 20/km2 still zoned): 0.8 x the floor for flat rules (as today). For the curve it stays
    **400,000**, today's figure, so this task moves no land into or out of dead space. The pickled inputs stay valid only because of this.
- **Kept as they are:**
  - `BIG_ZONE_KM2`: a zone of 100,000 km2 holds enough at 0.1M. Her 25x point, 0.4M, would otherwise re-merge Montana and Fairbanks.
  - The region-line guard: under 80% of the zone's **own** floor, a zone may join another region's zone. The dry runs show
    the curve needs no change here. Akkar's floor is 1.38M on 811 km2, so at 0.48M it crosses already.
  - The merge rule, `CITY_POP`, `FUA_WHOLE`.
- **Why nothing simpler works.** A flat higher floor (1M/3M) over-merges big regions and under-merges small dense ones:
  Syria 19 to 10 and Egypt 65 to 41, against the curve's 14 and 37. Lebanon is 4 either way. An extra area floor on top of the
  people floor puts two floors on every zone where one curve does. Editing each country's rule entry is the per-country
  patch she said no to.
- Track rules: none touched. Rows added 0, removed 0.

## Changes
- **plan_zones.py**
  - New `zone_size(rule)` and the curve's constants beside `ZONE_MIN_POP`: `ZONE_FLOOR_CURVE` (the four numbers above)
    and `ZONE_CAP_RATIO` (3). A short comment cites her 12-17 points and the 4% fit.
  - `zone_groups`: the `floor` and `cap` parameters become one `size`.
    - Inside, two closures beside `km2`: the zone's floor from its land, and the cap from the land of two zones. They use
      `km2` (simplified unit area), as the harness did, so the done counts reproduce.
    - Readers that switch to them: `full`; the guard "no border and under 0.8 floor"; the fit list's "within cap" (both
      the region's and the other region's); "nothing fits and at 0.8 floor, stays"; "every join wraps, under 0.8 floor";
      the contiguous pool's "under 0.8 floor"; the ring cut's "joined within cap"; the FUA reunion's "over the cap only
      by the FUA" (the cap of that zone's own land).
  - `mend_zones`: `cap` becomes `size`. A piece moves to a zone only if the zone's people plus the piece's stay within the
    cap of their joined land (unit geom areas), and the log line names that cap.
  - `plan_zones` (the per-country loop):
    - `floor, cap` from the rule becomes `size = zone_size(rule)`.
    - The three dead tests (reach, density, group density) read `size`'s dead-keep people.
    - It passes `size` to `zone_groups` and `mend_zones`.
    - The plan record's `rule` text names the curve: floor at 1,000, 10,450 and 100,000 km2 and the 3x cap, instead of one floor and cap.
- **country_rules.py `ZONE_RULES`:** delete the 38 entries' `"floor": 500_000, "cap": 1_500_000`. They copy today's default,
  and left in place they would keep 38 countries off the curve, Bangladesh and Egypt among them. CHN, TWN and IND keep theirs.
- **docs/zones.md section 2:**
  - The 0.5M floor and 1.5M cap become the curve as the current rule (her points, the formula, cap 3x, each country at its
    next rebuild). Fold in a9c7cfe58's "target T-6927" parenthetical.
  - The "80% of the floor" sentences say "of its own floor".
  - `mend_zones`' "within the cap": the cap of the joined land.
  - The US paragraph's "0.5M floor (cap 1.5M)" becomes the curve.
  - The DEAD_KEEP line: 0.4M stays.
- **docs/adding-a-country.md:** the rule table's first row "the default (floor 0.5M, cap 1.5M)" becomes "the default (the land curve)";
  intro "zones at least about 0.5M" becomes "about 0.4-1.5M by land".
- **SPEC.md:72** and **wiki/zones-and-realms.md** (then its read/html copies per wiki/RULES.md): "at least about half a million"
  becomes the range by land, with China, Taiwan and India's 1M named.
- **DECISIONS.md:** the 12-17 line already holds the rule. Add the lie: dead-keep stays 400,000 under the curve.

## Readers, from a search (`ZONE_FLOOR|ZONE_CAP|DEAD_KEEP|"floor"|"cap"`, plus `floor`/`cap` inside zone_groups)
- **Constants:** plan_zones.py:97 `ZONE_FLOOR`, :98 `ZONE_CAP`, :99 `DEAD_KEEP`. world_plan.py:136-150 re-exports neither (only `zone_groups`).
- **zone_groups** (owner after: `zone_size`): plan_zones.py:189 (signature), :266 `full`, :397, :411, :413, :420, :423, :436, :445, :637, :682.
- **plan_zones loop:** :1729 (`floor, cap` from the rule), :1790, :1792, :1927 (dead-keep), :1964 (call), :1994 (`mend_zones` call), :2136-2149 (record text).
- **mend_zones:** :1283 (signature), :1316, :1330.
- **Rules:** country_rules.py:62, :66, :164 (CHN, TWN, IND, kept); 28 lines covering 38 countries (:67-:285) carrying `"floor": 500_000, "cap": 1_500_000` (deleted).
- **Outside production:** notes/T-4364/kit/dry.py:54, :140 and notes/archive T-1140 scripts read `ZONE_FLOOR`/`ZONE_CAP`.
  Those are finished tasks' kits (T-4364 is closed), left to break.
- **Not readers:** fit_board's `"floor"` is a survey bound; `metro_belts`' `CAP` is the metro rows' own constant.

## Deletes
- `ZONE_FLOOR`, `ZONE_CAP` (plan_zones.py), and `zone_groups`' `floor=ZONE_MIN_POP, cap=ZONE_CAP` defaults.
- The 38 copies of the default floor and cap in `ZONE_RULES`.

## What the player will see
Nothing until a country's next rebuild (her 12-17: "we dont have to rebuild anythiing just for this"). Syria, Lebanon and
Jordan take it on their first build. After a country is rebuilt it has fewer, bigger countryside zones where land is small
and dense. Lebanon goes from 6 to 4 beside Beirut: Tripoli with Akkar, Saida with Tyre and Nabatieh, the whole Bekaa, and Chouf.
Egypt goes 65 to 37, Bangladesh about 133 to 85. Big empty regions stay about the same. Each zone's name covers more land,
the zoomed-out map has fewer bubbles, and a dense zone can hold up to about 3-4M (the size of a mid city's pack when it loads).
Demand totals barely move: commutes are one gravity over all zones, and everyday outings cross zone lines. No player text, no changelog item now.
The rebuild that ships it carries the changelog line.

## Fit board after a rebuild
"Commuters to another zone, per 100" drops when zones grow. Fewer commutes cross a zone line; nothing about demand changed.
- Countries with a census pair table remeasure the real figure on the same zones (`census.between`), so they stay comparable.
- Countries judged on a fixed figure or the stored range (Europe's 1.9-11.1 per 100 from fit_ranges.json, the default
  0.6-10) can fall under it.
- Recheck at each curve rebuild's `fit_board.py measure`: a `between` miss on the low side in a country whose zones
  shrank in count is the zone change, not a fault. The range moves only with her OK (DECISIONS 12-13), so the first such
  miss goes to her with the before and after zone counts. The five surveyed countries' range should be remeasured once
  they are rebuilt on the curve.

## Not asked for
- Zones beside a metro whose biggest travel partner is that metro stay small under every setting tried: Chouf 0.27M
  (Beirut), As-Salt 0.23M, Madaba 0.25M and Shuna 0.15M (Amman), Talbiseh 0.22M (Homs). Should such a zone be able to
  join the metro row it travels with most, as the metro already takes neighbours under 100,000?
- Her later "drop the cap and see how it goes", if it was about this: the cap is one number in `zone_size`. Without it,
  joins are limited only by the merge rule. That is untested; a harness rerun with no cap takes about 2 minutes.

## Edit time and derived state
- **Edit time:** pipeline only. No runtime code, no per-edit work, no cache skipped. Each merge test adds a sum over the zone's
  units' land, the same cost `full` already pays for the 100,000 km2 rule.
- **Derived state:** none. Zone rows store their units, as before; nothing is kept in sync.

## Goals
None made less true. Bigger countryside packs load as a mid-sized city does (metro rows up to 30M already ship).
That is no step-sized slowdown under Performance 2-3. Nothing is refused or undone.

## Production files
- trainworld/pipeline/plan_zones.py#zone_size#zone_groups#mend_zones#plan_zones
- trainworld/pipeline/country_rules.py#ZONE_RULES
- trainworld/docs/zones.md, trainworld/docs/adding-a-country.md, trainworld/SPEC.md, trainworld/wiki/zones-and-realms.md (+ its generated copies), trainworld/DECISIONS.md

## Done command and tests
1. **Harness counts on master's new code.**
   - A script in the worker's scratch loads `artifacts/trainworld/scratch/zone-sizes/cap_{LBN,SYR,JOR,PRT,EGY}.pkl` read-only.
   - Pickled order: units, free, region, then floor, cap, contiguous, fixed, flows, fixed_units, big_km2, cities, join_km,
     whole, core, fua_zones, alone_min, takers, arms_to, with `fua_zones` and `arms_to` reset to `{}`.
   - It calls the new `zone_groups` with `size = zone_size({})`. It must give **LB 4, SY 14, JO 6, PT 6, EG 37** zones.
   - With `zone_size({"floor": 500_000, "cap": 1_500_000})` it must give today's **6, 19, 9, 8, 65**, which proves the flat path unchanged.
   - Any other count: stop and report it beside these figures.
2. **One full dry run for Lebanon**, with geoBoundaries read without writing the shared cache (as zone-sizes/capture.py does):
   `world_run.py step world_plan zones --countries LB --out <scratch>/lb.json` must show 4 zone rows beside Beirut and no traceback.
3. `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p test_osm_units_cut_packs.py` (it reads plan_zones), then
   `node trainworld/checks/gates.mjs --change feature`.
- No unit test: the formula is pinned by the done counts and the docs, and zone_groups has no test harness (code-health 11-28).
- Budget: pipeline only. No game checks, no benchmarks. Claim 2 cores (`cores.py claim 2 t6927 --pool world`) for step 2.

## Estimate and builder
- **Similar work:** T-4687 (the mountain test inside the same merge rule) took 19 minutes on Opus. T-6853's zone stage
  landed +112/-42 lines.
- **This one:** about 60 lines changed plus 38 rule deletions and four docs, and about 10 minutes of dry run. **About 45-60 min.**
- **Builder: Claude Sonnet.** The brief settles every call, and the done counts make success easy to check. Move it to Opus
  if the counts miss and the cause isn't obvious.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing until each country's next rebuild; then fewer, bigger dense countryside zones (Lebanon 6 to 4, Egypt 65 to 37)
gaps: the metro-neighbour zones (question above); the fit board's between-zone range needs remeasuring after the curve rebuilds, with her OK
