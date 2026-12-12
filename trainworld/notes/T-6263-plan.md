# T-6263 plan: Europe's settings change, then Europe re-solved with no cut

Planner t6263-plan, 2026-12-12, read from master after dc80f7572. Steps 2 and 3 of notes/no-cut-plan.md "Order from
here". Replaces the queue paste in notes/T-5548-europe-plan.md section 6 (written for whole-unit rebuilds). Her yes
(12-12 ~12:45, "commute reach: yeah looks fine"): NL, FR, DE 16 km; England 12 km; Italy 9 km; pow 1.0, no flat near
end (DECISIONS.md Demand, 2026-12-12). Scratch: artifacts/trainworld/scratch/t6263-plan/ (held.py, eu_packs.py,
ids.py, nojoint.py, touching.txt: border_table.py's open-area land pairs).

## Simplest model and invariant

**A country listed in `pipeline/borders.json` `commute_reach_km` has no cut between its own packs and commutes on
d^-1 exp(-d / R km) with no flat near end, in every solve of its packs (build, coarse re-solve, joint solve). A
country not listed keeps the curve its packs were built with and its cut.** One table: being listed is the switch,
the value is the reach. Japan moves into it from `admin1_default`.

Today Japan's switch lives in three places (`admin1_default` JP 1.0, `build_city.DECAY_JP`, the JP case of
`kernel::flat_near_km`), and an unused fourth mechanism changes curve lengths (`far_end`, `commute_far_km`, never
set: no shipped header has `decay_km_base`). Adding Europe the same way would mean three entries per country.

The joint solve already writes each solved pack's curve into its header (the flat end, T-1091: "rerunning a join
applies the rule to the packs it solves"), so it reads the reach and writes it too. That is why `--merged-solve`
re-solves need no header step before them, and nothing is repaired after a solve.

Why nothing simpler: `admin1_default` entries plus a separate reach table is two keys per country kept in step by
hand. A header-rewrite pass before each solve (`pack_gravity --keep-zones`, T-6012's tool) repairs derived state per
pack and has no pipeline form (notes/T-5548.md K). A Python-only reader can't work, because joint_gravity must know
the curve and it already reads borders.json.

Readers: one Rust pair (`cross::commute_reach`, `cross::line_factor`) for joint_gravity, and one Python pair
(`borders.commute_reach`, `borders.line_factor`, the module that already mirrors cross.rs) for builds and seams.py.
Both are pinned against the shipped file. The data lives once.

## Settled here

1. **Reaches.** JP 10 (moved, unchanged), NL 16, FR 16, DE 16, GB 12, IT 9 (her yes). GB is one country code, so
   Scotland, Wales and Northern Ireland take England's 12 (orchestrator's call). FR's overseas packs (cye, sud, lem,
   fod) and NL's Caribbean ones (bcd, bcb) take their country's reach: one code, one reach.
2. **The rest of Europe (orchestrator's call).** Switched in the same edit at 10 km, her default for a country with
   no measured figure (no-cut-plan.md "The rule"). These are the 26 other countries of `longhaul.json` `open_area`
   that have packs: AT BE BG CH CY CZ DK EE ES FI GR HR HU IE IS LT LU LV MT NO PL PT RO SE SI SK. That makes 31
   countries and 541 packs (eu_packs.txt).
   Why now: the 0.07 borders change both sides' solves, and re-solving a neighbour with its cut is what she ruled out
   (12-12). If T-6293 settles a different default before eu-rest starts, its values go in the table instead;
   afterwards, at each country's next re-solve.
   Not in this round: Kosovo, the rest of the Western Balkans, MD, BY, UA, RU and TR, each at its own re-solve.
   Switched does not mean publishable. Every no-cut freeze is judged by the fit board's hold (T-6326, a hard
   prerequisite of every Europe job, below), so no freeze from this round becomes the publishable one before it has
   been looked at.
   The checks for the 26 are the ones no-cut-plan.md item 4 already settled:
   - commuting between zones within 40% of the census, where a census target is on the board;
   - each fit-board number inside the range of surveyed countries of similar income and density.
   The open part of item 4 is which countries count as comparable and how far the range reaches. Until she settles it,
   T-6326 holds an unsurveyed country's first no-cut measure for her yes. That is the one question for her, asked at
   the look after eu-chlu, with Switzerland's and Luxembourg's numbers in front of her. Once she answers, eu-rest's 24
   other unsurveyed countries are judged by that rule automatically.
3. **Open land borders 0.07.** The 43 pairs go into `national`: the 44 open-area land pairs from
   `border_table.py --touching` minus IT|SI, which stays at the 0.05 default with no entry. The pairs: AT|CH AT|CZ
   AT|DE AT|HU AT|IT AT|LI AT|SI AT|SK BE|DE BE|FR BE|LU BE|NL BG|GR BG|RO CH|DE CH|FR CH|IT CH|LI CZ|DE CZ|PL CZ|SK
   DE|DK DE|FR DE|LU DE|NL DE|PL EE|LV ES|FR ES|PT FI|NO FI|SE FR|IT FR|LU GB|IE HR|HU HR|SI HU|RO HU|SI HU|SK LT|LV
   LT|PL NO|SE PL|SK. The microstates have no packs of their own, so they need no entries.
4. **Eight island packs never joint-solved** (mll, eiv, tee, reu, ret, hou, mlt, kyp; nojoint.txt). They have no
   zone line, so no cut to remove. They keep their built curve until their next rebuild, when add_gravity takes the
   table (orchestrator's call). They are the only listed packs the header check below may find off the reach.
5. **eu-rest's first join covers every unit of its 11 countries** (units11.txt, from each pack's last `joint.solved`).
   Each unit holds a rebuilt row:
   - lon-gb's 62 members include Northern Ireland, with bry and bel;
   - ber-de 74 (rse, mun);
   - mil-it's 56 include Sicily and Sardinia, with mil and ven;
   - ath-gr's 14 include Crete, with ath, klm and irl;
   - trd-no 11 (osl), sto-se 11 (sto, vag, osg, skn), war-pl 44 (kat), buc-ro 21 (buc), pra-cz 11 (pra), pri-hr 6 (spi);
   - Spain's val-es 41 (acr, asr, mur) and gra (gra, laz).
   Northern Norway and Sweden have no unit of their own. The only packs in no unit are the never-joined islands (item
   4). So nothing is added to the second `--reseam --ids`. The orchestrator re-reads the units at paste time with
   `units.py`, in case a join changed them.

## Where each setting lives today (grep, master 12-12)

| Setting | Readers (file:line) | Owner after |
|---|---|---|
| Line factor (cut) | borders.json:3-4 (`admin1_default` US 0.23, JP 1.0; `pack_line_default` 0.5); sim/src/bin/joint_gravity.rs:265-272; pipeline/seams.py:142; pins: sim/src/demand/cross.rs:784-786, pipeline/test_crossunit_borders.py:272-273; inline fixtures joint_gravity.rs:1542,1570, test_seams.py:87,224 | `cross::line_factor` / `borders.line_factor`: listed 1, else `admin1_default`, else `pack_line_default` |
| Reach, build | pipeline/build_city.py:93-102 (DECAY_POW_US, DECAY_KM_US, DECAY_JP), :132 and :558 (JP configs), :303 lon 1.85/30, :324 par 1.3/20, :454 ber 1.4/28, :979-990 add_gravity; plan rows: pipeline/plan_config.py:111 ("borrowed") then tier0.py:1282-1287 | add_gravity reads `borders.commute_reach` first |
| Reach, solve | joint_gravity.rs:143-148 (country, far_km, curve), :934-935 (written), :974-982 (far meta); sim/src/demand/far_end.rs:10-27; pack_gravity.rs:92-94 (decay_km_base assert), :100-114 (--keep-zones) | joint_gravity via `cross::commute_reach` |
| Flat near end | kernel/gravity.rs:763-770 `flat_near_km` (US curve, JP); kernel/tests.rs:2528-2532; pack_gravity.rs:114; joint_gravity.rs:147; pipeline/coarse_zones.py:41-45 | listed: 0, set by the readers above; unlisted: `flat_near_km` |
| Curve read back (unchanged) | pipeline/read_pack.py:55,67,101; curves/t314_loo.py:71; runtime from each header (pack.rs, api/setup.rs) | the header |
| Border factor | borders.json:7-8; sim/src/demand/cross.rs:354-360 `border` (joint_gravity.rs:274,823; cross.rs:397 for cross_everyday); pipeline/borders.py:42-48 (tier0.py:1934 airport catchments); market_zones.py:754-756 into the registry, read by app/src/game/borderMults.ts:42 and intercity/build.rs:838; pins: cross.rs:779 FR,DE 0.05, test_crossunit_borders.py:269 | `national` |

## Landings

**L-A, the sim part. Built by the trainworld main orchestrator** (Opus, about 60 min: sim median 40, T-4632 46,
T-2984 16, plus one delete). It changes no figure while borders.json has no `commute_reach_km`, so it lands first and
alone. L-B must not land before it, or Japan's lines fall to 0.5.
- `cross.rs`: adds `commute_reach` (the country's value, uppercased, positive) and `line_factor`. The shipped-file
  test is rewritten to pin facts that hold before and after L-B: FI|RU 0; US|CA, CN|HK, JP|KR 0.05; MX|US 0.08;
  MY|SG 0.5; IL|PS 0.01; `line_factor` US 0.23 and JP 1.0; `pack_line_default` 0.5. The FR|DE pin goes, because L-B
  moves it and pins it in Python.
- `joint_gravity.rs#main`, three changes:
  - A solved (not fixed) pack of a listed country takes curve {pow 1.0, km R, flat 0}. Unlisted packs take today's
    path, and `--flat-km` stays a trial flag for them.
  - The same-country region pair takes `--admin1` if given, else `line_factor`. `seamless` still comes first, as now.
  - The written gravity gets `decay_pow` too. The report gets `curves` {pack: [pow, km, flat]}, and the log one line
    per listed pack.
  It also deletes `--far-km`, `Pk.far_km` and the far meta.
- `pack_gravity.rs#main`: `--keep-zones` keeps the pack's own flat unless given, as it already keeps pow, km and the
  border factor, so a hand re-solve of a listed pack can't get 2 km back. The `decay_km_base` assert goes.
  Accepted (check item 5): a hand call without `--keep-zones` and without `--decay-flat-km` on a listed pack still
  takes `flat_near_km`'s 2 km, since pack_gravity doesn't read borders.json. Both pipeline callers (add_gravity,
  coarse_zones) pass the flat, so one line in the module doc suffices: "a listed country's build passes all three
  curve arguments".
- Tests: `agent_cargo.py test --demand`. New: cross's `line_factor`/`commute_reach` on an inline fixture (listed,
  `admin1_default` only, neither). New: a joint_gravity test with two packs of one listed country, whose table pair is
  1.0 and whose written headers carry (1.0, R, no flat). Stop rule: the existing joint_gravity tests (unlisted path,
  inline JP 0.5) pass with their expected numbers unchanged.
- No runtime code changes, so the NYC figure diff reads 0 by construction.
- Files: trainworld/sim/src/demand/cross.rs#commute_reach#line_factor#borders_json_national_factors_and_fi_ru_closed,
  trainworld/sim/src/bin/joint_gravity.rs#main#tests, trainworld/sim/src/bin/pack_gravity.rs#main,
  trainworld/sim/src/demand/far_end.rs#* (deleted), trainworld/sim/src/demand/mod.rs#far_end, trainworld/docs/code-map.md.

**L-B, the pipeline and data part. Built by a world worker** (Opus, because a quiet wrong value survives here;
about 100 min with the tier0 fix, like jprebuild's K). It lands after L-A, with no join in flight: every join runs seams.py, which reads
and rewrites borders.json. The worker edits its tree's copy. At landing the orchestrator copies only
`commute_reach_km`, `admin1_default`, `national` and `note` onto the main tree's live file; the runner's uncommitted
seamless edits stay.
- `borders.json`:
  - `commute_reach_km` {JP 10, NL 16, FR 16, DE 16, GB 12, IT 9, the 26 others 10}.
  - `admin1_default` {US 0.23}.
  - `national` + the 43 pairs at 0.07.
  - In `note`: the JP sentence points to the table, and the reach rule and the 0.07 rule are added (her 12-11, T-6174).
- `pipeline/borders.py#commute_reach#line_factor`, mirroring cross.rs (named in the docstring).
- `pipeline/build_city.py`:
  - New `listed_reach(cfg)`: R for a config whose country (PACK_COUNTRY.get(iso2, iso2)) is listed, else None. It is
    the build side's one test of "listed".
  - `add_gravity`: when `listed_reach` gives R, it passes `--decay-pow 1.0 --decay-km R --decay-flat-km 0`, before
    any borrowed curve. Others are unchanged.
  - `_japan_metro`, `_japan_zone`: lose `DECAY_JP`.
  - `CITIES` lon, par, ber: lose their `decay_*` keys and fit comments (the fits stay in notes T-289, T-290, T-360).
- `pipeline/tier0.py#main#choose_curve` (check item 5: without this, L-B makes tier0 crash on the five configs).
  `main`'s curve block (tier0.py:1282-1287) reads `cfg["curve"]` whenever `decay_km` is absent. lon, par, ber and
  Japan's metro and zone configs have no `curve` key, so once L-B drops their decay keys `main` raises KeyError
  'curve': at t4876-lon-gb and at any later build of par, ber or a Japanese pack.
  The fix moves the block into `choose_curve(cfg, x, y, home, work)`, which does nothing when `listed_reach(cfg)`
  gives a value (add_gravity sets that curve) and otherwise does today's three branches. That also skips the wasted
  borrowed and fitted curves for every planned European row.
- `pipeline/seams.py#pairs_from_seams`: base = `borders.line_factor`. A listed country's pairs come out 1.0, as K did
  for Japan's two.
- `pipeline/coarse_zones.py#coarsen`: passes the header's flat (absent: 0) and reads `decay_km` without the
  `decay_km_base` fallback.
- `pipeline/japan_zones.py` (docstring).
- Tests: `pipeline/test_crossunit_borders.py`, pinning JP 10 and line 1.0, FR 16, GB 12, IT 9, KR none, US line
  0.23, FR|DE, GB|IE and CH|FR 0.07, IT|SI 0.05. `pipeline/test_seams.py`: a listed country's pair comes out 1.0.
  A new small test (beside test_crossunit_borders) for `build_city.listed_reach` and `tier0.choose_curve`:
  - lon, par, ber, tyo and one `_japan_zone` config give 12, 16, 16, 10 and 10;
  - `choose_curve` on each leaves the config without decay keys and raises nothing;
  - a KR plan-row config ("borrowed") is unlisted, and `choose_curve` sets `tier0.borrowed_curve()`'s pair.
  Accepted (check item 5): `curves/t314_loo.py`'s `decay_km_base` fallback stays. It is a research script that reads
  any header, and the fallback is harmless with the key never written.
- Docs (rule text): docs/demand-worldwide.md "Commutes between zones" and the Japan, Paris, London and Berlin curve
  lines, docs/demand-kernel.md 1 ("Borders outside the US", "The flat near end"), docs/demand-plain.md, SPEC.md 4,
  docs/zones.md 4, docs/world-run.md "Seamless pairs", docs/adding-a-city-by-hand.md (the admin-1 default line).
- Done:
  - unittest test_crossunit_borders, test_seams, test_border_slice, test_solve_stage pass; ruff clean.
  - `seams.py --dry` (3 min, one core, writes nothing) moves only European pairs to 1.0 (dor-dus, lon-nom, bir-sta,
    chy-mda; cmx-mil is at 1.0 already) and no Japanese pair.

**T0, test small. Run by a world worker** (Sonnet, about 90 min of agent time, mostly waiting; 3 cores, about 80
min of machine time). It is the riskiest step on the smallest cases, before any queue job. It copies t5548nc's
scratch-root method (artifacts/trainworld/scratch/t5548nc/ mkroot, solve). Units and fixed lists come from
`intercity.solve_units` (read only). The binary is joint_gravity built from master after L-A and L-B.
1. tyo-jp dry, twice with one binary: once with the borders.json from L-B's parent commit and once with L-B's.
   `by_pack`, `commuters`, `within` and `cross` must be identical. Any difference stops everything: Japan must not
   move.
2. lum-lu dry:
   - max error under 0.005 (`intercity.SETTLED`)
   - `curves` lum (1.0, 10, 0)
   - LU-FR, LU-BE and LU-DE at 0.07 in `border_pairs`
   - every Luxembourg `border_slice` row placed at its target, or its capped zones named
3. zur-ch dry: the same checks for its 10 packs, plus CH-CH pairs at 1.0 and CH-FR, CH-DE, CH-IT and CH-AT at 0.07.
   Commuters between Swiss packs are printed against the shipped zur-ch report. They rise as the cut goes; no
   threshold.
The write-up goes in notes/T-6263.md "T0".

## Order against the work in flight

- **Neon check** (notes/T-6263-check.md, PASS WITH FIXES): its item 5 is settled in place here. That covers the tier0
  crash (in L-B), the hold as a prerequisite and the checks for the 26 (this section and "Settled here" 2), the unit
  coverage ("Settled here" 5), and the two minor readers (accepted, in L-A and L-B).
- **T-6307 (work from home)** lands before eu-chlu, and only while no join runs. Its step in
  `world_run.solve_staged` then carries each country's share into every European re-solve: about 7% fewer commutes
  in Europe. Nothing to add here.
- **T-5960 code** (t5960f) lands now, after t4876-eg-join. Its `market_zones.py` change rides every European market
  step and moves no figure.
- **T-5960 values** must not land before eu-rest's freeze. If they did, Europe's zone files would carry the new rule
  and the rest of the world the old one (regional.md 5.1, "never mix"). After eu-rest: the values commit, then the
  world light pass (about 2.3 h on 4 cores, `light_pass run --steps backup,market,trips,freeze`) with t4065-pull
  folded in (notes/T-5960-plan.md).
- **T-6292, T-6325 and T-6326 (fit board, census targets, the hold)** are a hard prerequisite of every Europe job,
  not only of shipping (check item 5). It is written into the jobs' hold text, below.
  - Why: the hold works out `fit_held` at each freeze and refuses that freeze for publishing. Without it, eu-chlu's or
    eu-rest's freeze, never looked at, becomes the publishable one, and every unrelated publish after it carries
    Europe.
  - Before eu-chlu, the 31 countries join the board: first records on today's shipped packs, counted as accepted, with
    census targets where one is on the board.
  - One addition to T-6326's landing 3 (about 20 min more; the rule is already hers, no-cut-plan.md item 4): a
    country's first measure after it is listed in `commute_reach_km` passes only if every number meets its bars.
    Those are the survey's 40% where it has a survey, and the census between zones within 40% where a target exists.
    Until she settles the comparables' range, a country with no survey is held for her yes (`fit_board.py yes <cc>`).
    Without this, a country with no bar is never "newly off", so it would never be held.
  - Effect on the queue: eu-chlu ends 'fit held' (CH and LU have no survey), and rebuildq starts no `after` job until
    her yes. So eu-rest waits for her look at Switzerland and Luxembourg. That is the test small for the 10 km default
    too: if 10 km looks wrong there, the table changes before 24 more countries are solved.
- **Order of everything:** T-6307 and T-5960 code, then T-6292, T-6325 and T-6326 with the board's first records,
  then L-A, then L-B, then T0, then eu-chlu, then her look and yes, then the rebuilds, then eu-rest (held where a bar
  is missed), then the T-5960 values and world pass. After eu-rest come T-5549's check and T-6294's Italy reading.
- T-5865 (far_km's unused tests) closes with L-A.

## The queue (world orchestrator; held jobs read 12-12 with held.py)

Fifteen European jobs and 23 Chinese ones hold on "T-5548's values commit", which will never happen as worded.
- **Six t5548-*-dry jobs (jp, fr, de, it, gb, nl): delete.** They ran by hand in M0.
- **Eleven European airport jobs plus Spain's:** t4876-mil-it, -ath-gr, -sto-se, -trd-no, -pra-cz, -buc-ro, -lon-gb,
  -gra, -mad-es, -war-pl, -pri-hr. Each keeps its rows and task, adds `--no-join` before `--jobs`, gets
  `"after": ["eu-chlu"]` and the hold below, and its `what` ends "gated with no join (eu-rest solves it)". Their old
  res-9 hold reason is gone: the rows only build, and eu-rest solves with `--merged-solve`.
- **Erding (T-5571):**
  - t5571-de-plan gets the hold below and `"after": ["eu-chlu"]`.
  - t5571-de-w1 and -w2 add `--no-join` and drop their holds (their `after` chain stays, giver before mun).
- **t4876-psh-xk** loses its hold and adds `--merged-solve`. It joins its own unit with the old cut, under her 12-12
  airport-rebuild OK; Kosovo isn't switched this round.
- **The 23 Chinese jobs:** reword the T-5548 part of their holds to "China's switch (T-5548: China's reach measured
  and looked at, notes/no-cut-plan.md)". Keep their T-5725 part.
- **New jobs:** eu-chlu and eu-rest (appendix).
  - Insert the whole block at the top of the queue, so nothing else runs between the rebuilds and eu-rest. The runner
    takes only the top ready job, and a freeze taken between would carry rows that are gated on their own gravity.
  - Run `rebuildq.py check` after the paste.
  - At the paste, check that `world_run.py status` shows no other gated rows in the 11 countries of eu-rest's
    `--countries`.

Hold text: `T-6263 (notes/T-6263-plan.md): lift once T-6307, T-6292, T-6325 and T-6326 have landed (the 31 countries on the fit board), L-A and L-B are committed, and T0's dry solves passed`.
The airport and Erding jobs go `after` eu-chlu, which counts as done only after her yes on CH and LU (T-6326's
'fit held' status), so their gated, un-joined rows never sit under a freeze she hasn't looked at.

Machine time (est., 6 cores), about 20 h:
- eu-chlu 60 min.
- 12 rebuild jobs at about 35 min each, so 420. T-6175's compile-once took off the 10-13 min compile, which leaves
  the market heal at 13, the extract read at 6-17 and the rows.
- Erding 2 x 35.
- eu-rest 660. Its first join's units: ber-de 45, val-es 72, mil-it 35, lon-gb about 30 and eight small ones, plus
  the market step, drives and freeze, about 6 h. Its second join: par-fr 70, rot-nl 15, bru-be and vie-at 10 each and
  14 small ones, plus the market step, about 5 h.
That is more than no-cut-plan.md's 12-15 h: 31 countries instead of 16, and her one-task-per-country rule keeps the
rebuilds as separate jobs.

## Deletes

- L-A: sim/src/demand/far_end.rs and its mod line; joint_gravity's `--far-km`, `Pk.far_km`, the far meta and
  `record_base_km`; pack_gravity's `decay_km_base` assert.
- L-B: `build_city.DECAY_JP` and its two uses; lon, par and ber's `decay_*` keys; `admin1_default` JP;
  coarse_zones' `decay_km_base` fallback.
- Queue: the six dry jobs.
- Later, with T-5548's cleanup once the last country switches (main orchestrator): `flat_near_km`'s JP case and its
  test asserts (dead after L-B), the seamless list and seams step, the taper, `pack_line_default`.

## What the player will see

Nothing until eu-chlu and eu-rest are published. Then, in 31 European countries, commutes between a country's own
zones are no longer cut in half: more trips between the Ruhr cities, across the Randstad, around Milan and Venice,
and at the edges of London and Paris. Commute lengths follow each surveyed country's travel survey: fewer very short
commutes and more at 10-50 km. About 7% fewer commuters, the share who work from home. Commutes and everyday outings
across open land borders rise about 40% (0.07, was 0.05). In a sandbox, the border multiplier for commutes across
those borders tops out near 14x, was 20x. That number reaches the registry at the first market step after L-B, so
in any join, not only Europe's. Luxembourg gets about 229k cross-border workers (about 6k now), and the Swiss cantons
414k. About 20 airports' staff join their jobs, and Munich's airport moves into Munich's zone. Japan and the US
don't move. There is no new control, panel or game text.
One changelog item at eu-rest's landing (draft): "In Europe, commutes between a country's zones are no longer cut in
half, and commute lengths follow each country's travel survey. More people commute across open borders, and
Luxembourg, Geneva and Basel get their published cross-border workers."

## Edit time and derived state

Edit time: none. Everything is offline, and the game reads each pack's curve from its header as today: no per-edit,
preview or whole-save work.

Derived state:
- (1) The seamless list. seams.py writes a listed country's pairs at 1.0 at the start of every join.
- (2) Each pack's header curve and factors, written by its solve. A pack keeps its old curve until its country's
  re-solve; that is the switch rule itself.
- Check after eu-rest (a scratch script, not checks/): every pack of a listed country is at (1.0, R, no flat) except
  the eight islands, so 533 packs plus Japan's 41.

## Done (eu-rest, with numbers)

- Both joins end with no run fault, every unit under 0.005.
- The header check above passes.
- Every Swiss and Luxembourg `net_commuting` row is placed at its target, or its capped zones are named.
- On the fit board, or L2's scripts if T-6292 isn't built: each number for NL, FR, DE, England and Italy is no further
  from its survey or census than L2's no-cut figure at the approved reach. Census ratios are taken times (1 - the
  country's work-from-home share).
- Italy: commuters between zones near 1.9x its census, and Audimob's bands within 40% (T-6294's goal).
- Anything further off is held by T-6326 for her yes; the freeze is refused for publishing until then.
- The 26 countries with no survey are judged by no-cut-plan.md item 4's settled checks: census commuting between
  zones within 40% where the board has a target, and each number inside the range of comparable surveyed countries.
  The comparables and the range come from her answer at the eu-chlu look.
- The one question for her, at the eu-chlu look (item 4's open part), proposed: for Europe, the comparables are the
  five surveyed European countries, and the range is their lowest to highest value of each number.
- Then T-5549's check (notes/T-5548-europe-plan.md section 4).

VERDICT: simplest. One table is both the switch and the reach. The solve that already writes each pack's curve now
reads it there, and the only extra code is one reader per language. No header pass and no second copy of a country's
settings.

## Appendix: new queue jobs (paste after the edits above)

```json
[
{"id": "eu-chlu", "task": "T-6263", "kind": "rebuild", "what": "Switzerland's and Luxembourg's solve units re-solved on their merged packs with no cut, a 10 km commute reach, 0.07 open borders, work from home and the published cross-border workers (Luxembourg about 229k, the Swiss cantons 414k), then the market, drives and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "join", "--reseam", "--ids", "zur,lum,brx,luz,gee,aag,vux,stg,vai,tci,tgu", "--merged-solve", "--jobs", "{cores}"], "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "need_gb": 1, "est_min": 60, "hold": "T-6263 (notes/T-6263-plan.md): lift once T-6307, T-6292, T-6325 and T-6326 have landed (the 31 countries on the fit board), L-A and L-B are committed, and T0's dry solves passed", "note": "notes/T-6263-plan.md; the test small before eu-rest; ends 'fit held' until her yes on CH and LU"},
{"id": "eu-rest", "task": "T-6263", "kind": "rebuild", "what": "the rest of Europe re-solved with no cut, each country's commute reach and 0.07 open borders: first the units holding the rebuilt airport and Erding rows (join, which ships them), then every unit of the other 18 countries (join --reseam), each with its market, drives and a freeze", "cmd": ["{py}", "-I", "trainworld/tools/chain.py", "{py}", "-I", "trainworld/pipeline/world_run.py", "join", "--countries", "DE,GB,IT,ES,PL,RO,GR,SE,NO,CZ,HR", "--merged-solve", "--jobs", "{cores}", "--port", "6393", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "join", "--reseam", "--ids", "par,rot,bud,vie,bru,ant,lie,tou,cop,lyo,hel,sof,dub,ams,lil,mar,bor,loi,mie,ved,pas,ise,lor,ain,sei,eur,hea,gar,ill,fin,mob,coe,bsr,hat,vau,mol,ois,som,ais,loe,cte,soe,ala,reu,ret,utr,kop,twe,noe,nox,ove,get,hss,leu,tuh,zui,mis,soh,wex,mdl,bod,kla,grx,pre,kok,zil,nir,bay,boo,sza,bck,fee,gyr,bny,hee,pok,osd,saz,trc,plv,bux,vrx,vek,pln,hou,mlt,noj,vet,sty,pos,kid,vil,ria,syj,fyn,poj,aan,ins,vxx,liw,moi,nrd,wev,crr,ktj,nmu,bge,bla,sfi,pir,pim,vam,phj,clv,int,cex,pum,huv,drx,maf,mrt,dbs,tan,pyi,hup,pys,doe,crm,vee,sbk,hte,yne,htc,mdw,hju,jay,kip,kno,nro,ane,wed,vew,zul,flv,nrf,rgi,cvd,oet,tme,brj,nic,aen,atj,trs,ces,loz,phs,ksu,ete,lpp,lox,lst,vim,kuz,ute,lis,pot,cye,sud,lem,fod,bcd,bcb,kyp", "--merged-solve", "--jobs", "{cores}"], "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "need_gb": 4, "est_min": 660, "after": ["eu-chlu", "t4876-mil-it", "t4876-ath-gr", "t4876-sto-se", "t4876-trd-no", "t4876-pra-cz", "t4876-buc-ro", "t4876-lon-gb", "t4876-gra", "t4876-mad-es", "t4876-war-pl", "t4876-pri-hr", "t5571-de-w2"], "note": "notes/T-6263-plan.md; ids: every registered pack of FR NL BE AT DK FI PT IE HU SK SI BG LT LV EE CY MT IS (registry order, 12-12); never-joined islands in the list solve nothing and keep their curve"}
]
```
