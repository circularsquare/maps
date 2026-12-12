# T-5548 plan: no commuter cut at city lines, distance curves fitted to travel censuses (with T-5549's re-solves)

**12-12: the plan of record is now notes/no-cut-plan.md (one page, for Anita); it wins where this differs.**

Revised 2026-12-08 after the Fable review (artifacts/trainworld/review/t5548-plan-fable-review.md, GOOD WITH CHANGES; all
nine changes taken). Read-only plan: nothing built, solved or committed. "(est.)" marks estimates.

## Target changed (her 12-08 16:55-17:00)

Her words: "the thing i really care about is calibrating the total number of trips at each distance, ignorign zone" ... "yeah, i think thatd be great."
- **The target** is all trips (commutes, everyday outings, long trips) per person per day in each straight-line distance band (0-2, 2-5, 5-10, 10-20, 20-50, 50-100, 100-300, 300+ km), game against each country's national travel survey: Japan first, then England, France, Germany, the Netherlands, the US. Within about 20% a band; 0-2 km looser (surveys miss short walks). Route or reported distances convert at about 1.3x straight line unless the survey gives straight-line bands.
- **Dials, all distance-only**: the commute far end (`far_km`, below), how far everyday outings reach, the long-trip rate. No zone-line cut anywhere (section 1's invariant stands). One-way flow into cities is second order.
- **Game side**: T-5849 (trainworld) counts a pack's trips per resident by band and kind; a population-weighted sample of packs per country (a big metro, a mid city, a rural pack) plus the joint solve's trips across packs.
- **Survey side** (world data): find each country's published trips-by-distance table; Japan is pieced together (person-trip surveys for everyday trips, MLIT's inter-regional survey for long ones) and checked first.
- Section 2's exit 1-3 (commuters between zones against the census) become checks beside this one, not the goal.

## For Anita (plain summary)

1. Commuters will no longer be cut in half where two zones of one country meet. Each person's pull to a job depends only on distance.
2. The only cuts left are US state lines (raised to 0.3, as you asked) and country borders.
3. First we measure each country with no cut against its commuting census (Japan, France, Italy, the Netherlands; Germany and Britain for reference only).
4. Where a country then sends too many people between zones, its distance falloff is made a little steeper, one number per country. Countries with no census get no extra number this round.
5. Europe's, Japan's and China's data can only be re-solved by rebuilding them whole now (part of the 12-07 data loss), so they get the new rule in the rebuilds the queue already plans for them.
6. That saves about 8-10 hours of machine time (est.). Measuring and fitting cost about as much again, but they have to happen anyway.
7. Rebuilds already about to run (Russia, New Zealand, Iraq with Australia, Morocco, Kyrgyzstan, Thailand, Vietnam, Japan's Izu and Bonin islands) go ahead as they are and get a short re-solve later.
8. The US change waits for the next whole-US rebuild. Before it, one quick New York-only trial gives the exact shift in your New York save.
9. Expected there (est.): commuters crossing a state line rise from 8.3% to about 10% of New York's commuters, PATH gains about 15,000 rides, NJ Transit rail about 20,000-25,000.
10. Nothing changes in the game until each country is re-solved.

Who does what: **[world data]** = the world-data orchestrator (runs, solves, queue, data values, census targets);
**[trainworld]** = the trainworld orchestrator (sim and app code).

## 1. The model, and where the pieces live

**The one rule after.** A commute between two zones of one country weighs `f_home(d)`: the home pack's own curve
(`d^-pow exp(-d/km)`), made steeper by the country's far-end length only where a census needs it. It weighs the same
for a job in the home's own pack or the next one. The only steps are a US state line (0.3; Washington keeps 0.45
inside its pack) and a national border.

Invariant: a zone line inside a country (US state lines aside) changes no home's weight on any job. A zone that
moves to another pack takes that pack's curve; that is a curve difference, not a step.

**Simplest model first.** Take the cut out and keep every pack's own curve: a data edit to borders.json.
`joint_gravity.rs:258-265` already takes 1 when the line factor is 1. The one possible new number is
`far_km` per country, added only where a census shows too many commuters between zones.
- `far_km` multiplies every commute of the country by `exp(-d / far_km)`, inside a pack and across. That is the
  same curve form with a shorter length (1/km' = 1/km + 1/far_km).
- So the solver writes the composed length into `decay_km` and keeps the pack's own as `decay_km_base`. It always
  composes from the base, so a second solve never applies it twice. This is the same way it already writes
  `flat_km` (`joint_gravity.rs:927`).
- The runtime and the WASM never see a new key.

Dropped:
- **One curve per country.** It erases the metro and countryside curves (T-723) and Japan's per-pack census fits.
- **A falloff on cross-line pairs only.** It keeps a line effect.

**The three checks Fable named, read in the code:**
1. **`pipeline/curves/t314_loo.py:70` reads the header's `decay_km` as the pack's own fitted curve** (`own=`).
   This is the tool that chooses the borrowed curve (`fitted_curves.json`). Once a pack carries a composed length,
   that tool must read `decay_km_base` when present. L1 changes that one line.
   - The same rule covers the two tools that rewrite a pack's gravity from its header: `pack_gravity --keep-zones`
     (`pack_gravity.rs:97-98`) and `coarse_zones.py:44`. Today both run only during a row's build, before its
     join, when there is no composed length yet. L1 makes `pack_gravity` refuse a header that has
     `decay_km_base` unless it is given `--decay-km`, so a later reuse can't quietly drop the base.
2. **`flat_near_km` (`kernel/gravity.rs:717-723`) depends on `decay_km` only through an exact test for the US
   curve.** It returns 0 for the US curve and 2 km for any other. A composed non-US length is never the US curve, and
   US packs get no `far_km`, so the flat near end is unchanged.
   - The runtime takes a pack's shipped factors only when its `decay_km` equals the run's parameter
     (`gravity.rs:897`). `api/setup.rs:17` copies the header's `decay_km` into that parameter, so a composed
     value still matches and the pack opens from its shipped factors.
3. **Can an app build meet a newer pack? Yes.** `data` is a shared junction, so agent trees' and the main tree's
   builds read live `data/packs` with whatever WASM they were built from (`freeze.py` hard-links only for
   production builds).
   - A runtime-only key would be ignored by an older build, which would then use the base curve with factors
     balanced on the composed one: the pack unbalances.
   - With the composed length in `decay_km`, every build reads the curve the factors were solved for. This check is
     why composition in the solver is the right way.

| Piece | Where (file:line) | Fate |
|---|---|---|
| City-line cut 0.5, Japan's 0.5 | `pipeline/borders.json:3-4`; read at `joint_gravity.rs:258-265`, `seams.py:140` | **Values commit**: `pack_line_default` 1 (the key stays: `seams.py:140` indexes it directly and would fail on a missing key), JP entry gone |
| Continuous-city list | `borders.json` `seamless` (353 pairs); `seams.py`, `test_seams.py`; `joint_gravity.rs:8, 211-221, 256-257, 952-953, 1870-1901`, tests 1443-1500; `seam_record.py` seamless parts; `world_run.py` seams step 1641-1650; `tools/worker_allowlist.py:52`, `tools/test_worker_allowlist.py:56-114`; queue jobs t1193-stale, -dry, -in, -rest; T-1193 | **Values commit**: list emptied. At the next join `seams.py` writes pairs back, all at 1 (`seams.py:144`, base + t x (1 - base) with base 1), which reads the same as no pair. **Cleanup later**: code deleted, T-1193 and its four jobs closed as folded. |
| Near-line fade | `joint_gravity.rs:7, 69, 240-243, 269-277, 343-346, 903, 951, 1714-1868` and tests; `borders.json:5-6`; `seam_record.py:58-71` | Already off (0). **Cleanup later** |
| US state cut, across packs | `borders.json:3` `admin1_default` US 0.23; `joint_gravity.rs:263` | 0.3 in **the commit that starts the US rebuild**, not in the values commit |
| US state cut, inside a pack | `build_city.py:85` (used at 989 and by `usa.py:325`); Washington 0.45 at `build_city.py:181`; applied by `pack.rs:297`, `kernel/gravity.rs:1143-1162` | Same commit: `build_city` reads the US value from borders.json (one copy); Washington keeps 0.45 |
| Value-pinning tests | `sim/src/demand/cross.rs:768-770`, `pipeline/test_crossunit_borders.py:272-273`, `joint_gravity.rs:1527-1562` | Move with the values commit (and the US commit for 0.23 -> 0.3) |
| Solve-only join | `world_run.py` `join --reseam` 1856-1892 (runs `seams.py` first) | **Kept** at cleanup, without the seams step, under a plain name: `join --solve-again --ids` |
| Rule text | `docs/demand-worldwide.md` 456-463 and 1370-1387, `docs/demand-kernel.md` 21 and 39-40, `docs/demand-plain.md` 54, `SPEC.md` 123, `docs/adding-a-city-by-hand.md` 191 and 330, `docs/world-run.md` 46 and 272-275, `docs/code-map.md` 583 and 606, `docs/zones.md` 4, borders.json note | Rule text with the values commit; the code-path lines with the cleanup |

Untouched: country borders, `border_pairs.json`, `net_commuting.json`, everyday outings (already 1 inside a
country), long trips, the app.

**Stored once.**
- `borders.json` `"commute_far_km": {"<CC>": km}`. No `default` entry this round.
- Each solved pack records `decay_km_base`, and `gravity.joint.far_km` for what it was solved at.
- `seam_record.py`, generalised at cleanup, lists packs solved at another rule. Its list is a note in a join, not a
  block (`docs/world-run.md` 284), so about 4,000 stale packs stop nothing.
- Once `seams.py` is gone, nothing writes borders.json during a join, so it can be committed again.

## 2. The fit

**M0, measure first, no code. [world data]**
- **Two dry solves per country**, both writing nothing and needing no res-9 copy:
  - a **baseline** at today's values (seamless on, `admin1` as shipped);
  - **no cut** (`--admin1 1.0 --no-seamless`, the six queued t5548-*-dry jobs).
- **Check the baseline first.** The shipped joint reports went in the wipe; only ceb-ph, tas-uz and val-es are left in
  data/work. Japan's baseline should come out near the roughly 1.17M between packs that the Carbon audit read from the
  shipped report. If it doesn't, the measuring chain is off before any fit. These dry solves read merged packs, while
  the shipped solves read res-9 packs, and nobody has checked that the two agree.
- **The ratio, defined**:
  - Model: the `by_pack` cells where both packs are in the country.
  - Census: commuters between the same packs' units, less telework where the packs take it off.
  - Fixed foreign packs (Japan's nine Korean packs, for example) are out on both sides.
  - `by_pack` includes the 1% long add-back (`joint_gravity.rs:795`). That is right against a census that counts
    every commuter, and it is stated in the report.
- **The long add-back, split out.** `LONG_SHARE` is 0.01 of every zone's workers, sent to jobs 50-150 km away,
  unbalanced, with border factors applied (`joint_gravity.rs:65, 461-506`).
  - Its part across packs is the report's `long.commuters` minus `long.within_pack` (all foreign pairs included,
    which are small in these units).
  - Japan's 1% is about 500k commuters (est.) against a census of 763k between packs. Spain's shipped report has 105k
    of 709k across packs.
  - `far_km` cannot shrink it, and removing the cut sends more of it across lines.
  - M0 **reports this before any fitting**. If the overshoot sits there, the lever is that worldwide share, and that
    is her question (section 6).
- **Census targets**:
  - **Japan**: done, 763,221 (`artifacts/trainworld/scratch/border-plan/jp_target.json`).
  - **France**: MOBPRO 2022 (on disk).
  - **Netherlands, Italy**: CBS and ISTAT's 2011 matrix (to fetch).
  - **Germany (report-only)**: Pendleratlas, the ten largest flows per Gemeinde, a lower bound.
  - **Britain (report-only)**: 2011 WU01EW, England and Wales only.
  - Fitting either of the last two to the 0.75-1.00 band would steepen a curve that may not need it. They are fitted
    only when a full table is in hand (the Bundesagentur's Kreis-to-Kreis table, not looked for yet).
- Done when: each country has its baseline (Japan's checked), its no-cut ratio with the long add-back's part beside
  it, its distance-band and top-pair tables, and a verdict (in, over or under), in notes/T-5548.md.

**What is fitted.**
- One `far_km` per census country (Japan, France, Netherlands, Italy), and only where no cut overshoots.
- **The default is none**: countries without a fitted census keep their own curve, which for most is already the
  borrowed curve (T-314). A median would shorten commutes inside every pack with no figure behind it, and would hit
  packs with their own fitted curves (Toronto).
- Method: at most three dry solves at `--far-km L`, bisecting on the ratio.

**Exit, for each fitted country, stated before the runs:**
1. The total ratio is 0.75-1.00.
2. **By distance band** of the two packs' centres (0-50, 50-100, 100-150 km), each band's ratio is 0.6-1.25. This is
   the shape test: the 12-06 finding was the right total with too few commuters near the line and too many far.
3. **Player line** (her 12-08 16:55): no pair among the country's 20 largest census pairs, both directions counted
   together, is above 2 times its census; and the country's commuters by distance between home and work (all of them,
   inside zones and across: 0-2, 2-5, 5-10, 10-20, 20-50, 50-100, 100+ km) each hold a share within 20% of the census's.
   One-way flow into cities is second order (her 12-08).
4. Every pack passes the gate's `mean_commute_km` check (`checks/pack_gate.py:696, 716`).

Outcomes:
- **In range at no cut**: no `far_km`.
- **Under 0.75 at no cut**: kept and reported. The only lever would be a new factor, which is hers.
- **No `far_km` meets 1-4** (Japan is likeliest, since its curves were fitted inside each pack, and the one-way
  pulls into Osaka can't be made by a symmetric gravity): it goes to her, by her 12-07 rule.

## 3. What needs re-solving, and the cost on 4 cores

- **The 12-07 wipe.** The res-9 copies are gone except in countries rebuilt since (data/work/res9 has 187 stamps).
  A writing joint solve refuses a member without one (`world_run.py:1974`, `stale_stamp` at 2052). So **Europe,
  Japan and China can only be re-solved after rebuilding every row of each unit.** T-5549-state's solve-only Europe
  job would fail.
- **Every multi-pack country changes** (domestic pairs 0.5 -> 1). Single-pack countries don't, since there is no
  default `far_km`. The US changes only with its own rebuild.

| Area | Rows | Rebuild + solve + join, 4 cores (est.) | Solve + join only, once res-9 copies exist (est.) |
|---|---|---|---|
| Census Europe (DE 74, FR 59, IT 56, GB 62, NL 18, BE 11, CH 10, AT 9, LU 1) | about 300 | 8-9 h | 5-6 h |
| Japan | 41 | 3-4 h (t4405-tyo est 240 min) | about 75 min |
| China | 717 | about 10 h | 3-4 h |
| US, whole | 237 | 5-7 h | needs the rebuild (the state cut inside a pack is set at build) |
| Rest of the world | about 3,400 | 3-4 days (T-5725) | with each country's next rebuild (her 12-07) |

Rows take about 2 core-min to build and gate (T-5725). Solves take 20-40 s a member on 4 cores; a join adds 30-60
min. Whole-unit rebuilds also download their OSM extracts again; that time isn't counted.

## 4. Folding into the rebuild queue [world data]

Queue at 14:05:
- t4876-kyp (Cyprus) is running.
- t5657-ru (Russia) is ready, waiting only on a landing lock.
- The six t5548-*-dry jobs sit at the bottom. The runner takes one job at a time, its top ready one, so they sit
  behind about 12 h of rebuilds.

| Job(s) | Fold? | Why |
|---|---|---|
| t4876-kyp, t5657-ru, t2108-nz, t5609-iq, t4656-ma, t4823-kg, t4823-th, t4823-vn | **No** | The rule can't land before them, and 8800 waits on Russia. Each leaves res-9 copies, so its later re-solve is `join --solve-again` at night. Saves nothing. |
| t4405-tyo (Izu and Bonins, her ask), widened to all 41 JP rows | **No** | Folding would delay her ask a day or two to save about 75 min. Japan solves again after its fit. |
| t4876-mil-it, -lon-gb, -war-pl, -sto-se, -ath-gr, -pra-cz, -buc-ro, -trd-no, -pri-hr, -psh-xk, -gra, -mad-es; t5571-de-plan/w1/w2 | **Yes** | Already held on res-9 widening or extents. Widen each to its whole unit and add "after T-5548's values commit". |
| 13 t4876-*-cn-* jobs, t1765-cn, t3033-cn-*, t5571-cn-hfe-* | **Yes**, merged into one rebuild per China unit | Same. China has no census, so it waits only for the values commit, not for fits. |
| t1193-stale, -dry, -in, -rest | **Drop** | The list is gone. Those lines become 1 at each country's next solve. |
| t1933-us (and T-203) | **Yes**, one whole-US rebuild carrying 0.3 | See D-US. The rebuild is a cost of the 0.3 change, not a saving. |
| New: whole-unit rebuilds of par-fr, rot-nl, bru-be, vie-at, zur-ch, lum-lu | T-5549's own | They also carry T-5547's cross-border counts, which T-5549 checks. |
| t5548-*-dry plus six baselines | **Run beside the queue**, as a hand-started job on 3 cores, after checking each job's --packs and --fixed against today's registry (T-5760's cause) | The runner can't run them in parallel. |

**Time, honestly (est.):**
- **Saved**: one solve and one join for each folded unit, about 8-10 h of 4 cores (Europe 5-6 h, China 3-4 h).
- **Spent on fitting**: M0 with baselines about 7.6 h of 3 cores (229 min twice), plus fit sweeps up to about 11 h of
  3 cores in the worst case. Fitting costs about what folding saves, but the fit is the task itself.
- **Waiting**: Europe's and China's held jobs wait for the values commit. They are held on res-9 widening anyway.
- **Not a saving**: the US rebuild (5-7 h) is a cost of the 0.3 change.

## 5. Steps, in order (each one 90-minute run or less)

Agent minutes are the medians from `tools/agent_tokens.py stats`: "Trip figures, sim" 45, tooling 12.

1. **M0, measure.** [world data]: check jobs, plus a scratch census-target script.
   - Agent: about 45-60 min (Opus, data joins).
   - NYC: none.
   - Done when: section 2's M0 line.
2. **L1, the trial flag and composition in the solver.** [trainworld]: `joint_gravity.rs` only, plus one line in
   `t314_loo.py` and `pack_gravity`'s refusal.
   - Agent: about 45 min (Opus), with the Neon review at "Code written".
   - NYC: **no change.** The runtime is untouched and no WASM is rebuilt.
   - Done when: Rust tests pass; with an empty table, a dry tyo-jp solve gives the same `by_pack` as before;
     `--far-km` sets `decay_km` to the composed length and `decay_km_base` to the original, and a second solve
     gives the same result.
   - Skipped if M0 shows every census country in range.
3. **F, fits.** [world data]: dry check jobs, about 20 min of agent time.
   - NYC: none.
   - Done when: each fitted country meets exit 1-4, or is written up for her.
4. **V, the values commit.** [world data], with the trainworld orchestrator's OK on the two sim test files.
   - What: `pack_line_default` 1, JP gone, `seamless` emptied, `commute_far_km` filled; the three pinned tests;
     the rule text in docs.
   - When: the queue paused and no join in flight. A running join reads the main tree's borders.json with its frozen
     sim copy.
   - NYC: **no change.** No US value moves, the runtime reads no domestic value, and the registry's `national` table
     is untouched.
   - Done when: tests pass; a dry solve of one unit reads the table; the NYC figure diff shows 0 change.
5. **D-EU, D-CN, D-JP, the re-solves.** [world data]: lift the folded jobs, add T-5549's six, and run Japan's
   `join --solve-again` after t4405-tyo.
   - NYC: none.
   - Expected (est.): commuters between zones of one country rise about 1.5-1.9 times at no cut, mostly between
     neighbouring zones (Ruhr, Randstad, Lombardy, the edges of London and Paris), then are brought down to the
     census where it is fitted. Japan comes down from about 1.5 times its census to at or under it, with near-line
     pairs up and far pairs down.
   - Done when: exit 1-4 hold on the shipped reports, then T-5549's own goal (crossings within 25% of published
     counts).
6. **Cleanup.** [trainworld] for the sim part (taper, seamless, `--no-seamless`, `--taper-km`, their tests);
   [world data] for the pipeline part (`seams.py`, `test_seams.py`, the seams step, `seam_record` generalised,
   `--reseam` renamed `--solve-again`, the allowlist lines, `docs/world-run.md` and `docs/code-map.md`).
   - Agent: about 45 min each.
   - NYC: none (dead code).
   - Lands whenever; blocks nothing. The tooling freeze allows it, since it deletes.
   - Done when: `rg "seamless|taper|pack_line_default"` over sim and pipeline finds only notes and archive.
7. **US-trial.** [world data]
   - What: one `pack_gravity --border-factor 0.3 --keep-zones` on the New York pack, written to a scratch copy (as
     T-171 did at 1). Check first that pack_gravity accepts the merged pack; `coarse_zones` refuses merged ones.
   - Then [trainworld]: one NYC figure diff with that copy, the clean shift.
   - Expected (est.): commuters crossing a state line go from 8.3% to 9.7-10.8% of New York's commuters (straight
     line 9.7%, proportional 10.8%; LODES 8.5%); PATH up about 15k; NJ Transit rail up 20-25k; Kings, Queens and
     Manhattan rail shares down under 1 point; most moved: PATH, NJ Transit's Hudson crossings, Hudson-Bergen light
     rail.
8. **D-US.** [world data]
   - What: the commit that starts it moves `admin1_default` US to 0.3 and makes `build_city` read it; then the
     whole-US rebuild with T-1933 and T-203.
   - Machine: 5-7 h on 4 cores (est.).
   - Done when: every US pack is rebuilt and joined with `border_factor` 0.3 (Washington 0.45) and gates.
   - NYC: the step 7 trial's shift within 1 point of New York's cross-state share. The diff also carries T-1933's and
     T-203's changes, which the trial separates out.

## 6. For Anita

**Tell (not an ask)**: the US state cut goes to 0.3, as she asked.
- She noted on 12-07 that New Jersey and Camden counts reflect poor transit, not demand, so they aren't a fitting
  target.
- New York will send somewhat more commuters across state lines than LODES counts. The trial's exact figure comes
  before the US rebuild (est. 9.7-10.8% against 8.5%).

Draft DECISIONS line (with D-US):
> 2026-12-xx (Anita, T-5548): US state-line cut 0.3 for every US pack and pack pair, Washington's own 0.45 kept. A stated exception to "at or a bit under published figures": New York's cross-state commuters come out at about X% against LODES's 8.5% (measured on the New York trial), since NJ/Camden counts reflect poor transit, not demand.

Questions only she can answer, asked only if M0 or a fit needs them:
- **(a)** If most census countries need a steeper far end, should countries with no census get one too (a new
  worldwide factor)? I'd keep their curves as they are.
- **(b)** If the overshoot sits in the 1% long add-back, lower that worldwide share or leave it? Japan failing its
  fit goes to her anyway, by her 12-07 rule.

Decided here, to tell her: Japan's islands go first and Japan gets a short re-solve later; Russia and the other ready
rebuilds run as they are; there is no default far-end length this round.

## Brief decisions (first code landing, L1) [trainworld]

- **Kind and model**: feature; Opus; testing row "Trip figures, sim"; Neon review at "Code written"; no advisor.
- **Files**:
  - `sim/src/bin/joint_gravity.rs`;
  - `pipeline/curves/t314_loo.py:70` (read `decay_km_base` when present);
  - `sim/src/bin/pack_gravity.rs` (refuse a header with `decay_km_base` unless given `--decay-km`).
  - No `pack.rs` or kernel change, and no WASM.
- **Table**:
  - `borders.json` `commute_far_km`: `{CC: km}`, absent until the values commit.
  - Each solved pack takes its country's entry or none; fixed packs are untouched.
- **Trial flag**: `--far-km L` overrides the table for every solved pack, for dry fits. `--admin1` stays.
- **Composition**:
  - base = `decay_km_base` if the header has it, else `decay_km`.
  - With a `far_km`: `decay_km` = 1 / (1/base + 1/far_km), `decay_km_base` = base, `gravity.joint.far_km` =
    far_km.
  - With none: `decay_km` = base exactly, `decay_km_base` removed, so today's packs are byte-identical.
  - The composed length feeds both the in-pack tables and `cross_tab`. `flat_km` is computed as today.
- **Done when**:
  - `agent_cargo.py test --demand` passes, with one test for "no far_km leaves the curve unchanged" and one for
    "solving twice composes once";
  - a dry tyo-jp solve with no table gives the same `by_pack` as before;
  - NYC needs no figure diff (nothing it reads changes).
