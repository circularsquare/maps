# T-5548 plan: no commuter cut at city lines, distance curves fitted to travel censuses (with T-5549's re-solves)

Read-only plan, 2026-12-08, for the trainworld and world-data orchestrators. Nothing built, solved or committed.
Inputs: notes/border-falloff-question.md, artifacts/trainworld/gemini/border-falloff-carbon.md, notes/T-4053.md,
notes/T-5549-state.md, notes/T-5725.md (the 12-07 wipe), notes/T-463.md, notes/T-171.md, notes/rebuildq.json and
`rebuildq.py status` at 14:05, notes/handoff-world.md, the code below. "(est.)" marks my estimates.

Her calls this plan carries out (12-07, DECISIONS 2026-12-07 T-5548): no cut at lines between zones of one country,
anywhere; each country's distance curve fitted to its travel census, a default elsewhere (maybe by income); US state
cut 0.23 -> about 0.3; country borders keep their cut; delete the near-line fade and the continuous-city list. Her
12-07 11:38: a country that can't get near its census comes back to her, no automatic local exception. Her standing
undershoot rule: at or a bit under published figures, within 25%.

## 0. Short version

1. The simplest model: a commuter's pull to a job is the home zone's own distance curve, wherever the job is. The
   only steps left are a US state line and a country border. The one new stored number is an optional "far-end
   length" per country, used only where a census shows the plain curve sends too many people between zones.
2. Measure first with no code (the six dry jobs already queued: no cut, write nothing). Japan's census target on
   today's packs is already computed (763,221 between packs, less telework).
3. **The 12-07 wipe changes the cost picture.** Every res-9 copy is gone except for countries rebuilt since (Spain's
   group, the Philippines, Uzbekistan, then Russia, NZ, ...). A writing joint solve refuses a unit with a member
   lacking one (`world_run.py:1974`, `stale_stamp` at 2052). So **Europe, Japan and China can only be re-solved
   by rebuilding every row of each unit first**. T-5549-state's solve-only `join --reseam` job for Europe would fault.
4. So folding is the plan, and it does save time: the queue already holds whole-unit rebuilds for most of Europe,
   Japan and China (held on that same res-9 gap). Each unit that waits for the new rule is rebuilt and solved once,
   not rebuilt, solved, then solved again: about one solve and one join saved a unit, roughly 9-11 h on 4 cores
   over Europe and China (est.). It saves nothing for jobs that run before the rule lands (Russia, NZ, Iraq with
   Australia, Morocco, Kyrgyzstan, Thailand, Vietnam). Their rebuilds bring back res-9 copies, so a later solve-only
   re-solve is cheap (est. 15 min to 3 h each, Russia the longest).

## 1. Where the cut, the state cut, the fade and the list live, and what goes

| Piece | Where (file:line) | After |
|---|---|---|
| City-line cut 0.5 and Japan's 0.5 | `pipeline/borders.json:3-4` (`admin1_default` JP, `pack_line_default`); read at `sim/src/bin/joint_gravity.rs:258-265` (fallback chain), `pipeline/seams.py:140` | key and JP entry deleted; domestic pairs take 1 |
| US state cut, cross-pack | `borders.json:3` `admin1_default` US 0.23; `joint_gravity.rs:263` | 0.3, the only `admin1_default` entry |
| US state cut, inside a pack | `pipeline/build_city.py:85` `BORDER_FACTOR_US = 0.23` (used at 989, and by `pipeline/usa.py:325` for every US tier 0 pack); Washington's own 0.45 at `build_city.py:181`; applied at runtime by `sim/src/demand/pack.rs:297` and `kernel/gravity.rs:1143-1162` | build_city reads borders.json's US value (one copy); Washington keeps its own 0.45 |
| Near-line fade (taper) | `joint_gravity.rs:7` (flag doc), `69` `DEFAULT_TAPER_KM`, `240-243`, `269-277`, `343-346`, `903`, `951`, `1714-1868` (`taper_enabled`, `taper_factor`, `nearest_in_grid`, `TaperTable`) and its tests in 1345-1713; `borders.json:5-6`; `pipeline/seam_record.py:58-71` | deleted |
| Continuous-city list (seamless) | `borders.json:9-` (353 pairs); `pipeline/seams.py` (202 lines) and `test_seams.py` (255); `joint_gravity.rs:8, 211-221, 256-257, 952-953, 1870-1901` and tests 1443-1500; `seam_record.py` seamless parts; `world_run.py` seams step 1641-1650 and `--reseam` 1856-1892 (it runs seams.py first); `tools/worker_allowlist.py:52`, `tools/test_worker_allowlist.py:56-114`; queue jobs t1193-stale, t1193-dry, t1193-in, t1193-rest; task T-1193 | deleted; T-1193 and its four jobs closed as folded (every such line becomes 1) |
| Value-pinning tests | `sim/src/demand/cross.rs:768-770`, `pipeline/test_crossunit_borders.py:272-273`, `joint_gravity.rs:1527-1562` | updated to the new values |
| Rule text | `docs/demand-worldwide.md` 456-463 and 1370-1387, `docs/demand-kernel.md` 21 and 39-40, `docs/demand-plain.md` 54, `SPEC.md` 123, `docs/adding-a-city-by-hand.md` 191 and 330, `docs/world-run.md` 46 and 272-275, `docs/code-map.md` 583 and 606, `docs/zones.md` 4, the borders.json note | rewritten to the rule below |

Not touched: country borders (`borders.json` `national`, `border_pairs.json`, `net_commuting.json` and
`border_slice.rs`), everyday outings (already 1 inside a country, `cross.rs:338-344`), long trips, the app.

**The one rule after.** A commute between two zones of one country weighs `f_home(d)`: the home pack's own curve
(`d^-pow exp(-d/km)`), with the country's far-end length where one is fitted. It is the same for a job in the home's
own pack or the next one. The only steps are a US state line (0.3; Washington's 0.45 inside its own pack) and a
national border. Invariant: a zone line inside a country (US state lines aside) does not change any home's weight on
any job. A zone that moves to another pack does take that pack's curve; that is a curve difference, not a step.

**Simplest model that makes the problem go away.** Store nothing new: take the cut out and use the curves each pack
already has. If every census country then comes out at or under its census, that is the whole task. The only number
added, and only where a census shows too many people commuting between zones, is one length per country,
`far_km`. It adds a factor `exp(-d / far_km)` to every commute of that country, inside a pack and across. That is
the same curve form with a shorter length (1/km' = 1/km + 1/far_km), so the game needs no new kind of curve.
Considered and dropped:
- **One curve per country in place of each pack's.** It would wipe out the metro and countryside difference (T-723)
  and Japan's census-fitted curves for each pack.
- **A distance falloff on cross-line pairs only.** That is the old step in another form: moving a line still moves
  commuters.

## 2. The fit

**Countries with a travel census, by what is on disk** (docs/data-register.md "Commuting"):
- **Japan**: 2020 census table 4, municipality flows. Target done: `artifacts/trainworld/scratch/border-plan/jp_target.json`, 763,221 between today's 41 packs less telework (835,185 raw).
- **France**: MOBPRO 2022 commune flows (on disk). Target to build.
- **Britain**: 2011 WU01EW, MSOA (on disk), England and Wales pairs only. Target to build.
- **Germany**: Pendleratlas, the ten largest flows per Gemeinde (on disk). That undercounts, so it is a lower bound. A Kreis-to-Kreis commuter table from the Bundesagentur would be better (? not looked for).
- **Netherlands, Italy**: no flows on disk (CBS; ISTAT's 2011 commuting matrix): a fetch each. If either is not in hand when the others are fitted, it takes the default and gets fitted later.
- **US**: LODES. It keeps the state cut and is not refitted here.
- **Canada**: 2021 flows exist (98-10-0459-01). Not in this round; its zones take the default.

**What is fitted.** One `far_km` per census country, only where the no-cut dry solve overshoots.

**Target and exit.** A country's between-pack commuters (pairs where both packs are in that country, from the dry
solve's report) are 0.75-1.00 times its census between the same units, less telework where the packs take telework
off. Every pack of the country still passes the gate's `mean_commute_km` check (`checks/pack_gate.py:696, 716`).
- **Already in range at no cut**: no `far_km` for that country.
- **Under 0.75 at no cut**: kept as it is and reported. The only lever left would be a new factor, which is hers to approve.
- **No `far_km` reaches the band without a pack failing `mean_commute_km`** (Japan is the likeliest; its curves were fitted on flows inside each pack): stop and bring it to her (her 12-07 rule).
- **Reported, not part of the exit**: the 10 largest pairs' ratio to the census for each country.

**Method.** Dry solves only, on today's packs (a dry solve writes nothing and needs no res-9 copy):
- first no cut (`--admin1 1.0 --no-seamless`, the six queued jobs);
- then, for each country that overshoots, at most three values of a new `--far-km L` trial flag, bisecting on the
  ratio.

**Default for countries with no census.** If no census country needs a `far_km`, none. Otherwise one value, the
median of the fitted ones. Income is not usable yet: six rich countries give no spread to fit against. It becomes
possible once a middle-income census is fitted (Mexico's 2020 sample by municipality of work, Brazil's 2010
commuting). File that as its own task if the fitted values differ a lot.

**Stored once.**
- `pipeline/borders.json` gets `"commute_far_km": {"default": null, "JP": ..}`, with each value's source in the note.
- Each pack solved after that records the value it was solved at (`decay_far_km` in its gravity block).
- `seam_record.py`, generalised, lists every pack solved at another rule, as it does for seamless factors today.
- With seams.py gone, nothing writes borders.json during a join, so it can be committed again. That is one fewer
  file uncommitted on purpose (handoff-world "Only a person knows").

## 3. What needs re-solving, and the cost on 4 cores

**Units the rule changes.**
- **Every solve unit in a country with more than one pack**: domestic pairs go from 0.5, or a seamless value, to 1.
  That is nearly every country with zones (by the registry: IN 781 packs, CN 717, ID 207, PK 196, BR 178, ...).
- **Single-pack countries**: change only if the default `far_km` is set.
- **US**: every unit with packs in two states (0.23 -> 0.3 across packs), and every multi-state pack's own gravity
  (inside a pack). That is a US rebuild.

**Unit costs** (rows about 2 core-min each to build and gate, T-5725; solves 20-40 s a member on 4 cores; a join
adds 30-60 min). A whole-unit rebuild also downloads its OSM extracts again (region downloads are deleted once
shipped); not timed. All figures (est.):

| Area | Rows | Rebuild + solve + join on 4 cores (est.) | Solve + join only, once res-9 copies exist (est.) |
|---|---|---|---|
| Census Europe (DE 74, FR 59, IT 56, GB 62, NL 18, BE 11, CH 10, AT 9, LU 1) | about 300 | 8-9 h | 5-6 h (T-5549-state's 300 min on 8 cores for the seven western units, plus GB and NL) |
| Japan | 41 | 3-4 h (t4405-tyo est 240 min) | about 75 min (824 s solve on 11-22, plus the market step) |
| China | 717 | about 10 h | 3-4 h (2.4 h solve, T-4617) |
| US, whole | 237 | 5-7 h | (needs the rebuild: the state cut inside a pack is set at build) |
| Rest of the world | about 3,400 | 3-4 days (T-5725's full-rebuild price) | with each country's next rebuild, as she said 12-07 ("should follow with the rest of the world") |

**Measurement and fitting** are dry check jobs.
- The six no-cut jobs are estimated at JP 14, FR 73, DE 42, IT 35, GB 35 and NL 30 min on 3 cores: 229 min in all.
- Fit sweeps take at most three more dry solves for each country that overshoots, so up to about 11 h on 3 cores in
  the worst case (FR alone 3.6 h). They write nothing and can share the machine with a rebuild.

## 4. Folding into the rebuild queue

Queue state at 14:05:
- t4876-kyp (Cyprus) is **running**, since 07:32, estimated at 60 min.
- t5657-ru (Russia's whole unit) is **ready**, waiting only on a landing lock. It is not running.
- The six t5548-*-dry jobs are ready at the very bottom. The runner looks only at its top ready job, so they sit
  behind about 12 h of rebuilds.

| Job(s) | Area | Fold? | Why |
|---|---|---|---|
| t4876-kyp (running), t5657-ru, t2108-nz, t5609-iq (Iraq and Australia), t4656-ma, t4823-kg, t4823-th, t4823-vn | not EU, JP or CN | **No, run as they are** | The rule can't land before them, and Russia gates 8800 (8800 stays on its older freeze until Russia lands). Each leaves res-9 copies, so its later re-solve is solve-only, at night. Saves nothing. |
| t4405-tyo (Izu and Bonins, her 12-07 ask "near top of build queue"), widened to all 41 JP rows | Japan | **No** | Waiting for Japan's fit costs her ask a day or two to save about 75 min of machine. Run it once widened; re-solve Japan solve-only after the rule lands. |
| t4876-mil-it, t4876-lon-gb, t5571-de-plan/w1/w2 (Erding, all of Germany once widened), t4876-war-pl, t4876-sto-se, t4876-ath-gr, t4876-pra-cz, t4876-buc-ro, t4876-trd-no, t4876-pri-hr, t4876-psh-xk, t4876-gra, t4876-mad-es | Europe | **Yes** | Already held on res-9 widening (or extents). Widen each to its whole unit and add "after T-5548's rule lands"; one rebuild and one solve each. Saves a solve and a join a unit. |
| 13 t4876-*-cn-* jobs, t1765-cn (584 members, night), t3033-cn-w1/w2/k2-w1/k2-w2, t5571-cn-hfe-* | China | **Yes**, merged into one China rebuild for each unit (as Russia's jobs were merged) | Same: every one needs its whole unit rebuilt anyway. |
| t1193-stale, -dry, -in, -rest | India, Indonesia, Bangladesh, others | **Drop** | The seamless list is gone; those lines become 1 at each country's next rebuild or a solve-only re-solve. |
| t1933-us (nine US metros' airport jobs; held "for the next US rebuild" with T-203) | US | **Yes**: one whole-US rebuild after the rule lands carries 0.3, T-1933 and T-203 | Saves a second US rebuild (5-7 h, est.). |
| New: whole-unit rebuilds of par-fr, rot-nl, bru-be, vie-at, zur-ch, lum-lu | census Europe with no queued job | T-5549's own jobs | They also carry T-5547's cross-border worker counts, which T-5549 then checks. |
| The six t5548-*-dry jobs | | **Move up**, right after the running job (3 cores, write nothing); JP first (14 min, decides whether landing L1 is needed at all) | Before running, check each job's --packs and --fixed against today's registry: the 12-07 JP failure came from a neighbour list copied from an old report (T-5760). |

**What must land first, in order:**
1. **L1**, the `far_km` code. It changes nothing on its own.
2. The fits.
3. **L2**, the rule switch, with the fitted table, in one commit and with no join in flight. A join already running
   reads the main tree's borders.json while using its frozen sim copy: it would solve with no cut but without
   `far_km`.
4. Then lift the folded jobs.

**Saved in all** (est.): one solve and one join for each folded unit (Europe 5-6 h, China 3-4 h), plus one US rebuild
(5-7 h). That is about 13-17 h of 4 cores. Nothing is saved for the eight jobs in the first row.

## 5. Landings (each one 90-minute run or less)

Agent minutes are the medians from `tools/agent_tokens.py stats`: "Trip figures, sim" 45 min, tooling 12 min.

**M0, measure.** World-data orchestrator, check jobs, no code.
- What: move the six dry jobs up and check their lists; the census-target script (`t5548_stage_a.py` in the
  border-plan scratch folder) gains FR, GB and DE targets, and NL and IT once fetched.
- Agent: about 45-60 min (Opus: data joins).
- NYC: none.
- Done when: each available census country has a no-cut ratio and an in/over/under verdict, in notes/T-5548.md.

**L1, `far_km` support.** Trainworld orchestrator, sim (`pack.rs`, `joint_gravity.rs`, kernel gravity, `pack_gravity`).
- Agent: about 45 min (Opus), with the Neon review at "Code written".
- NYC: **no change, to the bit.** No pack carries the new key, and the table is empty.
- Done when: the Rust tests pass; a dry tyo-jp solve with an empty table writes a report identical to one before
  the change; the NYC figure diff shows 0 change.
- If M0 shows every census country in range, L1 is not landed.

**F, fits.** World-data orchestrator, dry check jobs.
- What: up to three `--far-km` dry solves for each country that overshoots.
- Agent: about 20 min, to read the results and write the table.
- NYC: none.
- Done when: every census country meets the section 2 exit, or is written up for her.

**L2a, the rule switch, sim side.** Trainworld orchestrator.
- What: joint_gravity's domestic rule becomes 1 or the state value; the seamless and taper code and their flags
  (`--no-seamless`, `--taper-km`) are deleted; tests updated.
- Agent: about 45 min.
- Lands in **one commit** with L2b.

**L2b, the rule switch, pipeline, data and docs.** World-data agent; the trainworld orchestrator lands it with L2a.
- What: borders.json values (pack_line and JP gone, US 0.3, the `commute_far_km` table, seamless and taper keys
  gone); delete seams.py and test_seams.py and the world_run seams step; seam_record generalised; build_city and usa
  read the US value from borders.json; the worker allowlist lines for seams.py removed (the tooling freeze allows
  it: it deletes); the docs in section 1.
- Agent: about 45-60 min.
- Expected for L2a and L2b together, at landing:
  - **NYC: no change.** No US unit is solved by the landing, and the runtime reads no domestic value. The registry's
    `national` table is unchanged.
- Done when:
  - `rg "seamless|taper|pack_line_default" trainworld/sim trainworld/pipeline` finds only notes and archive;
  - `seam_record.py` lists every non-US pack solved before as stale;
  - a dry solve of one unit reads the table;
  - the NYC figure diff shows 0 change.

**D-EU, D-CN, D-JP, re-solves.** World-data orchestrator, queue jobs; data only.
- What: the folded jobs in section 4, plus T-5549's six new unit rebuilds and Japan's solve-only re-solve.
- Machine: section 3.
- NYC: none.
- Expected movement (est.):
  - Europe at no cut: commuters between zones of one country rise about 1.5-1.9 times before any fit (from Japan's
    1.87 and Guangdong's 1.7), mostly between neighbouring zones (Ruhr, Randstad, Lombardy, the edges of London and
    Paris). Within-zone commuting falls by as many. Then they are brought down to each census where a census exists.
  - Japan: by the Carbon review's reading of the shipped report, about 1.17M commute between packs today. That count
    may include some pairs twice, and against 763k it would be about 1.5 times the census. After the fit it is at or
    under the census: pairs next to a line (Gunma and Tochigi to Tokyo, Shiga to Osaka, Saga to Fukuoka) go up, far
    pairs go down, and Tokyo's own commutes shorten a little if Japan gets a `far_km`.
- Done when: the section 2 exit holds on the shipped reports, then T-5549's own goal (crossings within 25% of
  published counts).

**D-US, whole-US rebuild.** World-data orchestrator, queue; also carries T-1933 and T-203.
- Machine: 5-7 h on 4 cores (est.).
- NYC figure diff (est., interpolating T-171's 0.23 and 1.0 solves):
  - commuters crossing a state line go from 8.3% of NYC's commuters to about 10.5-11% (LODES 8.5%);
  - PATH up about 15k rides (125k to about 140k);
  - NJ Transit rail up about 20-25k;
  - Kings, Queens and Manhattan rail shares down about 1 point (the balance fills Manhattan's jobs from New Jersey);
  - the lines that move most: PATH, NJ Transit's Hudson crossings, Hudson-Bergen light rail.
  - T-1933's and T-203's changes land in the same diff, so it can't be split between them.
- Done when: every US pack is rebuilt and joined with `border_factor` 0.3 in its header (Washington 0.45), and the
  gate passes.

## 6. For Anita

Ask Anita: You asked for a US state cut of 0.3. Fitted on LODES, New York's line comes out at 0.23 and
Philadelphia's at 0.21, while Boston's and Providence's come out at 0.28-0.32. At 0.3 the New York save would send
about a quarter more people across state lines than LODES counts (est.: 10.5-11% of commuters against 8.5%), which
is over your "at or a bit under" rule. Keep 0.3, or stay at 0.23 for New York's sake? I'd keep 0.3, since it matches
New England and you asked for it, and treat it as a stated exception.

Decided here, to tell her (not asks):
- **No census**: the default for countries without a census is one value (the median of the fits), or none if no fit
  is needed. Income waits for a middle-income census.
- **Japan's islands**: the Izu and Bonin rebuild goes first, and Japan gets a short re-solve later.
- **Not waiting for the rule**: Russia and the other ready rebuilds run as they are.

This plan is a major demand design: per docs/orchestrator.md, the Fable/Carbon review comes before it goes to her.

## Brief decisions (first landing, L1: `far_km` support)

- **Kind and model**: feature; Opus; testing row "Trip figures, sim"; Neon review at "Code written"; no advisor.
- **Header**:
  - `gravity.decay_far_km` (km). Absent or null means none.
  - `PackGravity` gets `far_km: Option<f32>` and one accessor for the curve's length. Every place that builds a
    decay from `decay_km` goes through it (grep `decay_km` in sim/: kernel gravity, joint_gravity's `cross_tab`
    and in-pack tables, pack_gravity).
  - With no `far_km`, the accessor returns `decay_km` itself, with no arithmetic, so every pack today is bit-identical.
- **Table**:
  - `borders.json` key `commute_far_km`: `{"default": null}` at this landing, per-country entries later (L2b).
  - joint_gravity resolves each solved pack's country: country entry, else `default`, else none.
  - Fixed packs keep their header's value.
- **Trial flag**: `--far-km L` overrides the table for every solved pack (as `--admin1` does), for the dry fits.
  `--admin1` stays until L2a.
- **Record**: solved packs get `decay_far_km` in their gravity block and `far_km` in `gravity.joint` (beside
  `taper_km`, which L2a deletes).
- **Out of scope** (L2): no deletions, no borders.json value changes, no seam_record change.
- **Done when**:
  - `agent_cargo.py test --demand` passes, with one test for the absent-key identity and one for the composed
    length;
  - a dry tyo-jp solve before and after the change gives an identical `by_pack`;
  - the orchestrator's NYC figure diff shows 0 change.
