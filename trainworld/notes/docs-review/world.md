# Docs review, share `world`

Files: `docs/adding-a-country.md` (AC), `world-run.md` (WR), `zones.md` (Z), `world.md` (W), `adding-a-city-by-hand.md` (BH), `data-register.md` (DR). Line numbers are as of 2026-12-24. Written to be handed to the world data orchestrator; nothing here has been changed in the docs. Questions only that orchestrator can answer are at the end.

## Summary

- **Size**: 3,188 lines, 382 KB (AC 31, WR 74, Z 74, W 24, BH 38, DR 141).
- **Could go without losing a rule**: about 120 KB, a third. Made by judging each section's size after an edit (cut plan below), so it is an estimate and not a count. DR's first tables and Z section 2 are the largest parts.
- **General state**: the constants, thresholds, script names and lock rules I compared mostly agree with the code. The trouble is (a) steps the runner or the queue has taken over, still written as hand steps, (b) the old fitted-curve model, still described in five of the six files, and (c) rules that live only in `orchestrator-world.md` and never reached the playbook.
- **Finds**: 36. Wrong now or missing 19, contradicts 4, said more than once 3, shouldn't be there 4, hard to use 3, design 3.

## 1. Wrong now or missing, worst first

1. **AC: the playbook never mentions commute reach, farm workers or the fit board.** l.11-12 says "no calibration beyond the gate" (WR l.76 says the same). But `docs/orchestrator-world.md` (l.65 on, "Commute reach", "Farm and family workers"; l.158 on, "Before a region's run") wants, before a country's solve: a `commute_reach_km` entry, `vulnerable_at_home` 0.5 where farming is 7% of jobs or more, and factors of 0 for closed borders, all in `pipeline/borders.json`. Afterwards it wants a fit-board measure.
   Evidence: `build_city.add_gravity` (l.949) takes the reach from borders.json and falls back to 10 km. borders.json has 113 countries; of the 37 country codes with planned rows, only Nigeria has an entry. Surveyed or recently solved poor countries are at 5-8 km. WR l.520: "The first measurement on no cut must pass every bar, even if the country just joined the board"; WR l.543: the job otherwise waits in `fit held`.
   An agent following AC would build and solve at 10 km, probably miss the fit bars, and have to solve again (borders.json is a hashed solve input, WR l.383-385).
   Fix: a step between AC 4 and 5 (reach, farm share, closed borders, each with its why in the note), and in AC 8 `fit_board.py measure XX`, with a link to orchestrator-world for what ships without asking.

2. **The fitted and borrowed commute curves are described as live; no build uses them.** `build_city.add_gravity` l.949-957 always passes border factor 1, power 1 and the country's reach. `tier0.choose_curve` (l.993) returns at once when a reach exists, and the default means one always does. So `"curve": "borrowed"`, `"borrowed_zone"`, `{"bands": ...}`, `decay_pow`, `decay_km` and `border_factor` in a config change nothing.
   Stale text: WR l.151, l.752, l.758; Z l.199, l.420-422, l.498-505; BH l.5, l.74-75, l.401-402, l.414, l.428-429, l.432, l.443, l.449-450, l.459; DR 34 lines naming the borrowed or zone curve (mostly the Commuting table, l.249-271) and archetypes A to D (l.445-484). BH l.323 is right for the US (reach 25 km), stale for the other columns.
   An agent would spend hours finding a distance table and fitting a curve that is then ignored, or pick an archetype by it.
   Fix: one sweep over the six files. "How far people commute" is one rule: the reach in borders.json, set against the fit board. Archetypes keep only what still differs: where people and jobs come from. `docs/demand-worldwide.md` has 6 such lines too (outside my share; not judged).

3. **AC 3 item 7, AC 5, AC 8 and BH 4: the hand-made sim copy is superseded.** AC l.195-198, l.235-236, l.250-251 and l.338 have the agent build a kit copy with `setup_sim.py` and set `TW_SIM_DIR` in every .cmd. `world_run.freeze_sim` (l.725) and `rebuildq.py` already freeze `sim/` into a cache with all junctions, unless `TW_SIM_DIR` is set (WR l.100-108). Following AC opts out of the safe route and brings back the failure AC l.250 warns of.
   BH l.86-90 is worse: it makes junctions for `data` and `app` only, but `sim/src/demand/intercity.rs` l.111 includes `pipeline/longhaul.json`, so that copy won't compile.
   Fix: delete all of it; one line: "the run freezes its own sim copy; leave `TW_SIM_DIR` unset". Then WR l.106's link to "by-hand 4" goes too.

4. **AC never says how its code and data edits reach the main checkout.** AC 1-3 and 7 have the agent edit `country_rules.py` (`ZONE_RULES`, `ARCHETYPE`, `ADMIN_TOTALS_CONFIGS`, `SOLVE_REGIONS`). Runs use the main checkout, and landings touching `pipeline/` are refused while any job runs (WR l.110-115). AC 7 puts `SOLVE_REGIONS` just before the solve, when a landing is most likely to be refused.
   Separately, AC l.327-332 has the agent write `zone-names.json` and `realms.json`. Both are in `freeze.GAME` (`freeze.py` l.83-86); landings refuse direct edits to those and the next sync overwrites hand commits (WR l.418-420, `orchestrator/landing.md` l.53).
   Fix: one short section "What you edit and how it lands": all `country_rules.py` edits in one tree, landed before the live plan, `SOLVE_REGIONS` included (the plan already says which countries need it); the two game files edited in the main working copy under their lock and left uncommitted (route to be confirmed, question 1).

5. **AC 5 and 7 start a detached run by hand; world jobs now go through the rebuild queue.** AC never names `tools/rebuildq.py`. `orchestrator-world.md` "Runs" files jobs there, and the queue handles cores, locks, pausing for landings, backups and pruning. A run started from the kit's `run.cmd` is outside all of that, and `rebuildq.py pause` doesn't stop it. WR l.94 "up to 12 on an overnight run Anita approves" also predates the queue's own core limit (`world_cores` in `notes/rebuildq.json`, 4 today).
   Fix: AC 5 and 7 become "file a queue job" with one example entry each for build and solve; the .cmd recipe goes. Keep `world_run.py ... --dry`.

6. **BH 7: the hand solve writes live packs, and its last step fails.** l.205-211 gives `merge_cells --undo`, `intercity --group auto`, `merge_cells`, `register`. That chain runs on live packs with no stage and no way back. `world_run.py solve T-x <id>` takes any registered pack and does the same in a stage.
   l.194 puts `routes.py <id>` last, after section 4 has merged the pack; BH l.113-130 say routes run before the merge and refuse a merged pack.
   Fix: section 7 becomes "register it, then `world_run.py solve`".

7. **AC l.168: `checks/town_centres.py --apply` isn't limited to your country.** The script takes no ids (l.33): `--apply` rewrites `center` in registry.json for every listed zone in the world. An agent fixing one town would move start points elsewhere.
   Fix: "run it without `--apply`, then set your own row's `center` under the registry lock", or add an ids argument (design 3).

8. **AC l.51-52 and BH l.397: `admin_totals.py dry <ISO2>` is given as a pre-build check.** It reads built packs' `data/work/<id>.tier0_signals.npz`, so for a country never built it prints only its header, which reads like a pass.
   Fix: before the first build use `check` and `ghsl`; `dry` is for a country that already has packs.

9. **WR l.148-167 states the old zone floor.** "a zone under the floor (0.5M, or 100,000 over 100,000 km²; 1M in China and Taiwan)". Z l.102-107 and `pipeline/zone_size.py` have the floor falling with the zone's land (1.5M to 0.4M) since T-6927, and India at 1M too.
   Fix: delete the restatement from "The free units are grouped" to "needs no input of its own"; link to Z 2. Keep the `--out` dry-run line.

10. **AC 6 and 8 assume gate pictures and row files for every row.** l.277, l.281 and l.315-317 use `gate/<id>-line.png` and `<id>.row.json`. The browser check samples about a tenth of rows (`pack_gate.BROWSER_SAMPLE` 0.1, WR l.243-255), so most rows have neither, and the "one rural zone" of the load check often won't.
    Fix: say it is a sample, and how to make a row file for a zone outside it (`pack_gate.py <id> --browser-only`, WR l.303).

11. **AC l.191 "smoke 20 of 20 on your own Vite" and l.325 "Smoke 22 of 22".** `checks/smoke.mjs`'s header says it runs on master after a batch lands and before a publish, not in agent trees, and it prints its own count. WR l.301-304 also asks for it before a world run.
    Fix: drop both from AC and the WR clause; if one is wanted, the orchestrator runs it.

12. **Z 2 opens with a rule that no longer decides anything.** l.67-79: a unit is modelled when it "touches two different city zones ... Today that is Worcester MA". Covered countries are now cut whole into zones (l.79 on), the US included. l.40, "One unit per zone", is also superseded by the merge rule (l.110 on).
    Fix: open with "a covered country is all zones, apart from dead space", and drop l.67-79 except the Japan exceptions `japan_zones.json` doesn't show.

13. **Z l.336-341 "Data": people "from Kontur (H3 resolution 8)" where a country has no small-area jobs.** Tier 0 uses GHSL GHS-POP (BH's inputs table, DR). `tier0.py` and `build_city.py` never mention Kontur; only `market_zones.py` and `world_field_build.py` do.
    Fix: replace the paragraph with a link to DR and BH's inputs table.

14. **Z l.451-454 and l.467-468: the joint solve's tolerance.** The doc says "to 1e-8 relative ... about 40 steps" and quotes Japan at 8e-4. `intercity.py` l.45-46: `SOLVE_STEPS = 300`, `SETTLED = 0.005`; a solve still over it at 300 steps writes nothing that merges. An agent would treat a normal finish as a failure.
    Fix: the two constants by name and what happens past the step limit.

15. **About 22 names are given as `world_plan.X` but live elsewhere.** `ZONE_RULES`, `LEFT_OUT`, `LINES`, `ABSORB`, `CORRIDORS`, `GAP_FILL`, `DE_FACTO`, `DE_FACTO_TAKE`, `GB_SPLIT_FAR`, `NE_INSIDE`, `NE_REPLACE`, `NUTS_STRAY`, `COMMUTE_FLOWS` are in `country_rules.py`; `FUA_WHOLE`, `ZONE_ALONE_MIN`, `CARRY_RELAX`, `centre_name`, `far_towns` in `plan_zones.py`; `census_isos`, `census_units`, `retired_ids`, `state_lost` in `plan_sources.py`; `gravity_flows` in `zone_travel.py`. `world_plan.py` only imports them, so an agent looks for the table in the wrong file.
    Fix: one mechanical sweep. Likewise BH l.391: `admin_totals.py`'s `CONFIGS` is `country_rules.ADMIN_TOTALS_CONFIGS`.

16. **WR l.763-773, the country module table.** It gives china and korea "none", but `china.plan_hooks` supplies township population (Z l.200 says so) and korea's supplies the KR admin totals. `admin_totals`, the module most new countries use, and turkey are missing. canada's row omits population.
    Fix: delete the table; each `plan_hooks` docstring says what it gives. Keep one line naming `admin_totals` as the usual choice.

17. **DR rows behind the plan.** Of the rows I checked, these are wrong against `world_plan.json` or the registry:
    - Archetype D where the rows are C on `admin_totals`: Vietnam (93 rows), Thailand (67), Iraq (38), Uzbekistan (36), Kyrgyzstan (6), Peru (26), Qatar, Kuwait. Vietnam contradicts itself: its Population cell says the 2019 census is used.
    - South Korea says `korea.plan_hooks` "gives none"; 23 rows are C on the census.
    - North Korea "planned, not built": 29 zones are registered. China "other provinces planned in waves": 716 registered. Norway "5 more planned" and Finland's planned zones: all registered.
    - Bangladesh 142, registry 141.
    Right: Japan 41, Iran 84, Spain 46, Lebanon 4, Laos 11; Armenia, Azerbaijan, Georgia, Afghanistan.
    An agent rebuilding Peru or Iraq from its row would drop the census. Fix: see cut plan 8.

18. **References to CLAUDE.md headings that don't exist.** AC l.10-12 ("Working here", "Agent working rules"), BH l.10-11 ("Working here", "General sources and methods only"), BH l.265 ("Keep your context lean"). Same for `tools/country/backup.py`'s docstring ("Pack rebuilds"). AC l.16 "each with a `--help`" also goes against CLAUDE.md's rule on `--help`.
    Fix: state the rule in place in a few words, or drop it.

19. **W: lines overtaken by the build.** l.67 `tile_of` "calls trigonometry today" (design voice). l.122-124 "A Europe market later is a second market entry": there is one world market, and every zone has `market` -1. l.194-195 "Paris also 0 until it has its +1 entry": Paris is registered. Z l.779-781 lists "the Northeast, Toronto, London, Tokyo" as the separate clusters.
    W l.236 says to replace China's 2027 holidays by hand when the notice comes out in November 2026. `pipeline/china_holidays.json` still has 2027 as `"source": "pattern"` on 12-24. That is a small open job, if the notice is out (I had no network).

## 2. Contradicts

20. **WR l.91-92 against AC l.163.** WR: apply `zone_new_origins.py --out` values "to the plan under the plan lock" by hand. AC: `--apply` does it. The script has `--apply` (planned rows only). Fix WR.
21. **Z l.414-415 against Z l.420-422 and l.498-505.** First: factor 1 between a country's packs. Then: "T-171 found the factor should stay as fitted per pack" and "Other countries fit the curve and their border factors". The code follows the first. Delete the others.
22. **AC 4 and 7 against WR l.117-121.** AC has the agent make `pre` and `prejoin` backups by hand. The runner backs up when it resets rows, and a solve is staged, so nothing live changes until its gate passes (WR l.374-382). AC l.304's `restore.py T### prejoin --go` "undoes the whole solve" would also overwrite what others wrote since. Probably delete both (question 2).
23. **AC 8 against itself.** Names, aliases and the realm line are in section 8, "After", but the text there says to write them after section 4 and before the run. The next planned countries (LY, SN, MR, ML, GM, NP, LK) are in no realm yet, so every new agent meets this. Move it to section 4.

## 3. Said more than once

24. **Gate thresholds and the browser check** are in AC 6, WR "Inputs, rows and the gate" and BH 8. BH's copy has drifted: l.263 "20 zones a page load", while `city-browser.mjs` `ZONES_PER_PAGE` is 8. Keep WR's; AC keeps only its table of parks and answers; BH links.
25. **How to run a data job** (cores, one wait, liveness, stop, restart) is in WR "Named runs" and "Running the pipeline", AC 5 and `orchestrator-world.md` "Runs". Keep WR for commands and orchestrator-world for who may do what.
26. **Per-country zone rules** in Z l.203-241 and l.285-326 repeat the comments beside `ZONE_RULES` in `country_rules.py`. Keep the code's; Z keeps the general rule and what each key means.

## 4. Shouldn't be there

27. **W l.103-116**: measurements of one save's conversion (1,647 edges, 4,500.62 km ...). Keep "any save not in the Mercator frame is converted once as it loads; a slot's original is kept".
28. **Z l.327-334**, why Mercer County is in New York, and Z l.498-505's county pair figures. The Mercer reason moves to DECISIONS.md first if it isn't there; the figures are in notes/T-268.md.
29. **DR l.308-372**: about 65 lines on long-trip surveys, trips abroad and pair counts, in the middle of a table file. It belongs beside `survey_targets.json` or in `research/`. DR l.23-24's "as of 2026-10-22" status goes.
30. **Lists the code holds**: AC l.56 on, the countries with an `ADMIN_TOTALS` config (already missing LB, IL and PS); WR l.5-6, where the file was moved from.

## 5. Hard to use

31. **Bullets that are whole chapters.** WR "Gate" l.234-303 (70 lines), "Joint gravity" l.307-373 (67), "Outline" l.716-745 (30), "Freeze" l.445-468 (24), "Per row" l.213-233 (21); Z l.188-313 (126 lines without a break), l.612-649 (38), l.78-111 (34). WR and Z have 21 paragraphs of 10 lines or more each. A grep lands mid-bullet with no heading to say which rule applies.
32. **DR can't be searched by country, though AC l.31-32 says to do that.** Many rows in Jobs, Commuting, Travel surveys and Destinations are keyed "the T-2695, T-2696 and T-2697 countries" or "the zones-only countries (Population above)". By a name match on row titles, 72 of the registry's 143 countries have no row in Jobs and about as many none in the other three; Peru is one. The agent concludes nothing is known and searches again. Fix: name every country in a shared row's first cell.
33. **`docs/code-map.md` links AC, WR and BH (l.519, l.593) but not Z, W or DR.** They are reached from SPEC.md only. Fix: one line each.

## 6. The design itself (possible tasks)

34. **Delete the dead curve code**: `tier0.choose_curve`, `borrowed_curve`, `fit_curve`, `fit_curve_bands`, `fitted_curves.json`, the `curve`/`decay_*`/`border_factor` keys in `CITIES` and `plan_config.py`, and `pipeline/curves/`. T-6814 removed the US part today. Until it goes, docs and agents will keep describing it. `test_crossunit_borders.py` and `test_guests.py` use it; other callers not traced.
35. **A new country is spread over about seven places**: `ZONE_RULES`, `ARCHETYPE`, `ADMIN_TOTALS_CONFIGS`, `NATIONAL_TERTIARY`, borders.json (reach, farm share, closed borders), `realms.json`, `zone-names.json`. `checks/country_preflight.py` could FLAG a missing reach, farm share, realm and tertiary figure. That fixes find 1 for good, whatever the doc says.
36. **The default zone rule is hardly used, and one script is too broad.** Nearly every recent country sets `contiguous`, `min_density` 0, `fua_whole` and `reach`. Making those the default would remove most `ZONE_RULES` entries and most of AC 2's table. In the same task, or a small one of its own: `town_centres.py` takes ids.

## Walking AC as the agent adding one country

- **0 Start**: grepping DR by name misses shared rows (32).
- **1 Sources**: a working path; `dry` prints nothing useful (8); no word on landing the config (4).
- **2 Plan dry run**: works. The table is long because the default is rarely used (36). Nothing on what to do with a very small country: Z l.43-49 has the guest rule, but worded for any country under 100,000, while many island countries that size are zones of their own. It should say it is for a country with a land neighbour.
- **3 Preflight**: the numbers agree with `country_preflight.py`. `town_centres.py --apply` is unsafe (7); smoke and the sim copy go (11, 3).
- **4 Plan**: names and realms belong here (23).
- **Missing step**: reach, farm share, closed borders (1).
- **5 Run**: by hand instead of the queue (5).
- **6 Parks**: thresholds right; pictures exist for a tenth of the rows (10).
- **7 Solve**: `SOLVE_REGIONS` too late (4); backups probably redundant (22).
- **8 After**: no fit-board step, so the job ends in `fit held` with nothing in the playbook to explain it (1).

## Cut plan

Each edit is one sitting for one agent. Sizes in KB, before and after, estimated; edits 2 and 3 are swept first so later edits don't meet stale text.

| # | Edit | Files | Before | After |
|---|---|---|---|---|
| 1 | Playbook: finds 1, 3-5, 7, 8, 10, 11, 18, 22, 23; add the reach and fit steps and "how it lands"; drop the config list | AC | 31 | 24 |
| 2 | Curve sweep (find 2, 21), archetypes rewritten to people and jobs only | all six | in the rows below | |
| 3 | `world_plan.X` names (15) | WR, Z, AC, BH, DR | no change in size | |
| 4 | Split "Gate" and "Joint gravity" into titled sections of one rule each; delete the zone-rule restatement, module table and duplicate run rules (9, 16, 20, 25, 30) | WR | 74 | 50 |
| 5 | Section 2: the general rule, then what each `ZONE_RULES` key means; country rules stay in code; Mercer to DECISIONS.md; Data and tolerance fixed (12-14, 26, 28) | Z | 74 | 48 |
| 6 | Sections 7, 8 and 11 become links to the runner; keep config, the inputs table, water, and short worked examples without curve fitting (6, 24) | BH | 38 | 24 |
| 7 | Conversion figures and overtaken lines out (19, 27) | W | 24 | 18 |
| 8 | First table cut to country, archetype, module, notes link; the plan's history goes (the plan file and notes have it); every shared row names its countries; survey prose moved (17, 29, 32) | DR | 141 | 95 |
| 9 | Links to Z, W and DR in code-map.md (33) | code-map | | +3 lines |

Order of value: 1, 8, 6, 4, 5, 7. Edit 1 matters before the next new country starts. For edit 8, archetype and module could be printed from `world_plan.json` instead of typed, which would stop find 17 coming back.

## Questions for the world orchestrator

1. How should an agent write `realms.json` and `zone-names.json`? The docs say landings refuse them, but a tree landed `realms.json` on 12-17 (T-6853) and a commit of 12-23 touches one of the two (T-7495).
2. Are the hand `pre` and `prejoin` backups in AC still wanted, given the runner's own and the staged solve?
3. Were the Uzbekistan, Kyrgyzstan and Iraq packs rebuilt on the census? The plan rows say so; DR says the shipped packs are GHSL alone. I compared rows only, not packs.

## What I checked, and what I took on trust

**Checked in code or data**: the gate thresholds quoted in AC 6, runner constants (`QUIET_S`, `STEP_ALARM_S`, `GATE_CHUNK`, sim cache and freeze keeps), the `freeze.GAME` list, the 400,000-zone solve limit, plan constants (scatter, reach, dead-keep, mountain and bridge rules), `zone_size.py`, the solve's step order, that every script AC names exists, `borders.json`, and DR's rows for the countries in find 17 plus which countries each table names.

**On trust**: W's track model, renderer and globe sections; Z 4a, 5, 6 and 8 (what the running game does), beyond checking that most functions named exist; freeze and publish refusals; that a landing really refuses `freeze.GAME` edits (read in the docs, not traced in `agent-tree.mjs`); DR cells beyond the spot checks, sources and licences included. Nothing was run: no build, solve, gate, smoke or dry run.
