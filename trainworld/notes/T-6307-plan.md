# T-6307 plan: the work-from-home share filled in wherever a figure is published

Planner t6307, 2026-12-12, read-only. Read: tier0.py, plan_config.py, build_city.py, the country modules, usa.py,
canada.py, pack.rs, joint_gravity.rs, world_run.solve_staged, merge_cells.py, checks/pack_gate.py, the M0 target
writer. Run: four read-only scripts over the 4,910 shipped pack headers, the Eurostat JSON and two res-9 packs
(`artifacts/trainworld/scratch/t6307/plan/`: shares.tsv, detail.tsv per pack, smt.txt, table.md, merge_flip.txt).

Her 12-12: "yeah lets put in this work from home figure everywhere. probably don't use any values bigger than 20%
from work from home just to limit the size of the change." DECISIONS.md Demand 12-12; notes/no-cut-plan.md.

## Simplest model and invariant

**Invariant: every pack's commuters are its jobs x (1 - its country's share), the share stored once, read by the
build and by every re-solve the same way.**

Today the share is keyed by *module*, not by country, so it reached only some packs:
- France 0.12, Germany 0.10, England 0.27 sit in france.py, germany.py, england.py (`WFH`, put on through
  `plan_hooks`) and again as literals in build_city.py (par, ber, lon). Only rows with that `module` get it: 6 of 59
  French packs, 11 of 74 German, 9 of 62 British carry it; every zone row (`module: null`) has 0. Lyon 0.12, Ain 0.
- Turkey's 0.033 (turkey.py) reaches no shipped pack: all 73 Turkish rows have `module: admin_totals`.
- Local measured figures, kept: US rows (usa.py, ACS 2019-23 over the row's counties, 0.034-0.249), the hand-made US
  packs (wfh.py, by tract and industry), Toronto (canada.py, LFS 0.247), Japan (per cell, census at home + MLIT
  telework), Mumbai (B-28, 0.201), Sao Paulo (OD 2017, 0.091).

**The one place**: `pipeline/work_from_home.json`, one entry per country (iso2): the published figures (Eurostat's
"usually" and "sometimes" per cent, or a census's at-home share), year, source, URL. One function in
`pipeline/work_from_home.py`, `share(cfg)`, is the only reader, used by `tier0.main` and by the pack step below:
1. `at_home` in the config (Japan): per cell, as now; the pack step leaves the pack alone.
2. `wfh` in the config (US counties, sao, mum): a local source wins.
3. else the country's entry, at most 0.20 (`CAP`, her 12-12);
4. else 0.

What moves there: France, Germany, Turkey, Britain out of their modules (the `WFH` constants and `"wfh"` keys go) and
the par/ber/lon literals out of build_city.py. Zone rows then get their country's share with no module.

## Calls in the brief that look wrong

1. **"Usually" alone undercounts hybrid countries.** The game counts a day's commuters, so the share should be the
   share of work days at home. france.py, germany.py and turkey.py already use one rule for that, from the same
   Eurostat table: 0.6 x usually + 0.2 x sometimes (T-289). "Sometimes" is large exactly where hybrid work is
   common: Norway 5.4 usually / 37.6 sometimes (rule 0.108 against 0.054), Netherlands 11.3 / 41.0 (0.150 against
   0.113), Denmark, Switzerland, Sweden, Iceland. It is lower where people are home full-time: Germany 0.101 against
   0.130, Ireland 0.148 against 0.192, Finland 0.165 against 0.205 (so no European country reaches the cap). The rule
   keeps France, Germany and Turkey at their shipped values (0.115, 0.101, 0.033) and Italy at 0.027 either way.
   **Recommend the days rule (B below)**; the 0.6 and 0.2 stay judgements (T-289), now in one place.
2. **The UK from Eurostat 2019 (4.7%)** is pre-pandemic: it would cut England's metros from 0.27 to 0.047 or 0.072
   (+27-31% commuters) while the rest of Europe takes 2025. Britain's current figure is ONS OPN 2022-23 (13% only
   at home, 28% hybrid at half their days: 0.27). **Recommend ONS, capped: 0.20** for every GB row (Scotland, Wales,
   Northern Ireland too; data-register already says so for the three nations).
3. **The US 13.8% (ACS 2023, national)** would replace finer figures of the same survey: each US row already takes
   ACS 2019-23 over its own counties. **Recommend keeping the US as it is.** Nine US rows are over 0.20 (Austin
   0.249, Raleigh 0.234, San Francisco 0.227, Denver 0.219, Seattle 0.210, Charlotte 0.208, Portland 0.204, sjh
   0.202, Vieques 0.247), and Washington's hand-made pack 0.225; also Toronto 0.247. Whether the cap pulls those down
   is hers (below): it would raise their commuters, the opposite of limiting the change.
4. New Zealand 0.177 and Brazil 0.079 as briefed (census-type figures: farmers and home businesses, who also never
   commute; taken at full weight). Sao Paulo keeps its survey's 0.091. Japan, Canada's other rows and Australia stay
   as they are (Japan per cell; Canada and Australia 0, their 2021 censuses in lockdown).

## How a share reaches shipped packs

**Where the count is.** In each pack's cells: `commute_home` and `commute_work` (pop x and jobs x the rest),
summed in the header's `totals`, with `commute.region_share` and `commute.work` text. The game balances on them
(pack.rs puts them in place of pop and jobs); the joint solve reads them as each zone's margins
(joint_gravity.rs). But the solved row and column factors are stored absolute (`zone_row` = A x O), so rewriting
the arrays alone changes nothing a player sees until the pack is solved again. A re-solve picks it up; no rebuild.

**A uniform share scales a country exactly.** The doubly constrained balance is homogeneous in its margins: both
ends x k gives every trip x k, the long add-back too (a share of workers). So inside a country a solve with the
share is the old solve x (1 - share); only cross-border pairs between countries with different shares move
otherwise, and they are small. Consequence: T-6263's no-cut figures (her Europe yes) need no rerun; the fit board
shows them x (1 - share) per country, and distance shares do not move.

**The step.** `python pipeline/work_from_home.py <ids>`: per pack, k = (1 - share(cfg)) / (1 - region_share),
`commute_home` and `commute_work` x k, totals and the commute block rewritten (as tier0.everyday_pack rewrites in
place); nothing when k is 1, so every join can run it. Skips `at_home` packs and packs not built by tier0's plain
rule (the US hand-made packs, Toronto).

**Where it runs: first in every join, before the snapshot** (world_run.solve_staged), on the solved members, never
the `--fixed` ones. Members with a res-9 copy go through `merge_cells <ids> --through "work_from_home {id}"` (undo,
scale the res-9 pack, merge), the others on their merged pack directly. Measured why: scaling a res-9 pack's
commuters changes its merged layout (merge_cells counts trip ends against 2,500 a parent): Valencia at k 0.937
goes 8,997 -> 8,935 cells (87 differ), Alicante 7,644 -> 7,590. Done after the snapshot, the join's own undo and
re-merge would FAIL the re-gate's `own_pack_unchanged`. Done before it via `--through`, the join's re-merge
reproduces the same layout and the re-gate stays as it is (read_pack still checks arrays against totals).

**So it rides the no-cut re-solves.** All new figures but New Zealand and Brazil are European, and Europe's
re-solve (T-6263) runs anyway; NZ and Brazil take theirs at their own no-cut re-solve, as each country switches.
Condition: the share lands before Europe's re-solve starts, else Europe needs a second pass. Not chosen: a
header-only pass (scale `zone_row`, `zone_home`, `zone_work`, the market's commute pairs and the res-9 copies by
k, no solve). Exact inside a country and it would reach NZ and Brazil now, but it touches the gravity block,
market files and res-9 copies separately for a gain of weeks in two countries.

## The size of the change (B: 0.6 usually + 0.2 sometimes; A: usually; cap 0.20)

Commuters today against after, summed over each country's shipped tier 0 packs (table.md has all 38):

| country | packs | share today | B | A | commuters, B | commuters, A |
|---|---|---|---|---|---|---|
| Brazil | 177 | 0 (sao 0.091 kept) | 0.079 | 0.079 | -7.9% | -7.9% |
| Germany | 74 | 0.10 metros, 0 zones | 0.101 | 0.130 | -6.3% | -9.3% |
| Turkey | 73 | 0 | 0.033 | 0.041 | -3.3% | -4.1% |
| Britain | 62 | 0.27 metros, 0 zones | 0.20 | 0.20 | -7.9% (metros +9.6%, zones -20%) | same |
| France | 59 | 0.12 metros, 0 zones | 0.115 | 0.111 | -7.5% | -7.0% |
| Italy | 56 | 0 | 0.027 | 0.027 | -2.7% | -2.7% |
| Spain | 46 | 0 | 0.063 | 0.079 | -6.3% | -7.9% |
| Poland | 44 | 0 | 0.057 | 0.061 | -5.7% | -6.1% |
| Netherlands | 18 | 0 | 0.150 | 0.113 | -15.0% | -11.3% |
| Sweden, Belgium, Austria, Switzerland, Denmark, Norway | 58 | 0 | 0.100-0.139 | 0.054-0.132 | -10 to -14% | -5 to -13% |
| Finland, Ireland, New Zealand | 24 | 0 | 0.165, 0.148, 0.177 | 0.200, 0.192, 0.177 | -15 to -18% | -18 to -20% |
| Romania, Bulgaria, North Macedonia, Greece | 45 | 0 | 0.012-0.023 | 0.013-0.023 | -1 to -2% | same |

All 38 countries: 371.8M commuters today, B -6.9%, A -7.3%.

**Italy**: 2.7% (Eurostat 2025, either rule), far under T-6294's x0.79. Its 1.27x too many commuters becomes
1.24x (0.408 x 0.973 = 0.397 a resident against the census's 0.32): about an eighth of that gap. The rest is people
with no fixed workplace or not going daily, and 2011 against 2025 employment; no rule here covers it. With the 9 km
reach Italy sits near 1.93x its census between zones (T-6294's 1.98 x 0.973), as T-6294's task now says.

## The fit board's census targets: like for like

M0's targets (`scratch/t5548-m0/m0_targets.py`, to move into `pipeline/census_targets/` with T-6292) take every
pair x (1 - the work pack's share) for every census. That is right only for counts by workplace that include
people at home that day: France's MOBPRO (teleworkers count at their usual workplace), Germany's Pendleratlas
(registers), the Netherlands' CBS jobs, Japan's telework part. It is wrong for Italy 2011 and England 2011, which
count only people who travel (home workers apart, and little telework in 2011): there the packs' new share would
be taken off the census as well, cancelling Italy's 2.7% on the board. **Each census target records which kind it
is** (a `counts_home_workers` flag beside its source): yes, the pack's share comes off; no, nothing comes off, and
the board notes the census year beside the number. For the Netherlands the board's target falls 15% when its packs
take the share: right, since CBS counts jobs at the workplace. T-5549's frontier-worker counts (registers) are the
"yes" kind too.

## Landings

1. **One landing, pipeline (Sonnet, about 60-90 min)**: `work_from_home.json` (38 entries, from the T-6307
   scratch csv and Eurostat file) and `work_from_home.py` (`share`, `CAP`, the pack step); tier0.main reads
   `share(cfg)`; the module constants, keys and build_city literals go; `test_turkey.py` drops its WFH asserts; one
   test `test_work_from_home.py`: the precedence and cap, and the step taking a pack to its share exactly and a
   second run changing nothing (the invariant). world_run.solve_staged runs the step first, as above, with one test
   beside `test_solve_stage.py`'s merged-solve test. Docs: tier0.py's docstring (lines 23-24, 67-69),
   docs/demand-worldwide.md (one worldwide "Work from home" rule), docs/adding-a-city-by-hand.md line 327,
   docs/data-register.md Commuting table (Work at home and Telework cells for the 38 countries).
2. **T-6292's landing** takes the census-target flag and the board's x (1 - share) for "Now" figures solved before
   the share.
3. **Europe's re-solve (T-6263)** carries the shares; NZ and Brazil at their own re-solves. No new machine time:
   the step is seconds a pack, and the res-9 members' extra merge minutes against Europe's 12-15 h.

Must land before Europe's settings change, the share's numbers are her rule already (DECISIONS 12-12), and nothing
is shown to her but the board.

## What the player will see

No control, panel or game text. At Europe's re-solve: about 7% fewer commutes across Europe, most in the
Netherlands (15%), Finland, Ireland, Sweden and Belgium (13-17%), least in Italy, Greece and the Balkans (1-3%);
the rest of Britain 20% fewer, England's nine metros about 10% more (0.27 -> 0.20). Line ridership in those places
falls by less (commutes are part of the trips). A changelog item at that landing, proposed: "Fewer commutes in
countries where many people work from home, from 1% in Romania to 18% in New Zealand."

## Open for her

Whether the 20% cap also lowers shares already in the game above it (England's metros 27%, nine US rows 20-25%,
Washington 22.5%, Toronto 24.7%). Recommend: cap the national table only (it holds Britain, so England's metros go
to 20%), and leave the US and Toronto local figures alone, since lowering them would add commuters there.

## Orchestrator's calls (12-12, after the plan)

All three of the planner's corrections are taken: Eurostat rule B (0.6 x usually + 0.2 x sometimes, as france.py,
germany.py and turkey.py already do); Britain from ONS 2022-23, capped at 0.20; the US keeps its county figures from
ACS. The 0.20 cap applies to the national table only: local figures already in the game (US metros, Washington,
Toronto) stay as they are, since capping them would add commuters there, against her "limit the size of the change".

## Plan check fixes, taken (notes/T-6307-check.md, PASS WITH FIXES)

1. curves/t360_curve.py, t289_curve.py and t290_curve.py read `wfh` from configs: they read `work_from_home.share(cfg)`.
2. The pack step passes `merge_cells --through` only the res-9 members whose share actually differs, so a later join
   undoes and re-merges nothing.
3. test_solve_stage.py's exact step lists: with the filter in 2, unchanged packs emit no step; update the tests where
   a changed pack now does.
4. `share(cfg)` resolves a callable `wfh` (usa.py's county lambda) the way tier0 does.
5. Done command: unittest on test_work_from_home, test_turkey, test_solve_stage, test_census_metros, then
   `node trainworld/checks/gates.mjs --change feature`; docs/world-run.md's work-from-home lines updated too.

VERDICT: simplest. One table by country, one reader for the build and every re-solve, one step at the start of each
join that is a no-op once a pack is at its share; it rides the re-solves Europe gets anyway and adds nothing for a
player to learn.
