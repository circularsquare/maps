# One update: domestic trips, trips abroad, holiday places

**Lifted, all of it (Anita, 12-25 11:08, typed in the trips abroad session, read in its record):** "yeah this seems fine. lets do it." and "and yeah things are no longer on hold. i dont see any issues with current plan". What moves no trip can go when it is ready. A3 and F wait for T-6730-plan.md's new figures (nearby trips over a border at 30%, the ceiling at GTMD's all visits dropped, the holiday list at 70%) and their check.

**Goes out in 0.6, with the new modes (Anita, 12-25):** "the stuff we're working on now can go in as like 0.5.2 or something... and then the new long trips / demand changes should ideally go in 0.6, alongside new modes. so like, a bit longer term. itll be a big update". She hopes the new modes' lower upkeep for quiet lines (T-7581 landing 14) makes up for demand lost
in some places, so the two are balanced and looked at together. The landings that move no trip still go to master as they are ready; the switch days wait until
0.5.2 is out, and are best kept close to 0.6, so small updates can go on coming from master.

Anita, 12-24 late: "i want to have this, trips abroad, holiday places all integrated and released at once", and she doesn't want to "hold up updates /
hotfixes". No long-lived branch (her 11-29): what moves no trip lands on master as it is ready; what moves trips is held and lands together.

Plans: domestic `T-7600-plan.md` (settled, checked); trips abroad `T-6730-plan.md` (rewritten and checked 12-24 late); holiday places: `T-7600-holidays.md`
(task T-6846; rule, list and landings H1 to H3); income by region: `T-7600-income.md`. Drafted 12-24 with the trips abroad
session's answers (T-6730-state.md, fe29b8103). Minutes are builder minutes and guesses unless a plan compares them.

## 1. Lands now, moves no trip

| Landing | Owner | Minutes | Waits for |
|---|---|---|---|
| T-7600 A: the border fit keeps its near level | world data | 20 | nothing |
| T-7600 0: "elsewhere" dropped | trainworld | 45 | A (it moves a test helper) |
| T-7600 B: each side of a pair asks for its own rates, trips bit-equal. **Leaving and arriving, nearby and faraway**, so neither T-6730's E nor a pass for the visitors step is needed | trainworld | 85 | 0 |
| T-6730 D: sandbox border values above 1 | trainworld | 60 | T-6730 F: in the switch tree after its run 1, lands with it |
| T-6730 B: `near_open`, one number a place in the zone file, unread; then a fill of about 10 min, rows, corridor file, freeze | world data | 50 | T-7600 B |
| T-6730 A3: the border fit follows the model | world data | 110 | T-6730 B's rows |
| Holidays H1: hotel rooms file and the hand list | world data | 45 | nothing |
| Holidays H2: the extras in the zone files, unread; then the pass (20-30 min on 3-4 cores, world queue empty) and rows | world data | 65 | T-6730 B; the pass also waits for A3's fit to have run (after the pass `near_open` goes with `zone_nh`, master's rates still with `zone_ng`, so a fit on master is off at holiday places) |

These may be in any release or hotfix in between.

## 2. Design still open

| What | With | State |
|---|---|---|
| What "no borders" means | her, in the trips abroad session | **settled 12-24**: "domestic rule as it is times one number per country pair makes sense yes". No size of its own for trips abroad |
| Density abroad as domestic | her | **settled 12-24** ("yeah"): draws only, 0.75, shared inside a country |
| Faraway distance abroad 1.4, as domestic | her | **settled 12-24**: one shared curve; a later change moves both ("ideally be a change to the shared curve for consistency") |
| Income by region for faraway trips abroad too | her | **settled 12-24** ("yes i think so, consistent") |
| Holiday strength | here | **settled 12-24**: rooms above the usual number, plus a hand list (`T-7600-holidays.md`); at 70% (hers, 12-25). The domestic list, 53 places: "yeah, seems fine." (12-25) |
| Visitors from abroad | her, in the trips abroad session | **settled 12-25** ("im pertty happy with holiday list too"), 59 places (`artifacts/trainworld/review/holiday-places-abroad.md`): a share of the country's faraway visitors from abroad, not extra people |
| Guest totals per country that may be shipped; hotel files for Brazil outside the southeast, Syria, Jordan, Lebanon | here; the download needs her OK | |
| About 25 Chinese cities' income | here | done 12-26, in the table for `T-7600-income.md` |

## 3. Built off to the side, still moves no trip

- The domestic refit as a pipeline tool that knows income by region and visitors (45; today it is `final2.py` in scratch, which knows neither). It takes the folder of the tree it runs on: the refit is made in the switch's tree.
- Trips abroad and holiday places need nothing more here (H1 and H2 are in section 1). Income per place: made (`T-7600-income.md`).
- **One small data pass, H2's**: the nearby extras go into a new sum (`zone_nh`; master goes on reading `zone_ng`), and the same command remakes `near_open`. A changed faraway number needs `--holidays <ids>`, then rows; a changed nearby one the pass again.
- One shared function in `market_zones.py` makes domestic's `fh` and trips abroad's `fx` (the same with the world as the country, its Q over `ta` x `tx`). Whoever builds first writes it; if that is A3, W and 1.4 are constants there until T-7600 C moves them to `longhaul.json`.
- **Tell world data a few days before** the data pass and before the switch days: from about 4 January it builds Libya, Mauritania, Senegal, Mali and neighbours, and Sri Lanka, several days of queue. Countries added in
  between also need rows under the new names.

## 4. The switch days

One tree, each step proved there against the state before it, with the world queue empty. **All four are one landing, with rows and refits done in the
tree first**: master's market refuses to open between the landing and its rows, about 15 minutes. Freeze and corridor file come after the landing (`T-7600-plan.md`, "Order around the switch", has the commands). **Before the landing, keep a build of the last commit before it, with its freeze** (T-7581 landing 19 compares
today's rules before and after the switch, and the new rules after it). The order in the tree:

1. T-7600 C: domestic. Trips abroad equal to the digit.
2. Income by region: only the faraway domestic leaving weight (one factor a place, mean 1 inside each country). Country totals within 1%, trips abroad equal
   to the digit. Plan, table and check: `T-7600-income.md`.
3. Holiday places, H3a (sim, app) and H3b (pipeline, text; it also deletes `purpose_fit.py`, which reads files this step deletes, so T-6730 F no longer does). Building plans: `T-7600-h3a.md`, then `T-7600-h3b.md`, by the same kind of builder. **The rows of steps 1 and 2 are made and copied before H3a's builder starts**: H3a changes the row builder. One rows run after H3b, held against `s2/inventory/h3_rows.py` (every place's draw and rate worked out again; countries end no further from the rule's own total). Trips abroad move too, since `ta` is shared: they are proved at step 4.
   **3c. In China, richer places draw more** (hers, 12-26: "could we just do it for china?"): `T-7600-draws.md`, a new row field `th` beside `fh`, after 3b's rows and proved against a copy of them by `s2/inventory/draws_rows.py`. Its own rows run is about a minute.
   Then the list's numbers are made once more on the tree's rows, `--holidays` writes the changed ones into the zone files, and rows run (`T-7600-holidays.md`, risk 2).
   Then rows in the tree and a border fit (minutes, the orchestrator's run): F lands with that table and is proved against it.
4. T-6730 F: trips abroad, `fx` times the place's `makes_abroad` from `pipeline/place_income.csv` (step 2's table; `makes` is the domestic one), in the border fit's `fx` too. Domestic equal to
   the digit: `s2/inventory/cmp_rows.py <old registry> <old rows> <new registry> <new rows> domestic` (step 1 is `abroad`, step 2 `income`; step 3 has its own, `h3_rows.py`).
5. Rows (8 min), domestic refit (L, W), border fit again (the same trips; the table's numbers move if W does), rows again. Then solve work with its stop rule, the landing, one rows run on master, corridor file, freeze.
   **The refit was left out by oversight and then judged not needed (12-27).** Solved again on `rows/6-abroad` with the same targets (`s3/final/refit.py`, `refit2.py`): L 0.9825 instead of 0.9993 (-1.7%), W +0.6%. The typical miss against the surveys is a factor of 1.50 (100-300 km) and 1.56 (over 300 km) either way.
   All of the shift comes from the holiday step; income, China's draws and trips abroad move no country's rate by over 2%. L and W stay, so rows and the border table stay.
6. After-checks once, on the whole: both plans' done-whens, the pile-up test, solved pairs in the three sets, a look at ten city pairs.
7. She plays it. Then the publish, on her word.

About 5 to 6 builder hours for steps 1 to 4 (75 + 45 + 115 + 120) and half a day of checks. T-6730 G (tools follow, 20) after.

## 5. Updates and hotfixes meanwhile

- Until section 4 starts: from master, as always.
- During the switch days: from a short-lived release branch at the last published commit (the publish page's rule), merged back after.
- If something goes wrong at step 6: the four steps are reverted together, never one alone.

## 6. Agreed between the two planning sessions

- Arriving weight abroad: `ta` x `tx`, one number a place; the holiday list abroad is a value of `tx`.
- The four border numbers stay in `longhaul.json` for the domestic nearby share; trips abroad has one number per country pair.
- Next to an open border a person can make more than one pot of nearby trips in all; shown to her with a named place in the trips abroad table.
- Not in this update unless she says so: everyday trips across borders (T-7559).
