# One update: domestic trips, trips abroad, holiday places

Anita, 12-24 late: "i want to have this, trips abroad, holiday places all integrated and released at once", and she doesn't want to "hold up updates /
hotfixes". No long-lived branch (her 11-29): what moves no trip lands on master as it is ready; what moves trips is held and lands together.

Plans: domestic `T-7600-plan.md` (settled, checked); trips abroad `T-6730-plan.md` (to be rewritten after her answers); holiday places: written here in
the T-7600 session, from `T-7600-model.md` "For the holiday work" (task T-6846); income by region: `T-7600-model.md`. Drafted 12-24 with the trips abroad
session's answers (T-6730-state.md, fe29b8103). Minutes are builder minutes and guesses unless a plan compares them.

## 1. Lands now, moves no trip

| Landing | Owner | Minutes | Waits for |
|---|---|---|---|
| T-7600 A: the border fit keeps its near level | world data | 20 | nothing |
| T-7600 0: "elsewhere" dropped | trainworld | 45 | A (it moves a test helper) |
| T-7600 B: each side of a pair asks for its own rates, trips bit-equal. **Leaving and arriving, nearby and faraway**, so neither T-6730's E nor a pass for the visitors step is needed | trainworld | 85 | 0 |
| T-6730 D: sandbox border values above 1 | trainworld | 60 | nothing |
| T-6730 B: the sim accepts two world sums per zone, unread | trainworld | 30 | T-7600 B |

These may be in any release or hotfix in between.

## 2. Design still open

| What | With | State |
|---|---|---|
| What "no borders" means | her, in the trips abroad session | **yes in principle 12-24**: the domestic rules with the world as one country. Open: the size of the faraway pot abroad (at domestic W it is too small: Norway, New Zealand); being tested |
| Density abroad as domestic | her | **settled 12-24** ("yeah"): draws only, 0.75, shared inside a country |
| Faraway distance abroad 1.4, as domestic | her | **settled 12-24**: one shared curve; a later change moves both ("ideally be a change to the shared curve for consistency") |
| Income by region for faraway trips abroad too | her | **settled 12-24** ("yes i think so, consistent") |
| Holiday strength: how many residents a visitor is worth | here | being measured (s2/tourists/) |
| Share of visitors from abroad, a list for the top 50 or so | her, one list for both sessions | drafted by the trips abroad session after the rooms rule is final |
| Guest totals per country that may be shipped; hotel files for Brazil outside the southeast, Syria, Jordan, Lebanon | here; the download needs her OK | |
| About 25 Chinese cities' income | here | |

## 3. Built off to the side, still moves no trip

- The domestic refit as a pipeline tool that knows income by region and visitors (45; today it is `final2.py` in scratch, which knows neither). It takes the folder of the tree it runs on: the refit is made in the switch's tree.
- T-6730 A3 (the fit follows her calls, 60) and C (the pipeline writes the world sums, 75). Visitors file (110). Income per place (a table, 45).
- **One data pass** (market only, 2.5 to 3 h of machine time) for world sums and visitors at once. It runs only when section 2 is answered, and **writes every changed sum under a
  new name**, so master's rows step goes on reading the old ones. The world queue is empty while it runs.
- **Tell world data a few days before** the data pass and before the switch days: from about 4 January it builds Libya, Mauritania, Senegal, Mali and neighbours, and Sri Lanka, several days of queue. Countries added in
  between also need rows under the new names.

## 4. The switch days

One tree, each step proved there against the state before it, with the world queue empty. **All four are one landing, with rows, refits and the last factor done in the
tree first**: master's market refuses to open between the landing and its rows, about 15 minutes. Freeze and corridor file come after the landing (`T-7600-plan.md`, "Order around the switch", has the commands). The order in the tree:

1. T-7600 C: domestic. Trips abroad equal to the digit.
2. Income by region: only the faraway domestic leaving weight (one factor a place, mean 1 inside each country). Country totals within 1%, trips abroad equal
   to the digit.
3. Visitors. Ordinary pairs hold; the named holiday pairs move as measured.
   Then rows in the tree and a border fit (minutes, the orchestrator's run): F lands with that table and is proved against it.
4. T-6730 F: trips abroad, reading the same income factor for faraway trips. Domestic equal to the digit: `s2/inventory/cmp_rows.py` proves only trips abroad today and needs a domestic side
   first (the T-7600 session writes it once C's row fields exist).
5. Rows (8 min), domestic refit (L, W), border fit again (should print the same table), rows again. Domestic's last factor goes in here, once; trips abroad has its
   own inside the border fit's table already, so step 4 is proved with it in. Then solve work with its stop rule, the landing, one rows run on master, corridor file, freeze.
6. After-checks once, on the whole: both plans' done-whens, the pile-up test, solved pairs in the three sets, a look at ten city pairs.
7. She plays it. Then the publish, on her word.

About 5 builder hours for steps 1 to 4 (75 + 45 + 100 + 90) and half a day of checks. T-6730 G (tools follow, 35) after.

## 5. Updates and hotfixes meanwhile

- Until section 4 starts: from master, as always.
- During the switch days: from a short-lived release branch at the last published commit (the publish page's rule), merged back after.
- If something goes wrong at step 6: the four steps are reverted together, never one alone.

## 6. Agreed between the two planning sessions

- Arriving weight abroad: `ta` shares inside a country. Whether a country draws as its plain people or as people x income factor is being tested by the trips abroad session (plain people cuts visitors to Korea, Taiwan and Japan by over a third).
- The four border numbers stay in `longhaul.json` for the domestic nearby share; trips abroad has its own.
- Next to an open border a person can make more than one pot of nearby trips in all; shown to her with a named place in the trips abroad table.
- Not in this update unless she says so: everyday trips across borders (T-7559).
