# T-6730: check of the plan rewritten 12-24 (night)

By an Opus reader that hadn't written it, against master e299bb887 and T-7600's landings 0, A, B, C. The 12-23 checks were of the old plan (this file's git history).
**CHECK: PASS WITH FIXES.** All are in the plan now; the fixed text itself hasn't been read a second time.

VERDICT: simplest. rule: trips abroad are what the domestic rule would give if the world were one country, times one number per country pair; exceptions: a closed border keeps a tenth (keep, her call), nothing faraway under 250 km (keep, as
domestic). edit time ok. derived state: `near_open`, `fx`, `tx`, and the table depends on which countries are built (now in the plan). visible: as asked. limits: ok. goals: none further away.

| Gap | Fixed by |
|---|---|
| Unit trips from the rows' near totals are far too small on poor borders (Lesotho to South Africa 19% there), so its number would be about 5 times too big | A3 counts near places zone by zone from the zone files, cut at the fitted number |
| The second fit in the switch tree couldn't run | the same, and `border_fit.py` in F |
| F deleted keys the pipeline still read until G | those parts of G moved into F |
| `fx` needs Q over `ta x tx`, and must leave domestic's last factor out | rule text |
| A new country has no numbers in the table; the built share of a destination changes | no trips and a failing `market_check` until refitted; targets x built share |
| Weekday against average day never said (17%) | A3 and F's check |
| W and 1.4 have no home before T-7600 C | constants beside the shared function |
| "A closed pair has no near total" was false | treated like any pair |
| The day-trip multiple needs the field pass redone | said in A3 |
| A sandbox value of 1 also lifts commutes | kept as today, for 1 and up |
| Corridor file and freeze after B; registry size; readers not named | in the plan |
| The joint file, T-7600's plan and TASKS.md still describe the old landings | told to their owners |

Checked and fine: `near_open`'s formula and that one number a place reaches zone pairs, selections, the corridor file and the app; a zone built later gets it; the fill touches one field; 1.2 and L aren't counted twice; every command for a worker is allowed.
