# T-6730: check of the plan as decided 12-25

By Neon (`gemini_audit.py`, brief `docs/orchestrator/plan-check.md`), on commit e04d73c5c: the whole plan, most carefully the 30%, the dropped ceiling and the 70% list. The check of 12-24 is in this file's git history; all it found is fixed.
**CHECK: PASS WITH FIXES.** All five were confirmed in the code and are in the plan; the fixed text hasn't been read a second time.

VERDICT: simplest

rule: trips abroad are what the domestic rule would give if the whole world were one country, nearby trips over a border at 30%, times one number per country pair; exceptions: a closed border keeps a tenth (keep, her call), nothing faraway under 250 km (keep, as domestic).
edit time ok. derived state: `near_open`, `fx`, `tx`, the border table; nothing refreshed after an edit. visible: as asked. limits: ok. goals: none further away.

| Gap | Fixed by |
|---|---|
| The rule divided by "no border", with nearby whole, and one line called that the unit trips: borders with mostly short hops would come out far under real | both now say 0.3 x nearby + faraway |
| The fit's last step (`MULTIPLIER`) wasn't mentioned, and the totals to check against leave it out | A3: it stays, last; totals are printed and checked before it |
| `free` in `marketRule.ts#workSums` works out trips over a border by itself and would miss the 0.3; `pair_legs` in the fit too | F and A3 name them |
| The cut at 0.01 is on a weekday's mean of both directions | A3 |
| Old text: "1 means as many trips as with no border", "GTMD is the cap" on 9 counts | gone |
| D: hand-listed commuter pairs are held by the long trips' ratio, so at 1 and up they could fall | D: they take their full level there |

Three more reads at 2c5185b1e (`T-6730-read2-*.md`): undo clean, two misses, both confirmed in the code and in the plan:

| Miss | Fixed by |
|---|---|
| D before F changes trips in old sandbox saves with a border at or near 1 | D is built and landed with F |
| `Inputs.read_air` scales by itself, so the destination's built share would miss flights | A3 names it, and prints Nigeria, Iceland and Palestine |

Checked and fine: one constant in `longhaul.json` reaches every other reader, and adding it before F would redo every row; A3 can be built on master before F; every command for a worker is allowed.
