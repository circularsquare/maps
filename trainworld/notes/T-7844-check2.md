VERDICT: simplest

1. Sliding locally from `pair_gap`'s already-picked loose-end pair ([gap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L451-L485)) with no app changes is the simplest model: `routeMarks.ts` already draws one ring with no dots and `"These tracks don't connect"` at `metres == 0` ([routeMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/routeMarks.ts#L70), [routeMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/routeMarks.ts#L129-L130)), and no grid search or second model is added.
   - rule: When two neighbouring stops have no joined track, the game marks the loose end of either side with the lowest gap plus half the extra straight-line distance, then slides from there to where the two sides come closest (or cross) if that scores lower; exceptions: none (a hole whose own track also passes over the other side closer than the hole can slide to that crossing — keep, inherent to local nearest-point sliding and checked by Step 1).

2. edit time ok: `route_faults` runs only in the worker query, never during edits, trials, or previews. Adding at most 8 `nearest_on` calls and 8 two-piece `cross::intersect_alignments` calls per broken line is strictly bounded, and the plan checks the `nearest_on` call count against master on `player-big.save` (`at most 8 more`).

3. derived state: none. `nearest_on` and `cross::intersect_alignments` run on demand over existing `Parts` and `net.edge_pieces` ([gap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L307-L328), [cross.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/cross.rs#L162-L188)).

4. visible: as asked. No new strings, UI controls, or visuals; matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L718-L720).

5. limits: ok. The 5 ms fixed-time rule from the first plan is gone, replaced by a `nearest_on` work count against master in the same run. No penalty, refusal, or track rule row is added or removed.

6. gaps:
   - **Step 3 rejects the 30° crossing on the acute side (Row 2 bug)**: see worked table below. With stops near the ends on the acute side of a 30° crossing ($r = 880\text{ m}$, $L = 1000\text{ m}$), the crossing scores $652.2\text{ m}$ vs the picked loose-end pair's $589.2\text{ m}$, so Step 3 rejects the crossing and keeps the 500 m mark. Fix before launch: either clarify that a crossing found by sliding is taken even when acute-angle detour exceeds the loose-end score (or bound by a rule that still protects real holes), or specify both acute and obtuse stop placements and resolve the scoring rule.
   - **Minor spec gaps to tighten**:
     - Tie-breaker in step 2 ("then the lower chainage", [T-7844-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7844-plan.md#L15)): specify *which* piece's chainage (e.g. side A's piece `s`, then side B's piece `t`), since steps alternate sides.
     - Units in step 1 ("at least 1 m shorter"): `nearest_on` returns plane metres `d` ([gap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L319)), so the 1 m threshold and `cap` should use `1.0 * k0` (ground metres).
     - Step 1 runs 100 removed pieces only on `player-typical.save`; the first check ([T-7844-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7844-check.md#L18)) also asked for `player-big.save` (where dense grade-separated crossings are far more common). Also list `agent_cargo.py wasm` (needed to run Step 1's script against the tree's WASM) and name the budget row (`Trip figures, sim` in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120)).
   - **Verified ok**: `nearest_on` and `pair_gap` are private to [gap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L307-L485) with one caller each (`beside::pair_gap` is unrelated); extending `broken_line_marks_the_removed_piece` ([gap_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap_tests.rs#L72)) adds 0 unnamed track tests; [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L1391) "The gap", [cross.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/gaps1/cross.mjs), [player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json), and changelog area `track` ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)) exist; scratch `.mjs` and `agent_cargo.py test|wasm` are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L338) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L589).

## First-check points (`T-7844-check.md`)

- **Crossings hijacking real holes**: answered by local sliding instead of scanning all crossings (with the acute-30° regression from Step 3 noted above).
- **Unbounded work on big networks**: answered (capped at 8 `nearest_on` + 8 `intersect_alignments` calls per broken line; big-save count specified).
- **Broken Step 1 (`T-6515.md` / missing folder)**: answered (self-contained script copying `cross.mjs` on `player-typical.save`), except `player-big.save` is still omitted from the 100-piece check.
- **Fixed 5 ms speed stop rule**: answered (replaced by `nearest_on` call count vs master).
- **Missing commands / budget / changelog**: mostly answered (`agent_cargo.py test gap_tests`, full Rust run, changelog `track --fix` added; `agent_cargo.py wasm` and budget row name still omitted).
- **Missing `pair_gap` details**: `cross::same_copy` answered; crossing tie-break still needs side-A/side-B piece order; piece lower-bound sorting is no longer needed.

## Deep-dive checks

- **Test table worked through** (using 2 km pieces $[-1000, +1000]$ with stations near $\pm 880$ splitting each piece into a 120 m stub $e_1$ and 1880 m main piece $e_2$):
  1. *90° crossing, stops at $(-880,0)$ and $(0,-880)$*: `pair_gap` picks $(-1000,0)$ on $e_{A1} \to (-2,0)$ on $e_{B2}$ ($d_0 \approx 998\text{ m}$, score $1375$). Step 1 projects $(-2,0)$ onto $e_{A2}$ ($d_1 \approx 2\text{ m} \le 997$); $e_{B2}$ and $e_{A2}$ cross at $(0,0)$, gap 0, score $258 < 1375$. **Reaches crossing in 1 step.**
  2. *30° crossing, one track a level up*:
     - *Acute side* ($S_A=(-880,0)$, $S_B=(-762.1,-440.0)$, $D = 2\cdot 880\sin 15^\circ = 455.5\text{ m}$): `pair_gap` picks $(-1000,0)$ on $e_{A1} \to (-750,-433.0)$ on $e_{B2}$ ($d_0 = 500\text{ m}$, $\text{extra} = 120+500+14.0-455.5 = 178.5$, **score $589.2\text{ m}$**). Step 1 projects to $(-750,0)$ on $e_{A2}$ ($d_1 = 433\text{ m}$) and finds the crossing $(0,0)$ (gap 0, $\text{extra} = 880+880-455.5 = 1304.5$, **score $652.2\text{ m}$**). **Step 3 rejects it ($652.2 > 589.2$)** — holds for any acute crossing sharper than $\approx 37^\circ$.
     - *Obtuse side* ($S_A=(-880,0)$, $S_B=(+762.1,+440.0)$, $D = 1700\text{ m}$): picked score $\approx 833\text{ m}$, crossing score $= 30\text{ m}$. Step 1 hits $e_{A2}$ and $e_{B2}$ and **reaches the crossing in 1 step** — *unless* an intermediate station/joint splits the track within $1000 \cos^9 30^\circ \approx 274\text{ m}$ of the crossing, in which case 8 alternating projections stop short of the crossing piece.
  3. *500 m real hole in line*: picked $(2000,0)\to(2500,0)$, $d_0=500\text{ m}$. Step 1 projects $(2500,0)$ back to $(2000,\pm 2)$, $d_1 \approx 500\text{ m}$ (not shorter by 1 m). Stops immediately. **Stays at 500 m.**
  4. *Crossing with loose end 38 m past it*: picked $(0,38)$ on $e_B \to (0,2)$ on $e_A$, $d_0=36\text{ m}$. Step 1 projects $(0,2)$ to $(\pm 2,2)$ on $e_B$, $d_1=2\text{ m} \le 35$; $e_A$ and $e_B$ cross at $(0,0)$, gap 0, lower score. **Reaches crossing in 1 step.**
  5. *500 m hole with crossing 1 km away*: picked the 500 m hole ends; Step 1 sees nearest own track at 500 m (< 1 km) and stops immediately. **Stays at the hole.**
- **Can it move a real hole's mark to somewhere worse?**: Only in the edge case the plan already names ("a hole whose own track also passes over the other side close by", [T-7844-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7844-plan.md#L21)), where a branch of side A passes closer to the hole's far end than the hole's length $G$ and crosses side B with a lower score; Step 1 tests how often that occurs on real saves. On non-crossing converging tracks, Step 3 prevents moving to a worse score.
- **Does it always end?**: Yes — bounded by at most 8 iterations, strictly decreasing non-negative distance ($\ge 1\text{ m}$ per step), and finite alignment piece pairs in `cross::intersect_alignments`.

## Goals

- No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L718) head.
- goals: none further away (checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

CHECK: PASS WITH FIXES
