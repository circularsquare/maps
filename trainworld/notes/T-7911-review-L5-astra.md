**Simplicity first.** The stored platform list is the right model. A line can use three of six platforms, and storing that choice on its last `RunStop` avoids reconstructing it after edits. `trainworld/notes/T-7911-plan.md:50–60` describes that ownership clearly.

The repeated route search is **on the edge**. Crossovers can change which platforms are reachable, which justifies reconsidering a choice. I found no justification for letting that reconsideration discard another end's working choice or exceed the original time allowance.

I reviewed `868a49351 → 4ec3f7772 → 6bd8b2682`, using the review and updated plan at `518c69070`. Read-only throughout. I did not run the game, tests or benchmarks.

## 1. Landing 4 mends

Line numbers in this section refer to `4ec3f7772`.

| Review point | Finding | Evidence |
|---|---|---|
| 1. Balloon loops | **Settled.** The shared `run_after` chooses the same run on a loop. The click, crossover and service paths use it. | `trainworld/sim/src/track/runs.rs:1026–1029`, `service.rs:709–711`, `wasm/platforms.rs:133–141`, `wasm/turns.rs:1403–1415`. Test in `trainworld/sim/src/track/wasm/plats_tests.rs:342–353`. |
| 2. Offer at the other end | **Settled.** The offer passes `\|n\| n == station`, and the laying loop applies that predicate. | `trainworld/sim/src/track/wasm/crossovers.rs:381–389`, `trainworld/sim/src/track/wasm/turns.rs:1479–1480`. Test in `trainworld/sim/src/track/wasm/plats_tests.rs:375–381`. |
| 3. Missing circles at a dead end | **Settled.** The station adds the turning end's side when the normal platform-side selection omitted it. | `trainworld/sim/src/track/wasm/platforms.rs:1575–1580`. Test in `trainworld/sim/src/track/wasm/plats_tests.rs:416–437`. |
| 4. Blueprint crossover left behind | **Settled for the reported case.** Old crossovers are collected with either setting. Cleanup and the line edit share a batch. The original edit alone remains a fallback if that batch fails. | `trainworld/sim/src/track/wasm/crossovers.rs:303–319,408–418`. Test checks removal and undo in `trainworld/sim/src/track/wasm/plats_tests.rs:383–395`. |
| 5. Existing unreachable platform blocks a click | **Settled.** The comparison uses the new platforms and previously working platforms, excluding ones that were already broken. | `trainworld/sim/src/track/wasm/turns.rs:1418–1450`. Test in `trainworld/sim/src/track/wasm/plats_tests.rs:397–413`. |
| 6. Work per hover | **Unsettled.** Distance limits the expensive platform finder, but cleanup still reads every rail line's paths and can check distant lines for awaited crossovers. | `trainworld/sim/src/track/wasm/turns.rs:367–369,1327–1344,1665–1692`. See fault 1 below. |

All six regression cases are called from `trainworld/sim/src/track/wasm/plats_tests.rs:192–196`. I verified their source, not their execution.

The separate landing 3 save-conversion concern remains open exactly as the review says. `trainworld/sim/src/track/wasm/plats_tests.rs:545–548` still sets an earlier load level and calls `b.load(&a.save())`. That does not establish compatibility with an actual player's older save.

The other two deferred L4 issues are accounted for by the track lead's decisions in `trainworld/notes/T-7911-plan.md:15–19`. I have not counted them against landing 5.

## 2. Landing 5 faults

Line numbers below refer to `6bd8b2682`, except the plan, which refers to `518c69070`.

### 1. Blueprint cleanup still grows with the whole network

**Player steps.** Build many unrelated lines in different parts of the map. At one Terminal, add a platform that needs a planned crossover. Hover over that platform to take it off.

`trainworld/sim/src/track/wasm/turns.rs:1674–1677`:

```rust
let lines: Vec<u32> = self.rail_lines().filter(|&l| Some(l) != except).collect();
for &l in &lines {
    self.crossed(l).for_each(|xo| free.retain(|&x| x != xo));
}
```

`crossed` walks the outbound and return paths at `trainworld/sim/src/track/wasm/turns.rs:367–369`. The distance check comes afterward at lines 1679–1689.

There is another unconditional check inside that second loop at lines 1690–1692:

```rust
for xo in self.waits_for(l) {
    free.retain(|&x| x != xo);
}
```

For a running line waiting on construction this can reach `net.route_cycle(...)` at `trainworld/sim/src/track/wasm/turns.rs:1329–1346`.

The regression test at `trainworld/sim/src/track/wasm/plats_tests.rs:468–490` counts calls to `turn_ways`. It cannot detect the whole-network path scan or those other route searches.

There is also duplicated ownership logic. `crossover_users` at `trainworld/sim/src/track/wasm/turns.rs:372–393` and `turnbacks_unwanted` at lines 1667–1694 separately enumerate crossed, terminal and awaited crossovers. The two implementations already use different filters.

**This is the outstanding L4 point 6.** I cannot quantify the delay without the edit-work measurements.

### 2. The 60-second allowance is a search bound, not an acceptance check

**Player steps.** Make the quickest platform busy. Provide a free platform reached by a detour just over 60 seconds longer. Add that station as a new end. A longer line with several intermediate stops makes this easier to encounter.

`trainworld/sim/src/track/wasm/platforms.rs:755`:

```rust
let limit = self.round_trip_s(l, laid).map(|s| s + FREE_PLATFORMS_S);
```

But `move_end`, lines 858–860, accepts the returned route after checking only that it can be applied and retains the requested list:

```rust
let Some(cy) = CycleInput::route_under(net, l, &asked, laid.see(net, &asked), limit).0 else { return false };
let there = CycleInput::put_on(net, &mut d, cy.runs) && d.circuit.runs()[r].last().is_some_and(|s| s.lit == keys);
there && self.sketch_line(l, d, laid)
```

`trainworld/sim/src/track/net/cycle.rs:342–345` expands that bound using `cr.search_ub(limit).next_up()`. Lines 625–632 define the expansion:

```rust
stops as f64 * (UNAIMED_S + AUTO_MOVE_TIE_S + STAND_IN_TIE_S)
```

```rust
limit + self.slot_ties() + 2.0 * QUICKER_TIE_S
```

Those constants are 1.5, 0.05 and 0.01 seconds per run-stop entry, plus the small final tolerance, at lines 603–620. A five-stop outbound and five-stop return therefore allow about 15.6 seconds of search headroom. A candidate need not spend that headroom on routing preferences.

The router deliberately allows this headroom to avoid losing valid candidates. The picker never measures the returned route against the actual allowance. The existing cost calculation is available at `trainworld/sim/src/track/net/cycle.rs:1858–1871`.

This contradicts `trainworld/docs/track-rules.md:18` and `trainworld/notes/T-7911-plan.md:96`. The code admits the overrun. I have not reproduced a particular detour in the game.

### 3. Picking a new end can discard the previous end's working Auto list

**Player steps.** Give a normal line an automatically selected pair at A. Extend its other end from B to C. Arrange the tracks so the original route still works with A's pair, but reaching C's preferred free pair requires arriving at A on a different platform.

`trainworld/sim/src/track/wasm/platforms.rs:856–859` temporarily pins only C:

```rust
let mut asked = d.clone();
asked.circuit.change_stop(r, last, |s| s.pin = crate::track::runs::Pin::Pinned);
```

A remains Auto. Consequently, the router's fallback at `trainworld/sim/src/track/net/propose.rs:552–563,573–583` can remove A's list:

```rust
if let Some(s) = run.last_mut().filter(|_| listed(r)) {
    s.lit = 0;
}
```

```rust
let free = self.route_cycle_search(&CycleRuns { exact: [&a, &b], ..*c },
    cands.as_deref_mut(), cap, ub, &mut free_short);
```

That alternative can be returned at line 591. Applying its arrival outside A's previous list clears the list in `trainworld/sim/src/track/runs.rs:237–242,1091–1098`.

The acceptance check at `trainworld/sim/src/track/wasm/platforms.rs:859` checks only C.

The distinction matters. A's old pair still worked for the player's requested extension. It became impossible only because the game tried a preferred platform at C. The optional choice should lose that comparison.

This also affects the search budget because the fallback can perform another bounded search and an unbounded verification search.

### 4. Deleting the end station bypasses the new-end default

**Player steps.** Run A–B–C. B is a Terminal with available adjacent platforms and is currently an intermediate stop. Delete station C from the map, leaving the track at B intact. Compare with removing C through Edit stops.

Station deletion enters through `trainworld/sim/src/track/wasm/stations.rs:1818–1822` and `trainworld/sim/src/track/wasm/links.rs:654–667`.

The affected-line handling in `trainworld/sim/src/track/wasm/links.rs:1497–1505` does this:

```rust
d = super::lines::line_without(&self.w.net, l, &d, |rs| {
    st.binary_search(&rs.node).is_err() && st.binary_search(&rs.serves).is_err()
});
```

```rust
ops.extend(self.plan_removal_ops(l, d, crate::track::net::View::of_built(running)));
```

`trainworld/sim/src/track/wasm/platforms.rs:1175–1178` returns an ordinary routed line:

```rust
ld.end_at_turns(&self.w.net);
vec![Op::Line { id, data: Some(ld) }]
```

The station deletion commits through `run_and_clean` at `trainworld/sim/src/track/wasm/links.rs:1046–1047`. It never enters the new-end picker.

By comparison, removing C through Edit stops passes that same routed result to `run_line_turnbacks_kind` at `trainworld/sim/src/track/wasm/platforms.rs:1235–1244`.

B qualifies as a new end under `trainworld/notes/T-7911-plan.md:95`. The two removal paths give it different treatment. An intermediate Auto stop has no retained platform list, so the map deletion can leave B with just one platform.

### 5. A line using a platform only on its return is invisible to the new ranking

**Player steps.** Give Red different outbound and return routes. Only its return passes through station T, on platform 1. Create Blue ending at T, with otherwise equivalent access to platforms 1 and 2. Make platform 1 its quickest arrival.

`trainworld/sim/src/track/platgoal.rs:246–254` begins with:

```rust
let lines: Vec<u32> = super::passing::rail_lines_at(self, n)
    .into_iter().filter(|&l| l != but).collect();
```

`trainworld/sim/src/track/passing.rs:343–351` builds that set from `net.lines_on_edge(e)`. Its limitation is explicitly documented at `trainworld/sim/src/track/platgoal.rs:222–224`:

```rust
/// Only lines whose way out runs on the station's pieces count (`rail_lines_at`), not one there on its return alone.
```

`through_places` examines both runs at `trainworld/sim/src/track/platgoal.rs:195–208`, but Red has already been excluded.

Blue can therefore share Red's platform while another is empty. The ranking at `trainworld/sim/src/track/wasm/platforms.rs:823–825` receives an incorrect zero.

The implementation follows the helper named in the plan. That helper's existing limitation conflicts with the player-facing rule in `trainworld/docs/track-rules.md:18`, which counts other lines using the platform.

## When the extra searches run

| Situation | What the code does |
|---|---|
| New routed end, automatic crossovers on | `lay_edit` calls the picker before laying. `trainworld/sim/src/track/wasm/turns.rs:1138–1147`. |
| Newly routed line or further cycle crossovers laid | Another picker call at `trainworld/sim/src/track/wasm/turns.rs:1064–1081`. An end retaining its list fails the new-end predicate and costs no further picker search. |
| Automatic crossovers off | The ordinary edit uses `free_ends_on_track` at `trainworld/sim/src/track/wasm/crossovers.rs:263–272,319–324`. An accepted offer calls the picker at lines 997–1002. |
| Existing end, unchanged station | `gave_end` normally excludes it. `trainworld/sim/src/track/net/cycle.rs:126–129` and `trainworld/sim/src/track/net/paths.rs:299–314`. |
| Hover preview | A dry click can execute the same edit pipeline. `trainworld/sim/src/track/wasm/click_path.rs:31–37,61–65` and `trainworld/sim/src/track/wasm/platforms.rs:1449`. |
| Terminal purchase | No candidate rerouting in `second_platforms`, but it explicitly walks every rail line. `trainworld/sim/src/track/wasm/platforms.rs:775–787` and `trainworld/sim/src/track/wasm/upgrades.rs:90–95`. |

**Six is not a proven upper bound on route searches.** The three-attempt counter at `trainworld/sim/src/track/wasm/platforms.rs:757–768` bounds calls to `move_end` per invocation. Fault 3 explains how one invocation can cause additional searches. Also, `lay_used` can replay the laying closure at `trainworld/sim/src/track/wasm/turns.rs:1122–1128,1145–1152`.

The plan specifies up to four bounded searches at `trainworld/notes/T-7911-plan.md:156`. Landing 5's own report says the edit-work measurements were not run at `trainworld/notes/T-7911-L5.md:21`. I would not sign off on the performance claim from source alone.

## Other checks

- **Exact stops.** I found no demonstrated change to an already pinned Exact stop. `gave_end` excludes pinned ends, `second_platforms` excludes them too, and routed Exact arrivals are pinned by `trainworld/sim/src/track/runs.rs:1091–1101`. This agrees with R48 at `trainworld/docs/track-rules.md:108`.
- **Other lines.** The ordinary picker writes only the line being edited. The seven-track regression checks that Red retains its platforms after Blue is added and edited at `trainworld/sim/src/track/wasm/crossover_tests.rs:1480–1496`. Fault 3 concerns the opposite end of the edited line.
- **Save and reload.** The current writer retains a nonempty singleton list at `trainworld/sim/src/track/save/blocks/late.rs:250–257`. The reader restores it at lines 281–305, and `trainworld/sim/src/track/runs.rs:264–268` preserves Auto singletons. I found no demonstrated current-format round-trip failure.
- **Undo.** The picker records its line operations and inverses at `trainworld/sim/src/track/wasm/platforms.rs:863–869`. I found no separate undo residue in the successful path. The L4 cleanup fallback remains unverified when the combined batch fails.
- **Landing 6 boundary.** I excluded the inaccessible free pair on a plain four-track approach and the older fan needing a new exit crossover, as directed by `trainworld/notes/T-7911-plan.md:7–13`.

Five findings require attention, including the unresolved L4 performance point. The stored-list model itself survives the simplicity review.

VERDICT: FIX 5
