# Revised plan for T-5672: one rule for where an Auto stop may stand

This was a read-only session. Write is turned off here, so the full plan is in this message and nothing was saved. It should go to `trainworld/notes/T-5672-plan.md`. Line numbers come from the main tree as it is now, where T-5671 has not landed yet (`worked_back` is still at `perdir.rs:1146`). Paths are under `trainworld/sim/src/track/`. I built and ran nothing.

## What changed from the old plan

- **The complex lookup moved out of the search.** The old plan called `complex_of` inside `Pass::new`. That is a whole-world scan (`complexes.rs:181`) for each one-way mid stop, in each search, and one `route_cycle` call can run up to 8 searches (`route_cycle_in` → `route_lap` → `route_one`, held and free tries). That is the same cost behind T-5803's 21 s stop-order edits. Now the alternates are worked out once per cycle input, from at most one `complexes()` table.
- **The task is split in two.** With the fix it comes to about 95-100 minutes, which is more than one run. There is a clean cut where the list of allowed stations widens.
- **A missed caller.** The old plan did not list `wasm/route_search.rs:242` as a `cycle_cost` caller. It runs once per turnback candidate.
- **Drifted lines.** Three `settle_auto` callers have moved: `platgoal.rs:565`, `wasm/lines.rs:159` and `world/impact.rs:262`. The `cycle_cost` caller in `impact.rs` is now at `:280`.

## 1. Simplest model and invariant

There is one test, run over one list of stations. The list's alternates are worked out once per cycle input, from one complex table.

**The test.** `runs::stand_at(net, &Stand, entry) -> Option<(node, side, place)>`, where `Stand { node, serves, pinned: Option<(side, Option<place>)>, alts: &[u32] }`.
- The train may stand at `node`, `serves` or any station in `alts`, at a platform on the track and side it arrives on (`stop_point`).
- `pinned` keeps side and place, which is today's rule (`cycle.rs:715-722`, the same as `runs.rs:532-541`).
- An arrival at an alternate counts only for a heading the stop's own station does not serve: `!serves_heading(serves, th)`, with `th` worked out as at `perdir.rs:612`.
- A Pinned stop has `serves` forced to its node and no alternates (`cycle.rs:452`).

**The alternates.** `runs::auto_alts(net, [&[RunStop]; 2]) -> [Vec<Vec<u32>>; 2]` gives a list per run, per stop.
- It is non-empty only for an Auto mid stop whose station is `way_limited`.
- The list is the other stations of that stop's complex, filtered by `Network::alt_ok`. That is the member test split out of `way_group`'s closure at `perdir.rs:134`, with one-way legs included. Every station either run names is taken out.
- It builds `net.complexes(|_| true)` at most once, and only when it meets the first stop that needs it. Most lines have no such stop and never build it.

**Where it is worked out.**
- Once, in `CycleInput::of`, after `share_ends` (`cycle.rs:92`). It is kept on `CycleInput` and lent to `CycleRuns` as a new field `alts: [&'a [Vec<u32>]; 2]`. An empty slice means no alternates.
- The lap split (`cycle.rs:911`) carries `alts: [c.alts[r], &[]]`.
- `Pass::new`, `cycle_cost` and `lap_price` read `c.alts`. None of them touches the complex code.
- `settle_auto` calls `auto_alts` itself, on the runs it is settling, and its signature stays the same. It has to work them out itself because those runs can differ from the routed input: `apply_runs` rotates a new balloon's run 0 at `cycle.rs:146-148`.

**The search estimate stays an underestimate (rule R21).**
- Each stop layer gets `reach_m`, the farthest member of its list from its node.
- `rest` (`cycle.rs:533-536`) subtracts the aimed stop's reach, floored at 0.
- `aim` (`cycle.rs:468-477`) drops the stop-to-stop term where this stop layer or the next one has more than one member.

**Why worked out and not stored.** The alternates depend on track: one-way settings, platforms and complexes. A stored copy would need repairing after every track edit. Nothing new is saved, and no cache goes on `Network`.

**I2 stays strict and separate.** The check at `invariants.rs:209` accepts node or serves only. It checks the writers, so it does not share their code.

**Invariant.** For every routed line, each Auto stop's stored (node, side, place) after `apply_runs` is what `stand_at` answers at the entry where the router stopped. Also, `cycle_cost(c, cy.runs) == cy.cost_s` holds with alternates in play.

## 2. One owner for the complex table, shared with T-5803

complexes.rs owns which stations form one complex. Both tasks read it through the existing `Complexes` value from `Network::complexes(|_| true)` (`complexes.rs:95`). Each call that needs the table builds it; nothing caches it. The only new code is three lookups, added once, in complexes.rs:

```
impl Complexes {
    pub fn id(&self, n: u32) -> Option<u32>                           // binary_search in stations, then of[j]
    pub fn same(&self, a: u32, b: u32) -> bool                        // a == b, or one id
    pub fn members(&self, n: u32) -> impl Iterator<Item = u32> + '_   // n's complex, in node order
}
```

- **T-5803 lands first and adds all three.**
  - Its fix stays in `net/paths.rs`: one table per `line_stretch`, passed to `part_back`.
  - `part_back`'s `same` at `paths.rs:421` becomes `cx.same(a, b)`.
  - The single call at `build.rs:342` builds its own table.
  - Its brief needs amending. Today it says "one complex_of per stop, or the complexes() table once". It should say: use the table and add the three lookups.
- **T-5672 reads `members`.** If T-5803 landed without it, T-5672 adds it beside `same` and writes no second lookup.
- **`complex_of` stays** for its two single-station callers, `way_group` (`perdir.rs:135`) and `set_station_only` (`wasm/lines.rs:645`).

## 3. Split: two tasks, one landing each

**T-5672 (keeps this id): "One stop test for the router and settle"**, about 45 minutes, after T-5671.
- `Stand` and `stand_at` go in runs.rs, with today's list of node and serves and no alternates.
- `Pass::stops` and `settle_auto` call it, and the second copy at `runs.rs:517-544` goes.
- `cycle_cost` (`:1076`) and `lap_price` (`:1108`) decide "is this a mid stop" from the stop's node and serves instead of the bare node. This fixes a quiet mismatch today: when a stand-in stop reverses at its own station `serves`, the router charges dwell plus TURN_MIN_S, but `cycle_cost` charges only TURN_MIN_S.
- It moves no route: the accepted stations, the estimate and the stop set are all unchanged. It can be built beside T-5803 and T-5543.

**New task, stage 84-1b, for the orchestrator to file.** Working title: "An Auto stop may stand at its complex's station serving its way". About 55 minutes, after T-5672, T-5803 and T-5543.
- Adds `members` if it is missing, `alt_ok`, `auto_alts`, the `CycleInput` and `CycleRuns` `alts` field, per-layer alternates and reach in `Pass`, the heading condition, the estimate change, rules R23 and R24, the track-and-service text and the new test.
- The 13 test struct literals gain `alts: [&[], &[]]` and nothing else in them changes.
- It moves routes, so it gets its own figure diff at landing.
- T-5673's `{after:}` moves from T-5672 to this task.

## 4. Every reader (from a search of the working tree)

**Stop test and list:**
- `cycle.rs:451-456`, `Pass::new` layers: `Some(rs) if rs.is_pinned() || (hard && rs.side < 2 && rs.place.is_some()) => (s, …)` and `Some(rs) => (rs.serves, None, …)`. In 84-1b each layer gets its alternates from `c.alts[r][i]` (a held layer gets none) and its `reach_m`; `Layer` stays Copy.
- `cycle.rs:461`: `matches!(layers.last(), Some(&Layer::Stop { node, serves, .. }) if node == first || serves == first)`. Unchanged, because run ends get no alternates.
- `cycle.rs:472`: `if serves != s { rest } else { net.passage_m(s, n) / v_top + rest }`. In 84-1b the term is dropped where this or the next stop layer has more than one member.
- `cycle.rs:493`: `stop_nodes … vec![node, serves]`. In 84-1b this becomes the union with the alternates.
- `cycle.rs:534-535`, `rest`: `passage_m(path_nodes(st.p).1, n) / v_top + rest`. In 84-1b, minus the reach, floored at 0.
- `cycle.rs:704-734`, `stops`: `if arr != node && arr != serves { return None; }`. In T-5672 this becomes `stand_at` followed by today's tie-break (`:724-733`). In 84-1b an alternate gets the tie `AUTO_MOVE_TIE_S + unaimed(alt)`.
- `cycle.rs:1076`: `let is_mid_stop = c.runs[r].len() > 2 && c.runs[r][1..c.runs[r].len() - 1].contains(&node);`. In T-5672 this tests node and serves from `c.exact` (node alone when `exact` is empty). In 84-1b it adds `c.alts`.
- `cycle.rs:1093` and `:1108`: `let mid = &stops[1..stops.len() - 1];` and `mid.contains(&node)`. Same change as `:1076`.
- `runs.rs:517-544`, `settle_auto`'s copy: `(arr == s.node || (!s.is_pinned() && arr == s.serves))`. In T-5672 this becomes `stand_at`. In 84-1b the alternates come from `auto_alts(net, runs)`.
- `perdir.rs:134-135`: `let ok = |m| …; self.complex_of(s).into_iter().filter(|&m| ok(m))`. In 84-1b `ok` becomes `Network::alt_ok(s, m, legs)`, read by both `way_group` and `auto_alts`.
- `perdir.rs:150`: `fn serves_heading`. In 84-1b it becomes `pub(crate)`.

**`settle_auto` callers.** None is edited, since the signature stays: `cycle.rs:166`, `passing.rs:450`, `platgoal.rs:565`, `wasm/lines.rs:159`, `wasm/onetrack.rs:262`, `world/impact.rs:262`, and the test at `balloon_tests.rs:364`.

**`cycle_cost` callers.** All unchanged.
- `world/impact.rs:280`.
- `wasm/route_search.rs:242`: `net.cycle_cost(&inp.runs(), &[d.path.clone(), back])`, run per candidate at `:329`. It builds a `CycleInput::filled` each time, so the alternates and their table come with it, only when needed.
- Tests: `cycle_tests.rs:262` and `:381`, `balloon_tests.rs:238`, `:262`, `:286` and `:335`, `save/tests.rs:2139`.

**`CycleRuns` struct literals (84-1b adds the field).**
- Production: `cycle.rs:121` and `:911`. `turns.rs:228` uses `..inp.runs()` and needs no edit.
- Tests:
  - `cycle_tests.rs:171`, `:203`, `:250`, `:369`
  - `save/tests.rs:2115`
  - `balloon_tests.rs:209`, `:274`, `:321`, `:350`
  - `stubturn_tests.rs:59`, `:346`
  - `wrongway_tests.rs:75`
  - `world/impact_tests.rs:151`

**`complex_of` callers.** `paths.rs:421` (T-5803 replaces it), `perdir.rs:135` (stays), `wasm/lines.rs:645` (stays). Tests only elsewhere.

**Untouched on purpose.** I2 (`invariants.rs:209`, `:155`, `:161`), and `find_hop_strict` in the old router, which keeps its own test until T-5685.

## 5. Production files

- **T-5672:** `runs.rs` and `net/cycle.rs`. In `docs/track-rules.md`, R24's code column changes from `net/paths.rs find_hop_strict` to `runs.rs stand_at`.
- **84-1b:**
  - Code: `complexes.rs` (only if `members` is missing), `runs.rs`, `perdir.rs`, `net/cycle.rs`.
  - Tests: the new test in `net/cycle_tests.rs`, plus the one-field literal edits listed above.
  - Docs: in `docs/track-rules.md`, R23 is reworded to "An Auto stop may stand at another station of its complex that serves the way the train arrives where its own station does not." Its code column names `auto_alts` and `stand_at`, `(target: T-5484)` is dropped, and its check column names `cycle_tests`. In `docs/track-and-service.md:1545-1559`, line 1554's "a station built beside later changes nothing" gets the same qualifier the old plan gave it.

## 6. Checks

**Both landings.**
- Rust tests (`agent_cargo.py test`), then `gates.mjs` with `--change refactor` for T-5672 and `--change feature` for 84-1b.
- These must pass unchanged: perdir, stand_in, oneleg, stop_edit (R23's check), exact, runs, cycle (cost identity at `:262` and `:381`), balloon, tracksel, invariants and the scene tests.
- If one fails after one rerun, stop and report the test, the assert line and both values.

**T-5672.** No new test: the existing cost-identity asserts cover it. A real-save run on NYC and Tallinn should show no change to any line's runs.

**84-1b new test**, at the end of `net/cycle_tests.rs`, named `an_auto_stop_stands_at_the_complex_station_serving_its_way`.
- Scene: `double_line()`, built with the player's tools. One-track station E on the south track near x 900, and W on the north track near x 1050.
- Premise, asserted first:
  - `way_limited(E)` holds.
  - `members(E)` is exactly {E, W}.
  - Westbound trains are not served at E but are at W, with both running hands.
- Runs: West, E, East and East, E, West, all `RunStop::auto`, with `alts` taken from `auto_alts`.
- Claims:
  - The cycle routes on existing track.
  - Run 1 stands at W.
  - `cycle_cost` equals `cost_s`.
  - I2 flags run 1 before settling and nothing after `settle_auto`, which writes node W, serves E.
  - With E pinned, run 1 never stands at W.

**At 84-1b's landing (orchestrator).** The NYC figure diff (no line over 20%, average under 3%) and one NYC `edit_bench` under the core hold. The bench is what judges the table's cost.

**Money.** No pricing code changes. A moved route can need fewer crossovers (`run_line_turnbacks_kind` → `apply_paid`) and fewer trains (`trains_to_buy`). No new charge anywhere.

## 7. Minutes and order

**Minutes, one agent each.**
- T-5672: about 45.
- 84-1b: about 55. Alternates and table 15, `Pass` and estimate 15, settle 5, literals 5, test 15.
- T-5803 itself: 45-60 as its diagnosis says, plus about 5 for the three lookups.

**Order.**
1. T-5671.
2. T-5672. It moves no routes, and it can be built beside T-5803 and T-5543: with T-5543 it shares only `cycle.rs`, in different places (`:704-734` and `:1076-1108` against about `:796`).
3. T-5803 and T-5543, in either order; they share no file.
4. 84-1b, rebased, with `cycle_tests` rerun before its figure diff.
5. T-5673.

## 8. Still guessed or patched after both landings

- **On the edge: `settle_auto` still works out a second time where the router stood.** It does not get it from the router. The answers differ in three cases:
  - a held search whose path passes another allowed station before the held platform;
  - a waypoint between two stops whose path passes the stop before the waypoint;
  - new in 84-1b: a line just turned into a balloon, whose rotated run 0 makes an old end into a mid stop with alternates.

  The router already knows where each stop stood (the layer numbers in `Found.path`, `cycle.rs:1029-1031`). Storing that on `Cycle` would remove all three cases for `apply_runs`. It would not delete `settle_auto`, though: its five other callers settle stored paths that no router run made. This is for T-5681's design round, before T-5674.
- **The table can cost more than one `complex_of`.** `complexes()` tests every building against every node (`building.rs:297-303`). Building it only when needed keeps it off most lines. If the edit benchmark shows it, the fix is a grid inside `complexes()`, not a cache.
- **The complex rule still has two implementations:** `complexes` and `complex_of`'s walk, kept equal by a test (`wasm/demand.rs:262-270`). Folding them together is a code-health task.
- **Unchanged:**
  - `way_group` still calls `complex_of` once per stop, until T-5673 and T-5674.
  - Stop markers and clicks keep the old router's test until T-5685.
  - The stored stop copies stay until T-5680.

## Questions for the orchestrator (not Anita's)

- Amend T-5803's brief to use the table and add `Complexes::id`, `same` and `members`? My pick: yes.
- File 84-1b as its own task and move T-5673's `{after:}` to it? My pick: yes.
- Carried over from the old plan: a run that already stands at a stand-in may now stand at a station built later on its way, before the stand-in. R23 allows it. Decide, and tell her after.

VERDICT: FAIL - redo simpler for the old T-5672 plan as written: its per-search `complex_of` calls become alternates worked out once per cycle input, from one `complexes()` table shared with T-5803.
VERDICT: PASS for this revised plan: two landings (T-5672 about 45 min, 84-1b about 55 min) after T-5671, with 84-1b after T-5803 and T-5543.


## Edit time (review 12-08, artifacts/trainworld/review/edittime-plans-track-2026-12-08.md): amendments, part of this plan
T-5807 (this design's second landing): waits on T-5814; auto_alts reads T-5814's stored complex, never a table built per CycleInput or per settle. Time its landing on Tallinn as well as NYC.

- Superseded by T-5814's redo (12-08): no stored complex. auto_alts takes the complexes table built once per route search and passed in.
