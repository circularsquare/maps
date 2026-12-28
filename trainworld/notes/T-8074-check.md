VERDICT: simplest

1. **Simpler model:** No simpler model exists while planned crossovers on built track remain planned junctions on an uncut host (`T-7229` is held until `T-8050`, `T-8054`, `T-7781`, and `T-7302` land, after which this ~10-line check comes out). Extracting the single-links-to-track check out of [`turn_step_clear_with`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/pair_walk.rs#L9-L30) into one helper shared with [`stub_walk`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L407-L508) avoids a second copy.
   rule: A new line does not turn back against one-way track past a crossover you drew (proposing a crossover at the join when needed), while an already-running line keeps its turn until Construct; exceptions: running lines keep turning past an unbuilt crossover until Construct (R33) — keep (without it, drawing a blueprint crossover would break running lines before Construct).

2. **Edit time:** edit time ok.
   [`windows_ahead`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L117-L133) iterates `blueprint_nodes()`, which is empty on pieces without planned junctions (zero extra iterations on the common case) and holds only the planned junctions on that part otherwise; [`stub_walk`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L407-L508) already runs only on [`stub_reach`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L162-L209).

3. **Derived state:** derived state: none.
   Uses existing `StubTurns.past` ([`stubturn.rs`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L61-L63)). Incremental refresh already covers planned junctions: [`pieces_of`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L152-L155) follows `bp_hosts`, [`piece_nodes`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L507-L510) yields `blueprint_nodes()`, and [`net/derive.rs:421`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L421) asserts `self.stubs == self.compile_stub_turns()` on every edit in tests.

4. **Visible changes:** visible: as asked.
   No new UI, strings, or unasked behaviour; only prevents a new line made beside a drawn crossover from breaking on Construct.

5. **Limits:** limits: ok.
   No fixed speed/memory threshold (`edit-work.mjs` compares against master with a 1% relative cap), no removed penalty/refusal/limit, and no new or rewritten track rule rows.

6. **Gaps:** gaps: none.
   - **Callers:** `turn_step_clear` / `turn_step_clear_with` are called only in [`pair_walk.rs:52,126`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/pair_walk.rs#L52), [`stubturn.rs:492-493`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L492-L493), and [`wasm/stubturn_tests.rs:128`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stubturn_tests.rs#L128); keeping their signatures breaks nothing.
   - **Master claims, commands, budget:** All cited files/functions exist; `draw_crossover` ([`answer_tests.rs:287`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/answer_tests.rs#L287)) is `pub(super)` in `wasm::tests`, so it is visible to sibling `crossover_tests` ([`wasm/tests.rs:48,234`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests.rs#L48)). `agent_cargo.py test --full`, `agent_cargo.py wasm` (needed before `edit-work.mjs`), `edit-work.mjs`, and `changelog.py add` are all allowed by [`worker_allowlist.py`](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L61-L90) and match the `Trip figures, sim` budget in [`CLAUDE.md:119-120`](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119-L120).
   - **Track tests:** Extends [`t7401_line_through_a_one_way_join_gets_its_crossover`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs#L1099), already named in row `R63` ([`docs/track-rules.md:148`](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L148)), adding zero new `#[test]` functions.
   - **Minor implementation note (no plan change needed):** In [`stub_walk`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L459), `slot_of(key)` is currently read after the `platform_len(n) > 0` block and just needs to move above `out.push(p)` (`:421`) so the planned-junction check has `slot`. Also in `stub_walk`, every entry has `span[1 - dir] == 0` ([`compile.rs:1646-1648`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1646-L1648), [`stubturn.rs:439,495`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L439)), so `windows_ahead(p).skip(1)` visits exactly the planned junctions inside `p`'s window.

## Goals

- No goal tag on [`T-8074`](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L558-L561).
- goals: none further away (brings Track 3 closer; adds no new refusal or rollback under Track 4 / Track 9).

## Extra questions

1. **Does the fault exist on master, which line turns it back, and what runs afterwards?**
   - **Yes.** Drawing a crossover on a built double adds planned junctions (`blueprint_nodes`) without splitting the piece. For the branch's stub turn, [`stub_entry`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L276) -> [`leaving_port`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1635-L1651) builds `p0` with `span[1 - yw] = 0`, spanning straight from the branch join (2,000 m) to `e1` (2,500 m). [`stub_walk`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L421-L435) hits `e1` and emits the walk with `passed = []` (`StubPast::Nothing`), so the new line `B -> e1` routes over the wrong-way turn with `past: false` and lays no crossover at the join.
   - On `construct_all`, [`construct_batch`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L326-L329) calls [`turned_past`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L246-L265), which only inspects stations being built and `waited_ends`, so it lays no crossover. `commit` splits the double at the newly built branch and crossover junctions; on re-derive, **[`stubturn.rs:492-493`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L492-L493) calling [`pair_walk.rs:5-30`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/pair_walk.rs#L5-L30) turns it back**: at the crossover's node on the branch's track, `links.iter().any(|x| ours.contains(x))` (`pair_walk.rs:27`) makes `turn_step_clear` return `false`, and `!net.edge_built[single]` (`pair_walk.rs:16`) is now `false` so `turn_step_clear_with(..., true)` also returns `false`, dropping the stub turn from `self.stubs`.
   - **What runs afterwards:** [`apply_rerouted_inner`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L259-L267) runs `affected_lines` and `rederive_ops`, which re-routes `B -> e1` without laying crossovers. Because the crossover only joins the double's two tracks without giving a way back onto the branch, `B -> e1` has no route in either hand or branch side and is left broken (`LinePath`).

2. **Fix at the owner?**
   - **Yes.** [`stub_walk`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L407-L508) and [`turn_step_clear_with`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/pair_walk.rs#L9-L30) own the rule for stub turns passing linked singles. Factoring the single-links-to-track predicate into one helper used by both keeps one copy at the owner.

3. **Overlap with T-8017, T-8006, T-7751, T-8050, T-7781:**
   - **No function overlap.** Only `T-7751` landing 2 ([`notes/T-7751-plan2.md:40,96,99`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7751-plan2.md#L40)) touches `pair_walk.rs`, and only `placement::split_pair` (`pair_walk.rs:68-83`), not `turn_step_clear_with` (`pair_walk.rs:9-30`); it also edits `spot_on_piece` calls in `answer_tests.rs`, which T-8074 does not edit. `T-8017`, `T-8006`, `T-8050`, and `T-7781` do not touch `stubturn.rs`, `pair_walk.rs`, or `wasm/crossover_tests.rs`.

CHECK: PASS
