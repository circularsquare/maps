# T-8142 plan

Read on tw/t8115 (3d7824512). Read only: nothing built, run or counted. Paths are from `trainworld/sim/src/track/` unless they start with `trainworld/`.

**Differs from what was asked, please read first**
- The task's two cases have different causes.
- **Only the middle is built** (not done after 20 minutes): the cause can be read, and this plan fixes it.
- **The whole way round is blueprint** (573-610 G): by reading, blueprint isn't what makes it slow. That would make it T-8125's problem. One counting run settles it (step 1), and I plan no change for it here.
- After this landing the middle-only case should cost about what the wholly blueprint case costs, so line 227 still takes minutes. The task's goal isn't met until T-8125 lands.

## What runs, and why it doesn't end

**How many searches.** The scene (`wait3.mjs`) calls `add_line_via`, which names no row.
- `via_slot` then takes every hop of both runs. `via_places` looks only at the hops, not at the piece, so line 227 has the 218 places counted in T-8115 for any piece.
- It is the same search many times over, multiplied by places and by limits:
  - Laps don't multiply it: `route_cycle_search` does one `search_one` for a line that isn't a loop.
  - Crossover rounds don't either: `lay_input` runs once, in the commit, for the place picked.

**A. Only the middle built.** The waypoint's own piece is constructed, so `picks_built` (`net/paths.rs`) says yes and `EditFrom::see` gives `View::AsBuilt`, built track first. But no built way reaches the piece, so every trip is `past`. Then nothing ends early:
1. `Heap` (`net/cycle.rs`) orders by `past` first. Each search goes through all built states under its limit before any state that waits.
2. `RouteCost::search_limit` is infinite for a `past` trip. In `price_vias` a trip found for one place therefore never lowers the limit for the next, and no place is skipped by its floor.
3. `quickest.search_limit() + 2*TIE_S >= reach` is then always true below the last limit. So all the limits run: +60 s, +600 s, near.
4. The best trip `may_hide`, so `on_track(INFINITY)` runs +60, +600 and no limit again. In that last pass all 218 places are searched with no limit.
5. A search that runs out of memory with nothing found runs once more without built-first (`search_one`).
6. `broken_hop` can't stop it: it covers stops only, and it never asks `waits_on`, so blueprint counts as a way.

Size, worked out and not counted: T-8115 has two full searches of line 227 at 178 G. 218 of those would be about 19,000 G, which fits "not done after 20 minutes". The infinite limit itself is certain from the code.

**B. All of it blueprint.** `picks_built` says no, so the view is `Planned` and `built_only` is off.
- `waits_on` and `waits_on_stop` are then false for every entry. No trip is `past`, and the limits work as on built track.
- The nearest count of a click on built track off the line is line 227 on piece 5248: 574.8 G on the tree in `notes/T-7777.md`. This case took 573 and 610 G.
- So it looks like the ordinary price of a waypoint off the line, which is T-8125's subject. **That is an inference from two different places on the map**, so step 1 checks it.

## The missing rule

**A running line is searched built track first only where built track joins everything the player set. Where it doesn't, no built way exists to look for.**

- `see`'s own comment already says "unless the player set something not built yet, which leaves no built way to look for". It misses the other case: something built that only blueprint leads to.
- It takes work away: the built-first search isn't asked. There is no new limit.
- **Why nothing simpler works:**
  - A finite limit for `past` trips could drop a slower built trip, which T-8115 ruled out.
  - Teaching `broken_hop` about waypoints would still ask once per place, after 20,000 states each time.
- **Why it can't say no wrongly:** the question is whether any built pieces join the two, ignoring directions and which track meets which. A new crossover joins tracks of one piece, or tracks that meet at a node (`notes/T-7805-plan.md`), so it can't join what this calls apart.

**Waypoints and stops:** the same rule for both, in the one function both use.
- Stops have the same gap by reading, for the reason in A6. It isn't counted.
- So in this case waypoints aren't dearer than stops. What does make them dearer is that `cut_off` and `broken_hop` leave them out (T-7805).

**Track rules:** no row added or removed. R33 covers it and already names `EditFrom` and `edit_from`. R56 is unchanged: such a line already waits.

## The change

1. **`net/cycle.rs`, `EditFrom`**: one new field, the pieces of the line's stored path both ways, sorted, filled only when `running`. `Network::edit_from` already walks both paths to find `own`.
2. **`net/paths.rs`, `picks_built`**: after today's test, each waypoint and each stop must be joined by built track to one of those pieces.
   - On one of the pieces already: yes, with no walk. That is every old stop and waypoint, so only the new one is walked from.
   - Otherwise walk out over constructed pieces, nearest first, until one of the line's pieces is reached.
   - For an unpinned stop, any station of its complex will do (`stand_nodes`), since a run may stop there instead.
   - If none of the edited line's stops is on its old path, don't ask, and keep today's answer.
   - It takes `EditFrom` in place of `own`.
3. **One walk, not two.** T-7805 adds `joined_any` with a tram flag. Make it take which pieces it may use, and have both callers use it. If T-7805 hasn't landed, split it out of `joined_by` here.

About 35 lines. `price_vias`, `lay_edit`, `existing_near` and the search don't change.

**Readers.** The one owner is `see_stops`, and `see` calls it. `picks_built` has one caller (`net/cycle.rs:132`). All of these get the rule without an edit:
- `net/detour.rs:111`; `wasm/detour.rs:86,171,194`; `wasm/gap.rs:592,602`
- `wasm/crossovers.rs:255,716,720,755,789,822`; `wasm/turns.rs:56,1099,1135`; `wasm/vias.rs:129,144,383,416,485`
- `wasm/lines.rs:65,100,254,858,1107,1377`; `wasm/order_table.rs:530,539,694`; `wasm/platforms.rs:564,1093,1259`
- `wasm/route_search.rs:70,143,158,162`; `wasm/slot_price.rs:117,131,222,302`; `wasm/stop_places.rs:201,321`

`EditFrom` is built only in `net/paths.rs#edit_from` (and by `default`). `joined_by` is read at `net/paths.rs:579`, `wasm/click_path.rs:173` and `wasm/lines.rs:1197`. Repairs in `world/` don't use `see` and stay as they are.

## Deletes

None. T-8115's search again after `may_hide` stays: a waypoint on built track that is joined, but only the wrong way round, still needs it. That case stays slow too, since this question ignores directions.

## One answer can move

Today such a line keeps to built track as far as it can, because a state reached on built track beats a quicker one over blueprint (`best_at` compares `past` first). With this rule it takes the quickest way over any track, as it does today when the waypoint itself is blueprint. The line waits for Construct either way. **The builder reports every counted line whose path changes, with both trip times.**

## What the player will see

On a huge save, adding a waypoint or a stop on a built piece that only blueprint track leads to no longer freezes the game for the better part of an hour. It takes as long as one on the blueprint track beside it, which on the longest lines is still minutes. The line may take a shorter blueprint way elsewhere too.

**Not asked for:** the same for stops. **Strings, goals:** none change. **Derived state:** none; the new field lives and dies with `EditFrom`.
**Edit time:** `see` runs several times per place. Something on the line's own track adds a lookup; something off it adds a walk to the line. If `edit-work.mjs` shows it, keep the answer in `EditFrom` instead of walking again.

## Production files

- trainworld/sim/src/track/net/cycle.rs#EditFrom#see_stops
- trainworld/sim/src/track/net/paths.rs#edit_from#picks_built#joined_by#joined_any
- trainworld/sim/src/track/wasm/vias_tests.rs#t7727_a_waypoint_takes_a_place_it_can_build
- trainworld/changelog/next.json

## Steps, tests, done

**Step 1, the one counting run.** Copy `artifacts/trainworld/scratch/t8115/wait3.mjs` into your own scratch folder, point `TREE` at your tree, and add a mode `built`: the `bypass` scene with every new piece constructed. Run `bypass` and `built` on the big save for lines 227 and 35, same build, both slots. This step doesn't depend on the change.
- **Within 15% of each other:** blueprint costs nothing there. Add the scene to T-8125's measured cases, and T-8142's wholly blueprint half is T-8125's.
- **`built` much cheaper:** use the counter in `instrument.py` (`Pass::search`), adding for each search its place, floor, limit, settled states, and whether it was pricing, new crossovers or the commit. Report that table and stop on this half; it needs its own plan. The change below can still land.

**Step 2, the change.** Tests, no new test function:
- `t7727_a_waypoint_takes_a_place_it_can_build`: its last scene (`running`, not `whole`) is this very case. Add that `see` no longer gives `built_only` there, and still does in the two `running` and `whole` scenes. Its other checks stay as they are.
- These must pass unchanged: the `t7352_*`, `t7380_*`, `t7339_*` and `t7334_*` tests in `wasm/tram_tests.rs`.
- Run `agent_cargo.py test --full`, then `agent_cargo.py wasm`.

**Done when:**
- `wait3.mjs island`, big save, line 227: each slot at most 1.2 times the same slot in `bypass`, same build. Stop it after 10 minutes; don't run it on master.
- `island`, typical save, lines 33 and 34: no new crossover, and the path is master's or is explained under "One answer can move". Work is no more than T-8115's (9.74, 11.80 and 12.95 G).
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step over what the tool allows.
- Changelog, one item, area performance, for the built-piece case only.

**Stop and tell the track lead** if an expected test result changes, if a typical-save line gains a crossover, or if `island` misses its limit.

**Overlap:** start once T-8115 is on master, and best after T-7805 (same walk in `net/paths.rs`). T-8125 is in `net/aims.rs` and doesn't clash. I found no branch for T-7805 or T-8125.

**Estimate:** about 85 minutes, counting included; my judgement, since this change is smaller than T-7973's (its Opus runs were 84 and 126 minutes). Builder: Gemini Neon, as for other track work. I didn't check whether its allowlist lets it run a scratch `node` script; if not, step 1 and the scene counts need a Claude worker.

VERDICT: simplest for the case it fixes. The wholly blueprint case gets one count and no design until that is in.

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs
- C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8115/wait3.mjs
