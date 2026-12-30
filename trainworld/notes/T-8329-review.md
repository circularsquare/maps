**Fault**

1. **A picked wrong-way track at a through station joins with no red mark.** The track lead's condition at the top of the plan was "without it the player gets a join that doesn't work and no sign of it".
   - **Case:** a double runs west into a station and one single leaves east, so one of the double's two tracks ends loose at the station. The player picks that loose track and draws a second single east, with a direction that track doesn't carry.
   - **Path:**
     - `branch_end` finds no way on for the loose track (`ahead` is None) and returns the station node with the pick kept (`draw.rs` about 1497).
     - `end_station_shift` does nothing, because it needs exactly one port.
     - `link_pick` (`draw.rs:1263`) links the single to the loose track.
     - `route.rs:1019` records the station node as picked, so `way_conns` (`oneway.rs:304`) skips it.
   - **Result:** no train can use the join. `node_unusable` returns 0 wherever there is a platform (`compile.rs:1835`), and the app skips platforms too (`networkMarks.ts:448`). Before this branch, `way_conns` moved the join to the track that fits.
   - **Fix:** this is the track lead's call. Either mark this join at stations as well (R58 says "Away from stations", so its text would change), or keep the swap at a node with a platform (then R5 has an exception). I read this from the code and did not run it.

**Checked, no fault**

1. **Ghost, laid track and join agree.**
   - Preview and click both run the same layout and then `finish_single_way`.
   - `end_join` aims at the picked track, and `way_conns` now leaves that end alone. This holds for the start, the end and both ends.
   - **Planned track:** the pick is used through `split_orig` and `pick_window`, and a reused planned node resolves to that node. The planned view stores the finished drawing and doesn't redo the join.
   - **Station at a dead end:** `route_picked` is set after `end_station_shift`, so it holds the new node.
   - **Tail merge:** the ends are put back in drawn order before `lay_along`, so `plan.ends[k]` matches `picks[k]`.
   - **No pick:** the swap works as before. The app sends no pick where a double's tracks are drawn as one, except at a node with fanned-out arrows, where the player does choose one.
2. **No wrong or leftover node.** `route_picked` is overwritten by each successful layout, and `finish_single_way` runs only after one. A refused layout never reaches it. Undo and redo replay the stored edit and never read it. Crossovers set none and return early. Flyovers apply only to double track.
3. **Deleting tracks** passes `&[]` (`links.rs:1459`), so nothing is skipped and it behaves as before.
4. **The changed scenes are right to pick the track now.**
   - `legs`: calls with `[2, 1]` on right-hand track and `[0, 0]` pick the same track as before. `[1, 2]` now picks the track the swap used to choose.
   - `teardrop` and `polylines_tests.rs:459`: the same correction at the double.
   - `t6889` (`turns_tests.rs:1115`) now runs its legs the other way round, so they no longer cross. Its assertions are unchanged, and crossed legs are still laid at `turns_tests.rs:1024` and `1214`. The plan doesn't list this change or the `polylines` one, so the builder's report should.
   - The only changed expected result is the approved one, Layout B from `Some(1)` to `Some(0)`, in both copies. The test now proves more: ghost against laid track, the mark, no pick, and drawing to the junction.
   - Not covered by a new assertion: a picked wrong-way track in a tail merge, and one joined mid-piece on planned track. Both read correctly.
5. **Red mark away from stations:** it shows at plain junctions. Planned junctions count too, since `port_count` includes the host's two sides. The test asserts it at a constructed junction. I saw no evidence of the game run the plan asks for.
6. **Rules:**
   - R5 is now true for one-way singles, and its Code cell is right.
   - R6 holds, and better than before, because the join no longer moves off the track the curve was aimed at.
   - R58 is still true as worded, but its station exception is what hides the fault above.
   - R68 is untouched: `carried_ways` doesn't change, and a direction the player sets already overrode it.

**Simplicity:** this is the simplest model that works. The pick decides the track once, and the later step stays out of it. Nothing new is saved.

VERDICT: FIX 1
