**Verdict:** E20's refusal is right. The t5674 two-way step was expecting the same reversal T-5529 removes, so the fix goes in that test and one doc sentence, with no production change beyond the worker's. I couldn't save the note: Write is disabled in this session, as well as being a read-only round. Please save the text between the lines as `trainworld/notes/T-5529-design2.md`. I only read code in tree t5529 and ran nothing, so the failure details come from the worker's own notes.

---

# T-5529 design round 2: t5674's two-way step against E20

Paths are under `trainworld/sim/src/track/`.

## 1. E20's refusal is right. t5674's two-way expectation encodes T-5529's own bug
- Both tests make the same player act, `set_edge_oneway(piece, 3)` on the north leg at (2500, 30) (`runs_tests.rs:663`, `wasm/tracksel_tests.rs:81`). They also use the same track: `kerbside_complex` is `kerbside` plus a link between N and S.
- The north leg joins only one track of the double at j0/j1. That track runs the leg's old way, so after the toggle the other way's trains reach N only by reversing. Master's `(2, 0)` came from exactly that: notes/T-5674.md rerun 12 says the two-way path "reaches N on run 0 by reversing", and the test's own comment at `:670` says "via a turnback at N". That is the "two silly reversals" the T-5529 plan calls the bug.
- **Rows for the refusal:**
  - Precedence 2: the line's stored cycle still runs, so it stays put.
  - Precedence 3 and R21: the cheapest full cycle, with turnarounds counted.
  - R44: a stand-in is kept "while that still serves", and S still serves the other way.
  - E10 and `route_on_track` (`wasm/platforms.rs:442`) already apply the same "no more partway reversals than now" bound.
  - R33 only asks that a touched line be routed again. It doesn't require new stops.
- **Rows behind the old expectation:** R19 plus R17 (N's platform now serves both ways). R19 is an editor shortcut that E11 already makes exceptions to. No row asks for a partway reversal to reach a platform.

## 2. Nothing new tells the two apart: the track does, and E20 already measures that
- A "leg flip" and a "toggle" are the same call, so there is no player-act difference to key on.
- "Both runs back at N" is right only where the other run reaches N on its way (the leg joins both tracks, or a crossover leads onto it). There the candidate adds no reversal and E20 accepts it, so T-5674's "brings the other way's trains back to their own station" still holds.
- **No production change** beyond the worker's. The changes all go in `runs_tests.rs` `t5674_resplit_invariant_across_leg_flips`:
  - `check_all`'s stale test (`:626-627`): replace raw `resplit` with the accept rule. That is `resplit_routed(net, &line_data, Some([path, back]), &cx, ...)` using `load.rs:146-150`'s `CycleInput::on_track` closure, and it expects None. This is the plan's section 9 stop-rule remedy; that rule fired on line 0 (`[p, n, q]`), not `[p, n, s, q]`, for the same cause.
  - `:665`: `(2, 0)` becomes `(1, 1)`, plus a check that `line_runs(l_pnq)` is unchanged by the flip, for both hands. The message cites E20.
  - `:669-678`: the stored runs now hold through the flip back for both hands. Drop the `if right_hand` branch and run its `before_back` check and the `else` body for both.
  - The doc comment at `:607-609` changes to say two-way keeps S for the other way where reaching N needs a reversal.
- **Docs:** `docs/track-and-service.md:1551` says "A run stops at its own station wherever that station serves its way". That contradicts the worker's `:1553` edit. Add "where that adds no partway reversal".
- If left-hand gives a different count from right-hand (it should mirror), stop and report.

## 3. Simpler model: not needed now (on the edge)
- E20 is a gate on a derived split. Storing the split once would be simpler, but it drops the return to N in the reachable case (doc `:1551` and T-5674's visible promise). That is a rule change and needs her ack.
- A writer that checks reach needs the router inside `autofill`. T-5876 moves `autofill` onto the one router. Fold E20 into the writer there, which also closes the new-line gap.

## 4. What each removal keeps
- `tracksel_tests.rs:74-75` weak assert. Keeps: the switch call (now `== 0`), the leg-ways asserts (`:72`, `:82`) and the strict per-line asserts.
- `tracksel_tests.rs:76-80` refusal branch. Keeps: `Issue::OneWayNoWay` and every place it is matched (`wasm.rs:578`, `copy.rs:96`, `rebuild.rs:990`, `app/src/game/issues.ts:163`). Removing those belongs to the code health review.
- `resplit_routed`'s `path` becomes `base`. Keeps: `resplit`'s own `path` and its callers (`runs.rs:721`, `:738`, `world/impact.rs:229`, `runs_tests.rs:773`, `wasm/stand_in_tests.rs:113`). The second exit (`runs.rs:738`) is unchanged, and `base[0]` is the same hint as before.
- t5674's raw `resplit` at `:626`. Keeps: the broken assert (`:625`), the T-5675 reader checks (`:629-650`), and the raw-`resplit` asserts in the reload test (`:773`) and in `stand_in_tests.rs:113`.
- t5674's right-hand-only branch. Keeps: both of its checks, now for both hands.
- `(2, 0)` at `:665`. Keeps: `has_stand_in`, the initial `(1, 1)` and the separated `(1, 0)`.

VERDICT: PASS. E20 stands. t5674's two-way step expected the reversal T-5529 removes, so the fix is in that test plus one doc sentence.

next: resume worker with "in t5674, switch check_all's stale test to the accept rule (resplit_routed with load.rs's on_track closure, expecting None); at the two-way step expect (1, 1) with the stored runs unchanged for both hands, and drop the right-hand-only branch; add 'where that adds no partway reversal' to track-and-service.md:1551; then rerun t5674, t3662 and --full."
