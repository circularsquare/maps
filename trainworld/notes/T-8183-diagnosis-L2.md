Reading leaves two possibilities. Nothing was run and no log names the variant. All paths are under `sim/src/track/`.

**Variant:** not proven. `(false,false)` runs first and all three share the mechanism, so it is the likeliest.

**The premise is right.** `beside`'s tracks are at 6 and 10 m, main's at ±2. Platforms in the 4 m gap need 10 m, so tracks are pushed.
- `(false,false)`, `(true,false)`: Isle joins unbuilt Mid's station. `beside` is pushed +3 m before the move and 0 after.
- `(false,true)`: Mid is built, so Isle is its own station. `beside`'s tracks go from +6/0 to +3/-3.
- The third track is 28 m away and changes nothing.

The line's rows should therefore move about 3 m, and `rows[0] > 0` only asks that the line is present. Keep it: it guards the line half of L2b.

**On paper no step drops the line.** `solve_held` compares old and new pushes both ways (`net/spread/held.rs:432-440`), so `beside` should be in `moved.pieces`. `lines_over` (`net/paths.rs:563`) then finds any line with a path on it. Left and Right are unbuilt, so the `line_constructed` filter keeps it.

**A, the likelier by elimination: the line has no usable route.** I did not find why it would lose one. The test can't notice:
- Line 342 uses `.all()`, which passes on an empty path.
- `toggle_stop` returns 0 even when it commits the line unrouted (`wasm/lines.rs:407`).
- Line 344 passes with no rows: three numbers, an edge count of 0 and a row count of 0 make length 5.

**B: `beside` is missing from `moved.pieces`,** against my hand sums. Line 347 doesn't rule this out: Mid's box also changes when it loses its neighbour. A player would see the waiting line about 3 m off its future place until Construct.

**Print before line 348:**
- `joined`, `built`, `hover`
- `line_path(line).len()` and `line_broken[line]`, today
- from `a.in_move_layout(|n, m| ...)`: `n.line_broken[line]`, `m.pieces.contains(&beside)`, `n.lines_over(&m.pieces)`

**Reading it, with the smallest mend:**
- Path empty or broken today: A. Print the path at 342 too. If empty there, the setup is wrong: mend the scene (`move_plan_tests.rs:311-340`). If lost at the toggle, clicking Mid unroutes the line for a player too: a code fault in `add_stop_in` (`wasm/lines.rs:972`), so don't hide it by changing the scene.
- Fine today, broken only in the planned view: code. The sketch at `wasm/move_plan.rs:35` or `:58` breaks it, and the line vanishes from the drawn plan.
- Path fine, `beside` absent: B, code. Mend where the old pushes are compared (`held.rs:138`, `:432-440`), not by adding neighbours in `in_move_layout`.

**Do either way, in `move_plan_tests.rs`:** at 342 also assert the path isn't empty. At 344 replace the length check with `hover[4 + hover[3] as usize] > 0.0`, and do the same at 254. No expected result is loosened.

CAUSE: OPEN
