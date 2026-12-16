# T-6703 design: a shunt past a blueprint node

Written 12-16 by d6703 (read-only) against master 14e124884 and tree t6703's uncommitted diff. Question: the simplest
model under which `her_r3_reverse_right_past_a_switch` (Spur to East reverses just past the blueprint switch N) works
as at a real split, with no shunt-only rule and I-T9 unchanged. Paths under `trainworld/sim/src/track/`.

## How a shunt works at a real split today
- A path holds `[a, h, back, b]`: `a` arrives at switch X, `h` leaves X (a table move, or a stub turn's wrong-way
  entry), `back = shunt_back(h)` is `h` reversed on the same track and part, and `b` leaves X (a table move, or a
  stub's trailing exit). Every leg ends at X, so `shunt_window` clips `h` and `back` to the E m next to X, and the
  run books both legs at E (the test's "both legs run E", "drawn over E only").
- The moves a shunt takes at its switch are already two sets: the node table (`moves_from`) plus moves no table
  holds, `StubTurns::shunt_in` / `shunt_out` (stubturn.rs:30-37, "read only by shunts_from, shunt_ok, cycle::next,
  steps_on_at, wrong_cost"). So shunts already read more than the routing table.

## Why the failure happens
At N the path must be `[branch, h = window(W..N) west, back = window(W..N) east, b = window(N..E) east]`. `back -> b`
runs N's host track straight on. N's table drops that move (the whole part carries trains that stay on it), so
`shunt_ok` finds no way out but the branch, the router never offers the shunt, and Spur to East detours via West
(8592 m against 2592). Mirror case East to Spur: `a = window(E..N) west`, and `a -> h` is the dropped move.

## Candidates weighed
- **Way back as the whole part from the reversal point** (the 15:25 call). The reversal point is per line
  (`shunt_m` reads the line's stops), so it cannot be a window end: windows are derived per piece from stored nodes,
  and a stop point is a stored anchor cut. The whole part as the way back would need: `shunt_window` and
  `line_windows` to clip from N's chainage inside an entry (not the entry's end), `shunt_back` / `shunt_span` to
  pair entries of different spans, `service/build.rs` to split one entry into two segments, and for East to Spur a
  new router generator for a shunt whose in-leg is a through entry that never arrives at N. It also changes the
  test's "both legs run E" and "drawn over E only". A second shunt model: rejected.
- **Keep the through move in N's table.** The router then has two equal routes for every through train (whole part,
  or two windows meeting at N): breaks I-T9 for running lines. Rejected.
- **N read as the junction it stands for, for the shunt's switch moves only (chosen).** 9b already made
  `junction_moves` (compile.rs:1229) the one owner of N's through move ("its two virtual ends still meet"), for
  drawing, badges, crossings and `continues_across`. The shunt is the one routing reader whose train leaves the
  whole part (it reverses inside a window ending at N), so it reads the junction, as those readers do. The through
  move joins the existing shunt_in / shunt_out sets; no new reader, no new set.

## Invariant
A shunt's moves at its switch are the switch's junction moves (the routing table, plus N's through move that the
whole part carries for every other train) and the stub turns' wrong-way legs, so a shunt at a blueprint node is the
shunt the real split would give: same legs, same E, same exits.

Why I-T9 holds as written: N's host sides are one track, so a shunt at N whose way out differs from its way in
(by track and direction, see `shunt_ok` below) always has the branch as `a` or `b`. Every window it names at N is
where the path turns onto or off the branch there. The reversal is E past N, so N is still never a turn point.

## Changes (one owner each)
- compile.rs `junction_moves`: lift its `through` closure into `bp_through(n)`; `junction_moves` chains it as now.
  New `bp_through_from(p)`: for `p` arriving at a blueprint node (`arrive_at`, `end_index` already resolve the
  virtual port), `windows_ahead(end_entry(n, other end, true))` for each `bp_through(n)` pair from `p`'s end.
- shunt.rs (owner of the shunt): `shunt_in(p)` = `stub_shunt_in(p)` chained with `bp_through_from(p)`;
  `shunt_out(p)` and `shunt_out_ok(p, q)` likewise over `stub_shunt_out`.
- Readers switched (every reader of what a shunt may take at its switch, from grep):
  - compile.rs:1189 `shunts_from`: `stub_shunt_in` -> `shunt_in` (entry steps validate through `shunt_span`, :336).
  - compile.rs:1204 `shunt_ok`: `stub_shunt_out` -> `shunt_out`; and the "way out other than `p`" test compares
    `(entry_track, path_dir)` instead of the whole entry. At a real node these are the same test (same track, way
    and start node is the same piece end); at N it stops a window span difference passing a host-only reversal.
  - shunt.rs:379 `steps_on_at` trailing exit: `stub_shunt_out_ok` -> `shunt_out_ok`.
  - net/cycle.rs:738 `next` (`from_shunt` ways out): `stub_shunt_out` -> `shunt_out`.
- Left on the stub-only sets, with why: stubturn.rs:378, :383 `stubs_use_single` (single-track stub legs only);
  stubturn.rs:438 `wrong_cost` (a through move has no `stub_w`); compile.rs:1309 `end_moves` (the host's two virtual
  ends share a track, already counted by `ends[y].track == ends[k].track`); net/cycle.rs:744 (stub steps' flag).
- `shunt_ok` also refuses an in-leg `h` whose far end is a blueprint node (`path_span(h)[1 - dir] != 0`): it passes
  that node straight, so by I-T9 it names the window to the part end. Without it, `windows_ahead`'s shorter
  candidates make a second representation of the same shunt, and `shunt_next` from a window ending mid-piece
  continues from the piece's end node (a broken chain). Not hit by her_r3 (one node per host); one line.
- Keep the tree's `shunt_back` fix (`with_field`, keeping the span): master's `with_part` strips it, a 9a2 gap.
- Doc comments: stubturn.rs:33-37 reader lists, cycle.rs:718.

## Deletes
None. No shunt-only host-to-host branch is added anywhere; the tree has none to remove.

## Fits in T-6703
Yes. About 25 minutes of code (one helper lifted, three thin accessors, four call sites, two conditions in
`shunt_ok`), then the reruns the worker already owes (the four isolated tests, full suite, WASM, held saves). Held
saves hold no blueprint node, so `bp_through_from` is empty for them and their routes cannot move. Add one line to
her_r3 or `t6710_planned_branch_matches_split` for East to Spur (the `shunt_in` side); her_r3's expectations stand.

## Order against T-6705
T-6703 first. T-6705 landing 2 touches shunt.rs `shunt_back` (drops the track-end refusal, the line above the
tree's `with_field` change: a textual conflict only), `shunt_track`, `far_turn_run`, `shunt_short`; its compile.rs
`shunt_ok` item drops a round-2 condition master never had. It does not touch `steps_on_at`, `shunts_from` or
cycle.rs `next` (its cycle.rs work is `search`, `Pass`, pricing). Its gate tests a shunt at its switch through
`shunt_span`'s switch entry, whose end node is N, so the 450 m zone works on blueprint shunts unchanged. Its her_r3
edit (Spur moved to 300 m, a refused case at 800 m) then tests the zone on a shunt that works, not on a detour.

## Track rules
Rows added 0, changed 0, removed 0. R27 ("a train length plus 40 m past a branch") covers a blueprint branch;
R9 ("trains take only the moves stored there"): the through move is the host's own stored track. Code columns only:
R27 adds shunt.rs `shunt_in`, `shunt_out`, `shunt_out_ok` and compile.rs `bp_through_from`.

## If T-6703 landed with the test failing
Who meets it: a planned line that uses the blueprint branch and must reverse just past its switch to go the other
way along the built line, either direction (from the branch toward the far side, or from the far side onto the
branch). Its route runs out to the next place it can turn and back (here 6 km more), so its length, time, trains
and price in the line panel are too high, or the line shows broken where nothing nearby turns. It corrects itself
at Construct (the real split), when its route jumps. Not met: lines that use the branch without reversing
(Spur to West), running lines passing the blueprint branch, shunts at real switches. One rare reroute-only case: a
running line that would turn back past the blueprint switch (not using the branch) can't until Construct; on
master, where drawing split the host, it could.

VERDICT: simplest
