# T-6146 design round 2: the t4914 stop (a single's join and pair disagree on 4 tracks)

**For Anita.** A single track branching off a double or 4-track line that carries on past the junction stays joined to
the track it is drawn onto when you set it one way or reverse it. Before, the game quietly moved its connection to
another track while the rail stayed where it was, and that drew one of the short crossover marks you couldn't select or
delete. Now, if trains can't get from that track onto the single in the way you picked, the junction shows the usual
"no train can use this" badge, and a line that needed it is moved or the change is refused naming it, as any one-way
change is. Singles drawn from now on are linked to a track, and their ends are drawn on whichever track they join, so
they still move over when you set them one way, as they do today. No new text.

Read only: master `cd8acc999`, branch `tw/t6146` (`.tw-trees/t6146`). Paths are under `trainworld/sim/src/track/`.

## Which side is wrong

**(b), and both writers are wrong where the piece carries on.** (c) follows: the test's `w1` was right before R13's
single rule and is stale now. (a) is not it.

- **(a) The check reads the join the way every reader does.** A `Join::Left`/`Right` names a side, and every reader
  maps it to the outermost track on that side: `ends.rs` `end_target` (draws the end there at lay time), `ways.rs`
  `join_away` and `join_for_end` (slot 0 or m-1), `net/conns.rs` `branch_track`. A side join cannot name an inner
  track. So "Right on a 4-track piece" is slot 3 everywhere, and `off_track_in` is right to flag a pair on slot 1.
- **(b) Two writers decide which track the single moves to, each by its own rule.** `wasm/oneway.rs` `set_way` writes
  the join through `join_for_end` (outer track on the side that carries the way: slot 3). `way_conns`'s Singles
  bullet moves the pair to the partner, else the nearest track that fits (slot 1). On a double the outer track is the
  partner, so they agreed by accident; on A B A B they split.
- **The deeper fault: neither should move at all beside a piece that carries on.** A way change lays nothing (no
  `Op::Laid`, so no `end_eases`), and a non-linked single's drawn end is its stored ease (E16's follow-the-pair drawing
  is for `Join::Link` only, `drawn.rs` `linked_end_offs`). After `set_edge_oneway(s, 1)` in the test, `s` is drawn on
  `w0`, joined Right (`w3`), paired with `w1`: three tracks. The pair to `w1` is a stored move between ends that don't
  meet, so `leads_at` draws a mark: the exact hidden switch T-6146 removes. On a through **double** the same path moves
  join and pair together to the far track, so I6 can't see it (join and pair agree) while the rail stays on the near
  track: the same mark, unflagged. Her save's 402 ("single 293, join right") fits this history.

## Rules that settle it

- **R13**: "a single beside a continuing 2+ piece meets its drawn track."
- **R12**: "Setting a track's direction never re-lays any track", with precedence 2 (existing rails stay put) over 3
  (the quickest automatic choice). The pair yields to the rail, not the other way round.
- **E16** explains the one exemption: a `Join::Link` end is drawn on the track it is paired with, so moving its pair
  moves its drawn end too and no mark appears (`lanes_tests.rs` `t3137_setting_a_way_moves_the_join` keeps that).

## Invariant

A single end beside a 2+ piece that carries on across the node is paired with exactly the track it is drawn on, and its
side join, if any, names that same track. Only drawing, moving or deleting track changes which track that is; a way
change never does. A linked end meets this for free (drawn where it is paired).

## Simplest model

Store "which track" once: the pair, drawn from the pair (fold side joins into pairs and draw every single's end E16
style). That is T-3137 stage c (plan finding 5), several landings, not this one. For this landing the smallest step
that keeps the invariant everywhere is to give the one owner of "carries on" (`net/conns.rs`, `branch_track`) a
question both writers ask, and have both leave a non-linked single alone there. No new state, no repair pass.

## Change list

1. `net/conns.rs`: new `pub fn beside_through(&self, c: u32) -> bool`. Single end `c` (`edge << 1 | end`) has, across
   its node, a 2+ piece that carries on: `branch_track(p, &at, s, q).is_some()` for some port `q` across, on
   `node_ends(n)`. Doc: R13; the writers ask it so a way change leaves such an end on its drawn track.
2. `wasm/oneway.rs` `set_way`: the join-move condition gains `&& !net.beside_through(edge << 1 | end)`. Linked and
   loose ends are already skipped (`apart`). Doc line: "except beside a piece that carries on (R12, R13)".
3. `wasm/oneway.rs` `way_conns`, Singles loop: `continue` when `!is_link && net.beside_through(edge << 1 | w as u32)`.
   Rewrite the Singles bullet of its doc to say so. The Bundles bullet is unchanged.
4. `wasm/conns_tests.rs` `t4914_oneway_moves_single_pair_at_converted_junction`, part 2 only: expect `vec![w0]`, plus
   that `s`'s join is still `Join::Auto`. Rewrite its comment: "T-6146 (R12, R13): beside a 4-track piece that carries
   on, an unlinked single stays on its drawn track when set one way." Parts 1 and 3 are at piece ends (nothing carries
   on) and keep every assert.
5. Docs: `docs/track-rules.md` R13 Code column adds `beside_through`. `docs/track-and-service.md` line ~340 ("it also
   moves the piece's joins that count to the double track that carries a set way 1 or 2") adds: "except a single not
   linked by hand beside a piece that carries on past the junction, which stays on the track it is drawn onto (T-6146)". One
   clause in the T-6146 DECISIONS entry.

`off_track_in`'s join check stays as it is. After this, the only live writer of `Left`/`Right` (`set_way`) never writes
one beside a piece that carries on, so the check only meets old saves and hand-written fixtures (t6022), which is where
it is wanted.

## Writers and callers (grep, `.tw-trees/t6146`, non-test code)

`Join::Left`/`Right` is written only by:
- `wasm/oneway.rs:519` `set_way` -> `ways.rs:86` `join_for_end` / `ways.rs:633` `join_for`. Callers of `set_way`:
  `oneway.rs:468` `oneway_plan` (the player's One way / Reverse, R12 applies), `draw.rs:543` `finish_single_way` (at
  lay time; the new single is `Link`, so step 2 changes nothing there), `links.rs:1120` (a double cut to one track).
- Loads from file codes (`save.rs:525` `Join::of_code`) and copies that keep a join: `world/join.rs:185` (joining
  pieces), the `Tracks` flip, split and `without` helpers.
- Not writers of Left/Right: `draw.rs:854` `set_end_join` (called with `Auto` or `Link` only: `route.rs:2154`, `:2202`,
  `:2346`), `route.rs:2002`, `:2411` (`Link`), `crossovers.rs`, `flyover.rs` (`Link`), `links.rs:157`, `route.rs:1034`
  (`Auto`). `Join::of_side` has no caller outside tests.

Callers of `way_conns`: `oneway.rs:479` `way_op` (from `oneway_plan`, and `crossings.rs:176`), `draw.rs:548`
`finish_single_way`, `links.rs:221`, `links.rs:1228` (track removal), `platforms.rs:1116`, `rebuild.rs:1259`. All get
step 3 through the one function, so no caller changes.

## Rebuild's older ordering copies: later

`rebuild.rs` `keep_rebuild_conns` still orders by hand: `rep_rep`'s `flip` (~726, slot to slot, reversed when both
pieces meet with the same end) and `rep_other`'s `sign` sort (~744, a copy of `node_ends`' place formula). Fold them
**later**, through the code health review, not in this landing.
- Nothing a player sees depends on it: `keep_on_track` runs on their output (line ~765), so an R13 break can't leave
  rebuild. A disagreement can only drop a pair (fewer moves), never add a hidden switch.
- Folding changes which pairs rebuild keeps, so it needs its own test pass, and this landing is on its tenth run.
- The fold's shape for that task: a rebuilt end's new pairs are its old partners filtered by `Auto`
  (`connector_with(p, &node_ends_with(node, reps), None)`). That replaces the flip, the sign sort and both all-to-all
  fallbacks, and `keep_on_track` is then not needed there.

## Risks to name in the report

- A line that used the hidden link at such a junction is now moved or the way change refused (`OneWayNoWay`). Same
  player-facing rule as the plan's "from the other track it needs a crossover"; no separate ack beyond T-6146's.
- Landing B: I6 can't see a single whose join and pair agree with each other but not with its rail (an old One way
  flip on a through double). `t6146_her_day107_branch_singles` should also assert that `leads_at` at 402, 458 and 460
  lists no lead on the single. If it does, the load drop should keep the drawn track over the join's; stop and
  report rather than patch.

## Stop rule for the worker

- Make steps 1-5, then `agent_cargo.py test conns_tests`, `t3137`, `t6080`, `oneway_tests`, `flip_tests`, `t6022`,
  `t6146`, then one `--full`.
- The only expected change is t4914 part 2's mate (`w1` to `w0`). Any other failure because a single's pair or join no
  longer moves on a way change: stop at the first and report test, expected, got. Don't edit its expectation, don't add
  a branch to `beside_through`.
- If `t3137_setting_a_way_moves_the_join` fails, its single is not `Link` as this design assumes: stop and report.
- No further reruns to chase a failure. One `--full`, then report.

VERDICT: simplest for this landing. One predicate on the existing owner (`branch_track`), asked by the two writers that
move a single on a way change; no new state. The simpler end state (pairs own the track, side joins folded in) is
T-3137 stage c.
