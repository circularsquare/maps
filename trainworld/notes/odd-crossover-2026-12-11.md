# Odd crossovers that won't delete (her 12-11, 8800 0a5fb3ce2, Tallinn/Helsinki save)

Read-only look. Her words: "things that look lik crossovers that are not removable ... east of bastioni kaigud ...
heres another instance." Screenshots: `artifacts/trainworld/review/her-8800-2026-12-11/odd-crossover-bastioni.png`,
`odd-crossover-2.png`. Save: `C:\Users\anita\Downloads\trainsworld-helsinki-day-107.save` (12-11 08:59, body level 14).
No diagnostics from today (newest, "(19)", is 12-10 22:23 with day-106, build mxic6djt; nothing about this in it).
Scripts and shots: `artifacts/trainworld/scratch/diag-oddxover/` (full.py reads a TWT7 body with joins, end ids and node
pairs; history.py compares her saves at a point; leads.py lists singles paired with 2+ tracks; look*.js are play.mjs
probes on a headless copy of her save against 8800, autosave off, her file untouched).

## What the pieces are

Three different things look like crossovers in her two shots.

1. **Bastioni, the thin shallow X between the two red badges** (first shot, left half): a real scissors, two crossover
   singles 394 (35 m) and 398 (45 m), both ends `Join::Link`, each `crossover_host_chain` over the split double
   331/332/337/345/333. Present since at least day-50 (12-02). **They delete fine**: on her save the delete tool's hover
   picks 398 ("Remove 0.05 km of built track"), and the click removes it (`bastioni-delete-hover.png`,
   `bastioni-after-remove.png`). The two red badges beside them are T-6081's false "unusable" badges, which T-6141
   (in progress) removes.

2. **Bastioni, the short dark diagonal further east** (first shot, right; node 458, about 130 m east of the station):
   **not a piece.** It is a *lead*: the drawing of a stored move (R9, I5: "every stored move is drawn",
   `ends.rs` `leads_at`, app `networkEdges.ts` `leadStrokes`, `F_TURNBACK` strokes in `net.turnbacks`). Single 342 (the
   passing loop's south track, `Join::Right`, unlinked) is paired at node 458 with **both** tracks of double 60. The
   pair with the far track (slot 0) is drawn as a diagonal from that track across the near one onto the single. The
   delete tool can't pick it: every point on it picks double 60 (`look8`), because there is no piece to pick. The
   pair, not a piece, is what would have to go.

3. **Suur-Ameerika zigzag** (second shot; node 623, about 130 m from the station): **four leads**, same kind. Linked
   singles 529 and 531 are each paired with both tracks of double 780; each far pair draws a diagonal, and the four
   cross into the zigzag (`suurameerika-z185.png` reproduces her shot). Not pieces; not deletable for the same reason.

## When and how the pairs appeared (her saves in Downloads)

- **Node 458.** Day-97 (12-10 13:34) and day-99 (16:54): 342 paired only with slot 1 (near track), as T-5121's drawing
  rule makes it. Day-105 (21:47): slot 0 of 59, 60, 341 had become two-way and set (`w3s`; was `w2`), and node 458's
  pairs went all-to-all (60 x 341 crossed too, and 60 slot 0 with 342). Cause, as T-6111's plan traced for nodes 449,
  450 etc.: a way change (D5's exact-stop flip before T-6119, `platforms.rs` `flex_way_ops_for`, or Reverse) calls
  `oneway.rs` `way_conns`, which pairs the changed track with every end `Auto` connects across (T-4949, 0e77519c9,
  11-30: "pairs it with every track across ... so its lines keep running"). Day-107 (her 0a5fb3ce2 build): T-6111's
  load step (309587ced, 12-11 02:37, `drop_cross_pairs`) dropped the 60 x 341 cross pairs (same-count rule) but left
  60 slot 0 with 342: T-6111 kept "singles and different counts connect every end across" (`auto_rank`, step 1).
- **Node 623.** Day-97: a quad (534) stood there, each single paired once. Day-99: the west side is a new double (781,
  48.5 m) and every end across pairs with both its tracks (8 pairs). Consistent with drawing a double onto that node:
  `route.rs` `pair_route_ends` -> `net/conns.rs` `nearest_pairs`, whose else-branch pairs each drawn track of a 2+
  route with the nearest leaving and arriving end in each port across; a lone single across is both, so it gets both
  tracks. T-5121's exception covers only the reverse (a drawn single onto a 2+ piece). Day-107: T-6111's load step
  fixed 528 x 780 (same count) and left the singles' double pairs. T-6111's plan saw this node ("A linked end paired
  with two tracks is a different fault (a link means one track). Worth a task only if she sees it on line 18").
- **Visible since T-6098** (12-10, leads_off gate deleted from `leads_at`): before it these moves were stored but not
  drawn at 623 (T-6111 plan, "Not T-6098").

## Can master still make them

Yes, both shapes:
- **Way change at a branch** (node 458's): `way_conns` -> `connector(.., false)` -> `auto_rank`, at a 3+ port node
  "singles and different-count pairs connect across as before" (`net/conns.rs` ~193 and ~233). Reversing or making
  two-way a double's track where an unlinked single branches pairs the far track with the single.
- **Drawing a 2+ route onto a node where singles leave** (node 623's): `nearest_pairs` else-branch (`net/conns.rs`
  ~977-993), linked singles included (`across` skips only loose and crossover singles).

These contradict T-5121's rule (drawing a single onto a double joins only the nearest track: "no automatic single-lead
crossover; Edit stops places crossovers") and R13's spirit (a train changes track only on a crossover single).

## Open tasks

None removes it. T-6111 (archived) fixed same-count pieces only, on purpose. T-6141 is the badge. T-5499 is 4-track
pair crossing (same family, not singles). T-6114 is end placement. T-5489 (single-rail primitives, P4 someday) would
remove the concept. track-simplify T-5456 is unrelated.

## The fix (one rule, store once)

Invariant: **a single's end meets exactly one track of a 2+ piece across a node, the one it is drawn on (its join
side, its link, else nearest); any other way between that piece's tracks and the single is a crossover single.** Put
it where T-6111 put the same-count rule: `auto_rank`/`connector` (a single onto a 2+ piece across connects only to its
own track), so `way_conns`, `convert_node`, `loop_link_ops` and the compile follow; `nearest_pairs`' else-branch takes
the same rule when the group across is one single (both drawn tracks no longer pair with it: only the one nearest it);
extend T-6111's load step to drop a single's extra pairs. Cost, as T-6111's: a line that today runs from the far track
onto the single (a hidden flat crossover) loses that move; T-6111's load notice ("a line left with no crossover stops")
and the proposer laying a real crossover (D1) cover it. That changes how lines route, so it is an ack for her, as
T-6111's was. Files: `sim/src/track/net/conns.rs` (`auto_rank`, `connector`, `nearest_pairs`, `drop_cross_pairs`),
`sim/src/track/wasm/oneway.rs` `way_conns` (doc only), tests next to `t6111_*` (`wasm/trackflip_tests.rs`,
`wasm/conns_tests.rs`), `wasm/mend_tests.rs` with her day-107 save (nodes 458, 460, 623 and the passing-loop ends
402, 404, 408, 417, 419 that leads.py also lists), `docs/track-rules.md` R13. Size: about 80-100 minutes of one agent
(T-6111's pair-rule landing was planned at about 100; this reuses its helper and load step).

Loading clears them cleanly with that load step, provided no line uses the dropped move or the T-6111 notice path
handles the one that does. Not checked: which lines step from 60 slot 0 onto 342, or 780's far track onto 529/531
(`look12.js` is written, not run). Next step for whoever takes it: run it, or the mend test's printout.

## Other singles paired with both tracks in day-107 (leads.py)

Nodes 402, 404, 408, 417, 419 (passing-loop ends near East Pae, Vahuri, Laagna tee; already in day-97), 458, 460
(Bastioni's loop, new since day-105), 623 (Suur-Ameerika, new since day-99). Some of the older ones may be drawn as
leads too; same fix.
