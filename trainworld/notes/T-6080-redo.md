# T-6080 redo: store every 2+ track's way once, copy it when laid (12-10, after review 2's FAIL)
Third repair of one rule (vote, load pin, vote snapshot): by her 12-07 rule, section 5 goes to her before landing B.

**Calls made mid-build of landing B (orchestrator 2):** the lay-time copy is all-or-nothing per piece end (Opus
review finding 1). A lone one-way single continued as a new double lays A A, as sections 2, 4 and 5 say (her "consistent
and not have exceptions"): both new tracks take the single as their source. T-3344/T-5172's one-track link stays only
for a split pair merging, where each single meets its own matching track. (03:28's call of W E for this case was wrong
and reversed at 03:50.) The T-6081 tests that relied on votes are rewritten: a quad drawn from a directed end copies
that end's ways; tests for junction pairing and the unusable badge set their ways with set_route_ways.

## 1. Premise and what broke it
- **Premise:** a new track reads its way from what its neighbours run now, and a 3+ track's way is still worked out
  from connections (votes) after laying. `bundle_widen` picked the outer quad tracks' joins from the new quad's default
  way, before its way was known.
- **Observation:** the new track is one of the voters, so reading votes reads its own echo (hence the tree's snapshot
  and swap around `end_ops`). And with joins taken from the default way, copying the partner hands the default back: a
  quad off a reversed double [E W] lays W E W E with two flat crossings.
- **Her 12-10 ask:** continuing copies, A A B B continues as A A and B B, "consistent and not have exceptions".

## 2. Simplest model
- **Invariant:** every 2+ track's way is stored once, in `TrackRec::way` (0 = the count's default), written when laid
  (picked arrow: `set`; else the copy; else default) and after that only by a player act or the one-time load step.
  Joins are picked by place alone; ways follow joins, never the reverse.
- **The copy, same at every width:** an unset new track whose end (drawn-from end first, else drawn-to) meets exactly
  one existing track, which went on nowhere else before this stroke (a bare end or a widening; never a split, fork or
  junction), takes that track's stored way, turned to the new piece's a-to-b sense. A single gives its way only if it
  stores one (one-way, `way != 0`).
- **One owner each:** new pieces: `push_pieces` (`LaidEnds::runs`). Joins: `bundle_ends`/`pair_route_ends`, with
  `bundle_widen` pairing each outer drawn track to the nearest track across (same-way filter and `Their::arrive/leave`
  go), so no join reads the new track's way. The copy: `Network::carried_ways`, reading stored ways only (`r.way`, else
  `default_way`; never `slot_ways`, `voted_ways` or a single's derived way), written by `end_ops` in its existing second
  batch, trials included. A new piece's partners: none stored at laying; `repair` pairs by the bracket rule (the same as
  `Tracks::new`'s defaults, and W E W E gets 0-1, 2-3 without a clearing step); `store_old_votes` writes the same way.
- **Goes:** `old_bw` and both swaps, `carried_ways`' `voted_ways` branch, `carried_partner`'s `edge_tracks >= 2` gate
  (the last count rule; it moves design3's row "double off a one-way single's end" from automatic to A A, as "no
  exceptions" asks), and everything T-6108-plan.md L2 deletes (Pass 2, Pass 3, `voted_ways`, `auto_way_of`, ...).

## 3. Landing order (Neon builds both)
- **A, T-6080 "pick each track's direction before placing", about 60 min from tree t6080; stands alone** (master's
  automatic double runs as laid; 3+ still votes, as now). Keep: arrows UI (`TrackArrows`, `WayPicker`, TrackPicture's
  shift-right-click), `set_route_ways`, `laid_tracks`, `route_slot_ways`, the `free_station` fix, the exact-flip fix
  (`place_flexible` refuses a corridor holding a set track), the two-pair quad split, `set_way_tracks`, their tests.
  Take out the copy (`carried_partner`, `carried_ways`, `end_ops`' copy, `old_bw`; saved as notes/T-6080-copy.patch).
  Add: a single's picked way goes through `oneway.rs` `set_way`'s join rule (review 1 finding 4); the bar price reads
  `previewSlotWays` (review 2 D); rename the t4980 test; fix notes/T-6080.md:15. Tree's market-rows/registry.json: not T-6080's?
- **B, T-6108 + the copy, one landing, about 95 min** (L2's 85 plus 10 to re-add the copy from the patch). Splitting
  it needs a vote-echo guard or a window where old saves load turned: the bridge review 2 rejected.

## 4. Tests B must show (literal ways, both running sides; never `carried_ways` compared with itself)
- **Shape 2:** a quad off a reversed double's bare end (t4993's shape, reversed by `set_tracks_way`) lays E E W W, q0
  and q1 joined to d0, q2 and q3 to d1, no joins crossing, nothing set; a triple likewise; an A A double gives A A A A;
  a default double keeps t4993's and t5140's joins. The tree's 2a/2b back to E E W W.
- **t5186 part 2:** quad from two doubles side by side lays W E W E, partners 0-1, 2-3; part 3 still W W E E.
- A A double continued from its b end, a end, and drawn onto at its bare end: A A, unset; shift-right-click: one each
  way. A A B B split by picks, each continued: A A, B B. Branch mid-piece or at a fork: one each way. One-way single
  continued as double: A A. Plus T-6108's two tests and rewrites; preview equals laid; undo restores. Else stop and ask.

## 5. What she will see
- **A:** one arrow per track under Advanced; pale is automatic, a changed one lays that way and keeps it. Stations
  ignore them; no exact-stop flip circle on a stretch holding a track she set; the bar price follows them.
- **B:** track carrying on from old track starts with its directions at any width (A A double on: A A; quad off a
  reversed double: copied pair by pair, no crossing; quad from two doubles side by side: each kept; A A B B split and
  continued: A A, B B; one-way single on as double: A A). A branch or junction lays the usual pattern. After laying,
  only she changes a double's or wider track's direction. Saves load as before.

VERDICT: simplest
