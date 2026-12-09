# T-5970 + T-5971 design round: which click names the leg on an exact line (2026-12-09)

Read: trainworld/CLAUDE.md, docs/track-rules.md (master), notes/track-single-unit.md, notes/T-5685-plan.md,
notes/T-5685-design-2.md, notes/T-5498.md, the T-5970 spin diagnosis and the T-5971 close check (artifacts/trainworld/review/),
trees t5970, t5971b, t5978. Line numbers are master 0c75a4a46.

## 1. Simplest model: store once

- **Store once.** On an exact line the stored runs are the only record of which leg a stop is on (R20). An act that
  names a leg writes the stop at that position, Pinned (R22), and nothing re-derives it. An act that names no leg (a
  plain station click) gets R46: the cheapest routed cycle, ties by click order, stop spread, then earlier slot in run 0.
  The hover is a dry run of that click (R36, `click_path`), so what it draws is what lands.
- **Derive and repair (rejected).** Keep a "leg the player is building on" cursor (last clicked stop) and place or move
  stops to match. That is new derived state with refresh points (every stop edit, reorder, undo, load, paste), a second
  answer beside the router, and a routing change that needs an ack. At least 2 landings.
- **Cost of store once:** T-5970 closes from its tree (about 20 min of cleanup). One new task for platform circles on
  turned exact lines (about 60 min), and one optional small task for the hover tag (about 45 min). No new state.
- **Standard sims.** NIMBY Rails and TF2 have no cost-placed insert: a stop goes where the player puts it in the list.
  Our explicit-insert act is **Add a stop after {name}**. A plain click stays on R46 because exact lines already rely on
  it to fit an infill station between two stops in one click; changing that is a routing change with no ask behind it.

## 2. Which act names the leg

- **Add a stop after {name}** names run and position (`add_exact_stop_after`, platforms.rs:296). It works on turned
  (balloon) exact lines today. It needs its own row, because R46 says cost decides and the precedence list doesn't name it.
- **A platform circle** names platform and heading, which is the leg wherever the two legs pass the station in
  opposite headings (any stem station). R24 + R22 + R46 already cover it: only slots arriving that way route, and the
  cheapest of those wins. No row needed. But `plan_click` refuses every exact line whose run 0 is closed
  (`exact_closed(&d.runs[0])`, platforms.rs:794), so on a turned exact line circles do nothing: new task below.
- **A spur off the stem** is entered the same way from either leg, so no circle can name the leg there. Add a stop
  after is the only leg-naming act for it. That is a fact of the track, not a gap.
- **A plain station click** names a station only: R46 decides (cost, then the ties above). The hover draws the click's
  path, which shows the leg only where the two legs run on different track. On a spur both legs draw the same edges,
  so the hover can't show it; the optional task adds a tag naming the stop it goes after.

Row to paste under R46 (next free id: E23; E8 is retired, R47+ is promised to T-5978):

| E23 | On an exact line, Add a stop after a row puts the picked station and platform right after that row, whatever the cycle costs. | exception to R46 | `wasm/platforms.rs` `add_exact_stop_after` | `wasm/exact_tests.rs` `t5263_stage3_visits_platforms_remove_and_add_after` |

Her 12-09 words ("in exact mode we need to respect whatever the player clicks") are met: the station and platform
clicked are kept (R22), and the acts that name a leg are obeyed whatever the cost. A plain click never said a leg.

## 3. Exact-line platform clicks use the shortlist: yes

Master E22 (`git show master:trainworld/docs/track-rules.md`): "A stop click prices only where the line passes the
station, or the four slots nearest in a straight line." It stays word for word.

- A platform click is a stop click; T-5971's Goal says "the same shortlist". The plan shortlisted only step 3 (simple
  lines), which is the gap the worker filled by rewriting the rule instead of asking.
- Her 12-08 edit-time rule: step 4 today prices every slot of both runs, about 2 x (stops + 1) whole-line routes per
  platform-button row on a long exact line, on every hover. That is the banned per-slot loop.
- The picked platform is still honoured (tier 1). Only which slot among those arriving that way is automatic (tier 3),
  as for a stop click; K = 4 can miss the best slot where track wanders far from the straight line, same edge as E22.
- **Shortlist per run**, not over both runs together: one run's inserts are the only ones that arrive the picked way,
  and a pooled top 4 could hold 2 of them or none. So at most 4 per run plus the terminus candidates.

## 4. What each task becomes

**T-5970** (close from tree t5970; it no longer touches lines.rs, so T-5892 is free to launch)
- Title: Tied branch stops on a turned exact line go on the way out
- Context: L2 of notes/T-5685-plan.md, narrowed by notes/T-5970-design.md: a plain click names no leg, so cost decides
  (R46). On a tie, `slot_orders` now tries earlier run-0 slots first, so a tied branch stop lands on the way out. Add a
  stop after picks a leg (E23); platform circles on turned exact lines are their own task. About 20 min, Neon, same tree.
- Goal: A branch stop that costs the same on either leg of a turned exact line lands on the way out, and its hover draws the click's own path
- Keep: `slot_orders` reorder (route_search.rs), R46 wording, ui-building.md text, changelog item, test
  `t5970_branch_stop_on_turned_exact_line_lands_on_way_out`. Add the E23 row.
- Drop: the lines.rs change (back to master), `exact_balloon_slots`, test `..._beats_cheaper_way_back` (it pins "way
  out wins whatever the cost", a rule nobody chose). Run the full suite: the new try order changes every tie.
- T-5537's Goal clause "a branch stop on an exact line lands on its leg" becomes "a branch stop on an exact line lands where its hover shows".

**New task, P2** {after:T-5971}: Platform circles on a turned exact line add their stop
- Context: From notes/T-5970-design.md (T-5498 P5's leftover): `plan_click` refuses every exact line whose run 0 is
  closed (platforms.rs:794), so on a balloon or ring exact line a platform circle click finds no route and only Add a
  stop after places a stop. A picked platform is a player act. Price run 0's interior slots (plus stem growth on a
  balloon), shortlisted per E22, through `choose_runs`; R24 keeps only legs arriving the circle's way. About 60 min, Neon.
- Goal: On a turned or ring exact line, a platform circle click adds the stop on that platform, on the cheapest leg arriving that way, and the hover matches the click

**New task, P2 (optional, my pick is to file it)**: Exact-line stop hover says which stop it follows
- Context: From notes/T-5970-design.md: on a spur off a turned line's stem both legs draw the same path, so the hover
  can't show which leg a plain click picks (T-5498 P5). `click_path` also returns the stop before the new one; the tag
  shows "After {name}" on exact lines. Sim + app, about 45 min, Sonnet. New string: "After {name}".
- Goal: Hovering a station on an exact line names the stop the click puts it after

**T-5971 resume note** (tree t5971b)
1. Put E22 back to master's text exactly. A worker never rewrites a rule row to pass.
2. Shortlist step 4 per run: map each single-run insert to its run's node order, call `shortlist(.., 4)` on run 0's
   and run 1's separately, keep the Runs whose order survives. Keep this in platforms.rs (T-5970 holds route_search.rs
   `slot_orders`). Fix track-and-service.md:1620 "every single-run slot in exact mode" to "the four straight-line-nearest
   single-run slots of each run in exact mode".
3. Terminus candidates back to design-2:90: candidates 2 and 3 (old end kept one way) are priced only when no keep-both
   candidate prices at all. Exact mode never drops a player's stop by itself (DECISIONS 12-02), and that outranks "no new
   crossovers" (tier 1 over tier 3). Code: `choose_runs(keep_both)` first to learn if any prices (shared memo), then one
   `choose_runs` over keep_both ++ inserts, or one_way ++ inserts. The hand-written winner loop goes, and with it the tie
   bug (`w.2.min(cand.2)` keeps the loser's cost).
4. Keep step 3's pin of the priced order (`routed.stops`): it is the Goal's "commits what it was priced as". Say so in
   notes/T-5971.md.
5. Full suite, then a fresh Code-written review of everything changed since the first review.

## 5. What the player will see

On an exact line, a station you click goes where the round trip is quickest, as now; when two legs cost the same (a
branch off a line that turns back), it goes on the way out. To put it on a particular leg, use Add a stop after on
that row, which places it there whatever it costs. Platform circles on an exact line that turns back in a loop start
working: the stop goes on that platform, on the quickest leg that arrives that way. Clicking a platform past an exact
line's end keeps the old end served both ways, unless that can't run at all. Platform buttons on long exact lines
compare 4 slots per direction instead of every slot, so their hover is faster; rarely, where track runs far from a
straight line, a platform stop lands in a slower slot. With the optional task, hovering a station names the stop it would follow.

**Big design?** No. No control, panel or tool is added (circles and Add a stop after exist; the tag is text on an
existing hover). The rule a player reasons about ("a clicked station goes where the round trip is quickest") is
T-5685's, unchanged; E23 writes down what Add a stop after already does. Tell her after landing; no ack.

## 6. Production files and overlap

- **T-5970:** wasm/route_search.rs (`slot_orders` only), wasm/stop_edit_tests.rs; docs/track-rules.md (R46, E23),
  docs/ui-building.md, changelog/next.json. Not lines.rs once reverted.
  - **Amended 12-09 after the Code-written review** (artifacts/trainworld/review/t5970-code-written-opus-run3-2026-12-09.md):
    the new tie order is one slot-order helper shared by `slot_orders`, `best_slot_among`'s open-line loops
    (route_search.rs) and the copy in crossovers.rs `relaxed_insert_stops`, so every caller tries slots in the same
    order (one copy per rule). Without it the open-line fast path kept the old order.
- **T-5971:** wasm/platforms.rs (`route_on_track_in`, `plan_click` steps 3-4, `pick_best_runs`), wasm/exact_tests.rs,
  docs/track-and-service.md. No route_search.rs, no track-rules.md diff.
- **Circles task:** wasm/platforms.rs (`plan_click`), wasm/exact_tests.rs. After T-5971. **Hover tag:** wasm/lines.rs
  (`click_path`), app/src/map/lineToolAhead.ts and the stop hover tag, i18n en.json; after T-5970 and T-5892 (lines.rs).
- **T-5978 (tree t5978):** platforms.rs +7 in `settle_edit` (~489), route_search.rs +1 in `turn_data` (~299),
  stop_edit_tests.rs `branch_stops_go_in_route_order` (~61). No hunk overlaps T-5970 (`slot_orders` ~806) or T-5971
  (~432-446, ~942-1140), so text merges cleanly. One semantic touch: T-5978's change to `branch_stops_go_in_route_order`
  and T-5970's new tie order both decide y_fixture branch stops, so whichever lands second reruns stop_edit_tests.
  E23 is taken here; T-5978 keeps R47+.
