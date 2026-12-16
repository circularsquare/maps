# T-6553 plan: add a waypoint or station right after a waypoint

**Call made mid-build, 12-16 17:07 (orchestrator, to t6553):** Orchestrator: don't git add. With both conflicts resolved in the working files, run node trainworld/checks/agent-tree.mjs continue t6553 (it stages resolved files and continues the rebase; CLAUDE.md 'Git worktrees'). Use the approved wording 'Add a station after this waypoint' (not 'Add a stop'). Then update track-rules R53 and R77/D4 as your brief says (quote old -> new), run the Rust tests (agent_cargo.py test), typecheck, one game run, the source gates, and report. A failing test: CLAUDE.md 'A failing test' (ask before changing an expected result, loosening or skipping a check, or changing a rule; fix everything else).

**Call made mid-build, 12-16 17:23 (orchestrator, to t6553):** Orchestrator: one game run is still owed (App logic row). 'a.take_stamped_rows is not a function' after your WASM rebuild means the page loaded old bindings: stop and restart your own Vite on port 5201 after agent_cargo.py wasm (CLAUDE.md 'Your own Vite ... restarted after app edits'), load with a cache-busting fresh page, then do one game run on NYC (node trainworld/checks/play.mjs) that opens a rail line's stop list with a waypoint, adds a station after the waypoint in the plain list and a waypoint after a waypoint in the exact list. Save two screenshots (the waypoint row showing both add buttons, and the list after the add) to artifacts/trainworld/review/t6553-*.png and judge the gaps above and below the buttons yourself. Then report with Fate as before. If the page still fails to start, report the exact console error and the command you ran; don't work around it.

**Call made mid-build, 12-16 17:28 (orchestrator, to t6553):** Orchestrator: the Opus visual review failed (artifacts/trainworld/review/T-6553-visual-review.md). Fix: (1) two waypoint rows in a row sit about 19 px apart against 21-22 px for station rows; make a waypoint row the same height as a station row (one shared row style, not a per-case margin). (2) In t6553-buttons.png (plain list) the first station row shows only the x, while the waypoint rows show both add buttons. Find out from the code and master what a plain list's station row shows (always, or only on hover or when selected) and make waypoint rows follow exactly the same rule; say which it is in your report. (3) The x is red on station rows and grey on waypoint rows in one shot and all grey in the other: say why, and match station rows. Leave the 28 px row-height rule and the label indent alone (older, not this task). Then retake both screenshots to the same paths with one NYC game run, judge them, and report.

**Call made mid-build, 12-16 17:28 (orchestrator, to t6553):** Orchestrator, correction to my earlier note: use 'Add a stop after this waypoint', not 'station'. Neon's text review (artifacts/trainworld/review/T-6553-text-review.md): station rows already say 'Add a stop after {name}', and the game uses one word per thing. 'Add a waypoint after this waypoint' and the reused hints stay as they are.

**Call made mid-build, 12-16 17:30 (orchestrator, answering t6553's question 1):** Orchestrator: take your recommendation. Keep both add buttons on plain waypoint rows while editing (her ask and the settled plan), leave plain station rows' controls as on master, and share the row height and the remove button's styling with station rows. Say in your report that plain station rows have no add buttons on master, so the plain list differs there on purpose. Question: "Master plain station rows never have either add button, including on hover or selection. Only remove and sometimes Open loop appear while editing. Exact station rows always have both during editing. Removing both from plain waypoints contradicts the settled plan and required plain station addition. I recommend retaining both on plain waypoint rows while editing, leaving plain station controls unchanged and sharing height and removal styling. Alternatives are adding buttons to plain stations too (requires new placement rules) or dropping plain waypoint adds. Which do you want?"

**Build it with the fixes in notes/T-6553-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins: a 0-based insert slot, and one commit_order path for both lists. A crossed-out limit: the route searches may change.**

Written 2026-12-14 from Astra's code reading (it stopped at the brief's route-finding limit; the limit is lifted here). Astra, about 90 minutes, one landing.

Anita, 12-14: "also we should be able to add a waypoint after a waypoint. or a station after a waypoint. we should just add those buttons."

## What the player will see
1. While stops are edited, a waypoint's row has the same two add buttons as a station's row, in both stop lists (plain and exact).
2. Click one, then click a track or a station on the map. The new waypoint or station goes in the list right after that waypoint, before the next waypoint or stop.
3. Waypoints after it stay after it. The route changes only to pass the new item. If no route passes everything in that order, the usual refusal shows.
4. Adding a waypoint without a row button works as today: the game picks the place.

## Settled
- One optional position ("after waypoint k of this hop") travels with the edit and is the one rule both searches and the station edit read. Without it, today's search over every position is unchanged.
- One shared waypoint row component for both lists.
- Labels: "Add a waypoint after this waypoint", "Add a station after this waypoint".


In either rail list, adding after a waypoint must put the new item immediately
before the next waypoint or stop in displayed order. For A, W1, W2, B, adding
S after W1 must leave W1 on A–S and W2 on S–B. A cheaper order cannot substitute.

## Scope boundary

The smallest model is a position in the ordered waypoints of a hop, supplied
with the edit. The current edit can identify a hop but cannot constrain its
internal order. Stopped before adding controls under the route-finding limit.

- In track/wasm/vias.rs, add_line_via_at passes the run, hop and optional
  endpoints through put_line_via to via_slot. run_hop_cands narrows the hop.
  Both the existing-track search and the crossover proposal search try every
  position among held waypoints and price the resulting cycles. Both would
  need to respect the position. Free add and move share this search.
- In track/wasm/platforms.rs, add_exact_stop_after takes a run and stop
  index, rejects plain lines and passes runs to commit_runs, which reads
  the line again. Plain set_stops_data in track/wasm/lines.rs uses autofill.
  Neither supplies a waypoint split. In track/vias.rs, hop_vias can choose
  by distance when an old hop spans multiple new hops.

## Plan if scope expands

1. Carry the position through protocolEdits, clockEdits and both station
   edit paths. Split the affected hop before routing. Constrain both via_slot
   searches with one position rule. Check reversed plain lists, return runs
   and a queued edit shifting the anchor.
2. Share the waypoint row between ExactStops and RailLineInspector.afterStop
   (including related and turned rows). Reuse the exact station button pair,
   useRowAdd and RowAddingLine. Plain stopRow currently has removal and
   loop controls. BusInspector shares the button and hook for ferry ports.
3. Follow stopRowAdd through game/ui, ToolNotes, main, tools, lineTool and
   stopMarkers. Both lineTool and stopMarkers gate row clicks on exact mode.
   Preserve ferryDraw and the existing cancellation paths. Check both adds
   between two waypoints in both lists.

Proposed labels are “Add a waypoint after this waypoint” and “Add a station
after this waypoint”.
