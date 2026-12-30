# T-8460: a waypoint on a stopped line comes within seconds

**Call made mid-build, 12-30 14:44 (orchestrator, answering t8460's question 1):** Keep the normal Trip commit, as the plan says. No second commit path in try_via: once a trip is found the line runs again, and it should be committed like a waypoint on any running line, detour offer included. Bound the placement only. So zero proposals holds for placing (hover, click, drag, row) and for the Unrouted answer, including its commit: a line that stays stopped must not reach plan_crossovers_for_edit. A committed Trip may plan once, as today. Word the tests that way: no proposals where no trip is found, at most the one normal commit where one is. In the report give line 29's counts, placement and commit apart. If the commit alone does more than one round of planning there, say so and leave it, do not build around it. Question: "T-8460: via_slot can skip pricing but a successful ViaSlot::Trip goes through try_via -> with_detour_offer + run_line_turnbacks_kind -> lay_edit when auto is on, or plan_crossovers_for_edit on refusal. This can still propose crossovers. Keep the normal Trip commit as the plan says and bound placement searches only, or add a stopped-line branch in try_via for existing-track runs to commit via run_answered(Op::Line) after apply_runs, avoiding extra planning? I favor the latter to guarantee zero proposals including commit."

Hers, 12-30: put it between the nearest two stops; exact stops for a specific order. Takes nothing from T-8418. Written by reading; the counts are line 29's (Polska day 15922, 53 stops).

**Fault.** `price_vias` searches a line without a route once per place, with no limit, then proposes crossovers per place: 104 full searches and up to 104 proposals. Then the waypoint goes in the nearest hop, which needed no search.

**Rule.** On a stopped line a waypoint goes between the nearest two stops, in a straight line (`added_behind`, today's fallback). No pricing of places, no crossover proposal. Running lines keep the quickest round trip.
- **Stopped** is stored: `net.line_broken[id]`, the flag behind "Broken" in the Lines list. No search.
- **Direction.** Out and back between the same two stops are equally near. In a player's words: "It goes on the way out, unless only the way back gets the line running again." So: search with it on the way out; with no trip, and the way back as near, search that too. The first trip found is committed as today (`ViaSlot::Trip`), and the line runs again. No trip: `Unrouted` on the way out. At most two searches.
- **Hover:** `via_path` runs the click dry, so it shows the same. A click after its finished hover reuses the answer (`StopMemo.via`, as today).
- **Drag:** the same code as the click, so the nearest hop, not its own; on a tie its own direction is tried first (`prefer`, as today).
- **Exact stops, today:** a shift click for a waypoint searches all places too. A waypoint added from a row looks in its own hop only, but still proposes crossovers, and on one-way track tries every hop of the other direction. Same function, so both are fixed here: a row keeps its hop and gets one search. On a stopped line a row click is then never refused as the wrong way; the waypoint goes in and the line stays stopped.
- **Lost:** a waypoint far out on a long way may be nearest to other stops than the ones it would help; the line stays stopped, and the player drags it or uses a row. It also no longer lays the crossover a stopped line lacks; a stop click still does.

**Where.** One branch in `via_slot`, after the `joined` test: `places` sorted by `added_behind`, the first and any as near searched with `route_via_cand` (no limit) and `via_trip_ok`. The fallback at its end becomes the same sort.
**R53**, for Anita's yes: "A free click picks the quickest round trip (run 0 wins ties), on a stopped line the nearest hop; one from a row goes in that hop, in passing order." Kept: R25, R33.
**Tests (extend), counted with `take_search_counts`, no seconds.** `t6022_unreachable_waypoint_breaks_line`: click, drag and row on the stopped line give no proposals, and settle no more than two searches of that place. `t7785_broken_line_waypoint_survives_stop_edit_and_save`: nearest hop; a waypoint only the way back can pass gets the line running. `t7618_a_waypoint_click_builds_what_its_hover_showed`: also on a stopped line, normal and exact.
**Budget row: Edit speed.** `agent_cargo.py test`, `agent_cargo.py wasm`, `edit-work.mjs <tree> --saves typical`, then `--saves big`: no edit does more work than on master. Once for the report, line 29: master 104 searches and its proposals, here at most 2 and none.
**Builder.** Astra, with an Opus review. A running line whose track no trip can reach is T-8463.

## Production files
- `trainworld/sim/src/track/wasm/vias.rs` #via_slot
- `trainworld/docs/track-rules.md`
