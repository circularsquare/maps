# T-7319: why the last two tests fail (diagnosis, 12-21)

**Verdict: no code change for either test.** Test 1 is fixed already by the last layout edit. Test 2 has a wrong layout and, in case 3, a wrong expectation that comes from the design.

## 1. `t7319_lengthen_over_waited_crossover`: old layout wrong, current one passes
- **Premise:** no replacement crossover exists, so either `lengthen_op` doesn't re-lay for a line that only waits, or the layout is off.
- **Observation, current layout (First 200, Mid 420, built crossover 620..700), Mid lengthened to 340 m:** before `#9@274bp users=Some([0]) waits=[9, 6] line_xos=[6, 3]`, after `#9@126bp users=Some([0]) waits=[9, 6]`, `running=true`. The line isn't on #9, only waits for it, and it is re-laid. Finding 1 is fixed: `crossover_users` (wasm/turns.rs:239) adds `waits_for`, and `lengthen_op` (wasm/stations.rs:1462, 1495) hands those lines to `relay_broken`.
- **Cause of the 0:** the layout before (First 260, Mid 500, 380 m) put Mid's platform at 310..690, over the built crossover at 620 that the line runs on. `lengthen_op` moved that one too, as built (`|= built`, stations.rs:1472): after `#3@186B`, `waits=[]`. No blueprint one is needed then. That is plan change 6, its own task.
- **Next:** nothing. Keep the layout: Mid 250..590 stays clear of 620, and 0..160 behind First has room.

## 2. `t7319_no_room_past_blueprint_station`: test and design wrong, code right
- **Premise:** at 155 m `name_short` had no room to name a short crossover, so the line was accepted; 25 m would give the refusal.
- **Observation, Mid at 155, line First, Mid, Second:** `set_line=0 issues=[] broken=true running=false`, empty path, nothing laid, the same with Mid built (`midbuilt=true`) and blueprint. So 0 means "saved, not running", not "accepted with a route". A built Mid stands in for master here, since master's walks stop at any station; master itself wasn't run.
- **Cause:** `finish_line_edit` (wasm/platforms.rs:1106) saves every edit with no route through `commit_unrouted`; `NoRoomForCrossovers` isn't among the kinds it still refuses. Master has the same function (f5b13ffd9, 12-20). Her rule in docs/track-rules.md says it too: "a line edit is refused only for one-way track the wrong way; any other edit that leaves the line with no route applies". Also, `issues()` prints the Rust name, so it can never contain "No room for crossovers".
- **The layout at 165 is wrong as well:** a crossover needs 19.6 m (sqrt(16 x 25 - 16): 4 m between tracks, 25 m radius) plus 1.5 m at each platform, 22.6 m. The gap there is 25 m, and the print shows `#12@112bp` for both lines, so case 2 fails too. At 155 the gap is 15 m, and behind First 13.5 m is free: no room on either side.
- **Next, test only:** Mid at 155 in both places (and the comment that says 180). Case 3 expects `set_line` 0, stops First, Mid, Second kept, `line_broken`, empty path and no new crossover. This changes an expected result, so it needs the orchestrator's yes.
- **Next, design:** the fourth call and "No room" in section 6 should say "is saved but doesn't run, as on master" where they say "refused with 'No room for crossovers'".
- **Proof:** with exactly those edits both tests pass (run 2 of 3, since taken out). `route_faults` gives reason 3 (can't turn back) at First for case 3, with Mid blueprint or built.

## 3. What is left of the design (sections 2 to 5), by reading
- **(past, cost) order holds only in the router and `lay_input`.** `price_slots` (platforms.rs:954), `beats_choice` (:789), `autofill_in` (runs.rs:689) and `lay_far_end` (turns.rs:452) still compare seconds alone, so a past route can win a stop slot over one 20 s dearer with a crossover. No test shows it.
- **`HopTable` drops past turns** instead of ranking them last, so stop order treats a running line with no room as having no turn there.
- **`turnless`, `first_stop_point_as`, `stub_arrivals`** are unchanged and take no view; the notes don't say they were checked, as the second call asks.
- **`rests_on_unbuilt` is narrower than designed:** only a past step at an unbuilt station counts, not one past an unbuilt crossover (on purpose, "Before rerun 9").
- **`turn_step_clear`** is master's again, plus a second function with a skip switch that only `stub_walk` uses. `relay_broken` kept its name.
- **Built as designed:** the views, throats, `waits_for`, the `apply_removal` gate, moving, and the parts to throw away. Not run since the design round: the full suite, wasm, held-saves, typecheck, gates.
