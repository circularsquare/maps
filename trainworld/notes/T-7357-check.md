VERDICT: simplest

1. No simpler model is left: the reach is one constant, there is no conversion, and nothing is pinned.
2. edit time ok
3. derived state: none
4. visible: as asked, except for gap A. Old saves may put a few stops back on the street, which the plan states and accepts.
4b. limits: ok. No stop rule, removed limit or track rule row.
5. gaps: A-D below. All are small, and none changes the model.
6. goals: none further away. The task has no goal tag, and the plan adds no refusal or rollback. T-7358 gets no harder.

**Fixes**
- **A. Clicks past an end station do nothing.** Ends still join a station within 200 m (`bus.rs:834-835`). If the route runs 120-200 m past its end station, the app would now show a marker there, but `hand_stops` drops the stop (`bus.rs:772`). On an open route, `pickOnRoute` should return null before the first stop (unless the start was taken out) and after the last. Add one app test.
- **B. The "removed first stop comes back" test can fail as worded.** With a station 150 m along the road from the start, the first stop is that station's (`bus.rs:834`). A click at the route's start is over 50 m from it, so nothing is restored (`wasm/bus.rs:210`) and a street stop is added. Either click the station's place, or use a bend with the station over 200 m by road and under 200 m on the ground.
- **C. "Keep the docs" would keep wrong text.** In the tree, `ui-building.md:629-630` still describes pinning, so remove it. The hand-stop rule in `track-and-service.md` ("within 200 m along the road", master line 3219) must say 120 m.
- **D. Files missing from the list:** `app/src/game/trackSpecs.ts` (regenerate it, or `track_specs_file_is_current` fails), both docs and `changelog/next.json`.

CHECK: PASS WITH FIXES (A: no marker past the end stops; B: reword the first-stop test; C: correct both docs; D: add the missing files)
