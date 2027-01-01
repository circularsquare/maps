1. `ends_min` asserts for Tram/Train and Ferry/Bus: covered ([T-8707-plan.md:25](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8707-plan.md#L25)).
2. Derive x-axis ceiling from `CRUSH_PER_CAR / RATED_PER_CAR`: covered ([T-8707-plan.md:26](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8707-plan.md#L26), [L34](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8707-plan.md#L34)).
3. Compute bar max from `COUNTS` instead of hardcoded 4 min: covered ([T-8707-plan.md:34](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8707-plan.md#L34)).
4. Derive `top`, right margin, and 100%/end mark labels from `RIDING`: covered ([T-8707-plan.md:34](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8707-plan.md#L34)).
5. Long-locale `"Cable car"` and `"Bus"` curve labels inside right edge: covered ([T-8707-plan.md:37](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8707-plan.md#L37), [L76](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8707-plan.md#L76)).
6. Gap between widest row name and bar: covered, 12 px gap added ([T-8707-plan.md:35](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8707-plan.md#L35)).
7. Phone row name wrapping over `.et-way` `nowrap`: covered ([T-8707-plan.md:36](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8707-plan.md#L36)).
8. New findings: none (`BUS_CROWD_START` wiki marker, `fullTrain` removal, and mode capacities match [pass.rs:55-65](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/pass.rs#L55-L65)).
VERDICT: simplest
