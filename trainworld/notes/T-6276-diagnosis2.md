# T-6276 diagnosis 2: why the fixture passed on untouched code (read-only, 2026-12-12)

**Premise the stopped run assumed:** the fixture's shape (four passing tracks joined to a double, a line turning at B with the crossover on the approach side) is the shape that refuses Korea's turnbacks. **False:** the fixture's station is faced, Korea's are not, and that alone sets how much track the cut leaves past the platform.

**Observation that tests it.** `scenes::straight` places stations with `TEMPLATE_SIDE` and `room: true` (wasm/tests/scenes.rs:450-451), so B's platforms carry face bits (wasm/stations.rs:1766) and `station_faced(b)` is true. Add passing tracks then goes through `spread_room` (passing.rs:244-254): new island platforms beside the old outward faces (passing.rs:291-292) spread the tracks apart, and the run past the platform becomes `l + SPREAD_CLEAR_M + 1` = l + 21 m (passing.rs:56). Korea's nine stations are old-save stations with no faces (`station_faced` false), so `spread_room` returns 0 and the run is `RUN_OUT_M` = 20 m. The T-6253 probe (artifacts/trainworld/scratch/t6253q/nine.log) shows this: every anchor window ends at exactly reach + 20 (1249, 2501, 2827, 3273, 710 at 120; 3805 at 95; 4164 at 104; 324 at 80). With l + 21 > 20 that is only possible with no spread.

**What else was compared.** None of these explain the difference:
- Slot pair: Korea offered all four pairs. Even the 1-pitch pair (least S 19.6 m) fails there, so the pair doesn't decide it.
- Crossover side: the approach side in both (`arrival_side`, wasm/crossovers.rs:571-590, starting at `platform_cover.from/to`).
- Junction or station beyond: none inside Korea's windows, except 9418, a node station with the same 20 m run. The cut's own turnouts stop the walk in both cases.
- Train length: the placer never reads it.

**The condition that refuses Korea and that the fixture never reaches** (wasm/crossovers.rs). With the aggressive fit:
- `busy_spans_aggressive` (:356-376) blocks `SPLIT_ROOM` 5 m at the cut node (:363-364) and platform + 1.5 m (:372-376). That leaves 20 - 6.5 = 13.5 m.
- In `spot_on_piece_ex`, the 2- and 3-pitch pairs already fail `w1 - w0 < least` (:1305), with 27.1 and 32.5 m needed. The 1-pitch pair fails `b - a < least` (:1331): 13.5 < 19.6.
- The normal fit has no free span at all: `BRANCH_CLEAR` 20 m from `busy_spans` (:315).
- `spot_on_side_ex` then calls `pair_on` (:1467), which returns None at the cut. `track_partner_inner`'s mutual check (net/conns.rs:1017-1021) sees A A -> A. So `lay_turn` returns false and `lay_candidate` returns Err (wasm/turns.rs:230).

In the fixture the window from the cut to the platform is l + 21 m, so :1331 passes on the first piece and the walk never reaches `pair_on`.

**Next for the worker (a different shape, not a retry).** Build B as Korea's stations are: an unfaced station.
- Use `scenes::straight(2, 6000.0, &[(1500.0, "A"), (4500.0, "C")])`, then `a.add_station(3, e, 3000.0, 0.0, 200, "B".into())` on the piece under x = 3000. That is `old_pick`, `room: false`: no faces, like an old save (wasm/stations.rs:25-27, :1125-1127).
- Assert before the line: `!net.station_faced(b)`, and the passing piece is 240 m (200 + 2 x 20, within the snap).
- Keep the rest of the fixture (Add passing tracks, auto crossovers, line A-B, a single between the cut and 2900).
- It must fail on the untouched tree. If it still passes with the 240 m piece asserted, stop and report: then run the diagnosis's probe (notes/T-6276-diagnosis.md, "Probe") in `t6179_day324_loads_in_time` (wasm/load_timing_tests.rs:53), test-side prints only. For each of the nine lines' last stops: `station_faced`, the anchor piece's `edge_len`, `platform_cover` from/to, and the windows and free spans `spot_on_side_ex` sees.
- No further Korea probe is needed first: nine.log's windows already establish the 20 m run.

**For the orchestrator (a judgement, not tested).** The passing fixture shows that a faced 200 m station already has turnback room on master (run l + 21). The plan's change for faced stations (run = l + `run_out`, about 41-50 m past the S) is not needed for the nine lines; all nine are unfaced. Scoping the landing to unfaced stations and node stations would avoid lengthening every faced station's passing tracks. The plan's unfaced rule stands as written.
