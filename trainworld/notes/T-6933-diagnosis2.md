# T-6933 second diagnosis (d6933b, 12-17)

**Premise of every fixture so far:** squeeze the West-Mid and Mid-East gaps and `add_stop(l, mid)` will try a through
crossover onto Mid's platform track and refuse it. The runs below show add_stop never gets that far.

Why each setup failed (Neon runs 1-6, then my 3 runs, prints since removed):
- Neon 1-2: gaps loose enough that add_stop laid its crossovers and passed.
- Neon 3: Mid lengthened before the `platform_stop` lane moves, so the move to East hit a real run-end turnback refusal (East, East).
- Neon 4-5: the `platform_stop` moves left crossovers `[6, 3]` on the line, which blocked lengthening Mid.
- Neon 6 (West/East single platforms on the express track): never ran, refused by the 6-run limit.
- Mine 1, Neon 6's fixture as is: setup works up to the line (`ways=[3, 3, 1] xos=[] runs=[(0,1,0,0,(3,2)), (0,2,0,0,(2,4))]`), then `set_station_props(mid, 280)` fails `NoRoomToSpread { node: 2 }`: on 3 tracks Mid's side platform for key 1 sits between keys 0 and 1, so lengthening has to spread key 0, and its ramps don't fit beside West's and East's platforms.
- Mine 2, the same on `straight(2, ..)` with every platform on the outside face (Mid `TEMPLATE_SINGLE, 1` at `-4 * k`, West/East at `+4 * k`, both tracks two-way): setup and lengthening pass, but add_stop returns 0. The cycle it lays has only Mid and East: `lay c=Candidate { part: 2, a_key: 1, b_key: 0, s0_dm: 6296, s1_dm: 6492 } i=0 run0=1 all=[(0,2,0,0,(2,4),120), (0,2,1,1,(4,2),280)]`, then `add_stop=0 kinds= xos=[3] runs=[(0,2,1,0,(2,5)), (3,0,0,1,(5,6)), (2,0,0,0,(6,4))]`. West has left the line's path, and only a turnback at East was laid, so the through crossover was never proposed.
- Mine 3, run 2 plus `a.separate(west, mid, &[west, mid, mid, east])`: same result. `station_of=[1, 0, 2]` (three stations), `way_limited=[true, true, true]`, `stand_nodes(west)=[]` both before and after. So the station complex rule doesn't cause it. Most likely `best_runs` -> `slot_cands` -> `autofill_in` reads the single-platform stations as one-way stops; not proven.

**Fixture to use: the unit test the brief allows, on `stops_beside` (wasm/turns.rs).** Run 2's setup is shown working up to
the line, which runs on key 0 past Mid with Mid as a path node (platform 280 at node 2). Copy that setup from this note, not from another test:
`straight(2, east_x + 200.0, &[])`, `k = a.w.net.k_at(0.0)`, Mid `add_station_as(3, e, mid_x, 0.0, 120, "Mid", TEMPLATE_SINGLE, 1, mid_x, -4.0 * k)`,
`set_tracks_way(&[e, e], &[0, 1], &[3, 3])`, West/East `add_station_as(3, e, x, 0.0, 120, .., TEMPLATE_SINGLE, 1, x, 4.0 * k)`,
`construct_all`, `set_line_with_trains(l, &[west, east], ..)`. Then, with `path = a.w.net.line_data(l).unwrap().path`:
`assert_eq!(turns::stops_beside(&a.w.net, &path, 0), (west, mid))` and `(.., 1) == (mid, east)`. The gap squeeze and lengthening are not needed.
This assertion has not been run. Read from the code: entry 0's start node is West and its end node is Mid, both with platforms.

**Not proven, worth its own look:** a player who adds a one-platform station that a line passes may see the line drop
its first stop (run 2: West-East became Mid-East, with no refusal). Neon also put the test on track-rules row E25. R80 is the
row whose code column has `lay_candidate`.
