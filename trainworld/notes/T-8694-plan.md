# T-8694 plan: trips count a changed train length from the sim

By reading, 2027-01-01, for after 0.6.

Cause: service/build.rs:991 lists a rebuilt line for trips only when ok, running, stops, only or carries_on change (plus lines with new rates or schedules, and times moving 5 s). It never compares the vehicle.
Rule: a running line is listed when anything about its vehicle that demand reads changes: cars, car_crush, train (type), brt.
Change 1: a small LineSvc method in service.rs returns cars, car_crush, train and brt; line 991 adds `now.running && now.vehicle() != old.vehicle()`. No new stored value or scan.
Change 2: editTraits.ts drops the app marks: LINE_READ goes (lineCars, lineType, lineTypes back to LINE_ROWS) and busBrt, busSize, ferryBoat lose `snapshot`.
Kept: lineFareDist `snapshot` (a fare setting outside the line's service). Construct's "paid" mark stays: building planned platform faces can make an island platform, which trips read and no list names.
Ways cars change, and what is listed today:
- stepper or typed length (set_line_cars): nothing on a Simple line. Fixed by the rule.
- train type, one or several lines (caps cars, changes room, fare kind, running cost): only if a time moves 5 s. Fixed.
- platform length, or a stop moved to a shorter platform (cars = min(wanted, fit)): not listed unless times move; the app's station check catches length changes. Fixed in the sim.
- undo and redo: rebuild the same lines, so covered by the rule; a change of the game's hours lists every line already.
- bus size (car_crush), boat size (train_len), bus BRT (brt): app mark only today. Fixed.
- load and conversion: every line is new to the service, and the app sends a fresh picture after a load. Paste and copy: new lines, listed. Train-count settling never changes cars.
Else the list forgets: speed limit or type moving times under 5 s is meant to be ignored; stop time is listed (Op::StopTime reschedules); distance fares are not in the service (app mark stays).
Also decided: `now.one_way != old.one_way` is compared beside the method on line 991, since a symmetric loop switched one way keeps its times and is not listed today. `train_len` is not in the method: it follows cars on rails, car_crush on buses and train (the boat's kind) on ferries.
Test (must fail on master for length): each case above lists the line, both in the edit's own result and after answer-first settling (take_settled_demand); setting the same value lists nothing. Then `agent_cargo.py test --full`, typecheck, gates. One game run: 2 to 10 cars on Simple, as T-8681.
Figures: no loaded save moves, so the landing's figure diff should show nothing. No player text or changelog item.
Overlap: none in files. T-8651's plan edits track/capacity.rs and its tests; T-8683's draft patch edits track/timing.rs, timing/tests.rs, save.rs and docs. Neither touches service.rs or service/build.rs (checked against that plan and draft, not their trees).

## Production files
trainworld/sim/src/track/service.rs
trainworld/sim/src/track/service/build.rs
trainworld/sim/src/track/wasm/tests/fleet_tests.rs
trainworld/sim/src/track/wasm/bus_tests.rs
trainworld/sim/src/track/wasm/ferry_tests.rs
trainworld/app/src/workers/editTraits.ts
trainworld/app/src/workers/clock.worker.ts
