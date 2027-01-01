# Train speed

A train goes as fast as the slowest thing in front of it. That is its own top speed, the cap of the track it is on, the bend it is in, or a ramp.

**Bends.** A curve of radius R can be taken at a speed that grows with the square root of R: top speed in m/s is the root of {{sim/src/track/params.rs:A_LAT}} times the radius in metres. A tight {{sim/src/track/params.rs:MIN_RADIUS|0}} m bend, the tightest the game lets you build on rail, tops out at {{sim/src/track/params.rs:sqrt(A_LAT*MIN_RADIUS)*3.6|0}} km/h. High-speed track needs at least {{sim/src/track/params.rs:HSR_MIN_RADIUS|0}} m. A bend a kilometre in radius allows {{sim/src/track/params.rs:sqrt(A_LAT*1000)*3.6|0}} km/h. Taking a bend at {{sim/src/track/params.rs:REGULAR.v_cap_kmh|0}} km/h, the most train track allows, needs a radius of about {{sim/src/track/params.rs:R_CAP|0}} m, and {{sim/src/track/params.rs:HIGH_SPEED_TRACK.v_cap_kmh|0}} km/h on high-speed track about {{sim/src/track/params.rs:V_HSR*V_HSR/A_LAT|0}} m. A maglev's full speed needs a radius of about {{sim/src/track/params.rs:(MAGLEV_TRACK.v_cap_kmh / 3.6) ** 2 / A_LAT / 1000|0}} km. Tram track bends down to {{sim/src/track/params.rs:TRAM_MIN_RADIUS|0}} m, monorail track to {{sim/src/track/params.rs:MONORAIL_MIN_RADIUS|0}} m and maglev track to {{sim/src/track/params.rs:MAGLEV_TRACK.min_radius|0}} m.

**Train types.** A line's stops decide what runs on it. At train stations you pick the type on the line's panel: Train, Metro, Intercity or High speed. Tram stops, monorail, rubber-tired metro, maglev and cable car stations each run their own.

| Type | Top speed | Time at each stop |
|---|---|---|
| Train | {{sim/src/track/params.rs:TRAIN.top_kmh|0}} km/h | {{sim/src/track/params.rs:TRAIN.dwell_s|0}} seconds |
| Metro | {{sim/src/track/params.rs:METRO.top_kmh|0}} km/h | {{sim/src/track/params.rs:METRO.dwell_s|0}} seconds |
| Intercity | {{sim/src/track/params.rs:INTERCITY.top_kmh|0}} km/h | {{sim/src/track/params.rs:INTERCITY.dwell_s|0}} seconds |
| High speed | {{sim/src/track/params.rs:HIGH_SPEED.top_kmh|0}} km/h | {{sim/src/track/params.rs:HIGH_SPEED.dwell_s|0}} seconds |
| Tram | {{sim/src/track/params.rs:TRAM.top_kmh|0}} km/h | {{sim/src/track/params.rs:TRAM.dwell_s|0}} seconds |
| Monorail | {{sim/src/track/params.rs:MONORAIL.top_kmh|0}} km/h | {{sim/src/track/params.rs:MONORAIL.dwell_s|0}} seconds |
| Rubber-tired metro | {{sim/src/track/params.rs:RUBBER_TYRED.top_kmh|0}} km/h | {{sim/src/track/params.rs:RUBBER_TYRED.dwell_s|0}} seconds |
| Maglev | {{sim/src/track/params.rs:MAGLEV.top_kmh|0}} km/h | {{sim/src/track/params.rs:MAGLEV.dwell_s|0}} seconds |
| Cable car | {{sim/src/track/params.rs:CABIN.top_kmh|1}} km/h | {{sim/src/track/params.rs:CABIN.dwell_s|0}} seconds |

Track has a cap of its own: {{sim/src/track/params.rs:REGULAR.v_cap_kmh|0}} km/h on train track, {{sim/src/track/params.rs:HIGH_SPEED_TRACK.v_cap_kmh|0}} on high-speed track, {{sim/src/track/params.rs:TRAM_TRACK.v_cap_kmh|0}} on tram track ({{sim/src/track/params.rs:STREET_TRAM_TRACK.v_cap_kmh|0}} on the street at ground level), {{sim/src/track/params.rs:MONORAIL_TRACK.v_cap_kmh|0}} on monorail track, {{sim/src/track/params.rs:RUBBER_TRACK.v_cap_kmh|0}} on rubber-tired metro track, {{sim/src/track/params.rs:MAGLEV_TRACK.v_cap_kmh|0}} on maglev track and {{sim/src/track/params.rs:CABLE_TRACK.v_cap_kmh|1}} on a cable. So High speed only reaches its top speed on high-speed track. Tracks side by side can be of both types, and each has its own cap.

Monorail, rubber-tired metro, maglev and cable cars run on their own track. To build them, tick their boxes in the Modes window, which opens from the gray plus in the track bar.

**Trams.** A train line becomes a tram line once it has a route with a tram stop on it, and stays one if you take the tram stops off. Trams run on tram track and on regular and high-speed track too, never faster than their own top speed. They brake at {{sim/src/track/params.rs:TRAM.brake}} m/s² and wait at a stop as long as the Train type does, so a tram loses as much time at each stop as a Train going as fast. Trains can't run on tram track.

**Speeding up and stopping.** Trains speed up in three bands. They pull hardest at low speed and ease off as they go faster, like a real electric train. Rubber-tired metro and maglev pull away quickest, then Metro, and Intercity and High speed are the slowest off the mark. Only high-speed and maglev trains reach the last band. Every train brakes at {{sim/src/track/params.rs:BRAKE}} m/s².

**Speed limit.** You can also cap a line at a speed of your own, anywhere from {{sim/src/track/wasm/lines.rs:LINE_LIMIT_MIN}} km/h up to its train's top speed. Its trains then go no faster than that anywhere on the route, and the round trip grows to match. A piece of track can have a limit of its own too, as low as {{sim/src/track/params.rs:EDGE_LIMIT_MIN}} km/h, set for free in the bar at the top of the map when you click it, or on a whole stretch at once. Every train slows down for it there. Where a line limit and a track limit meet, the lower one wins.

You save on running costs wherever trains don't reach their top speed between stops, because of a speed limit, a bend or stops close together. At {{sim/src/track/params.rs:SLOW_SAVING_AT*100|0}}% of it or slower you save {{sim/src/track/params.rs:SLOW_SAVING_MAX*100|0}}%, the most you can save.

So stations close together mean slow lines, because the train spends its time speeding up and braking. A fast train gains most on long gaps between stops.

**Joins.** The whole train has to be under a limit before it may speed up again, so a train brakes before the joint where fast track meets slower track, just as it does before a bend.

**Ramps.** A ramp from one level to the next is good for {{sim/src/track/params.rs:RAMP_KMH_PER_M}} km/h for every metre of it. A {{sim/src/track/params.rs:RAMP_PER_LEVEL|0}} m ramp holds trains to {{sim/src/track/params.rs:RAMP_PER_LEVEL*RAMP_KMH_PER_M|0}} km/h, and one twice as long to twice that. The track tool makes ramps long enough for the target max speed where there's room, and shorter, slower ones where there isn't, down to {{sim/src/track/params.rs:RAMP_FLOOR|0}} m on train and maglev track, {{sim/src/track/params.rs:TRAM_RAMP_FLOOR|0}} m on tram track, {{sim/src/track/params.rs:MONORAIL_RAMP_FLOOR|0}} m on monorail track, {{sim/src/track/params.rs:RUBBER_TRACK.ramp_floor|0}} m on rubber-tired metro track and {{sim/src/track/params.rs:CABLE_TRACK.ramp_floor|0}} m on a cable. Ramps on track from older saves don't slow trains. A maglev at full speed needs {{sim/src/track/params.rs:MAGLEV_TRACK.v_cap_kmh / RAMP_KMH_PER_M|0}} m of ramp for each level. The ground itself doesn't count, only the ramps you build.

The line panel's hover on a stop's time says what limited the speed on that stretch. How long a trip takes feeds into the cost of a ride in [[perceived-minutes]].

Exact rule: `docs/track-and-service.md` "Placing stations, curve speed and levels" for bends and caps, "Trains and lines" for the train types and how they speed up, "Blueprint, trains and running costs" for savings. Stop times and turnaround at the ends of a line are in "Scheduling".
In the code: **main** `sim/src/track/params.rs` `A_LAT`, also `TRAIN`, `METRO`, `INTERCITY`, `HIGH_SPEED`, `TRAM`, `MONORAIL`, `RUBBER_TYRED`, `MAGLEV`, `CABIN`, `MAGLEV_TRACK`, `CABLE_TRACK`, `MIN_RADIUS`, `V_TOP`, `V_HSR`, `TRAIN_PULL`, `BRAKE`, `design_radius`, `RAMP_KMH_PER_M`, `RAMP_FLOOR`, `ramp_for` `sim/src/track/geom.rs` `limits`, `ramp_speed` `sim/src/track/profile.rs` `BANDS`
