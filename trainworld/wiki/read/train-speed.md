# Train speed

A train goes as fast as the slowest thing in front of it. That is its own top speed, the cap of the track it is on, the bend it is in, or a ramp.

**Bends.** A curve of radius R can be taken at a speed that grows with the square root of R: top speed in m/s is the root of 1.1 times the radius in metres. A tight 25 m bend, the tightest the game lets you build on rail, tops out at 19 km/h. High-speed track needs at least 50 m. A bend a kilometre in radius allows 119 km/h. Taking a bend at 160 km/h, the most train track allows, needs a radius of about 1,796 m, and 320 km/h on high-speed track about 7,183 m. A maglev's full speed needs a radius of about 25 km. Tram track bends down to 15 m, monorail track to 30 m and maglev track to 100 m.

**Train types.** A line's stops decide what runs on it. At train stations you pick the type on the line's panel: Train, Metro, Intercity or High speed. Tram stops, monorail, rubber-tired metro, maglev and cable car stations each run their own.

| Type | Top speed | Time at each stop |
|---|---|---|
| Train | 140 km/h | 30 seconds |
| Metro | 100 km/h | 25 seconds |
| Intercity | 160 km/h | 60 seconds |
| High speed | 320 km/h | 60 seconds |
| Tram | 75 km/h | 30 seconds |
| Monorail | 80 km/h | 30 seconds |
| Rubber-tired metro | 80 km/h | 25 seconds |
| Maglev | 600 km/h | 90 seconds |
| Cable car | 21.6 km/h | 30 seconds |

Track has a cap of its own: 160 km/h on train track, 320 on high-speed track, 75 on tram track (60 on the street at ground level), 80 on monorail track, 80 on rubber-tired metro track, 600 on maglev track and 21.6 on a cable. So High speed only reaches its top speed on high-speed track. Tracks side by side can be of both types, and each has its own cap.

Monorail, rubber-tired metro, maglev and cable cars run on their own track. To build them, tick their boxes in the Modes window, which opens from the gray plus in the track bar.

**Trams.** A train line becomes a tram line once it has a route with a tram stop on it, and stays one if you take the tram stops off. Trams run on tram track and on regular and high-speed track too, never faster than their own top speed. They brake at 0.9 m/s² and wait at a stop as long as the Train type does, so a tram loses as much time at each stop as a Train going as fast. Trains can't run on tram track.

**Speeding up and stopping.** Trains speed up in three bands. They pull hardest at low speed and ease off as they go faster, like a real electric train. Rubber-tired metro and maglev pull away quickest, then Metro, and Intercity and High speed are the slowest off the mark. Only high-speed and maglev trains reach the last band. Every train brakes at 0.9 m/s².

**Speed limit.** You can also cap a line at a speed of your own, anywhere from 40 km/h up to its train's top speed. Its trains then go no faster than that anywhere on the route, and the round trip grows to match. A piece of track can have a limit of its own too, as low as 40 km/h, set for free in the bar at the top of the map when you click it, or on a whole stretch at once. Every train slows down for it there. Where a line limit and a track limit meet, the lower one wins.

You save on running costs wherever trains don't reach their top speed between stops, because of a speed limit, a bend or stops close together. At 70% of it or slower you save 10%, the most you can save.

So stations close together mean slow lines, because the train spends its time speeding up and braking. A fast train gains most on long gaps between stops.

**Joins.** The whole train has to be under a limit before it may speed up again, so a train brakes before the joint where fast track meets slower track, just as it does before a bend.

**Ramps.** A ramp from one level to the next is good for 0.8 km/h for every metre of it. A 200 m ramp holds trains to 160 km/h, and one twice as long to twice that. The track tool makes ramps long enough for the target max speed where there's room, and shorter, slower ones where there isn't, down to 120 m on train and maglev track, 75 m on tram track, 86 m on monorail track, 60 m on rubber-tired metro track and 20 m on a cable. Ramps on track from older saves don't slow trains. A maglev at full speed needs 750 m of ramp for each level. The ground itself doesn't count, only the ramps you build.

The line panel's hover on a stop's time says what limited the speed on that stretch. How long a trip takes feeds into the cost of a ride in [perceived minutes](perceived-minutes.md).

Exact rule: `docs/track-and-service.md` "Placing stations, curve speed and levels" for bends and caps, "Trains and lines" for the train types and how they speed up, "Blueprint, trains and running costs" for savings. Stop times and turnaround at the ends of a line are in "Scheduling".
In the code: **main** `sim/src/track/params.rs` `A_LAT`, also `TRAIN`, `METRO`, `INTERCITY`, `HIGH_SPEED`, `TRAM`, `MONORAIL`, `RUBBER_TYRED`, `MAGLEV`, `CABIN`, `MAGLEV_TRACK`, `CABLE_TRACK`, `MIN_RADIUS`, `V_TOP`, `V_HSR`, `TRAIN_PULL`, `BRAKE`, `design_radius`, `RAMP_KMH_PER_M`, `RAMP_FLOOR`, `ramp_for` `sim/src/track/geom.rs` `limits`, `ramp_speed` `sim/src/track/profile.rs` `BANDS`
