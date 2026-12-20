# T-7215 plan: a Manual bus line may stop at a station twice

Planned as one landing with T-7208: **notes/T-7208-plan.md** holds the whole plan. Written 12-20 against master b6f80469a.

Why together: both change what `bus::reach` returns and its one path to the app (`Plan::reach` -> `bus_reach` ->
`ClockBus.reach` -> `app/src/map/busStops.ts`). T-7215 needs one entry per pass of a station; T-7208 needs a reason on
each entry. Built apart, two workers would reshape that interface twice.

T-7215's part, in short:
- **Invariant:** on a Manual line, `bus::reach` gives a station one entry per pass at least 1 km apart along the road
  (`REPASS_M`, her 12-19 "manual. idk 1km seems fine."); Auto and spaced lines keep one entry per station, as today.
  `hand_stops` treats a station as the same stop only within 1 km along the road, for the ends and the stop before.
- **Track rules:** 0 rows added, 0 removed (bus stop rules live in docs/track-and-service.md 6.7).
- **Player text:** none new.
- **Goals:** none made less true; no refusal or undo added.
- **Split, if the joint landing runs long:** T-7215 lands first as landing (a) in that file, with every entry's reason 0.

VERDICT: simplest (with T-7208)
