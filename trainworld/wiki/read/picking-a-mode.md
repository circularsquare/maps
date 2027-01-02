# Picking a mode

Each mode is good at something.

- **Train**: the everyday choice, in town and out of it.
- **Metro**: quick off the mark with short stops, for busy lines with stations close together.
- **Intercity**: faster than a Train with longer stops, for towns far apart.
- **High speed**: the fastest thing on rails, for cities far apart. It charges more.
- **Tram**: cheap track along the streets, with stops near people. Its trains are short.
- **Monorail**: its own track, cheaper than train track above the ground.
- **Rubber-tired metro**: pulls away fast, for stations close together. Its cars cost more to run.
- **Maglev**: faster than High speed, and much dearer to build. For very long hops.
- **[Cable car](cable-cars.md)**: little cabins for a short hop over hills or water.
- **[Bus](buses.md) and [BRT](brt.md)**: follow the roads, so there is almost nothing to build.
- **[Ferry](ferries.md)**: crosses water, and the route is free.

Speeds are in [train speed](train-speed.md), and how many each holds in [train length and cars](train-length-and-cars.md).

**What can share track.** Train, Metro, Intercity and High speed stop at the same stations and run on train track and high-speed track. High speed only reaches its top speed on high-speed track. Trams have tram track and can run on train and high-speed track too, but trains can't run on tram track. Monorail, rubber-tired metro, maglev and cable cars each keep to their own.

Once a line has a stop, you can only add stops its trains can run to. For a tram line that also uses train stations, add a tram stop first.

**Turning a mode on.** Some modes start switched off. Press the gray plus after the last icon to open the Modes window, then tick the ones you want.

Exact rule: `docs/track-and-service.md` "Trains and lines".
In the code: **main** `app/src/game/modes.ts` `MODE_BY_ID`, also `sim/src/track/params.rs` `join_group`, `TrainType` `sim/src/track/net/edit.rs` `store_type`
