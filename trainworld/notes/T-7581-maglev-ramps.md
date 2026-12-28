# Maglev on 8800: ramps at 160 km/h, and "A platform blocks this track." (12-28)

**The plan is notes/T-8158-plan.md (12-28). Where the two "fix I'd plan" parts below differ from it, the plan counts.** This file keeps the causes and replays.

Anita, 12-28, laying maglev in Philadelphia: "oh random thing, was placing maglev track and saw that its autoramps are 160km/h. also when
trying to put it over water it incorrectly attributes a rejection to "a platform blocks this track" when really i think its water
blocking the track". Section 1 is read from the code and her pictures. Section 2 was replayed on her save (in the diagnostics of 10:06,
`trainsworld-diagnostics (62).json`, `--extract-save`), against the WASM of 09:19. Tasks T-8158 and T-8159.

## 1. The ramps (T-8158)

**160 is the true limit of the ramps that were laid, not a wrong figure.** A ramp's limit is 0.8 km/h per metre of ramp per level
(`RAMP_KMH_PER_M`), so 160 means the ramps are 200 m a level. Maglev at 600 km/h wants 750 m (`ramp_for`).

**Why 200 m.** `ramp_tries` (sim/src/track/wasm/bridges.rs) gives the lengths a drawn piece tries: the target's, then 200, then the
kind's aim (160), then its floor (120). For maglev at full speed that is 750, 200, 160, 120. Two faults in how it is used:

1. **One length for the whole piece.** `route_op` tries a length on every ramp of the piece at once. Where a single ramp has no room,
   all of them drop. `bridge::lay` gives up as soon as the first crossing is nearer the piece's start than one ramp (or the last nearer its
   end). In her picture the first ramp stands right by the start, and all four carry 160 on one long piece, which fits this. A
   platform or another track under a long ramp does the same.
2. **Nothing between the full length and 200 m.**

**High speed track has it too**: 400 m at 320 km/h, then straight to 200 m, so 160 on 320 track. Regular track never shows it, since its
full length is the 200.

**What it should be: each ramp as long as its own place allows, up to the track's speed.** Then a crossing 400 m from the start costs a
320 km/h ramp there, and the others keep 600.

**Is 750 m too long for maglev?** No. By hand: a comfortable vertical curve at 600 km/h (0.6 m/s²) has a radius of about 46 km, and climbing
8 m on two of those takes about 1.2 km. So maglev gets no rule of its own.

### The fix I'd plan

- `bridge::lay` takes the target length and a least (the kind's `ramp_aim`; its `ramp_floor` on the last try). The first ramp is as long as
  the room before the first crossing allows, the last as the room after the last one, each between the least and the target. No room for the
  least: refused, as now.
- Between two crossings nothing changes: with room for two full ramps the track comes down, else it stays up. (On maglev it stays
  up across gaps under about 1.5 km, as it does today on the first try.)
- Laid ramps are already stored one by one (`EdgeData::ramps`, R114), and speed labels and limits read each ramp's own length. So no save change.
  To check before building: that nothing lays them again from the piece's one `ramp` figure when it is constructed or cut.
- The order of tries stays for what the change can't help (a platform on a ramp, a drawn level change). No step is added between: each try works
  the whole piece out again while the pointer moves.
- Bridges over water and flyovers go through the same function, so they gain it too, on every kind.
- Track already laid keeps its ramps. She would draw it again to get the longer ones.
- Tests: a maglev piece with crossings at 400 m and 3 km: the first ramp about 400 m less the crossing's margin, the rest 750. The same on
  high speed track. Regular track with full room is laid as today. List every expected length that moves. Budget row: Edit speed.
- Production files: sim/src/track/bridge.rs, sim/src/track/wasm/bridges.rs, sim/src/track/wasm/flyover.rs, docs/track-and-service.md
  ("Ramp length per level"). About 60 lines plus tests, 60 min.

## 2. "A platform blocks this track." (T-8159)

**Anita was right: it is the water.** (This section first said it wasn't. That was wrong.) The platform is real too, but it isn't on the way
of what she drew. It is on the piece she had drawn before.

**What happens.** Her maglev starts at ground level just past Fitler Square and the next piece goes to +1 over the Schuylkill. Maglev's ramp
at 600 km/h is 750 m, and the river is nearer than that. Where a bridge's ramp has no room, the game raises the end of the piece before it
instead (`raise_end`, sim/src/track/wasm/bridges.rs, T-2414). That piece is 619 m, too short for its own 750 m ramp, so all of it goes up to
+1. There it runs into Fitler Square's platform at +1 (node 1288, the green line's). The refusal names that platform.

**Replayed** on her save: the piece after the first one taken off, then drawn again from the same end (node 12420) to +1. The river is a
made-up strip 150 m wide at different distances, since the real water isn't in a save.

| Target speed | No river | River 60 to 110 m away | 140 to 300 m | 400 m |
|---|---|---|---|---|
| 600, 320 | builds | "A platform blocks this track." | the same | the same |
| 250 | builds | the same | the same | builds |
| 200, 170, 160, 130 | builds | no room for the bridge's ramp (the right words) | builds | builds |

**Her second report, 10:12**: "the rejection doesnt show up if i put the endpoint on land on the near side of the water, or sufficiently far on
the fire side of the water. if i put it near the water, it's like assuming something about how i want the ramp and then saying a platform
blocks it." Right on every point. Her save of 10:12 (`trainsworld-north-america-day-883.save`) has the first piece laid and nothing after it.
Replayed there at 600 with the end at ground level and a made-up river 400 to 530 m from the start:

| End of the piece | What happens |
|---|---|
| near bank (370 m) | builds: no water to cross |
| in the river, or up to 400 m past it (490 to 930 m) | "A platform blocks this track.", the drawn piece all at +1 |
| 800 m past it or more (1,330 and 2,000 m) | builds, with the short 160 km/h ramps |

Why the far end decides: beyond about 750 m past the water, the ramp down fits. The first try is still refused, but it has a ramp in it, so the game goes on to
shorter ramps and the 200 m ones fit on both sides. That is her 2.0 km picture. Nearer than that the end stays up at +1 too, the drawn piece has no
ramp at all, and the game stops at the first refusal.

Which platform: with node 1288 (Fitler Square, +1) taken out, the refused piece builds. With the ground one or the +2 one out, it is still refused.

So two faults:

1. **Wrong words**: the refusal comes from the raised piece, which the player didn't touch.
2. **Shorter ramps are never reached at a fast target.** At 160 the same river is crossed with a shorter ramp. At 250 and up the game stops at the
   first refusal. Read in the code: `route_op` tries a shorter length only where `route_levels` is set. The raise clears
   `bridge_refused` (route.rs 1018), and a drawn piece all at +1 has no ramps, so line 1039 leaves `route_levels` unset.
3. **The raised piece keeps its own ramp length** (`ramps_scope(net.edge_ramps(e))`), here 750 m on 619 m of track, so it goes up whole on every try.
   Shorter ramps can only help the drawn piece.

**Other kinds**: nothing in this path asks the kind, so any track with long ramps should do it, high speed first (400 m at 320). Not run: her save
wouldn't let that piece change kind. Regular track's 200 m ramps seldom meet it.

### The fix I'd plan

- **A raised piece counts only if it passes the checks.** `raise_end`'s way is tried, and where the raised piece is refused (a platform, a
  crossing, anything) it is dropped as if it had no room. Then the next shorter ramp is tried, and with none left the refusal is
  the bridge's own, which exists in every language. No new words.
- `route_op` goes on to shorter ramps whenever a bridge was refused or an end was raised, also where the drawn piece ends up with no ramp.
- A raise that passes stays the first choice, as today, so a crossing that builds now comes out the same.
- With T-8158's ramps, each as long as its place allows, the river at 300 m gets a ramp of nearly 300 m instead of 200.
- Tests: her three ends above (near bank, just past the river, 2 km on), and her case (a stub through a stacked station, a river 60, 200 and 400 m on, target 600): refused with the bridge's words at 60 m, built at 200
  and 400. The same on high speed track. Where the raised piece is free of platforms, it is raised as now.
- After the fix, run her save's case once in the game over the real river.

Naming the station in "A platform blocks this track." is not needed for this. Where that refusal is right, the platform is on the drawn piece's own way.

Production files: sim/src/track/wasm/bridges.rs, sim/src/track/wasm/route.rs, docs/track-and-service.md (T-2414's rule). About 40 lines plus tests, 60
min. T-8158 first, then this: both touch how ramps are tried. They could be one landing.
