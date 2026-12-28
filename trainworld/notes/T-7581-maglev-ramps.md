# Maglev on 8800: ramps at 160 km/h, and "A platform blocks this track." (12-28)

Anita, 12-28, laying maglev in Philadelphia: "oh random thing, was placing maglev track and saw that its autoramps are 160km/h. also when
trying to put it over water it incorrectly attributes a rejection to "a platform blocks this track" when really i think its water
blocking the track". Read in the code and in her three pictures (10:00 and 10:01); nothing was run. Tasks T-8158 and T-8159.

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

**It isn't the water.** Track at +1 goes over water with only a price for it, and her tag shows that price (Water +2.5x). Water has its own
refusals ("ground over water", too long, no room for a bridge's ramps), and none of them turns into the platform one.

**What gives these words.** Three places, all with a real platform in hand (`Issue::TrackPlatformBlock { node }`):

| Where | When |
|---|---|
| `net/validate.rs` | the piece crosses other track at the same level inside a platform there |
| `wasm/draw.rs` `branch_end`, two places | an end drawn from a station or beside a platform is slid past it and lands in the next platform |
| the same, `Err` | it slid along the track for 16 pieces, or met another station's node; without a node it names its own |

None looks at the kind of track, so **every kind gets the same words**.

**What I can't tell from the pictures: which platform.** The far end is on open ground, so it is the start or a crossing. No crossing track
is drawn under the piece, but tracks on levels switched off in Show levels don't show. The likely place is Fitler Square, whose station is right by the
start in the wide picture. The likely way there, not proven: near the start the piece meets track at its own level. The game tries to go over it,
then under it, at each ramp length. The start is too close for any, so it falls back to a level crossing, which lands in the
platform. `route_op_ramped` drops the ramps' reason and shows the last try's. **Then the words are true of the last try and useless to
her**: what stops her is that there is no room to go over.

**To settle it:** a save of that game. It is in her browser only; the newest one in Downloads is from 12-26. Without it, T-8159's first step is to
build the likely case and see that it gives these words.

### The fix I'd plan

The refusal knows the platform's node and doesn't say it. Two parts, both for every kind:

1. **Name it and show it.** The words carry the station's name, and the station gets a red ring while the drawn piece is refused.
   Draft: "The platform at Fitler Square blocks this track." With no name to give, today's words stay.
2. **Say when going over was tried.** Where the ramps over and under had no room and the level crossing is then refused by a platform,
   say that instead. Draft: "No room to ramp over or under the platform at Fitler Square."

Both strings are for Anita's review when built, after a check of the wording. Other refusals that hold a station's node (`PlatformCrossing`,
`PlatformNotLevel`, `PlatformRoom`) could name it by the same helper: decide in the plan, not here.

Production files, a first list: sim/src/track/wasm/route.rs, sim/src/track/wasm.rs, sim/src/track/net.rs, app/src/game/issues.ts, the ghost's
drawing in app/src/map/, app/src/i18n/messages/*.json. T-8158 and T-8159 both touch how ramps are tried: one after the other, T-8158 first.
