# T-8470: real networks use each line's own kind of train

## Settled after the check (12-30, notes/T-8470-check.md; this wins over the text below)
- **A build stops on track below its kind's lowest level.** `net.set_edge` doesn't check it and `net.validate` is only printed, so without this a
  monorail city built before T-8474 could ship with monorail below ground. `realsave.rs` refuses any edge under `kind.spec().lowest_level`, naming the line.
- No monorail or maglev city is rebuilt or shipped before T-8474.
- `pick` stays `TrainType::Train` for tram, monorail and maglev lines, whose train comes from the track's family.
- The worker's check is `agent_cargo.py test`. The orchestrator runs `realsave` on Mexico City, Taiwan and Tokyo from the tree before landing.
- The three fleet fields stay written here. Once T-8474 has stopped reading them, the next change to `realsave.rs` (T-8405's sim part) takes them out.

Hers, 12-30: "do we actually correct place modes? ... ideally if we know something is a tram we do it as a tram".

**The claim is true.** `realsave.rs` reads a line's stored `kind` only to ask whether it is a tram, and `hsr` for high speed. Metro, monorail and
light rail all come out as Train on train track.

**Two things to know first**
- **Two lines go against the stored kind.** Shanghai's maglev and Changsha's are stored as `monorail`, because the map data has no maglev kind, but
  their names there say Maglev. They get a stated `maglev` row. As monorails (80 km/h) they would be slower than now.
- **This is two landings with a task id each.** `tools/tasks.py` `plan_entries` refuses a plan with two Production files blocks. This file is the sim
  part. The pipeline part is written as its own plan, ready to copy to notes once it has an id:
  `trainworld/notes/T-8474-plan.md`.

## Invariant
**A real line's stored kind gives its train and its track through one table, and a kind the table doesn't know stops the build.** Nothing is worked
out from size, capacity, speed or stop spacing. Simpler (only setting Metro) would leave 27 monorail lines as trains.

No track rule row is added, changed or removed. R109 (only train, high-speed and tram track join one another) already covers it.

## The table (measured: all 63 shipped networks, 2,244 lines, from the net files on disk)

| Stored kind | Lines | Networks | Now | After |
|---|---|---|---|---|
| commuter | 1,054 | 44 | Train | Train |
| commuter with `hsr` | 9 | 1 (Taiwan) | High speed | High speed |
| metro | 699 | 62 | Train | Metro, same track |
| tram | 345 | 29 | Tram | Tram |
| light_rail | 110 | 32 | Train | Train |
| monorail | 25 | 13 | Train | Monorail, on monorail track |
| monorail, named Maglev | 2 | sha, chs | Train | Maglev, on maglev track |

- **Missing or unclear kinds:** none. Every line has one of these five.
- **light_rail stays Train.** The game has no light rail type, and the word covers Berlin's S-Bahn, London's DLR and Hong Kong's street lines alike.
  The mapped track under them says `light_rail` too, almost everywhere, so it doesn't settle which are trams.
- **Rubber-tired metro:** the data only says metro, so these become Metro. See "Not asked for".
- **Funicular, cable:** in no network. They stay unknown kinds, which stop a build.
- **Not available yet:** Metro, Monorail and Maglev reach players with 0.6. No line needs a stand-in until then: master no longer hides them (T-7795),
  and each version has its own frozen data, so the published 0.5 keeps its present files.

## What changes for a line
Measured: line counts, cars, platforms, levels, today's trip times. **Estimated:** all times, trains and costs after, from each type's speed, pull and
stop time on straight level track, applied to today's measured times. No game was run. "Trains" is at peak.

| | Lines | One way | Trains | Running cost |
|---|---|---|---|---|
| All metro lines | 699 | -3.5% | 13,690 to 13,194 | +16% a train-km |
| All monorails | 25 | +5.4% | 184 to 192 | same |
| Tokyo metro | 16 | -5.9% | 440 to 416 | +17% |
| Tokyo monorails | 5 | +3.7% | 28 to 29 | same |
| Chongqing metro | 15 | -0.3% | 288, same | +16% |
| Chongqing monorails | 4 | +5.4% | 33 to 35 | same |
| Paris metro | 20 | -7.2% | 504 to 470 | +15% |
| Shanghai maglev | 1 | 13 to 7 min | 7 to 4 | about double |

- **Some metros get slower:** 100 of the 699, 51 of them by over 5% and 26 by over 10%. They are airport and regional lines with long gaps, since
  Metro tops out at 100 km/h and Train at 140: Beijing Daxing Airport 19 to 25 min, Guangzhou 18 34 to 42, Hong Kong Airport Express 26 to 30.
  The stored kind says metro, so they stay Metro. 351 lines get over 5% faster.
- **Platforms and cars:** metros have 2-10 cars (limit 12) and the same station range as Train. Monorails have 2-4 (limit 6), and platforms of 60-80 m
  (range 40-120). One Tokyo station is 200 m because a train line shares it; the pipeline part separates them.
- **Curves and speed limits:** metros keep their track. Monorail track is capped at 80 km/h with a 30 m smallest curve (train track 25 m); real curves are
  traced at 100 m or more, so all fit. Maglev's smallest is 100 m.
- **Shared track:** commuter and metro share 18 pieces (Barcelona 6, London 12), fine on train track. Commuter and monorail share 2 pieces and a
  station in Tokyo (Tama Monorail and the Dobutsuen line), which monorail track can't do. Trams and light rail share with nothing else.
- **Levels:** 10 monorail patterns in 6 cities (Chongqing, Beijing, Busan, Changsha, Singapore, Tokyo) are below ground now, taken from whatever
  track was near. Monorail can't be. The pipeline part puts every monorail and maglev on a viaduct, one level up.
- **Money:** starting cash stays $10B and fares are unchanged. A six-car Metro costs $22 a train-km against $19. Monorail track costs the same to keep
  as train track at the same height. Maglev costs far more ($130k a km a day against $30k on a viaduct) and charges its own higher fare.
  Real networks are Sandbox only, so no edit is refused for money. The game buys missing cars unpaid as such a game opens.
- **Riders:** not measured. A Metro car holds 240 against 225, a monorail car 195, a maglev car 150. Expect small shifts with the trip times.

## Steps (sim part)
1. `params.rs`: `of_real_line` becomes the table: from a kind and its `hsr` flag to a track kind and a train type, or an error naming the kind. It knows
   the kinds above and `maglev`.
2. `realsave.rs` `main`, both paths (shared and not): cars, track kind and `pick` come from the table, with `pick` stored as the line is laid. The
   later loop that picks High speed for a line over half on high-speed track goes. Taiwan's nine lines share no piece with others (53 pieces,
   0 mixed), so they come out the same.
3. A piece of track takes the kind its lines agree on. Train and high speed or tram together stay train track, as now. A monorail or maglev with
   anything else stops the build and names the lines.
4. Refused pieces stop the build, where today they are only counted. No build in the logs on disk had one.
5. After the reload, each running line's train type is compared with the table's, and a difference stops the build. The log gets one count per type.
6. The three fleet fields go from `<id>_real_track.json` **in the pipeline landing**, whose `cmd_gamesave` is their only reader. Here they stay.
7. `joined_names.rs` `kind_rank`: `maglev` beside monorail.

## Does every line still run?
What could stop one: a monorail below ground, on a piece shared with trains, or with no room to turn back on its own track. Metro changes no layout.
- **How a build shows it today:** `realauto.py` `build_one` drops a line that doesn't run and builds again. `cmd_ship` holds a city only if a
  whole route name or a station went, so a lost branch or express passes silently.
- **The fix:** `save_service` and `lost_service` also count the lines under each route name, and a smaller count holds the city as a lost route does.
  T-8405's pipeline part asks for the same comparison, so it goes in that landing, once, in the file T-8395 moves them to.
- **If the rebuild comes before that:** the rebuild agent compares each city's running lines with its shipped save by name and ends, and ships
  nothing with a line fewer. No line falls back to Train to get through.

## Readers (grep on master)
| What | Read at | Owner after |
|---|---|---|
| `of_real_line` | `realsave.rs:281`, `:477`; tests `params.rs:1427-1430`, `joined_names.rs:130` | `params.rs` |
| `kind_rank` | `joined_names.rs:34` | itself |
| `fleet`, `fleet_fast`, `fleet_tram` | written `realsave.rs:884-886`; read `realnet.py:1522-1526` | gone with the pipeline part |
| a line's `kind` == tram | `realcorridors.py:176, 870, 891, 1198`; `realnet.py:1361, 1537`; `realshared.py:199` | unchanged except 891, 1198 and 1537 |

Edit time: none, all of this runs when a network is built. Derived state: none.

## Deletes
- `TrackKind::of_real_line(hsr, tram)`, replaced by the table.
- The "over half its length" High speed loop in `realsave.rs`.
- With the pipeline part: the fleet fields and their sums in `realsave.rs` and `realnet.py`.

## Tests and done
- `params.rs`: the four `of_real_line` asserts become one row per kind, plus an unknown kind refused.
- `joined_names.rs`: the existing test takes its track from the table.
- New in `real_finish.rs`, citing docs/architecture.md "Real networks": a metro, a monorail and a maglev line on their own track all run after a
  save and reload, each with its own type and its cars.
- By hand in scratch: `realsave` on Mexico City and Taiwan from the files on disk. Same running lines as the last build; Taiwan's high-speed lines
  the same. Tokyo must stop and name the Tama Monorail, until the pipeline part.
- `docs/architecture.md` "Real networks" gets the table.
- Done command: the crate's tests.

## Rebuild
**62 of 63 networks** (all but Melbourne, which has no metro or monorail). **Every file needed is on disk; nothing is downloaded.**
- 48 metro-only cities: `realsave` and `gamesave` again from the kept files.
- 14 with monorails: bei bus cai cho chs dua fuk kua osa sao sha shz sin tyo. Corridors again too; Shanghai and Changsha from the net step.
- Files: `artifacts/trainworld/scratch/t8248b/out` (42), `t8073b/out` (20), `t8215c/fixed` (Taiwan). Work in a fresh copy. Riyadh, Rome, Lisbon and
  Brussels have hand drops (`auto_<id>_drop.json`), which a full `build` deletes, so run their steps singly or after T-8395 keeps the list.
- Time: the last builds of the timed cities took 1.67 h on one core, of which `realsave` 1.1 h. The seven hand-made ones have no times. **Estimate
  1.5-2 h on one core, about 1 h on two**, after the live data run ends.

**With T-8405: one rebuild.** Both change `realsave.rs`, and its six cities (Rome, Lisbon, Stockholm, Brussels, Rio, Busan) are all in this list.
Order: this sim part, T-8405's sim part, T-8395, both pipeline parts, then the rebuild. Only the ship check above needs T-8395. If T-8405 is late for
0.6, rebuild for this alone and do its six cities later (minutes each).

Saves already started from a real network stay as they are. Their owners can pick Metro on a line's panel.

## What the player will see
In a new game on a real network, metro lines run Metro trains: quicker away from stops, a little more room, a little dearer to run. Most metro trips
get shorter, but a few long airport lines get slower. Monorails run on monorail track on viaducts, and the maglevs of Shanghai and Changsha run as
maglevs. Trams, ordinary trains and light rail are as before.

No new text in the game. One changelog line, for Anita to word:
"new games on real networks run Metro trains on metro lines, and monorails and maglevs have their own track"

## Not asked for
- Answered 12-30: "lets actually leave this as normal metro for now. see if anyone asks. the benefit is compatibility."
- **Rubber-tired metros:** should the real ones get the game's rubber-tired trains and track? The map data can't say which they are, so it needs a short
  hand list. From memory, to be checked against a source: Montreal, Sapporo, most of Mexico City, five Paris lines, three in Santiago.

## Estimate
Sim part 60-75 min for the builder (T-8240, also real networks, took 75 min from launch to landing). Pipeline part 75-90 min with its three trial cities.
Rebuild about 30 min of agent time beside the machine time.

## Production files
- `trainworld/sim/src/bin/realsave.rs#main`
- `trainworld/sim/src/track/params.rs#of_real_line`
- `trainworld/sim/src/joined_names.rs#kind_rank`
- `trainworld/sim/src/real_finish.rs#tests`
- `trainworld/docs/architecture.md`

VERDICT: simplest

## Settled after the check (12-30, orchestrator)
- Done command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. The orchestrator's side runs `realsave` on Mexico City, Taiwan and Tokyo before the landing.
- A piece of track no line uses stays plain train track, as on master; it never stops a build.
- `pick` is stored only for the plain train family (Train, Metro, Intercity, High speed). Tram, Monorail and Maglev get their type from their track.
- Airport and regional metros stay Metro, the slower ones too.
