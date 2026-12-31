# T-8473 landing 2: several real networks open as one game

**First step of this landing (orchestrator, 12-30 night): two rows of landing 1's table still fail in a game that holds networks of both sides**, which joining makes possible. Opus's third look, `artifacts/trainworld/review/t8473-T-8473-code-written-20261230205042499899-opus.md`:
1. *Drawing on from a double the player reversed.* `carry_run` (world/reroute.rs 566) asks `side_near` for the source's side after the new run is laid, and the walk reaches the new piece first, so it gets no mark. Read the side before the run is laid, or skip the run's own pieces; `with_flyovers` calls the same function.
2. *One Add a track over a left-hand and a right-hand double joined end to end.* `segment_ops` (wasm/crossings.rs 485, 504) and `station_add_ops` (addtrack.rs 730) compare every piece with the first one's side. Compare each piece with its own side from before the edit.
One test each, seen failing first.

Track lead's planner, 2026-12-30. Design: `real-network-join-design.md` "Joining". Before it: T-8472, landing 1. **Counted** = a script over the
63 shipped saves today, **read** = from the code, **guess** = neither. No game, build or test was run.
The window sends one network until landing 4, so this landing changes nothing a player sees.

## Where the design no longer fits
1. **`copy.rs` stays as it is.** The design split it in two. A network just read from a file already has plain ids from 0, so joining is adding an
   offset to each id, as `save/frame.rs` `convert_frame` does its work: read, change records, write. The ordinary load then opens the result once.
2. **Save levels (missed).** A joined file has one level, and a load repairs by that level (`open_save`: 131, 133). The 63 files are all at 129
   (counted), so they join as they are. A set with mixed levels must be brought to today's level first (step 3 below).
3. **Cutting moves to after the load** (landing 3).

## The order, from picked regions to a running game
| Step | Thread | Player sees |
|---|---|---|
| 1. Download each network's save and names, all at once | page | Start is busy, the sheet stays (today) |
| 2. Send the list to the clock worker, `newGame` | page | loading card, "real network" (today) |
| 3. Join: read one file, append it, let it go, next. Skipped for one network | clock worker | the same card |
| 4. `openSave` from there on: zones start downloading, load, clock | clock worker, then demand workers | today's steps |

A failure in 3 is a failed open: back to the start menu, no empty slot, as today. No new string and no limit or warning (her call).
## The model
**Invariant: a joined network is each network as its own file has it, with an offset on every id. Nothing is matched, merged, moved or worked out.**

1. **`Network::append(&mut self, other: Network) -> Result<u32, String>`**, new `net/append.rs`; returns the first line's new id.
   - Take `other` apart naming **every** field, no `..`, under `#[deny(unused_variables)]`, as `line_tables` (`net/service.rs`) does. The stored
     structs inside are taken apart the same way, each with a small shift function in its own file where its fields are private. A new field then
     stops the build until someone says how it joins. The encoder proves the ids (Tests).
   - *Lists by node, edge, line, station, platform:* extended. A list of `self` that is short is first filled to full length with what its readers take for a
     missing entry (empty in both stays empty): 0 for `line_phase` and the ranks, 0.5 for `line_split`, the line's weekday value for `line_phase_rest` and `line_split_rest`.
   - *Ids, by kind* (offset = `self`'s count; 0 or `u32::MAX` meaning "none" stays):
     | Kind | Where it is stored |
     |---|---|
     | node | `edge_a`, `edge_b`, `stops`, `Station::nodes`, `Platform::node`, `links`, `apart`, `line_only`, `RunStop::node` and `serves`, `BlueprintNode::node`, `KeepLink::Station`, a bus route's `HandAt` stations (`stations_mut`), `move_plan` nodes and anchors, `load_table` |
     | edge | paths, `RoutedBack`, `TrackSpot::piece`, `PlatformAt`, `Push::piece`, `move_plan.edges`, `auto_turnbacks`, `loaded_crossovers`, `old_side_joins` (`edge << 1 | end`), waypoints |
     | line | `settle_kept`, `settle_kept_rest`, `held_rest_old`, `Move::other_line`, `load_table` rows |
     | track end (by `next_end - 1`) | `TrackRec::end`, `node_conns`, `BlueprintNode::ends` |
     | the rest | station, platform, bundle, building and kept-stop ids (`keeps`, `KeepLink::Keep`), `stop_names` places (`BusRoute::marks`, `HandStop::mark`), pool spans (`off`), free lists |
     | group, rank | by `self`'s highest: `line_group` and `line_group_outer` together; `line_rank`, `node_rank` |
     | mixed | `move_plan.off`: even = `node << 1`, odd = `edge << 1 | 1`. In a path entry only the piece moves; part, track and direction stay |
   - *`load_table`* is by line and station, and `encode` reads it for every file just read: `lines` is filled up and extended, `vias` and `stations` get new keys.
   - *One per network:* `next_line_number`, `next_bundle`, `next_end` = first id after both. `phases_placed` = either (a file without phases means all
     zero: 9 of 63). `rates_settled`, `rates_from_save`, `bundles_known`, `spreads_known`: true only if true in both. `rest_solved`: if only one has it, the
     other's weekend figures are copied from its weekdays, then true. `rows_default`, `hours_default`: the first network's; a line of `other` that
     followed another default gets that value written on it.
   - *Worked out on load* (`dg`, lengths, prices, grid, masks...): named and left as `_`. The game starts from the first file as read: its origin and side.
   - *Flags for old saves* (`conns_old`, `ends_old`, `axes_old`...): equal, as both files come from one level. Not equal, or another `frame_kind`: Err.
2. **Running side, inside `append`.** If `other.right_hand != self.right_hand`: for each piece of two or more tracks read `ways(other's side)`, write them to
   the records, then `repair(own side)`. `set` stays as it is. Equal sides: nothing is touched. Singles store their own way already.
3. **`NetworkJoin`** (new `wasm/join.rs`): `new(open_first)`, `add(bytes, level) -> first line id` (throws with the reason), `bytes()`, `level()`. One
   part is held at a time. `open_first` true: each part is first loaded in a throwaway `TrackApi` at its own level and saved, so all are at today's
   level. The app passes true only if the parts' levels differ.
4. **`realJoin.ts`** (new, clock worker): `joinReal(parts)` gives `{ header, track, names }`. Header: the first part's, each of `FLEET_FIELDS` added up,
   `level` from the join. Each part goes through the checks `openSave` makes on a file (`isThisWorld`, `isRetiredTrackFormat`, `save_unread`), moved
   into one function both call. Names: station rows one after another (they match by name and place); line rows with the
   first line id added. A part without a names file adds none.
5. **`NewGameSpec`**: `real?: ArrayBuffer` and `names?` become `real?: RealPart[]`, `RealPart = { id, save, names? }`. Readers of `spec.real` elsewhere only
   ask whether it is there, so they stay, but one: `clockClient.ts` 515 hands `game.real` over to the worker without a copy, so it must list each part's `save`.
   `NewGame.tsx` sends a list of one. `realId` stays the first network's id.
6. **`newGame`**: one part goes to `openSave` as its downloaded bytes, by today's code. Two or more go through `joinReal`, and `openSave` takes the
   already read `{ header, track }` in place of bytes, and the names as an argument, as `fresh.names` goes. No second path below that line.

## What a player will find in a joined game (settled, for landing 4)
| Question | Rule | From |
|---|---|---|
| Two lines "1", same color | both keep name, color and symbol; nothing is renamed | read: names needn't differ |
| Order in lists, new line's number | the order the regions were picked; after the highest of all | offsets |
| Touching networks | nothing drawn across. Closest: Hong Kong-Shenzhen 484 m, Osaka-Nagoya 4.2 km, Shanghai-Suzhou 4.4 km, Guangzhou-Shenzhen 17 km (counted; no other pair within 30 km) | design |
| Left and right | each keeps its own tracks' directions; the first region's side is the game's and decides new track on open ground | landing 1 |
| Trains | each network keeps its settled numbers: nothing it shares track with was added | read |
| Buses | one switch a game, from the start city. No shipped save has a bus (counted) | read |
| Money, difficulty, goals | as one network: sandbox, start cash, no loan, nothing earned | `openSave` |
| Date, game name | 07:00 in the first picked region, and its name; other zones run on their own local time | `startClock`, `newGameName` |

## All networks at once (counted from the 61 files)
| | One, middle | Tokyo | Tokyo + Osaka + London | All 61 |
|---|---|---|---|---|
| Download | 36 KB | 224 KB | 663 KB | 3.4 MB, names 1.2 MB more |
| Stations | 330 | 1,933 | 4,561 | 28,033 |
| Lines | 20 | 133 | 461 | 2,223 |

- **One at a time already:** reading and appending; one file is in memory beside the result. Demand is solved per cluster (stations within 1 km, zones
  within 30 km), so far-apart cities add up and don't multiply. Only the four pairs above share a cluster.
- **Grows with the total:** the load's one working-out of the network, masks, terrain, map layers, and settle rounds over all lines.
- **Grows faster:** the table of trips between places, by the square of the places reached (T-2136): the likely wall for all 61. The memory check
  guesses 1.9 GB for a solving worker holding everything; any game over 3.5 is refused today, so all 61 would open.

**Real networks rebuilt with other train numbers (T-8486):** nothing changes, as trains, rates and phases are copied. Ship rebuilt files at one level
(`realnet.py resave` brings the rest along), or every mix pays the extra load of step 3.
**Edit time and state:** no edit path changes, nothing new saved. Deletes: `real: ArrayBuffer` and top-level `names` in the spec.
**Builder:** Astra, 80-120 min (guess; `append` is most of it). After T-8472 and landing 1, since both share files. `realsave.rs` is t8470's: start once it has
landed. **Stop and ask** if a field has no clear rule, or an old expectation would change.
**VERDICT: simplest that works** (`T-8473-check-L2.md` agrees). Rejected: joining inside the save code. The writer does map every id through one table, but the
reader reads plain numbers in about 60 blocks, each its own way; so the writer is used as the proof, not the tool. Also: splitting `copy.rs` (hash maps, blueprint rules); one `TrackApi` per network (every reader would need to know).

## Tests
- Rust, new `sim/src/real_join.rs` (comment `docs/architecture.md` "Real networks"):
  - `every_stored_id_moves`: append a network to `blank_like(other)`: its flags, side and origin, with as many **dead** nodes, edges, lines, stations, platforms, kept
    stops and buildings as `other` has, and as many empty `stop_names`. `encode` numbers live things from 0, so the bytes must be exactly `other`'s. An id left
    unmoved points at a dead one and changes them. Run it on `save/tests.rs` `sample()` and the fullest test scenes. `blank_like` is native only.
  - `joined_networks_keep_every_line`: two scenes with the same ids and names, opposite sides, a group, ranks, a daily schedule, a ring. Each line's path,
    stops, trains, phases and directions as alone. It also covers what the save writes as it is: track ends and groups.
- `realsave --join <a> <b> ... [--each]`: joins files, loads once, compares every line's path, round trip, trains and stops with its network loaded alone. `--each`: the
  same-bytes check above on each file, any save, listing which `BLOCKS` were met. A worker can only build it (`agent_cargo.py cargo build --bin realsave`);
  **the orchestrator runs it at landing**: `--each` over the 63 and the two player saves (buses, groups, buildings), then all 61 joined.
- App, new `realJoin.test.ts`: `one_network_opens_its_own_bytes` (the array handed to `openSave` is the downloaded one, `NetworkJoin` never called): **this is the
  proof that one picked network is today's game**. `names_and_fleets_join`: line rows shifted, fleets added.
- One game run: `t3225-real-load.mjs <url> bru`, 36 lines and 580 stations, as in its file (T-8472 already moved this check to the new window). The timing run waits for landing 4, the first way to start a mix.

## Production files
- `trainworld/sim/src/track/net/append.rs`
- `trainworld/sim/src/track/net.rs#top`
- `trainworld/sim/src/track/tracks.rs#top`
- `trainworld/sim/src/track/circuit.rs`
- `trainworld/sim/src/track/wasm/join.rs`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/real_join.rs`
- `trainworld/sim/src/lib.rs`
- `trainworld/sim/src/bin/realsave.rs#main`
- `trainworld/app/src/workers/realJoin.ts`
- `trainworld/app/src/workers/saveFile.ts#NewGameSpec`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts#newGame`
- `trainworld/app/src/workers/clockSaveOpen.ts#loadGame`
- `trainworld/app/src/workers/clockSaveOpen.ts#openSave`
- `trainworld/app/src/ui/NewGame.tsx#NewGameSheet`
- `trainworld/docs/architecture.md`
- `trainworld/docs/code-map.md`
