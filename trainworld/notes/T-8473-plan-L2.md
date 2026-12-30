# T-8473 landing 2: several real networks open as one game

Track lead's planner, 2026-12-30. Design: `real-network-join-design.md` "Joining". Before it: T-8472, landing 1. **Counted** = a script over the
63 shipped saves today, **read** = from the code, **guess** = neither. No game, build or test was run.
The window sends one network until landing 4, so this landing changes nothing a player sees.

## Where the design no longer fits
1. **`copy.rs` stays as it is.** The design split it in two. A network just read from a file already has plain ids from 0, so joining is adding an
   offset to each id. The model to follow is `save/frame.rs` `convert_frame`: read, change records, write, nothing worked out. The ordinary load then
   opens the result once.
2. **Save levels (missed).** A joined file has one level, and a load repairs by that level (`open_save`: 131, 133). The 63 files are all at 129
   (counted), so they join as they are. A set with mixed levels must be brought to today's level first (step 3 below).
3. **Cutting moves to after the load** (landing 3), so it needs nothing here.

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
   - Take `other` apart naming **every** field, no `..`, under `#[deny(unused_variables)]`, as `line_tables` (`net/service.rs`) does. A field added
     later then stops the build until someone says how it joins. That is the proof nothing is forgotten.
   - *Lists by node, edge, line, station, platform:* extended. `self`'s lists are first filled to full length, since some may be shorter
     (`line_phase`, ranks).
   - *Ids inside them* get that kind's offset: node, edge, line, station, platform, bundle (0 stays "none"), track end (`next_end`), line group (0
     stays "none"), pool spans (`off` only), path entries (edge field only; part, track and direction stay). Free lists too.
   - *One per network:* `next_line_number`, `next_bundle`, `next_end` = first id after both. `phases_placed` = either (a file without phases means all
     zero: 9 of 63). `rates_settled`, `rates_from_save`, `bundles_known`, `spreads_known`: true only if true in both.
     `rest_solved`: if only one has it, the other's weekend figures are copied from its weekdays, then true. Game-wide defaults (`rows_default`,
     `hours_default`, load table): the first network's; a line of `other` that followed a different default gets that value written on it.
   - *Worked out on load* (`dg`, lengths, prices, grid, masks...): named and left as `_`. The first network's origin and side are the game's.
   - *Flags for old saves* (`conns_old`, `ends_old`, `old_side_joins`...): equal, as both files come from one level. Not equal, or another
     `frame_kind` (all are Mercator, counted): Err.
2. **Running side, inside `append`.** If `other.right_hand != self.right_hand`: for each piece of two or more tracks read `ways(other's side)`, write them to
   the records, then `repair(own side)`. `set` stays as it is. Equal sides: nothing is touched. Singles store their own way already.
3. **`NetworkJoin`** (new `wasm/join.rs`): `new(open_first)`, `add(bytes, level) -> first line id` (throws with the reason), `bytes()`, `level()`. One
   part is held at a time. `open_first` true: each part is first loaded in a throwaway `TrackApi` at its own level and saved, so all are at today's
   level. The app passes true only if the parts' levels differ.
4. **`realJoin.ts`** (new, clock worker): `joinReal(parts)` gives `{ header, track, names }`. Header: the first part's, each of `FLEET_FIELDS` added up,
   `level` from the join. Every part passes `isThisWorld`. Names: station rows one after another (they match by name and place); line rows with the
   first line id added. A part without a names file adds none.
5. **`NewGameSpec`**: `real?: ArrayBuffer` and `names?` become `real?: RealPart[]`, `RealPart = { id, save, names? }`. Readers of `spec.real` elsewhere only
   ask whether it is there, so they stay. `NewGame.tsx` sends a list of one. `realId` stays the first network's id.
6. **`newGame`**: one part goes to `openSave` as its downloaded bytes, by today's code. Two or more go through `joinReal`, and `openSave` takes the
   already read `{ header, track }` in place of bytes. No second path below that line.

## What a player will find in a joined game (settled, for landing 4)
| Question | Rule | From |
|---|---|---|
| Two lines "1", same color | both keep name, color and symbol; nothing is renamed | read: names needn't differ |
| Order in lists | the order the regions were picked | offsets |
| New line's number | after the highest of all | `next_line_number` |
| Touching networks | nothing drawn across. Closest: Hong Kong-Shenzhen 484 m, Osaka-Nagoya 4.2 km, Shanghai-Suzhou 4.4 km, Guangzhou-Shenzhen 17 km (counted; no other pair within 30 km) | design |
| Same place twice | can't happen once Taipei's and Kaohsiung's own entries go (landing 4) | counted |
| Left and right | each keeps its own tracks' directions; the first region's side is the game's and decides new track on open ground | landing 1 |
| Trains | each network keeps its settled numbers: nothing it shares track with was added | read |
| Buses | one switch a game, from the start city. No shipped save has a bus (counted) | read |
| Money, difficulty, goals | as one network: sandbox, start cash, no loan, nothing earned | `openSave` |
| Date | 07:00 in the first picked region; other zones run on their own local time as in any game | `startClock` |
| Game name | the first region's, as today | `newGameName` |

## All networks at once (counted from the 61 files)
| | One, middle | Tokyo | Tokyo + Osaka + London | All 61 |
|---|---|---|---|---|
| Download | 36 KB | 224 KB | 663 KB | 3.4 MB, names 1.2 MB more |
| Stations | 330 | 1,933 | 4,561 | 28,033 |
| Lines | 20 | 133 | 461 | 2,223 |

- **One at a time already:** downloads, reading and appending; one file is in memory beside the result. Demand is solved per cluster (stations within
  1 km, zones within 30 km), so far-apart cities add up and don't multiply. Only the four pairs above share a cluster.
- **Grows with the total:** the load's one working-out of the network, masks and terrain, every list and map layer, and rounds over all lines in a
  settle. Loading them one by one would repeat the first part of it, so one load is right.
- **Grows faster than the total:** the table of trips between places goes with the square of the places reached (T-2136). That is the likely wall for
  all 61. The memory check guesses 1.9 GB for a solving worker holding everything (its limit is 3.5), so it would let the game open.
  Over 3.5 any game is refused today, since a worker can't hold more than 4. All 61 stay under it.

## If real networks are rebuilt with other train numbers
Nothing changes here: trains, rates and phases are copied. The rule to keep: rebuilt files ship at one level, or step 3's extra load is paid by every mix.
`realnet.py resave` brings the rest to the same level. (`diag-trains-line-ends-2026-12-30.md` did not exist yet.)

## Edit time and state
No edit path changes. State: none saved. Deletes: `real: ArrayBuffer` and top-level `names` in the spec.

**Builder:** Astra, 70-100 min (guess; `append` is most of it). After T-8472 and landing 1, since both share files. `realsave.rs` is t8470's: start once it has
landed. **Stop and ask** if a field has no clear rule, or an old expectation would change.
**VERDICT: simplest that works.** Rejected: splitting `copy.rs` (hash maps, blueprint rules); one `TrackApi` per network (every reader would need to know).

## Tests
- Rust, new `sim/src/real_join.rs`: `appending_to_an_empty_network_changes_nothing` (same `encode` bytes); `joined_networks_keep_every_line` (two scenes with the
  same ids and names, opposite sides, a group, a daily schedule, a ring: each line's path, stops, trains, phases, directions as alone).
- `realsave --join <a> <b> ... [--each]`: joins files, loads once, compares every line's path, round trip, trains and stops with its network loaded alone. `--each`: every file
  appended to an empty network writes the bytes it writes when read alone. Orchestrator at landing: `--each` over 63, then all 61 joined.
- App, new `realJoin.test.ts`: `one_network_opens_its_own_bytes` (the array handed to `openSave` is the downloaded one, `NetworkJoin` never called): **this is the
  proof that one picked network is today's game**. `names_and_fleets_join`: line rows shifted, fleets added.
- One game run: `t3225-real-load.mjs <url> bru`, same line and station counts as master. The timing run waits for landing 4, the first way to start a mix.

## Production files
- `trainworld/sim/src/track/net/append.rs`
- `trainworld/sim/src/track/net.rs`
- `trainworld/sim/src/track/wasm/join.rs`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/real_join.rs`
- `trainworld/sim/src/lib.rs`
- `trainworld/sim/src/bin/realsave.rs#main`
- `trainworld/app/src/workers/realJoin.ts`
- `trainworld/app/src/workers/saveFile.ts#NewGameSpec`
- `trainworld/app/src/workers/clockSaveOpen.ts#newGame`
- `trainworld/app/src/workers/clockSaveOpen.ts#loadGame`
- `trainworld/app/src/workers/clockSaveOpen.ts#openSave`
- `trainworld/app/src/ui/NewGame.tsx#NewGameSheet`
- `trainworld/docs/architecture.md`
- `trainworld/docs/code-map.md`
