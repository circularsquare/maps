# T-8494: select some tracks of a bundle and make only those high speed

Track lead, 2026-12-30. Replaces the six landings that split a bundle (`git show 013de5da3:trainworld/notes/T-8494-plan.md`). **Read** = from the code on master, **run** = a WASM run, **guess** = neither. Checked (`T-8494-check.md`), its points are in: it found about 25 more readers, so the size went from 700 to 950 lines.
First half (more types to rebuild as): `T-8493-plan.md`.

Her words, 12-30: "ideally we should be able to rebuild like just one track as a different rail type out of a bunde, or just two. this can split the bundle into separate bundles if we can't handle bundles with multiple track types."
"currently theres no way to lik select 2 parallel tracks of a quad track for instance. ideally by shift clicking in the map we should be able to expand the selection of tracks in a bundle so that we can like rebuild 2 tracks of a quad as high speed, for instnace."

## 1. The judgement

**There is a smaller model: one piece can hold ordinary and high-speed tracks together.** Three landings, about 950 lines (guess), in place of six and about 2,100. It gives two tracks of a quad and one track of a double by the same rule. Splitting was only
for "if we can't handle bundles with multiple track types", and for these two types we can.

**Why it is cheap (read).** Ordinary and high-speed track are the same kind of track in all but five numbers: top speed (160 or 320 km/h), price, upkeep (both 1.5 times), what ground and water add to the price, and the tightest curve (`params.rs` `REGULAR`, `HIGH_SPEED_TRACK`). They carry the same trains, join each other, and have the same
stations, platforms, levels, ramps and time between trains. So a mixed piece needs one more fact per track, read where speed, price and looks are worked out, about 45 places in sim and app. Stations, turns, crossovers, joints, directions and stops don't ask.
- **Speed limits per track exist:** a train's run already asks `track_limits(piece, track)`, and the route search asks for one track's time (`entry_d_time`).
- **No rail moves (run):** 1,265 pieces of two or more ordinary tracks made high speed in one rebuild each, in 5 saves: no rail and no height changed by more than 0.1 mm. `artifacts/trainworld/scratch/track-lead/t8494/hsr.mjs`.
- Splits, joins, copies and reversals of a piece carry each track's record along already.

| | Mixed piece | Six landings | Ordinary split with junctions at both ends |
|---|---|---|---|
| Two of a quad high speed | yes | yes | yes |
| One of a double | yes | yes, after four landings | no: two singles in a bundle don't turn trains (run, 3 trains/h or refused) |
| Crossovers between the parts | as today | landing 2, the largest unknown | none, or by hand |
| Stations | untouched | a second stop node, every line's stops renamed | the same work |
| New places to turn | none | hidden in 94 tests of a joint | one at each end of every stretch |
| Upkeep | each track its own | 11 to 20% more while apart | the same, for good |
| Lines (guess) | 950 | 2,100 | 1,000 or more |

**What it doesn't give**, and what a player does instead:
- **Tram, monorail, rubber-tired metro or maglev on some tracks of a bundle.** Those have other trains, stations and platforms. Remove the tracks and draw the new ones beside: that works today, one station across both (R14). Whole track to those types is T-8493.
- **Level, speed limit, Construct, Enable/Disable and Copy for some tracks.** She didn't ask for them. The buttons are greyed while only some tracks are picked. A speed limit per track could follow in the same way as the type; level could not.

If she wants those too, the six landings are the honest price. I wouldn't build them for this.

## 2. The model

**A piece is high speed if any of its tracks is. In a high-speed piece a track can be marked ordinary.** `TrackRec.ordinary: bool`.
- So everything about the piece as a whole keeps its one answer, the stricter: tightest curve 50 m, station upgrade prices, the search's fastest-possible bounds.
- **One form for each network:** all tracks ordinary makes the piece ordinary with no marks. All high speed has no marks. Set in one place, where a piece is stored (`net/edit.rs#set_edge`), so no edit, undo or load can leave the two out of step.
- `Network::track_kind(piece, track)` is the one reader. `edge_kind` stays for what the piece shares.
- A single track never has the mark. R2 (one to the limit), R55 (directions) and R109 (what joins what) are untouched.

**Money: each track pays its share at its own type's rate.** A quad costs 1.8 of a double (`tracks_share`), so a track is 0.45. Two of four high speed: 0.9 x 1.5 + 0.9 = 2.25, against 1.8 and 2.7. Rebuilding pays for the changed tracks only: two and then the other two cost what four cost at once.
A station on the piece pays when the piece itself turns high speed or back, as today, so not again for the second pair.

## 3. Landing 1: selecting (app, about 200 lines, guess; Sonnet)

- Click track: all tracks there. Click again: the one under the pointer. As today.
- **With one or more tracks picked, Shift+click another track of the same bundle: it is added. Shift+click a picked one: it goes.** Along a longer selection this follows that track through all the selected track, as clicking an arrow in the panel's picture does.
- Shift+click further along the line: every picked track is extended to there (today only one can be).
- With all tracks picked, Shift+click works as today: it adds or takes out the whole place. Adding the last missing track makes it "all tracks" again.
- The panel's picture shows every picked track bold. Its own Shift+click keeps meaning one-way or two-way.
- Direction and Remove act on all picked tracks. **The other buttons are greyed while a piece is only partly picked**, with the hover "Select all tracks to change this". Today they change the whole piece without saying so.

Today a selection holds one track per piece (`blueprintPick.ts#unionPicked`), and Shift+click on a selected piece takes the whole piece out (`blueprintBox.ts#shiftAdd`).

## 4. Landing 2: ordinary and high-speed tracks in one piece (sim, about 500 lines, guess; Opus)

1. `tracks.rs`: the mark; the one form in `set_edge`. `corridor.rs` (423): two pieces become one only where the marks match, track by track. **Add a track** gives the new track the type of the one it is laid beside.
2. **Speed:** a track's cap is its type's. `service/build.rs` (186), `spread.rs#track_limits`, `d_time`, `entry_d_time`, `entry_time` (`derived.rs`), `paths.rs#piece_time`, `derive.rs` (149, 245), `stubturn.rs` (456), `wasm/money.rs` (388-403, why a train is held to its speed), and the speed labels: `wasm/snapshot.rs` (229, 753), `wasm/draw.rs` (1016), `wasm/move_plan.rs` (698).
   - `edge_time` stays the high-speed time. The ordinary time is kept beside it only for pieces with a mark, written and cleared where `edge_time` is, so other networks do the same work as today.
   - **A piece cut by a station has a time per part** (`derived.rs` `window_parts` 201, `derive_parts` 272, `check_blueprint_nodes`), one for all its tracks. On a mixed piece each track's part gets its own.
   - A mixed double draws its two tracks apart (`draw.rs#per_track`), so each has its own label and look.
3. **Reroute:** `world/impact.rs` (168) asks whether a piece got faster by its type. It asks each track, else making the second pair high speed would leave lines where they are.
4. **Crossovers** inside a mixed piece (`wasm/manual_crossover.rs` 72, `wasm/crossovers.rs` 203) take the slower type of the two tracks they join (`TrackKind::slower`), so one between two ordinary tracks is laid and priced as ordinary.
5. **Money:** one function gives a piece's built and planned share by type. It is used by `price_at`, `edge_price` and `price_of_fit` (`net/edit.rs`), `built_edge_cost`, the Construct and quote rows (`net/costs.rs`), upkeep (`wasm/money.rs` 689), `rebuild.rs#stretch_price`, `addtrack.rs` (531), `compile.rs` (583) and `spread.rs` (1914).
   A quote row per type, as for two pieces.
6. **The edit:** `set_edges_kind` and `rebuild_pieces` take the tracks of each piece (none: all). Some tracks only between ordinary and high speed, else refused; the app doesn't offer it. In `rebuild.rs`, `retyped` (1035) compares tracks, and `full_price` charges the changed tracks' shares where today it takes the whole piece.
   A planned track on built track keeps its type until Construct. A line stays on the platforms the player picked; automatic stops take the quickest route, as after any edit.
7. **To the app:** one flag per track row (`polylines.rs#rail_rows`) and one mask of ordinary tracks per piece beside `hsr_edges` (`wasm/kept.rs`, `workers/stateRows.ts`, `stateRowsParts.ts`, `protocolState.ts`).
8. **Save:** a new optional block in `BLOCKS` (`save.rs`, `save/blocks/late.rs`) that writes nothing where no track is marked. **Not in the piece's own record** (`encode.rs#body_at`), which would raise the body level and change every save. Old saves convert to nothing new. `save-levels/T-8494.level` names the block, as an older game can't read it.

**First step, before the rest:** the mark, `track_kind` and the speed readers, on a quad with a line on each pair. Stop and ask if a route, stop or direction differs from the same quad all high speed other than by time.

## 5. Landing 3: the buttons and the look (app, about 250 lines, guess; Sonnet)

- With some tracks picked, Train and High speed are live. Tram and T-8493's types are greyed with the same hover.
- The map and the panel's picture draw each track in its own type's look (`networkEdges.ts`; `isApart` true for a mixed double, else it draws as one high-speed stroke). A high-speed line's white middle shows only on its high-speed tracks (`networkLines.ts#hsrEdge`).
- **A new line on the ordinary tracks doesn't get high-speed trains:** `clockEdits.ts#hsrShare` counts the line's own tracks.
- **Hiding High speed in Modes** leaves a mixed bundle on the map while Train shows, and the other way round (`visibility.ts`, `lineVisibility.ts`, `modesHeld.ts`).
- The panel with two of four tracks picked (`TrackInspector.tsx#OneTrackPanel` takes one track today): the same panel, its title with the tracks' count, direction for all of them. Speed and limit rows (`PieceLimit.tsx`) show the picked tracks' own type.
- Upkeep and price by the same shares: `regionRules.ts#edgeUpkeepAt`, `trackPrice.ts#trackUpkeepLines`, `regionMoney.ts`, `clockWordPieces.ts`. What the map shows before the sim answers (`pieceAhead.ts`) recolors only the picked tracks.

2 and 3 land in the same round.

## 6. Tests

- R1 has one free place: `wasm/edit_table_tests.rs` `tracks_of_two_types_in_one_piece` (new). Rows: a double with one track high speed, a quad with the middle two, a quad with one. Each: rails, heights, directions, stops and crossovers as before; trains on the high-speed track are timed as on an all high-speed piece and on the ordinary
  one as before; price and upkeep are the shares above; two and then the other two equal four at once, saved bytes included; and back again gives the network from before; save and load; the piece split by a station and joined again.
- The route search takes the high-speed pair where both lead there and no platform is picked.
- After the second pair changes, a line on it is timed at the new speed without another edit. A crossover between two ordinary tracks costs what it did. A station pays once.
- Real saves: every one loads and saves to the same bytes as on master.
- `edit-work.mjs` typical, then big, once: no more work on networks without marks.
- One game run for landing 1 (a quad, two tracks picked, Remove leaves the other two), one for landings 2 and 3 (her example on a built quad with a station, laid with `play.mjs`; if two runs don't give that shape, stop and say which). Two pictures.

## 7. Player text

| Key | Where | New |
|---|---|---|
| `trackInspector.shiftTip` | hover of the track's name | unchanged: "Shift+click to add to selection.", now true for single tracks too |
| `blueprint.wholeOnly` | hover of a greyed button while some tracks are picked | Select all tracks to change this |
| `trackInspector.mixedTrain` | panel title of a piece with both types | Train and high-speed track |

Changelog, area track: "Shift+click to select more tracks of a bundle"; "rebuild some tracks of a bundle as high speed, or back".
Wiki: `levels-and-tunnels.md` (price of a mixed bundle), `train-speed.md` (the cap is each track's own). Docs: `track-and-service.md` "High-speed track", `ui-building.md`.

## 8. Production files

Landing 2 (landing 1 is on master since 12-31, 3a75b0a2f):

- `trainworld/sim/src/track/tracks.rs#*`
- `trainworld/sim/src/track/derived.rs#*`
- `trainworld/sim/src/track/addtrack.rs#*`
- `trainworld/sim/src/track/compile.rs#*`
- `trainworld/sim/src/track/cost.rs#*`
- `trainworld/sim/src/track/stubturn.rs#*`
- `trainworld/sim/src/track/service/build.rs#*`
- `trainworld/sim/src/track/net/edit.rs#*`
- `trainworld/sim/src/track/net/corridor.rs#*`
- `trainworld/sim/src/track/net/costs.rs#*`
- `trainworld/sim/src/track/net/derive.rs#*`
- `trainworld/sim/src/track/net/paths.rs#*`
- `trainworld/sim/src/track/net/spread.rs#*`
- `trainworld/sim/src/track/save.rs#*`
- `trainworld/sim/src/track/save/blocks/late.rs#*`
- `trainworld/sim/src/track/world/impact.rs#*`
- `trainworld/sim/src/track/wasm/crossovers.rs#*`
- `trainworld/sim/src/track/wasm/manual_crossover.rs#*`
- `trainworld/sim/src/track/wasm/move_plan.rs#*`
- `trainworld/sim/src/track/wasm/polylines.rs#*`
- `trainworld/sim/src/track/wasm/kept.rs#*`
- `trainworld/sim/src/track/wasm/links.rs#set_edges_kind`
- `trainworld/sim/src/track/wasm/rebuild.rs#*`
- `trainworld/sim/src/track/wasm/money.rs#*`
- `trainworld/sim/src/track/wasm/snapshot.rs#*`
- `trainworld/sim/src/track/wasm/draw.rs#*`
- `trainworld/sim/save-levels/T-8494.level` (new)

### Files of landing 3
- Landing 3: `trainworld/app/src/map/networkEdges.ts`, `networkLines.ts`, `game/rebuild.ts`, `game/blueprintPick.ts#kindPicked`, `game/regionRules.ts#edgeUpkeepAt`, `ui/Blueprint.tsx`, `ui/TrackPicture.tsx`, `ui/inspector/TrackInspector.tsx`, `ui/inspector/PieceLimit.tsx`, `workers/clockSnapshot.ts`, `workers/clockEdits.ts#hsrShare`, `workers/stateRows.ts`, `workers/stateRowsParts.ts`, `workers/protocolState.ts`, and the readers named in section 5

## 9. Order

Landing 1 after T-8473 landing 1 (`blueprintPick.ts`, `oneTrack.ts`). Landing 2 after T-8473 landing 1 and T-8493, which changes the numbers of `set_edges_kind` and `rebuild_pieces`. No waiting for T-8476, T-8460 or T-8487: the six landings needed them.

Goals: none further away. Track rules: none new, none changed.

VERDICT: simplest

## Settled mid-build, 12-31 06:25 (landing 2)
A station, the track it pushes aside and the road crossings on a piece are priced at the piece's type and paid once, when the piece itself turns; only the tracks are priced one by one. So step 5's change to `spread.rs` falls away. Two then two tracks of a quad cost the same as four at once.

## For landing 3 (seen on 8800, 12-31 06:35)
With two tracks of one piece picked by Shift+click, the edit bar still says "1 selected" (it counts pieces). Decide what it counts once tracks of one piece can be rebuilt apart.

## For landing 3, from landing 2's report (12-31)
Rebuilding a whole piece must take its planned tracks along: with the whole piece picked, a player who presses High speed expects every track to be high speed, as on master before landing 2. Landing 2 leaves a planned track's type alone (so quotes and charges cover built tracks only); landing 3 changes the planned tracks' type in the same press, free, as the blueprint's own type buttons do. With only some tracks picked, just the picked ones change, planned or built.
