# T-8715 plan: a one-way ring's trains count on the one track they run on
Written 2027-01-01 against master (4b35af83f) and T-8653's tree (`.tw-trees/ringway`), which lands first. Read from T-8653's Berlin proof build; nothing was built.
Scripts and output: `artifacts/trainworld/scratch/plan-8715/` (`b.py` loads, `e.py` packing, `f.py` the game's own loads). Check: `T-8715-check.md`, its gaps are worked in.

## What costs the trains: the double count, but in the packing, not the trim
- The cut is the planner's. `trim_lines` gives S41 x 0.81 (18.25 > 14.8) and S42 x 0.833 (> 15.2); the save runs 14.7 and 16.0. The game cuts nothing more.
- **Counting by direction in `trim_lines` alone changes nothing** (the function T-8653's notes name): both factors come out the same, because the track really is overfull by then.
- The fault is one step earlier. `pack` sees S41 and S42 as 1.46 of a double track, though each runs on its own track of it at 0.73. So it parts them and puts each with a two-way line.
  Worst is piece 812, 3.2 km between Hermannstraße and Tempelhof with two double tracks:

| Piece 812 | First double track | Second | Fullest track |
|---|---|---|---|
| Now | S41 + S47 | S42 + S46 | 1.11, so S41, S42, S46 and S47 are cut |
| By direction | S41 + S42 | S46 + S47 | 0.73, nothing is cut |

- The same happens with S85 between Schönhauser Allee and Frankfurter Allee (pieces 350-360, 1.01-1.08 full), which costs S85 17 percent.
- `e.py` repeats `pack` on the 67 Berlin pieces with a ring line (55 come out exactly as the plan has them; the others take their split from a neighbor, which it leaves out). By direction, no ring line, S46, S47 or S85 is cut. U9, S2, S25 and S26 keep their cuts: they don't meet the ring's fault.
- **The game has room for it.** With every line at what the map asks, five of its sections would pass 0.9 (0.93-1.02). All five are on the pieces above, where the ring stops sharing with S46, S47 or S85. The fullest place left is 0.87 (S42 + S46, piece 1460).

## The rule
**A line loads only the tracks its trains run on: a two-way line both tracks of a double track, a one-way line the one for the way it goes. A double track is as full as the fuller of its two tracks.**
Stored once: the seconds a train holds a piece (`s_of`) become two figures per line and piece, one for each way along it, 0 where the line doesn't run that way. A one-way line that passes a piece both ways (a loop on a stem: Dubai, Melbourne 35) has both.
Not simpler: halving a one-way line's trains gives S41 + S47 0.75 where the track has 1.11. Fixing only the trim does nothing. Naming S41 and S42 as a pair misses Hong Kong's 705 and 706.
Not needed: a new way to choose between double tracks. Spreading by "where it adds least" was tried and gives the same trains.

## What changes
1. `realcorridors.py#build`: `s_of` holds the two figures, from the directions in the line's path and its `one_way` mark. `load` adds up each way and returns the larger.
   `pack` and `inherit` test whether a group fits by the load of the double track **with the group on it**, where they now add two loads. For two-way lines that is the same sum.
   `occ` in the output stays one figure per piece, the larger.
2. `realcorridors.py#trim_lines`: each way is checked by itself and cuts only the lines that run that way.
3. `realshared.py#share` (platform tracks at a station): a move of a one-way line counts for its own way, the number of platform tracks comes from the fuller way.
   Each platform track's running total is kept per way too, so that where a station needs several, lines going opposite ways can still share one. A move that turns or ends there (an end missing, or both ends on one side) counts both ways, also on a one-way line.
   **This has to be in the same landing:** once S41 and S42 share a double track, each of the ring's stations would otherwise count up to 1.46 and get a second pair of platforms (the limit is 0.8).
4. `docs/architecture.md` "Real networks": the rule, one sentence where double tracks are described.

## Readers
| Thing | Where (master) | After |
|---|---|---|
| `s_of` | `realcorridors.py:912` made, `:916` `load`, `:1219` `occ`, `:1327` copied by `split_by_hand`, `:1349` `trim_lines` | owner `build`; the copy moves both figures as it is |
| `load` | `realcorridors.py:932, 973-988, 1032, 1045, 1068-1078, 1143, 1152, 1336` | follow by themselves; `:976-977` and `:1068-1069` take the joint load |
| `occ` | `realshared.py#track_model`, `#sections`; read by `share` and `fabric` | unchanged |
| `share` | `realshared.py:458` (`arms`), `:526` (`sided`) | both follow |
| `one_way` on a line | `realnet.py#build_lines` writes it (T-8653); `realsave.rs:264` | two new readers, both here |

(`s_of` at `realcorridors.py:363-384` is another variable, in `map_chains`.)
Left alone: `route_hops` (which kind of line has most trains on a chain, not how full it is); `fabric` (links inside junctions of over 8 ends: only Melbourne has any of the six, and too many links cost no trains); the two printed subway figures (`plat_max`, the 88 km/h one: New York has no marked line).

## Deletes
Nothing is replaced beside the old: the single figure goes, and no path for "unmarked" rings stays. 0 track rule rows added or removed. Nothing refused.

## What the player will see
In a new Berlin game after the rebuild, the Ring runs about every 3 minutes each way at the peak (S41 14.7 > about 18 an hour, S42 16.0 > about 18). S46, S47 and S85 can get up to a fifth more trains. About 19 km less double track is laid side by side.
Hong Kong's 705 and 706 share one double track in a few more places (about 1.4 km less track), with the trains they have. Melbourne, Lisbon, Istanbul and Dubai should hardly change. Saves already started don't change.
**Not asked for:** nothing.

Edit time: none, the pipeline only. Derived state: none kept; both figures are made once per plan.

## Tests (`test_realcorridors.py`, with `DoubleTrackTests`' helper, lines marked one way)
The file's `corridors` helper gives every line the stops 0 and 1 and fails when a test passes its own: let the test's win, so a line can run the other way.
- Two one-way lines in opposite directions, each filling 0.7 of a track: one double track, no line trimmed, one pair of platforms at a station they stop at.
- The same two in the same direction, and the same two unmarked: as on master.
- Two such lines and two two-way lines on a piece with room for two double tracks (piece 812's shape): nothing is trimmed.
- A one-way line that passes the piece both ways counts on both tracks, and one that ends or turns at a station counts both ways at its platforms.

## Done when
The worker writes its own comparison script in its own scratch folder (`artifacts/trainworld/scratch/<tree>/`): master's pipeline against its tree's, same extracts, one `realsave.exe` for both sides (this task doesn't touch `sim/`).
`scratch/ringway/proof.py` and `compare.py` are there to read as a pattern, not to run: they are tied to the ringway tree and compare with the code before T-8653, and a worker may not run scripts from there.
- Plans only (the corridors step, no save), tree against master in the same run: London, Osaka and Moscow, which have no marked line, come out identical. **Stop** if not.
- Builds of `ber hon mel`, master beside the tree: S41 and S42 within one train an hour of 18.25, every line runs, no capacity row, no line in the three more than one train an hour below master.
  **Stop and report** if the ring misses it: then something other than this cuts it, and the fullest sections in the new build's `ber_holds.json` name the place (`plan-8715/f.py` shows how to read them).
- Plans only for `ist lis dua`: list what differs.
- Gates and all pipeline tests. One changelog item, joined with T-8653's if that isn't out yet.

## Order
T-8653 > **T-8715** > T-8661 > T-8638 > T-8657 > T-8670 > the rebuild.
- T-8638 shares `realcorridors.py#build` and `test_realcorridors.py`, and measures how full mapped tracks are: it must read the per-direction load, so this goes first. T-8638 is the one that recounts: its planned new count, after T-8661, is made with this landed too.
- T-8657 (`real_finish.rs`) shares only `docs/architecture.md`, but Berlin is one of its proof cities. T-8661 shares only `docs/architecture.md`, so the two can be built side by side. T-8670 is a judgement of builds.

## Production files
- `trainworld/pipeline/realcorridors.py#build#trim_lines`
- `trainworld/pipeline/realshared.py#share`
- `trainworld/pipeline/test_realcorridors.py#corridors#DoubleTrackTests`
- `trainworld/docs/architecture.md`

## Estimate
About 40 lines and four tests. 75 minutes, 30 of them builds (Berlin took about 4 minutes a side, Melbourne 8). Close in size to T-8573 and T-8641 (30 and 58 lines). Gemini Neon; Sonnet would do too.

VERDICT: simplest
