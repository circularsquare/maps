# T-7631 plan: passing tracks end joined, and crossovers don't count as tracks

**Checked twice; the second (T-7631-check2.md) passes and confirms the crossover test used here.** Master's held-saves result on 12-24, at T-7558's landing (2fdff544d): 10 saves, 382 lines, 0 failures. T-7617 lands before this and may pin new routes: take its landing's result as the one to compare with.

By reading, 2026-12-24, against tree t7617 as it stands uncommitted (`addtrack.rs` and `net/conns.rs` there equal master). Start after it lands, and re-read the names below first. Nothing was run. Cause: notes/T-7631.md. Paths are under `sim/src/track/`. Budget row: sim. About 90 minutes for one agent (a guess).

## The rule

A passing track ends joined to the line, or at a bare track end. A count of tracks counts tracks lying side by side, so a crossover, or a branch starting on a rail already there, adds none.

**Added while building (orchestrator, 12-24):** T-7617 made drawn lines end on the rails, so `host_run` no longer saw a drawn single as a crossover. Fixed there, in the one owner (`HostRun::slant`; readers in `capacity.rs` and `wasm/polylines.rs`), so the count needs no rule of its own.

## One owner?

**None fits today, so one small helper is added and used by all three.** What exists:
- `corridor_step` (`net/corridor.rs`) steps past crossovers, but only between equal counts, never over a station, and also past single branches, where a new outer track would cut across the branch.
- `track_on_past_crossover` follows one track that is already joined. The new track isn't yet.
- `passes_beside_track` (`compile.rs`) asks whether a train can be overtaken, by direction. R82 ignores direction (a single into a double end station counts), so it can't answer the button.

**New: `Network::line_ports(n)`** in `net/corridor.rs`: `ports_at(n)` with crossovers left out. Nothing is stored. Where `ports_at(n).n` is 2 or less it returns that as it is, at no cost, so a crossover that is the only way on still counts. It must not test `node_ports[n].n`: a planned crossover's node has 1 there and 3 in `ports_at`.
**What counts as a crossover: `laid_crossover(q) && merges_tail(q) != Some(true)`**, both already in `compile.rs`. That is the shape where the shape finds one, else the stored mark, and never a tail merge (a single from double track onto the single track beside it), which is a real joint and stays counted. The stored mark `is_crossover()` alone was checked for each origin. It is right for automatic ones, the crossover tool, and ones drawn straight between two tracks of the line, planned or built (all through `crossover_single_data`). It falls short in three:
- Old saves: `mark_laid_crossovers` sets it, but in `wasm/saves.rs` that runs after the load's own count (`move_off_through_tracks`).
- A tail merge drawn straight (`drawn_tail_merge`): marked, though it isn't a crossover. `net/paths.rs` already has to exclude it the same way.
- A single drawn from a passing track's loose end to the line: not marked, since it goes through the ordinary route code. By mark alone the count stays 2 + 1 + 1 = 4 and the button goes out, which is this report. Different positions don't help, since each single starts at its passing track's own place.

Simpler options weighed: joining at the crossover's near end needs 39 m of bend, and crossovers can sit 1.5 to 5 m past a platform; storing "has passing tracks" on the station goes stale when track is edited.

## Steps

1. **Carry on past a crossover** (`addtrack.rs`). `segment_step` and `station_joint` take the `Ports` to read. The live walk (`station_stretch`) passes `line_ports`. `track_segment` and the old-save paths (`legacy_windows`, `station_joint_pieces`) pass `ports_at`, so they are unchanged. The reach starts again after the crossover's nodes, as it does after a joint now.
   - A planned crossover on built track is a blueprint node inside a whole piece, not a joint. Treat it the same, restarting the reach, and extend that piece's last window instead of adding a second. Test `t7389` compares the two forms and must stay equal. `store_joins` already joins new track to new track across a crossover's node.
   - No new refusal: if nothing past the crossover fits (another platform is close behind it), fall back to ending at the crossover, however near, joined or not by step 2's room rule. Today's `last_plain` fallback needs 20 m, so on its own it would refuse.
2. **Join at a branch** (`meet_across`). Drop "exactly one piece across". The new end joins what its neighbour joins on `line_ports`: the track that carries on, and a branch leaving that same rail. Where the neighbour fans out onto one piece, keep today's outermost choice. `line_ports` has its own indexes: match `node_ends` by piece end, not by port number.
   - **One room rule:** count the pieces across in `ports_at(node)`, crossovers included. One: join with no room test, as now. More than one (a branch, a split, or a crossover the tracks had to end at): join only where `end_room` at that end is at least `min_ramp_len` for the sideways distance (about 25 m for 4 m, 39 m for the 10 m of side platforms, on regular track).
3. **Too close to a branch: one outcome, Anita's.** Below that room, `meet_across` leaves the end unjoined, as now. Build this; it needs no answer. If she says refuse, `station_stretch` returns `PassingHere` on the same test at a branch only, so the quote is refused too.
4. **Count** (`compile.rs` `fed_by`). Walk by `line_ports`. The feed is the number of different sideways positions among the built (or planned) track ends across, `LEAD_M` apart, in place of the sum over pieces.
   - 4 tracks, then a double and a double branch on the same rails: 2 (was 4). Double into two singles: still 2. Quad into two doubles side by side: still 4. A node where a crossover was left out doesn't use up one of the walk's 4 steps (`PASS_REACH`), or two crossovers inside the passing tracks would hide where they join. Stop if the walk comes back to its first piece.

Every reader of `station_passing_state`: the station and Crowding panels (`wasm/upgrades.rs`), `passing_candidate`, Construct (`wasm/links.rs`, which moves stopping trains to new platforms), and loading saves from before T-7403 (`wasm/saves.rs`). All want the corrected answer.

## Her words, which pull both ways (notes/asks-log.jsonl)

- 12-14 (a-2026-12-14-72): "yes we can cause occasional refusals for add passing tracks. i think peopel can just add their own passing tracks in these cases"
- 12-15 (a-2026-12-15-26), on refusing at a branch or crossover the player built: "i dont like that exception. can we get rid of it?"
- 12-16 (a-2026-12-16-24), on making the button a plain Add a track: "i think these faetures we hve for passing tracks are helpful and desirable. lets keep them."
- 12-17 (a-2026-12-17-70): "i think its fine to refuse when stations are close together"

GOALS.md Track 4 begins "A track you draw is refused only in these cases:" and lists no branch. Her 12-15 answer was about that goal, so a refusal needs her yes naming Track 4 and a new line in it. Until then: "gap: a passing track beside a branch with no room stays unjoined", held by T-7631 and not written into the rules.

## What the player sees

| Near the platform | Now | After | Price |
|---|---|---|---|
| Plain track | Joined | Same | Same |
| Crossover | Stops there, unjoined | Runs on past it, then joins | Higher: more track. 598 m in place of 364 m in the test's layout, about 1.6x |
| Branch, with room | Stops there, unjoined | Stops there, joined | Same |
| Branch, no room (or a crossover with a platform close behind it) | Stops there, unjoined | Same; at a branch, no button if she says refuse | Same |
| Crossover laid inside passing tracks | Button goes out | Stays lit | Same |

The panel shows the new price before the click. A line with stops left on Auto may move to the passing platforms on Construct where the count was wrong before; that is the 0.5.1 behaviour reaching stations it missed.

**Saves:** a loose end already laid stays loose. Joining it would bend placed track (Track 1), and extending it past a crossover costs money. The player can delete those tracks and press the button again, or draw a single to join the end. On straight track that single has a crossover's shape, so the button stays lit (by reading; the test below proves it). Drawn with corners or on a curve it may not, and then it counts as a track, as now.

## Rules (docs/track-rules.md, no new row)

- R97: "Add a track lays along a station's platform to R74's reach, past crossovers, and joins the line at a branch, count, kind or way change, platform, slope or end." (29 words)
- R82: "A station already has passing tracks and cannot add more when at least one side continues and each continuing side, crossovers aside, feeds fewer tracks than the station has." (29 words)
- docs/track-and-service.md: "Passing tracks" (a crossover no longer ends them) and "Passing tracks inherit joins only where one piece lies across".

## Changed expected results, for approval

`check_passing_obstacle` in `wasm/offset_tests.rs`:

| Case | Old | New | Why |
|---|---|---|---|
| Crossover 30 m out | four tracks end 30 m past the platform | 264 m | 30 to the crossover, 100 along it, then the full 134 m reach (the test's own `left`) |
| Crossover 250 m, branch 250 m | 134 m | 134 m | Beyond the reach |
| Branch 50 m | 50 m, joins unchecked | 50 m, joined | Room for the 39 m bend |
| Branch 30 m | 30 m, joins unchecked | 30 m, unjoined | Too close. Refused if she says so |

Measure the four-track stretch by position, since it now spans several pieces. The function also gains, except at 30 m from a branch: every new track end joined, state 1, and 2 after Construct. At 30 m, then draw a single from each loose end to the line: state 1. Also one tail merge beside a double station: state 0, as now. Rename the crossover test to `t6579_passing_tracks_end_joined_past_crossovers`, in R97's row too.

## Checks

1. `agent_cargo.py test --full` (it moves platform picks). A different result in any other test: stop and report. This also covers price quoted equals price charged, and placed rails don't move (`lay_passing` asserts both).
2. `agent_cargo.py wasm`, then `held-saves.mjs` on the tree: R82's answer can change old-save loading. Master's result isn't known (nothing was run). If anything moves, run held-saves on master first, and only what master doesn't show is ours. List each route change with its station; never re-pin.

No game run and no benchmark: the added work is one crossover test per extra piece at junctions a station reaches. Strings: none. Changelog (track, `--fix`): "fixed passing tracks left unjoined next to a crossover or branch". Goals: Track 1, 2 and 8 no further away; Track 4 only if refusing is chosen.

## Production files

sim/src/track/addtrack.rs
sim/src/track/compile.rs
sim/src/track/net/corridor.rs
