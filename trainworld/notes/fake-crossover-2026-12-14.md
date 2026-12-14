# The diagonal left by deleting tracks from a wide piece (her 12-14, 8800 at f2c471673)

Her words: "i made a 6 track and then deleted two of them. it made a diagonal fake crossover that i cant select!"

Read-only diagnosis. No save: the newest file in Downloads is Seoul, 12-14 9:30 AM, and nothing there is from the
afternoon. Reproduced instead on 8800's own simulation build (`.tw-snap/trainworld/app/src/wasm/track`, f2c471673) run
in Node on one core, without a browser.

## What happens
Two 6-track strokes end to end, then the two right tracks of the south piece deleted (`delete_tracks`, slots 4 and 5).
Offsets in metres left of travel, going south:

| | tracks | links drawn at the joint |
|---|---|---|
| before | north 10 6 2 -2 -6 -10, south the same | none |
| after | north unchanged, south 10 6 2 -2 | one, from -10 to -2: the outermost loose end to the outermost track left |

That is her picture. A line between one-track stations (tracks made two-way, automatic crossovers off) shows what
trains can do:

| from north track to south track | before | after |
|---|---|---|
| 10 to 10, straight on | runs | runs |
| 6 to 6, straight on | runs | refused, needs crossovers |
| 2 to 2, straight on | runs | refused, needs crossovers |
| -2 to -2, straight on | runs | refused, needs crossovers |
| -10 to -2, the diagonal | refused | **runs** |

So the simulation has the link, and the delete also disconnects three of the four tracks that look untouched. A line
already running straight on there (track 2) is broken by the delete, on blueprint and built track. Undo restores it.

## Why
1. A stroke drawn on from a loose end stores no track pairs at the joint: `pair_route_ends` (`wasm/route.rs`) skips a
   node with fewer than two piece ends. An added point (`add_point`) gives the same result.
2. A joint with no stored pairs is worked out again each time by `Auto` (`net/conns.rs` `pair_window`). Equal counts
   join one to one, which is right.
3. `delete_tracks` goes to `plan_removal` and `post_split_removal_ops` (`wasm/links.rs`), which drops the tracks with
   `Tracks::without`. The kept rails stay in place. It stores pairs only at cuts it makes itself (`split_conns`), not
   at the piece's own ends.
4. The joint is now 6 against 4, so `Auto` uses its fan: the 4 are centred on the 6 and the extra track on each side
   merges into the outer one. North slots 0 to 5 join south slots 0 0 1 2 3 3. It counts slots and ignores where the
   rails lie, so every straight track but the first is joined to its neighbour. Most of those joins run opposite ways,
   which leaves one drawn link.

**Makes it:** `Network::pair_window`, its "wider piece ends" half, read through `connector` by `compile_node`.
**Draws it:** `Network::leads_at` (`ends.rs`), `lead_into` (`wasm/polylines.rs`), `leadStrokes`
(`app/src/map/networkEdges.ts`). It is thin and has no blue because `rendererShaders.ts` skips the casing pass for these
links, and on blueprint track that pass is the blue rails. Nothing in that path dashes it; I did not explain the dashed
look. It can't be selected because it is a row of the joint, not a piece.

**Control.** Give the same joint stored pairs first (draw a single off it and delete that single), then delete the same
two tracks: no link, all four straight tracks run, and -10 to -2 is refused.

## Sibling cases (same build)
| Case | Result |
|---|---|
| 3 to 8 tracks, 1 or 2 outer ones deleted, either side, either piece | 0 to 3 links. The joint goes through the same fan every time, so a case with no link can still have wrong joins |
| The two middle tracks of 6 | no link drawn, same fan |
| Deleted one at a time | same as together |
| The same two deleted on both pieces | clean, the counts match again |
| Built track | same as blueprint |
| Undo | clean |
| Save and load | the link stays |
| Fewer tracks picked in the panel (`set_edges_tracks`: 6 to 4, 4 to 2, 6 to 3, 4 to 3) | same fault, 1 to 3 links |
| More tracks in the panel (4 to 6, 2 to 4) | no link drawn |
| Narrower or wider track drawn on (6 then 4, 4 then 6, 2 then 4, 4 then 2, 2 then 3, 2 then 6) | no link drawn |
| Deleting between stations of one piece | read only: the cut stores pairs by track, so it should be clean |

25 recent saves from Downloads: 16 have at least one link between two pieces of 2 or more tracks. Helsinki day 121 has 6,
day 106 (before T-6150) 48. I did not sort which came from deletes.

## History
- **T-6150** (10e6d3849, 12-11) removed joins between every track and every other at such joints, and put the fan in their
  place. Its tests draw a narrower piece on from a wider one, which stores pairs. None deletes a track at a joint with no
  pairs, and its check (I6) allows a fan's merges, so it passes this.
- **T-6111, T-6146**: same counts, and singles beside wider track. **T-5834**: crossovers removed from a line's proposals,
  unrelated. `t5006` deletes a track beside a joint but checks only that the rails stay put.
- `notes/repeats.md` has no entry for fake crossovers.
- **Versions.** T-6150 is in 0.5.0.1 and 0.5.0.2, not in live 0.4.7.4. By the code, the same delete before T-6150 joined
  every track to every other, so straight running worked but there were more hidden switches. Losing the straight tracks
  came with T-6150. I did not run live.
- **No open task covers it.** T-6501 is station curves, T-6476 which track a click means, T-6491 tracks being added. T-5862
  and T-5537 are archived and unrelated. T-6487 (reversing moves what a track joins) is the same kind of fault.

## The rule and the fix
Rule: what a track joins at a joint is stored when the track is laid. Deleting a track deletes its joins and changes no
other. Between two pieces of 2 or more tracks, a track end joins at most one track, the one it meets on the map. This
follows her 12-14 decision that a pick is stored once and never worked out again.

**Landing 1, about 60 minutes: joints store their pairs.**
- One owner, in `apply_rerouted_inner` beside the `end_ops` step: after an edit lays track, any joint it touched with
  unstored ends is stored through the existing `convert_node`. Loading a save does the same once for equal counts.
- Deletes, panel changes and redraws then leave only pairs that name a missing track, which are already ignored.
- The `split_conns` pairing in `links.rs` probably goes; check that `Op::Split` halves are stored by the same step.
- First test, failing today: the two tables at the top, over 3 to 8 tracks, both sides, built and blueprint, undo,
  and the panel.

**Landing 2, about 60 minutes: the fan goes.**
- Old saves' joints of unequal counts store the tracks that line up, one to one, and the rest end. Tracks that line up
  with nothing (3 centred on 2) pair in order, with no merges. This also repairs joints already broken by a delete.
- Deleted: the "wider piece ends" half of `pair_window`, its merge branches in `off_track_in`, and the two-wide-piece half
  of `leads_at`.
- Needs a save level. A line that runs over a merge in an old save loses it and goes through the load repair, as in T-6150.

Simpler option: only convert the joint inside `post_split_removal_ops`, about 25 minutes. It fixes her click but not the
panel (a separate path in `rebuild.rs`), and leaves the guess in place for the next edit that changes a count.

**Check.** Tighten I6, which already runs after edits: between two pieces of 2 or more tracks no track end has two
partners, and `leads_at` returns no link between them. Run the same read over the held saves once at landing 2.

Not covered: a single that opens into a double also draws its fork as one of these links. That is a real branch, and it
stays.

The minutes are a guess. Finished builder runs on T-6111, T-6146 and T-6150 took 3 to 27 minutes each, with several runs
per task.

Probe scripts, temporary: `C:\Users\anita\AppData\Local\Temp\claude\s\245161616702\scratchpad\fakexo` (`q.mjs` cases, `s.mjs 10 7`
and `r.mjs 10 7` lines, `w.mjs` panel, `saves.mjs` saves).
