# T-5481 design: one station model in the fewest landings (Fable, 2026-12-07)
Read-only round: nothing built or run, no code or task changed. Advisor called twice. Builds on T-5656; after T-5484.

## Summary for Anita
1. The simplest model: every station belongs to one piece of track and counts everything along that piece's own drawn direction: which track a platform is on, and which way a train arrives. Stations in the middle of a piece already work this way.
2. A station on a joint or a track end becomes the same thing, with its piece ending under it. Nothing saved reads the compass or a count across the joint any more, so no edit can turn a station and there is nothing to mirror after edits.
3. Cost: 6 landings, about 400 minutes, up to about 500 with fix runs. The matching part of the earlier estimate was 8-9 landings, 520-900 minutes. It goes after the stop-list work and the split-and-join helper.
4. Deleted: saving a platform as a number counted across the joint, the mirror step after edits (if it has landed by then; if not, it never needs building), and the renumbering when a track is added or removed beside a station. The step that turns stations when an old save loads is replaced by a one-time conversion, which is the only place left that turns anything.
5. What you would notice: nothing in normal play. Old saves load with platforms on the same tracks; at a few odd-angled joints a line may pick its platform again. Saves written afterwards can't be opened by older versions.
6. Not covered: a station sitting on a junction of three or more pieces cannot name one track per platform, so it keeps today's rule. One ask at the end.

## Model and invariant
A station is at (piece, track, where along). "Where along" may be the piece's end: that is a station on a joint or a
track end, and that piece is its **home piece**. A platform is a track of the home piece (`PlatformAt::On`). A stop's
side means travelling with or against the home piece's a-to-b, already `arrive_side`'s rule at a cut. At a piece end
the saved `mid` says only which end, read through one accessor, so a reshape leaves nothing stale. A piece's id or
direction changes only in a split, a join or a delete: three known places, no step after every edit.
Invariant: **no edit changes which physical track a platform or a pinned stop is on, or which way its trains arrive,
unless the player edited it.** Rows R14, R15, R18, R22, R32 and precedence line 2; notes/track-single-unit.md item 1
(a slot is a position in a bundle, a key is the track itself). A bug class removed: no new row.
Not chosen: (a) moving every station off its joint onto a piece: platforms move half a length on load, placing can
fail, stop ids change. (b) Naming the track but leaving sides on the compass: the mirror stays for sides. T-5600
rejected keying a station to a track (its option C) because a deleted track needs a fallback; here that is a rename at
the one place a piece is deleted (`Op::DeleteEdge` in world/ops.rs), beside the split and join carries, not a mirror.

## A stop's side (constraint 2)
The field, what the router writes and every reader stay. One line changes: `derive_node` gives a station that names
its tracks its home piece's heading (the anchor branch's own expression) instead of `node_axis`, so its two sides are
numbered as an on-piece station's are. Saved side values are renumbered once, on load. Without that line a north-south
drag still flips stop sides and the mirror cannot go. The readers of `node_heading` with a side (perdir.rs 151-723,
stops.rs 71, links.rs 1401, onetrack.rs 145) add 0 or pi by side or go through `axis_along_heading`; none assumes
east, and anchors already hand them a-to-b headings. The review's stage 4 (2 router landings) is not needed.

## Landings
Minutes from finished runs: T-5429 39+33, T-4771 76+15, T-5591 29, T-5603 61+49+20. T-5654 was priced at 90.
| # | What | Min | Why master works alone after it |
|---|---|---|---|
| 1 | **End stations are carried.** `home_of(n)`: an anchor's piece and middle, or an end station's home piece and end. Split and join carry a station at a piece end as they carry one inside it (today they loop `anchors_by_record` / `anchors_on`, which skip nodes with ends): one site in T-5532's helper, 6 without it. `Op::DeleteEdge`'s one apply point hands platforms, places and sides to the track in line (`plats_renamed`); with no piece left the station loses its track as today. Opus | 60 | Nothing writes an end `On` yet (no writer on master: every `On` write is behind `anchor_of`); tests build one |
| 2 | **Readers.** Nothing has read an `On` at a node with ends. About 20 readers outside an `anchor_of` guard use `mid` as a distance (net/spread.rs, net/stations.rs, world/ops.rs 578 and 1225-1299, wasm/demand.rs 108, layout.rs 30, move_plan); they take it from the accessor. Track-to-platform matching (`platform_on`, lines.rs 1158, crossings.rs 420, links.rs 1395) goes through `home_of` | 70 | Still nothing writes one; tests from 1 extended |
| 3 | **Edits write tracks.** `station_to_tracks(n)`: a `Slot` list becomes `On` on the home piece and lines' places are renamed (wasm/draw.rs 213-240, generalised). Each `Slot` writer converts first, then writes `On`: onetrack.rs 136/162, oneway.rs 206/684, platpic.rs 246, passing.rs 315-329, crossings.rs 373 | 70 | Axis untouched: an end `On` reads through `slot_on`, whose two flips cancel. A list is all `Slot` or all `On` |
| 4 | **New stations name tracks.** On a track end or a plain joint (1 end, or 2 with equal track counts) a station gets an `On` per track, or the one picked, where `station_ops` saves an empty list today | 55 | Placement only. Proof adds station price and upkeep unchanged (`platform_tracks_of`, `one_platform`) |
| 5 | **Ruler, load, level: one unit.** The `derive_node` line. One network function replaces `turn_old_axes`, in its place before `migrate_runs`, `merge_old_stations` and `keep_plats`: each station node with ends runs `station_to_tracks` under the ruler its save used (below level 76 the lowest end: mirrored exactly when the home piece ends there with b; at 76 the compass), an empty list on 1-2 equal ends becomes `On` as in 4, stop sides flip where the home piece runs against the old ruler, and what it cannot read becomes Auto. Called by load and by paste. Takes over 84-4a's table flip; legacy.rs's merge then uses the join carry. Opus, flagged | 90 | Any subset misreads saves. After it no `Slot` exists at runtime. Proof: T-5600's old-save fixture test, NYC figures, station prices and upkeep unchanged, counts reported, load-invariants |
| 6 | **Delete.** Remove the variant; the compiler lists every reader | 60 | Pure deletion |
6 landings, 405 minutes. Landings 1 and 5 are the likely fix runs (about 50 each): up to about 500.

## Old saves (constraint 1)
Where platforms are must convert (a platform on the wrong track changes service). Lines' picks are kept where they
read cleanly and dropped to Auto otherwise (her rule). The function is about 60 lines against `turn_old_axes`'s 35:
still one load step and one save level, and the last code that turns a station. No rail moves (`face` 0, no edges).

## Deleted, and what stays
- Gone: `PlatformAt::Slot` (47 uses outside tests), `Turned`, `turn_old_axes`, `axes_old`, `axes_turned`, T-5655's
  step, the by-slot blocks in draw.rs 213-240, links.rs `shift_slot_stations`, oneway.rs 674-684, passing.rs 313-329,
  platpic.rs `axis_slots`, the `Slot` arms of `slots_moved` and validate.rs 264, the save writer's slot form (the
  reader stays for old saves), `slot_parity_tests`. By my count of the sites, 200-350 lines net outside tests.
- Stays as a lookup, nothing saved against it: `axis_slot` (21 uses), `axis_swap`, `slot_on`, which match a train's
  track on one side of a joint to the platform's track on the other. Equal track counts there stay required.
- Stays for stations with no per-track platforms (junctions of 3+ pieces, old joints of unequal track counts, ports,
  BRT, trackless): `PlatformPlace::Axis`, `StationData::one`, `axis_along_heading`, `one_for_side`, `node_axis`.
  The audit's 1,500-2,500 lines assumed this went too; it does not.

## Other tasks
- T-5655: not on master. If it lands, landing 6 deletes its step. If it is dropped, the north-south drag gap stays
  open until landing 5; nothing here needs the step.
- T-5706: closed by landing 5, only because the conversion is one network function that paste also calls.
- T-5532: not removed. Do it first; it is where landing 1 puts the end-station case.
- T-5545: not removed: it is which side the router writes for a first stop, and no router write changes here.
- T-5656: unchanged, comes first. End stations keep platforms with no edges; islands at a joint are a later task.

## What a player would notice
Nothing in normal play: platforms and pinned stops at a station on a joint or track end stay on their tracks under any
edit. A new station there has a platform per track from the start. Old saves: summary line 5. No changelog item.

Ask Anita: stations sitting on a junction of three or more pieces (and old ones where pieces of different track counts
meet) keep today's rule, so a drag through due north-south can still make a line pick its platform again there. OK to
leave them? I would: the only fix is moving those stations off the junction when a save loads.
