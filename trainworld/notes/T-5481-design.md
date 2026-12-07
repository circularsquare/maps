# T-5481 design: one station model in the fewest landings (Fable, 2026-12-07, revised after review)
Read-only round: nothing built or run. Revised after Carbon's review
(artifacts/trainworld/review/T-5481-design-carbon-2026-12-07.md): its model replaces the first draft's. Last section.

## Summary for Anita
1. The simplest model: every station on track belongs to one piece of track and counts everything along that piece's own drawn direction: which track a platform is on, and which way a train arrives. Stations in the middle of a piece already work this way.
2. A station on a joint or a track end becomes the same thing, with its piece ending under it. No exceptions among stations on track: on single track too, and where pieces with different numbers of tracks meet the station belongs to the wider one. Only stations with no track (ports, bus stations) keep the old form.
3. Cost: 4 landings, or 5 if the first has to be split, about 330 minutes, up to about 430 with fix runs. The first draft of this plan was 6 landings and the estimate before it 8-9. It goes after the stop-list work and the split-and-join helper.
4. Deleted: saving a platform as a number counted across the joint, the mirror step after edits (landed today as a stopgap), the renumbering when a track is added or removed beside a station, and the reset to the old form when a piece drops from two tracks to one. The step that turns stations when an old save loads is replaced by a one-time conversion, the only place left that turns anything.
5. What you would notice: nothing in normal play. Old saves load with platforms on the same tracks; where a line's platform pick cannot be read, that line picks again. Saves written afterwards can't be opened by older versions.
6. The junction question is gone: the game already refuses a station where three or more pieces meet, so none can be built. Nothing to ask you.

## Model and invariant
Every station whose node has 0, 1 or 2 track ends stores `PlatformAt::On` on one **home piece**: the piece it stands
in, or one that ends under it. Home is whatever the platforms name: it is chosen at placement and at conversion (the
wider piece where track counts differ) and never re-picked after an edit. Where along is typed, `Where::Mid(m)` or
`Where::End(0|1)`, replacing `mid: f64`, so no reader can take an end for a distance and a reshape leaves nothing
stale. `derive_node` gives every such station its home piece's a-to-b heading, so a stop's side means with or against
the home piece everywhere (`arrive_side`'s rule at a cut already). `PlatformPlace::Axis` is left for nodes with no
track ends; `node_axis` is never read for a station. 3+ ends cannot hold a station (`check_station`, net/stations.rs
960, `Issue::StationJunction`); a station with ends and no home piece is an invalid state, reported by validate,
and reads `node_axis` like a plain joint. A piece's id or direction changes only in a split, a join or a delete.
Invariant: **no edit changes which physical track a platform or a pinned stop is on, or which way its trains arrive,
unless the player edited it.** Rows R14, R15, R18, R22, R32, precedence line 2; notes/track-single-unit.md item 1. No
new row.

## A stop's side (constraint 2)
The field, what the router writes and every reader stay. Only the numbering's ruler changes (the `derive_node` line),
and saved side values are renumbered once on load. Without it a north-south drag flips pinned stops and the mirror
cannot go. Readers of `node_heading` with a side (perdir.rs 151-723, stops.rs 71, links.rs 1401) add 0 or pi by side;
none assumes east (Carbon checked the same). No router landing.

## Landings
Minutes from finished runs: T-5429 39+33, T-4771 76+15, T-5603 61+49+20; T-5654 was priced 90.
| # | What | Min | Why master works alone after it |
|---|---|---|---|
| 1 | **Type, lookup, carry.** `mid: f64` becomes `Where` (56 sites outside tests bind `mid`; the compiler lists each, save/frame.rs 113 and the spans at world/ops.rs 578 and 1299 among them). `home_of(n)`. validate.rs 261-267 accepts an end `On`. Split, join, `anchor_follow_ops` and `Op::DeleteEdge` carry an end station (T-5532's helper for the first two); `anchor_followed` then re-lays an end station's platforms when its home piece loses a track, which is `axis_relay_ops`'s job today (net/stations.rs 449-454 already does it for on-piece stations). The delete hand-over to the track in line writes each line as `turned_ops` does: its own `Op::Line`, `Op::Back` re-pushed, `Frozen` told, sides flipped where the survivor runs the other way. Opus | 90 | Nothing writes an `End` yet; tests build one. If the type change fills the run it lands alone and the carry follows |
| 2 | **Readers and edit tools.** Each tool's on-piece branch widens from `anchor_of` to `home_of` (onetrack.rs 126, oneway.rs 199, passing.rs 276, platpic.rs 212). platpic.rs takes its rows from the home piece, not `ends().first()`, and refuses edges on an `End`. `place_slot`, `station_tracks`, `station_base_built`, `wants_loop`, `through_station` and rebuild.rs 480 read `home_of`. `slots_moved` stops renaming `On` keys (crossings.rs 336, links.rs 1551). Of the 15 `anchor_of(..).is_none()` guards, the 4 that mean "holds slots" (oneway.rs 305 and 665, links.rs 1365 and 1539) test for `Slot`; the rest mean "has track ends" and stay. A train's track is matched to the home track by the stored links, one lookup: slot to slot on equal counts (`joint_slot`), else `linked_ends`, where several mates resolve by the train's path or the pinned key and no mate means no platform on that track. This matching at unequal joints is the call that needs most care | 80 | Still nothing writes an `End`; `Slot` stations take today's branches |
| 3 | **Switchover, one unit.** The `derive_node` line; `turned_round` and `turned_ops` go with it (else a hand-over flips sides twice). `station_ops` places `End` platforms, two on single track as `anchor_at` lays them. Decode puts an old save's slot numbers in a load-only table (84-4a's) and never builds `Slot`. One network function after the first derive, called by load and by paste, turns table rows and empty lists into `End` platforms under the ruler the save used (lowest end below level 76, compass at 76) and flips stop sides, or frees to Auto what it cannot read. Save level: an end is written in the on-piece form with a marker in place of the millimetres (`put_place`), and picks are read through the home piece, not by matching `Slot` (`plat_place`, save.rs 554). Opus, flagged | 100 | Any subset misreads saves or flips twice. After it no `Slot` and no on-track `Axis` at runtime. Proof: T-5600's fixture, NYC figures, station prices and upkeep, old saves' passing loops laid, load-invariants |
| 4 | **Delete.** `Slot`, `Turned`, `turn_old_axes`, `axis_relay_ops`, `axis_slots`, `axis_swap`, `shift_slot_stations`, the by-slot and by-axis branches of the five edit tools, the save writer's slot form | 60 | Pure deletion; the compiler lists the rest |
330 minutes. Landings 1 and 3 are the likely fix runs (about 50 each): up to about 430. T-5532 first.

## Old saves (constraint 1)
Platform positions must convert (the wrong track changes service); picks are kept where they read cleanly, else
Auto. One function, about 60 lines against `turn_old_axes`'s 35: one load step, one level, the last code that turns
a station. No rail moves (`face` 0). Paste works from an un-derived decode (wasm/copy.rs 153), so landing 3 derives
the clip and makes the same call; if that cannot be done there, an older clip's joint and end stations are left out
by paste's existing leave-out path. Either way nothing is pasted unconverted, which closes T-5706.

## Deleted, and what stays
- Gone: landing 4's list, T-5655's step (landing 3), the `Slot` uses (42 in code outside tests), oneway.rs 674-684,
  passing.rs 313-329, draw.rs 213-240, the `Slot` arms of `slots_moved`, validate.rs 264 and net/store.rs 779.
- Stays: `PlatformPlace::Axis` for nodes with no track ends; `node_axis` for plain joints; `axis_slot` (13 code
  sites, 7 after) as a lookup over the links, nothing saved against it.
- Left open, as on master: a one-way station's saved way (`StationData::one`) reads the compass for every station.
  Landing 4 should check whether it can be read from the platforms; else it belongs with T-5656.

## Other tasks
- T-5655: landed (bb718275f) as a stopgap; landing 3 deletes it. T-5706: closed by landing 3.
- T-5532: not removed; first. T-5545: not removed, no router write changes. T-5656: unchanged, first.
- T-5484's 84-4a: its load table also carries the old slot numbers; its flip at turned stations moves to landing 3.

## What a player would notice
Nothing in normal play. A new station on a track end or joint has a platform per track from the start, and can no
longer fall back to the old form when a track beside it is removed. The existing move of a station off a joint when
added track makes the counts differ (`Issue::StationClear`, crossings.rs 329) stays. Old saves: summary line 5. No changelog item.

## What the review changed
All 6 blocking findings hold in the code: (1) validate.rs 264 rejects an `On` at a node with ends; (2) single-track
stations need two platforms for `wants_loop`, and `anchor_follow_ops`, `station_tracks`, `station_base_built` skip
nodes with ends; (3) `plats_moved` leaves run sides alone and `lines_renamed` drops the kept return, and T-5655 (on
master since this round began) would flip a hand-over twice; (4) `slots_moved` renames `On` keys and
`axis_relay_ops` resets stations to the old form; (5) platpic.rs 164 writes edges on any `On` and reads rows from the
first end; (6) decode builds `Slot` before any derive. The reader gaps in its finding 7 and its counts hold too.
Adopted from it: no on-track exception, the typed `Where`, no per-edit converter, the atomic switchover. Mine: the
load table moves to landing 3 so 4 is pure deletion, and 330 minutes against its 280 (56 sites, and landing 3's load).
