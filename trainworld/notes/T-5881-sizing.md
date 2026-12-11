# T-5881 sizing: one function says where a rail is (read-only, master 54914a143, 12-10)

**In plain words.** A rail's place is centre line + slot + stored end eases + station push + (a single linked onto a
double) a ramp onto the rail it follows. The map's rails agree today. The tools that place a *new* end leave the push
out on purpose (T-5880) and count on it being added back; when it isn't (a refused route, a single meeting a pushed
double) the ghost and the laid end sit beside the drawn rail. A few sim spots add up their own partial sums. Fix: one
rail type holding the whole sum, read by everyone, and end aiming in drawn positions. Three landings, all sim (the app
already reads the sim's drawn rails, `railOffAt`). Do it in 0.5.

## Where a rail's position is summed today (sim/src/track)
Full sum (own + ease + push + linked ramp):
- drawn.rs `Network::track_off_at` / `track_moved_at` / `track_pos_at`: the reference. Read by crossovers.rs, conns.rs
  `bundle_pick` places, route.rs pickers, ends.rs `leads_at`, invariants.rs I3 (`rail_points`, `rail_gap`), stations.rs
  `slot_offs_at`, draw.rs `preview_route_pieces` positions.
- wasm/polylines.rs `RailAt::off_at`: a second copy of the same sum (pushes looked up once) for map rails, line rows,
  stands, platforms. Same answer as `track_off_at` on rails. The only difference is `moved_to` (lead_ends): line rows
  over a lead move their end onto the lead's track. That is on purpose (the train runs over the lead) but lives only here.
- wasm/draw.rs `preview_route_pieces`: positions via `track_off_at`, own copy of where offsets change (`ease_spans`).
Partial sums, each its own frame:
- ends.rs `end_off` / `end_target`: own + ease, **no push, no linked ramp**; meet test (1 mm) and stored end eases.
- wasm/route.rs `end_target_offs`: `no_push` = `track_off_at` - push (keeps the linked ramp); `single_track_pick`
  and `end_pick` read pushed offsets, then the push is subtracted. Aims the ghost and the route's pinned ends.
- drawn.rs `track_end_offs`: linked ends with push, others without; feeds `track_rows` (app `offs`), `wide_double`.
- net/edit.rs `s_cap`: compiled offset + push, **no ease**: speed cap on a linked crossover single (edit.rs:94).
- net/spread.rs `spread_clear`: slot (`place_m`) + push, no ease. wasm/across.rs ~449: ease rebuilt by subtraction.

## Where they disagree, and what she sees
1. Ghost vs drawn rails at stations (her 12-10 report 2): route.rs aims push-free; the new piece gets no push when its
   route is refused (or when it is a single meeting a pushed double), so the ghost starts nearer the centre line.
2. Meeting test vs lead drawing: ends.rs says two ends meet if push-free offsets are within 1 mm; `leads_at` draws a
   lead if drawn offsets differ by 0.5 m. Ends meeting push-free but pushed apart get a lead nobody meant.
3. Two pickers: ends.rs (Join / One track / Rank / Nearest) and route.rs (link_pick / single_track_pick / bundle_pick)
   choose the rail to meet by different rules, in different frames. The ghost's end can differ from the built end.
4. `s_cap` ignores stored eases: a crossover onto an eased double gets its speed cap from the wrong gap (sim speed).
   `track_end_offs` mixing frames is harmless today, a trap for the next reader.

## Simplest single owner
A `Rail` in drawn.rs (today's `RailAt`, moved): built once per track, holds own, eases, pushes, linked ends; answers
`off_at`, `pos_at`, `chainages`, and names its parts for the few callers that need one. `track_off_at` becomes
`rail(e, key).off_at(s)`; the lead move stays a line-row override on it. Invariant: **every reader asks `Rail`; nothing
re-adds layers. A laid end's drawn offset equals the drawn offset of the rail it meets.**
Not picked: baking pushes into stored eases (rewrites neighbours' eases on every station edit and delete).

## Landings (about 90 minutes each), in order
1. **One `Rail` type.** Route `track_off_at`, `preview_route_pieces` (sampling via `chainages`), `track_end_offs`,
   `s_cap`, `spread_clear`, across.rs through it. She sees little: crossover speed caps right on eased doubles; the
   ghost sampled as built rails are. The base for 2 and 3. Full Rust suite (moves speeds).
2. **Aim ends at drawn rails.** `end_target_offs` returns drawn offsets; the route's stored end ease is target minus
   (own + the push its new piece will carry after `opened_spreads` on the trial). She sees: report 2's ghost starts on
   the station's outer rails, refused or not; a single off a pushed double starts on the drawn rail.
3. **One end picker.** Fold ends.rs `end_target` and route.rs's pickers into one Network function in drawn positions,
   used by building and by the preview; the meet test and `leads_at` use the same 0.5 m / drawn rule. She sees: the
   ghost's ends are where the built track's ends land; no stray leads at stations. Must wait for T-6081 (running; it
   changes `bundle_pick` and the app's `pointerJoin`). May split in two if T-5880's refusal rules need rewording.

## Before 0.5?
Yes. Her standing rule puts track configuration in 0.5, and on 12-08 she approved raising T-5881 to P2 (review note
release-vs-now-...-2026-12-08.md item 1); TASKS.md's P3 `{after:0.5}` doesn't match. 1-2 are low risk and fix a
bug she reported; 3 after T-6081. T-5489 (single-rail track) is the bigger rework and stays after 0.5.
