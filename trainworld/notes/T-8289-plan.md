# T-8289 plan: an edit beside passing tracks leaves the times a reopened save has

**What a player sees now (read in code, not run).** A line that shared track with others and ended at a station with passing tracks is deleted. The others'
trips stay a few seconds too long at that station until the save is reopened.
**Why.** Track the same lines share on both sides of a station with passing tracks is one section with one queue (T-3972), in
`capacity/sections.rs#build_sections`: from the section before the station it walks past the passing tracks, at most 6 steps, and joins the section after, `if
let Some(b2) = kidx(key_of(nxt))`. `kidx` knows only the tracks being rebuilt. A load rebuilds all. An edit (`capacity.rs#update`) rebuilds sections on the
touched pieces and those ending at a touched node. Where the passing stretch is more than one piece past the deleted line's last one, the section after it isn't
rebuilt, so the join is missed and a second queue stays. T-7589 fixed the neighboring fault (whether the next track is held one way, `kept_directed`), not this
one.
**Rule.** After any edit, sections are what a load of the same network builds.
**Step 1, prove it first.** In `overtake/tests.rs`, on `shinkansen()` with `set_passing(&n[1..6], true)`: add a third line from `n[0]` to `n[k]`, delete it,
`same_as_global`, for k = 1 to 5. If none fails, try once with the station's passing stretch split into several pieces, by adding a planned branch the way the
game does. If that passes too, stop and report: the task can then be closed as untrue.
**Change, if it fails.** The two ends of one passing stretch are rebuilt together.
1. Take the walk past the passing tracks out of `build_sections` into one function, "the track after this passing stretch", used by both.
2. In `update`, beside `hot_single_neighbours` (the same idea for single track): for each line on a hot piece, where its run goes from a hot track into a
   passing stretch, or comes out of one onto a hot track, mark the track at the other end hot. Its whole section is then dropped and built again, as for any hot
   piece. One step is enough: the section's far end has the same lines as before.
3. `kept_directed` stays: other neighbors outside the edit still need it.
**Edit time.** The walk covers only runs of lines on hot pieces, which `build_sections` walks already. At most two more sections per hot passing stretch are
rebuilt. No scan of the network. Count with `checks/edit-work.mjs <tree> --saves typical`, then `--saves big` before the report. If it rises on edits with no
passing tracks near them, the marking is too wide: fix that before anything else.
**Stays the same.** What a load gives, on every save. Times change only for lines beside such an edit, to what reopening gives.
**Proof.** The new loop over k, kept as one test (it extends `an_edit_beside_passing_tracks_changes_nothing`, which passes unchanged), and `agent_cargo.py test
--full`. No game run: `same_as_global` compares every queue, hold and round trip. No fixed expected value changes.
**Docs, strings, changelog.** docs/track-and-service.md 6.3 only if it says what an edit rebuilds there. No strings. Changelog, scheduling, `--fix`: "deleting a
line beside passing tracks now updates the other lines' trip times right away".
**Trees.** t7193 changes two other places in `overtake/tests.rs` (`shinkansen_joined`, a T-7658 test). T-8290 changes another function of `capacity.rs`.

## After the check (this wins over the steps)
- Lines come from both `net.lines_on_edge(e)`, which knows only the way out, and `resources_at(&[e], &[])`, so a line's way back counts too.
- Both ends of a passing stretch are marked when either end or any piece between them is hot.
- The docs place is track-and-service.md 6.2.

## Production files
- `trainworld/sim/src/track/capacity/sections.rs`
- `trainworld/sim/src/track/capacity/places.rs`
- `trainworld/sim/src/track/capacity.rs#update`
- `trainworld/sim/src/track/overtake/tests.rs#an_edit_beside_passing_tracks_changes_nothing`
