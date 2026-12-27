# T-7960: a line on a detour takes a shortcut you build

Call made mid-build, 2026-12-26 (orchestrator): Construct does 5.4% (typical) and 7% (big save) more work, over the 5% bar; accepted, since it is 0.07 G instructions on one click and nothing else rises. Opened places are one question, before against after (second look, 23:46): new or constructed, more tracks, a direction gained, a join opened (by Op::Conns alone too), another type, a speed limit raised or cleared, and the pieces at the ends of a constructed crossover or merge. Track taken away, turned one way, unjoined or shifted opens nothing. About 40 lines in world/impact.rs, accepted. A hop is matched by its place in the run, and shorter means by over 1 m.

Track lead, 12-26, on master 2cfe6656b. Read, nothing built. Causes and saves: `notes/T-7960.md`.

## 1. The rule

**After an edit, a line with a detour is routed again when the edited track is part of a shorter way for it.** Her decision, 12-25: "Where the track for a shorter way exists, the game takes it, unless the player chose otherwise (quicker counts, not shorter: R21)." "Detour" is her definition (`track-and-service.md`, "Long detours"): over 1.5 times as far and over 2 km extra between two stops, not quicker, no waypoint on the way.

Today `world/impact.rs` `affected_lines` asks a running line only when track it already runs on grows, or a drawn crossover joins two tracks it already uses (`Why::Bridged`). A separate shortcut, track drawn again after deleting it, a direction turned back, or a crossover on the way it should take: nobody asks.

Opening an old save already does this (`wasm/mend.rs` `relay_detours`, T-7847), with the same test for a detour. This gives edits the same test and the same care.

## 2. The change (Opus, about 2 h)

Paths under `sim/src/track/`. Rewritten 12-26 after the first check (`T-7960-check.md`).

1. **One measure of a detour.** `each_detour`, `has_detour`, `line_hops`, `visit_s`, `active_hops`, `Hop`, `HOP_RATIO` and `HOP_EXTRA_M` move from `wasm/detour.rs` to `net/detour.rs` (new), on `Network`. `each_detour` takes the view and the run paths from its caller: the panel and `wasm/mend.rs` pass what they use today, an edit passes `View::of_built(was_built)`, the same view `rederive_ops` routes on, so Construct asks and routes on one view. `wasm/mend.rs` calls the moved function; no wrapper stays. The offers' own code stays where it is.
2. **`affected_lines`** gets one more reason, `Why::Shorter`. In this order, each test cheaper than the next:
   - only where `allow_mend` is set: real edits and the dry runs behind a question to the player (removal, direction). Hover and drawing previews run with it off and already leave out mending broken lines the same way, so they do nothing new;
   - only pieces of `edges` that are live, and for a running line only built ones. Drawing planned track asks no running line;
   - lines not already in `affected`, not broken, not in `no_route`, rail parents, not one-way circles;
   - for each hop without a waypoint (`line_hops`): the straight line from stop to the piece's bounding box to the next stop is under the detour limit for the hop;
   - `each_detour`'s search: its shorter way uses such a piece.
   The line is added with the hops that matched (from, to, metres run). The tests for grown track and drawn crossovers (`Bridged`) stay as they are: they catch savings far smaller than a detour.
3. **`rederive_ops`**: `Shorter` routes and is accepted as `Bridged` is (existing track, the line's own stops, platforms, waypoints and exact stops, the round trip at least 1 s quicker), and gives the `Bridged` row, with **one more condition: in the new route a hop that matched, between the same two stops, is shorter than it was.** Without it a shorter way that still lacks its crossover would let the search move some other hop. Checked in `route_once` beside the 1 s test, so a re-split order is held to it too; a matched hop that no longer exists doesn't count as shorter. "Uses a changed piece" would be weaker: the line may already run on a piece the edit cut.

**Cost, measured on master's WASM 12-26:** asking every line of the save, hop search included and with none of the tests above, takes 5 ms on the typical save (50 lines) and 32 ms on the big one (331 lines). That is the ceiling, and only an edit that changes built track can reach it. **Step 1 of the build** is point 2 alone and one `edit-work.mjs` run on both saves: hovers same work as master, no other step over 5% more. If one is over, ask only on edits that lay, construct or turn track or draw a crossover (`info.laid`, `built_up`, `der.ways`, `drawn_xos`), which leaves out cuts and stations; still over: stop and report the step.

**What stays put:** lines without a detour, lines with one the edit can't shorten, broken lines (they have their own path), one-way circles, hops with a waypoint, lines in `no_route`. A running line doesn't take planned track until Construct (R33): `least_hop_m` already looks only at track the line may use.

**A platform or exact stops the player picked** stay as picked; only the way between them changes. Loading leaves those lines alone altogether, because there nobody has just built anything.

**Where the shorter way lacks a crossover**, no matched hop gets shorter and the line stays, all of it. The offer after a track edit is T-7751's.

**Stops and waypoints:** nothing differs; a waypoint's hop is no detour by her definition.

## 3. What the player sees

Build a shortcut, or put back track you deleted: a line going the long way round takes it as soon as it is constructed. Hovering shows nothing new; the line moves when the edit is made. A Construct can't be undone in the game; where the edit is one that can (turning a one-way track back), undo puts the line back. Other lines don't move. Turning a one-way track back asks "{line} takes another way" first, as it does for other lines (R34). No new text.

## 4. Rules and docs

R32 changes (Anita 12-26: "new rule: ok"):

- Old: "An edit applies first, and lines it did not touch keep their stored cycle unchanged."
- New: "An edit applies first, and lines it did not touch or give a shorter way keep their stored cycle unchanged."

`docs/track-and-service.md`: under "Lines", "so new track never reroutes a line by itself" becomes "new track reroutes only a line it saves a detour (T-7960)"; one sentence under "Long detours". Wiki: one sentence in `wiki/tracks.md`.

## 5. Tests and done

No new `#[test]`. Both go into `t5417_unrelated_frozen`, which R32 already names, with its own small map:

1. A line round a long way, no waypoint. A separate shortcut is drawn: nothing moves. Constructed: the line runs on it, one `Bridged` row (a Construct clears undo, so undo and redo are tested on turning the track back). **On the code as it was this must fail; if not, stop.** Then the same shortcut deleted and drawn again; one track turned one way against the line and back; and a crossover drawn on the shorter way where the line used neither track.
2. The same line with an edit elsewhere, a shortcut only 1.2 times shorter, and a waypoint on the long hop: no route changes. And a shortcut drawn and constructed that lacks its crossover, on a line with a second, slower-than-needed hop elsewhere: neither hop moves.

On a real save, once: `player-typical.save`, a line whose way between two stops has a longer alternative. Delete a piece between them, construct, see it go round, draw the piece again, construct: it comes back to the route it had.

```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/edit-work.mjs <tree> --saves typical
node trainworld/checks/edit-work.mjs <tree> --saves big
node trainworld/checks/gates.mjs
```

**Cost:** as in section 2, run again before the report.

Any other changed result: stop and report it, with old and new. Changelog, `--area track`, one raw item: "a line on a long detour takes a shorter way when you build one".

**If step 1's fallback is used** (second check, 12-26): `info.laid` in `op_info` holds only pieces that grew, not newly drawn ones, so add the new ones too; else a planned line misses a shortcut just drawn.

Shares sim/src/track/wasm/detour.rs with T-7951: one after the other, either first.

## Production files

- `trainworld/sim/src/track/net/detour.rs` (new), `trainworld/sim/src/track/net.rs#use` (its `mod` line)
- `trainworld/sim/src/track/wasm/detour.rs#each_detour#has_detour#line_hops#line_detours`
- `trainworld/sim/src/track/wasm/mend.rs#relay_detours`
- `trainworld/sim/src/track/world/impact.rs#affected_lines#rederive_ops#Why`
- `trainworld/sim/src/track/world/impact_tests.rs#t5417_unrelated_frozen`, `trainworld/sim/src/track/wasm/detour_tests.rs` (its `line_hops` import), `trainworld/sim/src/track/wasm/gap_tests.rs` (its `active_hops` import)
- `trainworld/docs/track-rules.md` (R32), `trainworld/docs/track-and-service.md`, `trainworld/wiki/tracks.md`, `trainworld/wiki/read/tracks.md` (rewritten by the wiki build)
- `trainworld/changelog/next.json`



## Change after the review (12-26)

Section 2, point 2, "its shorter way uses such a piece", becomes: the shorter way passes a place this edit opened, which is a built piece on it, or a built crossover with an end on it. `least_hop_m` measures without asking how tracks join, so a crossover built on track that was already there is never on the short way itself.
