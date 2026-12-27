# T-7960: a line on a detour takes a shortcut you build

Track lead, 12-26, on master 2cfe6656b. Read, nothing built. Causes and saves: `notes/T-7960.md`.

## 1. The rule

**After an edit, a line with a detour is routed again when the edited track is part of a shorter way for it.** Her decision, 12-25: "Where the track for a shorter way exists, the game takes it, unless the player chose otherwise (quicker counts, not shorter: R21)." "Detour" is her definition (`track-and-service.md`, "Long detours"): over 1.5 times as far and over 2 km extra between two stops, not quicker, no waypoint on the way.

Today `world/impact.rs` `affected_lines` asks a running line only when track it already runs on grows, or a drawn crossover joins two tracks it already uses (`Why::Bridged`). A separate shortcut, track drawn again after deleting it, a direction turned back, or a crossover on the way it should take: nobody asks.

Opening an old save already does this (`wasm/mend.rs` `relay_detours`, T-7847), with the same test for a detour. This gives edits the same test and the same care.

## 2. The change (Opus, about 90 min)

Paths under `sim/src/track/`.

1. **One measure of a detour.** `each_detour`, `has_detour`, `line_hops`, `Hop`, `HOP_RATIO` and `HOP_EXTRA_M` move from `wasm/detour.rs` to `net/detour.rs` (new), on `Network`. They use nothing of `TrackApi` but its network. The panel's row, loading and edits then share them. The offers' own code stays where it is.
2. **`affected_lines`**: a running or planned line no other reason has picked is added as `Why::Bridged` when `each_detour` finds a hop whose shorter way (it returns the pieces) uses a piece this edit changed. "Changed" is the `edges` list the function already makes: set, cut, joined up or given another way. Nothing else in it changes. The tests for lines on grown track and for drawn crossovers stay: they catch savings far smaller than a detour.
3. **`rederive_ops` needs nothing.** `Bridged` already routes on existing track with the line's own stops, platforms, waypoints and exact stops, takes the answer only if the whole round trip is at least 1 s quicker, and goes into the edit's undo.
4. **A cheap test first**, since previews run this too. For each stop-to-stop hop, the shorter way through a changed piece is at least the straight line from stop to piece to stop (piece as its bounding box). Ask `each_detour` only where that is under the detour limit for the hop's real length. No straight line passes: no search.

**What stays put:** lines without a detour, lines with one the edit can't shorten, broken lines (they have their own path), one-way circles, hops with a waypoint, lines in `no_route`. A running line doesn't take planned track until Construct (R33): `least_hop_m` already looks only at track the line may use.

**A platform or exact stops the player picked** stay as picked; only the way between them changes. Loading leaves those lines alone altogether, because there nobody has just built anything.

**Where the shorter way lacks a crossover**, the search finds nothing quicker and the line stays. The offer after a track edit is T-7751's.

**Stops and waypoints:** nothing differs; a waypoint's hop is no detour by her definition.

## 3. What the player sees

Build a shortcut, or put back track you deleted: a line going the long way round takes it as soon as it is constructed. Undo puts it back. Other lines don't move. Turning a one-way track back asks "{line} takes another way" first, as it does for other lines (R34). No new text.

## 4. Rules and docs

R32 changes, **her yes needed before landing**:

- Old: "An edit applies first, and lines it did not touch keep their stored cycle unchanged."
- New: "An edit applies first, and lines it did not touch or give a shorter way keep their stored cycle unchanged."

`docs/track-and-service.md`: under "Lines", "so new track never reroutes a line by itself" becomes "new track reroutes only a line it saves a detour (T-7960)"; one sentence under "Long detours". Wiki: one sentence in `wiki/tracks.md`.

## 5. Tests and done

No new `#[test]`. Both go into `t5417_unrelated_frozen`, which R32 already names, with its own small map:

1. A line round a long way, no waypoint. A separate shortcut is drawn: nothing moves. Constructed: the line runs on it, one `Bridged` row, undo gives the old route back exactly. **On the code as it was this must fail; if not, stop.** Then the same shortcut deleted and drawn again; one track turned one way against the line and back; and a crossover drawn on the shorter way where the line used neither track.
2. The same line with an edit elsewhere, a shortcut only 1.2 times shorter, and a waypoint on the long hop: no route changes. The edit elsewhere runs no route search (`scans` counts).

On a real save, once: `player-typical.save`, a line whose way between two stops has a longer alternative. Delete a piece between them, construct, see it go round, draw the piece again, construct: it comes back to the route it had.

```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/edit-work.mjs <tree> --saves typical
node trainworld/checks/edit-work.mjs <tree> --saves big
node trainworld/checks/gates.mjs
```

**Cost:** no step over 5% above master on either save, hovers included. Over that: report the step and stop before landing.

Any other changed result: stop and report it, with old and new. Changelog, `--area track`, one raw item: "a line on a long detour takes a shorter way when you build one".

## Production files

- `trainworld/sim/src/track/net/detour.rs` (new), `trainworld/sim/src/track/net.rs` (its `mod` line)
- `trainworld/sim/src/track/wasm/detour.rs#each_detour#has_detour#line_hops#line_detours`
- `trainworld/sim/src/track/world/impact.rs#affected_lines`
- `trainworld/sim/src/track/world/impact_tests.rs#t5417_unrelated_frozen`, `trainworld/sim/src/track/wasm/detour_tests.rs` (its `line_hops` import)
- `trainworld/docs/track-rules.md` (R32), `trainworld/docs/track-and-service.md`, `trainworld/wiki/tracks.md`
- `trainworld/changelog/next.json`

Shares `wasm/detour.rs` with T-7951: one after the other, either first. Shares nothing listed with T-7782 or T-7778.

VERDICT: simplest
