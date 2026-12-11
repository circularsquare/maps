# T-6068 plan: a single between a quad's two doubles joins the track under the pointer

Written 12-11 against master 32b58c69b. Read only; nothing was run in the game or in cargo. Her report: 12-10,
`artifacts/trainworld/review/her-8800-2026-12-10/quad-loop-snaps-inner.png` (single track picked, Tracks 1; the ghost
from one double's loose end loops round 0.27 km to the other double's loose end, rings the inner track and is refused
"Track runs the other way"). App only.

## Cause
- With single track picked and a stroke started on a track of a 2+ piece, the app hides "the start's own track" from
  every snap (T-5201/T-5447: a single dragged along a double must not join the rail it started on).
  `trackSnap.ts` `bundleStartSlots` finds that track by walking the start piece's chain, and `onStartTrack` filters it
  out of the node hit (`snap`), the edge hits (`snap`) and the slot bubbles (`slotTargetsAt`).
- The walk's hop test is "exactly one other piece here with the same track count". At the node where a quad splits
  into two doubles, the quad is ignored (4 is not 2), so from one double the walk steps into its sibling double and maps
  the start's slot onto it with the a/b flip. Both doubles leaving the quad's end the same way round, the lower pair's
  outer track (slot 0) maps to the upper pair's slot 1, its outer track.
- So at the other double's loose end `slotTargetsAt` offers only the inner track, `pickNodeTrack` rings it whatever
  the pointer does, and the sim refuses it for its way. Two segments work because a second segment starts on open
  ground, where `bundleStartSlots` returns null.
- The walk's own doc comment already says "across plain joints and crossover nodes"; the code is looser than its
  comment.

## Simplest model and invariant
- **Invariant: the start's own track is followed only across joints where R13 pairs track for track: the node holds
  exactly one other piece of 2+ tracks, with the start piece's count (crossover singles there are allowed). Anywhere
  else the walk stops, and every track the pointer is over is its own pick; the sim's dry run says placed or refused.**
- **Why nothing simpler:**
  - Drop the own-track filter: T-5201's case comes back (dragging a crossover along a double snaps onto the start's
    own rail), and the sim has no rule refusing a track laid along a rail (`find_crossings` compares centre lines and
    exempts crossover hosts), so it would lay one.
  - Send each node's stored pairs (`connector(.., true)`) to the app and follow them: exact everywhere, but a new
    snapshot buffer, stride and reader for one hover filter. T-5489 (each rail its own record, after 0.5) makes "own
    track" a stored id and retires the walk anyway.
  - Stop at the start's own piece (no walk): after a crossover splits a double, dragging past the crossover node snaps
    onto the own rail again (T-5201's verified case).
- **Rule rows enforced:** precedence 1 (the track end the pointer names is the player's act; the app no longer swaps
  it), R1 (each track its own unit: the sibling double's tracks are not the start's), R13 (the walk crosses exactly the
  joints R13 pairs one to one), R5 (the ghost finishes on the rail it joins, the one under the pointer), R36 (hover and
  click run the same `snap`, so the hover's result is the click's). No row changes: this makes the code match them.
- **Not covered (no task proposed):** a single from a track back onto the same track along the same chain, e.g. round
  a U of double within 8 plain joints, is still hidden, because only a sim "no track on a rail" rule could tell it from
  T-5201's drag. Not her report; I'm not sure a player meets it. T-5489 ends it.

## Changes
- **app/src/map/trackSnap.ts `bundleStartSlots`**, the inner `walk`: the hop test reads every other piece at the
  node with 2+ tracks; it carries on only when there is exactly one and its count equals `nTracks`. The platform stop,
  the 8-hop cap, the a/b flip and the NaN start stay. Its doc says the rule as above, citing R13.
- Nothing else: `onStartTrack`, `slotTargetsAt`, `pickNodeTrack` and `snap` keep their code and read the corrected map.

## Deletes
- None. One test replaces another inside `walk`.

## Readers, from a search (one owner each)
| Thing | Owner | Readers |
|---|---|---|
| `bundleStartSlots` | app/src/map/trackSnap.ts:378 | trackSnap.ts:98 (`snap`), :698 (`slotTargetsAt`) |
| `onStartTrack` (unchanged) | trackSnap.ts:369 | trackSnap.ts:103 (node hit), :185 (edge hits), :719 (slot bubbles) |
| `slotTargetsAt` (unchanged) | trackSnap.ts:658 | trackSnap.ts:57 (node reach in `snap`), :299 (`pickNodeTrack`); app/src/map/toolMarks.ts:120 (the bubbles drawn) |
| `edgesAt` (read only) | trackSnap.ts:493 | the walk's node list, as today |

No sim reader: the pick goes to the sim as today (`route.rs` `single_track_pick` honours a pick on a piece across the
node).

## What the player will see
With single track picked, a track drawn from one of the two doubles a quad splits into can now end on either track of
the other double: at its loose end both tracks get a bubble, and mid-piece both can be hovered. Over the track that
runs the right way the ghost is laid in one stroke; over the one that runs the other way it is refused with the
existing "Track runs the other way". Drawing a crossover along a plain double, across its joints and crossover nodes,
is unchanged. No new text.

## Edit time
Per pointer move while drawing a single from a 2+ piece: the walk already reads the node's piece list (`edgesAt`,
cached); it now counts the 2+ pieces in it. At most 8 hops each way. No scan in a loop over stops, pairs or lines, no
cache skipped, no whole-save work per edit or preview. Nothing in the sim.

## Derived state
None. `bundleStartSlots` is worked out per call from the world's edges, as today.

## Production files
- trainworld/app/src/map/trackSnap.ts#bundleStartSlots
- No docs (rows unchanged). Changelog: one `--fix` item, track area, e.g. "A single track drawn between the two
  doubles a quad splits into can join either of the other double's tracks" (the worker writes it).
- **Overlap with open trees (12-11):** none edits trackSnap.ts. t6069 edits app/src/game/oneTrack.ts (`trackDir`,
  which `slotTargetsAt` imports) and app/src/map/trackHover.ts: no shared function. t6119, t6128, t5900 are sim only.

## T-6114 and T-6119
- **T-6114 (plan notes/T-6114-plan2.md)** changes where a laid end sits (ends.rs `end_eases` reads pairs, the route's
  pins go). It does not touch which track the app picks, so it does not fix T-6068, and they share no file. Either
  order.
- **T-6119 (running, tree t6119)** changes what an exact-stop click does to a track's direction (platforms.rs,
  oneway.rs, save). No shared file or rule with this.
- **The task's second sentence** ("making a single track one-way changed which track a line used") is not this fault
  and is left out. Setting a way never re-lays track (R12), and R33 routes a touched line again by the quickest round
  trip, so a line moving track can be correct; without the line and save it can't be told from a fault. See the ask.

## Test and done command
- **No new standing check or unit test** (one function; the Node test runner for app files is `npx vite-node`, which a
  Neon builder can't run).
- **One game run** (budget "App logic"), by the player's path in a fresh world (`play.mjs`), copying her shape: a
  straight quad; two doubles drawn off its loose end, one on each pair (k = 2 picks at the quad end, T-6081), parting
  as in her shot; single track picked; click the lower double's outer track at its loose end; move to the upper
  double's loose end.
  - **On master first** (the tree before editing): `reads.snapAt` over the upper double's outer track names its inner
    slot, and `reads.drawing().preview.ok` is false. **Stop rule:** if master already names the outer slot, the shape
    is not this cause (most likely one double chain looping back on itself); stop and report the shape and the
    `bundleStartSlots` map it produced.
  - **After:** over the outer track the pick names the outer slot and the preview is ok; over the inner track the pick
    names the inner slot and the tag reads "Track runs the other way"; a click on the outer lays it in one stroke (one
    new single, both ends on the outer tracks). The same from the upper double back to the lower one.
  - **T-5201 still holds:** on a plain double with one crossover laid, a single started on track 0 and dragged past
    the crossover node over track 0 snaps to nothing there, and over track 1 picks track 1.
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`
- Any other unexpected result: stop and ask, with what was expected and got.

## Estimate and builder
- About +6 / -2 lines plus the game run. Similar: T-5836 (app snap fix, +132/-188) launch to landing 29 min; the
  T-6114 fallback 33 min. **About 30 min, Gemini Neon** (track work).

Ask Anita: after you made the loop's single track one-way, which line switched track, and did its trains get slower? If you don't remember, we'll drop that part of the task.

VERDICT: simplest
