# T-6195 — Add passing tracks lays the crossovers locals need

## Track lead's calls, 12-28 (they win over what follows; read against the code, nothing run)

**Not built yet.** On 12-16 Anita put this task by name among the new track features that wait until the track goals have no holding tasks (`DECISIONS.md`, ask a-2026-12-16-50). It also comes after T-7911's landing 3, which rewrites what steps 3 and 8 stand on (`Pin`, `RunStop.place`, the list of platforms). Read the plan against the code again then.

1. **R117's new line:** the wish is settled, hers of 12-11 ("i do want actual crossovers to be laid"). The wording goes to her when this is next to build, with old and new text.
2. **D1:** yes, the round trip through the new platforms. A picked platform works that way today. R117's line says it, so D1 keeps its words.
3. **Auto-build off:** tracks, no crossovers.
4. **A line that can't reach them:** tracks stay, the line stays as it is, no half set, no warning.
5. **Station by station.** Today `outer_plat_ops` changes all of a line's stops at once and drops them all when no route is found. That hardly ever fails while a platform is only a preference. Once the platforms are required, one station out of reach would keep the line off the passing tracks at every other. So: each station on its own, both directions together.
6. **The price is worked out often.** `passing_cost` runs again for every station listed under Crowding upgrades each time the map changes. Search for crossovers in the price only where a line that would move can't reach the outer track. By reading that is wide track such as four tracks; on a double the tracks outside join by themselves. The builder counts the searches for that list on the big save, before and after.
7. **One more test:** after Construct, an edit elsewhere that routes the line again leaves it on the passing track. The place is only a preference again by then, so nothing else guards this.

The correction to the old diagnosis is right: `RunStop::stand` asks for the platform only when it is picked, so the search can succeed on the inner track.

## Diagnosis

**Worth doing.** Anita explicitly wants real crossovers (`trainworld/TASKS.md:373–375`). The simplest model is to ask the existing crossover proposer for the local's round trip through the new platforms. The tracks, their joins and the line's route already have representations.

- [R] `trainworld/notes/T-6150-diagnosis.md:36–43` describes the 4-to-6 fan correctly for the reported case. Today's `t4796` draws four real crossovers and constructs them before testing Add passing tracks (`trainworld/sim/src/track/overtake/tests.rs:634–663`). That removed the original failing case from the test.
- [R] `passing_ops` lays the tracks and platforms. `Op::Outer` requests the subsequent platform move, immediately or at Construct (`trainworld/sim/src/track/passing.rs:88–99`, `trainworld/sim/src/track/wasm/links.rs:289–311`).
- [R] `outer_plat_ops` chooses the eligible lines and platforms, changes each Auto stop's `place`, then calls `CycleInput::on_track` (`trainworld/sim/src/track/passing.rs:138–217`). That searches existing track.
- **The old diagnosis needs one correction.** An Auto stop's changed `place` is a preference. `RunStop::stand` requires the place only when pinned (`trainworld/sim/src/track/runs.rs:225–242`, `trainworld/sim/src/track/net/cycle.rs:468–474`). The search can succeed on the inner track. Checking only for a failed cycle would miss that case.
- [I] The cause is clear. No stage of this edit asks for the crossovers needed by a round trip required to use the outer platforms. I haven't established how many crossovers today's proposer would choose.

## Plan

## The rule

Add passing tracks includes the real crossovers needed to put eligible Auto stops on their new passing platforms. A running line keeps its built route until Construct. A player-picked platform stays picked.

**Rows** in `trainworld/docs/track-rules.md` — R13 (79), R48 (106), R97 (138), R117 (140), D1 (147), R63 (150), R32–R33 (160–161), R36 (165), R102 (173).

## Track lead calls

1. Ask Anita to approve adding to R117, “Add passing tracks also plans the crossovers needed to reach those platforms, where they fit.”
2. Confirm D1 applies to the round trip **through the requested passing platforms**. The existing inner route otherwise defeats the request.
3. Recommend respecting Auto-build off, leaving the tracks available to build without automatic crossovers.
4. Recommend keeping usable passing tracks where a local cannot reach them, leaving that local unchanged and laying no incomplete set. Confirm whether she wants a warning.

## Steps

1. Extract the existing eligibility and outer-platform selection from `outer_plat_ops` into one shared function. Keep the ranking, ties, directions and player picks exactly as written (`trainworld/sim/src/track/passing.rs:169–207`).
2. Give that function the existing `include_planned` choice of `passes_beside_track` (`trainworld/sim/src/track/compile.rs:1461–1473`). Planning includes the new tracks. Ordinary operation retains today's choice.
3. Make one temporary routing input per eligible line, requiring its selected outer arrivals on both runs together. Use `Pin::Pinned` on the routing copy only. Leave the line's stored pins alone.
4. In `passing_plan`, retain the successfully sketched stations and plan their crossovers together after all the stations have been sketched (`trainworld/sim/src/track/wasm/upgrades.rs:313–344`).
5. In `wasm/turns.rs` expose a small helper using `CycleInput::of`, `View::Planned`, `lay_input`, `MidRun::UntilClosed` and `built=false`. Existing track that meets the request needs no additional crossover. See `trainworld/sim/src/track/wasm/turns.rs:114–133,799–842,1149–1164`.
6. Reuse `Laid` across lines. Mark before each line, verify its required cycle on the sketch, and `unlay_to` that mark on failure. Retain the existing dropped-spot check at `trainworld/sim/src/track/wasm/turns.rs:880–884`.
7. Unsketch crossovers before station edits. Return their ops and allocations with the station batch. Keep `add_passing_tracks`' single edit and failure release (`trainworld/sim/src/track/wasm/upgrades.rs:146–157`).
8. At the existing `Op::Outer` step, route with the same required arrivals and settle the resulting runs onto the original Auto data using `CycleInput::put_on` (`trainworld/sim/src/track/net/cycle.rs:357–375`). Preserve today's fallback where the requested cycle cannot close.
9. Quote the combined plan by its blueprint value change, using the existing single-track trial pattern. Release all allocations. Preserve the NaN and infinity answers (`trainworld/sim/src/track/wasm/upgrades.rs:159–185`).
10. Update `trainworld/docs/track-and-service.md:1098–1112`. No save field, additional Construct pass or change to Auto joins.

## Tests

- Extend `t4796_four_track_aabb_anchor_becomes_six_tracks` (`trainworld/sim/src/track/overtake/tests.rs:606–684`). Run both direction arrangements with and without the four hand-drawn crossovers. Enable automatic crossovers explicitly.
- **Fails on master [I]** — without the hand-drawn crossovers, require new blueprint crossovers, the quoted blueprint increase, and the local on the outermost track in both directions after Construct. Keep the existing `StopMoved`, six-platform and express assertions.
- With the hand-drawn crossovers, require no additional crossovers. With Auto-build off require none automatically laid. With a picked inner platform require it to remain there.
- Extend `t7403_locals_use_passing_tracks_built_later` (`trainworld/sim/src/track/wasm/passloop_tests.rs:890–938`) with the quad case. Check unchanged built service before Construct, Auto pins afterwards, quote rollback and Undo of the blueprint.
- Build the failing cases first. If the constrained proposer cannot close the original quad case, report its first missing move before expanding the proposer.

## Expected results that change

The previously unassisted quad gains priced blueprint crossovers and a local using the passing tracks. Existing reachable cases pay no extra. No expected change to the express, fan joins or through-track directions.

## Done when

From the repository root, in the builder's tree, run:

```sh
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/gates.mjs --change feature
```

The trip-figures budget applies (`trainworld/CLAUDE.md:114–124`). Obtain Anita's rule approval before landing a changed row (`trainworld/docs/track-rules.md:188–191`).

## Production files

```text
trainworld/sim/src/track/passing.rs#*
trainworld/sim/src/track/wasm/upgrades.rs#*
trainworld/sim/src/track/wasm/turns.rs#*
trainworld/sim/src/track/overtake/tests.rs#t4796_four_track_aabb_anchor_becomes_six_tracks
trainworld/sim/src/track/wasm/passloop_tests.rs#t7403_locals_use_passing_tracks_built_later
trainworld/docs/track-rules.md#*
trainworld/docs/track-and-service.md#*
```

VERDICT: simplest
