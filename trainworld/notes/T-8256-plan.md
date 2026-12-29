# T-8256 plan — Store real-network joins when building the network

**Call made mid-build, 12-29 09:42 (orchestrator, to t8256):** Reviewed: Neon found no fault, and your raw storage is settled in the plan's head (trainworld/notes/T-8256-plan.md on master, 5e0f0a1fe). World data built six cities with and without your change: same lines, stops, routes and free times; joints without ids 8 to 82 a city before, 0 after; Melbourne's waits move by 2 of 4,920 minutes, accepted. Two things left. (1) store_initial_joins runs on a world that already has lines and passes note=false: make sure line services can't be stale after it, in the simplest way (update them as an ordinary edit does for the lines it touched, or, if stored pairs always equal the fallback's so nothing can change, one short comment saying so and a test line that shows it). Don't add a checked edit path. (2) Rebase on master, run venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full and the gates, and read the final result before you report. Report what changed since your first report, the test result with counts, and the landing sentence.

Master `3aef0a421`. One landing, Gemini Neon. Read-only planning. No tests or builds run.
No departure from Anita’s request. No new player refusal or rollback under Track 4 or 9.

## Settled after the check (world data, 2026-12-29), wins over the text below

- The first joins are stored with raw application and derivation (`apply_and_derive_raw`), not `w.apply`. The full edit step also bends ends towards each other and drops pairs over `LEAD_M`, which would change real track that already runs by the fallback. Approved on purpose: no edit checks, because nothing is laid.
- `bench::synth` shares it as long as its network comes out byte for byte the same (it did, 24 lines).
- What stands in for the skipped checks: the test that the connector gives the same pairs before and after, `unstored_joint` in realsave, and the old against new comparison of cities.
- The method leaves line services as current as an ordinary edit does, or says why it needs nothing (pairs can't change for equal doubles).
- One call site in realsave, after both ways of building have merged stations.

## Simplest model and invariant

**Every live joint has its track-end ids and connections stored when the network is laid, before any line gets its turnbacks.**

Use the existing laying rule once on the finished raw network. Earlier, station merging can remove joints. Later, turnback edits have already read and changed some of them. Converting on load would leave the writer producing incomplete saves.

R13 already requires stored joins at laying (`trainworld/docs/track-rules.md:79`). Add 0 rows, rewrite 0, remove 0. Track 8 unchanged.

## What the player will see

New games on rebuilt real networks have the same tracks, lines, stops and journeys. Editing beside a previously untouched joint no longer produces the developer warning about missing track-end ids. Existing games stay as they are.

## Not asked for

None.

## Build

1. `trainworld/sim/src/track/world/reroute.rs`, new public `TrackWorld::store_initial_joins`. Move the all-node batch from `bench::synth` here. Use `store_joins_ops` with no added tracks, apply one nonempty batch, propagate failure. Keep the general operation builder crate-private.
2. `trainworld/sim/src/track/bench.rs`, `synth`. Call that same method and drop the unused `Op` import.
3. `trainworld/sim/src/bin/realsave.rs`, `main`. Both construction paths call it after station merging and any reload, before `cycle_line`. A failed batch fails the build. Never continue with guessed joins.
4. `trainworld/sim/src/track/net/conns.rs`, new public `Network::unstored_joint`. Return the first live node with at least two ports and an end whose id is zero. Use the same port and end reads as I6. A bare terminus is exempt.
5. `realsave::main` checks the final network after turnbacks and allocation, before writing bytes. Check the existing reload too, moving the file write after verification. Refuse with city and offending joint. No new standing check or repair pass.

## Where stored joins and the fallback differ

- Auto uses the opposite ports’ rank window and can fan multiple rails onto a narrower piece. With ids on both ends the stored pair decides (`trainworld/sim/src/track/net/conns.rs:383-438`).
- Two wholly fresh, unequal ports with at least two rails each are a cut. Storage joins free aligned rails within `LEAD_M`, leaving extras unmatched. A fresh narrower piece against a placed wider one keeps its window. A fresh wider piece can fan onto a placed narrower one (`trainworld/sim/src/track/net/conns.rs:847-859,909-949`).
- A line using a wider piece’s extra rail to reach the narrow piece could lose that movement. **Neither raw writer makes that case today.** Both lay doubles (`trainworld/sim/src/bin/realsave.rs:420,547`). Side-by-side doubles stay separate pieces, and merging copies a piece’s tracks (`trainworld/sim/src/track/legacy.rs:35-70,413-419`). Multiple arms alone do not make unequal ports.
- Keep Auto for raw construction, conversion of saves and clips below level 94, and already-written level 94+ real starts and their descendants with zero ids. Those newer files skip settlement. Below level 73 the older end conversion also applies. No save-level change (`trainworld/sim/src/track/save.rs:468,487`, `trainworld/sim/src/track/save/decode.rs:63-75`, `trainworld/sim/src/track/wasm/saves.rs:347-353`).

## Readers from grep

All paths below start at `trainworld/sim/src/track/`. No connection representation or reader changes.

| Thing | Existing readers, file:line | One owner |
|---|---|---|
| All-node initial batch | `bench.rs:166-170` | New `TrackWorld::store_initial_joins`, also called by `../bin/realsave.rs` |
| `store_joins_ops` | `bench.rs:167`, `world/reroute.rs:96` | `world/reroute.rs:68` |
| `store_joins` | `world/reroute.rs:70` | `net/conns.rs:783` |
| Explicit connector | `bundle_ways.rs:26`, `compile.rs:902,1763,1829,1842`, `net/conns.rs:1298,1551,1579,1636,1709`, `wasm/hop_way.rs:159`, `wasm/route.rs:1215` | `net/conns.rs:395-438` |
| Auto connector | `loops.rs:518`, `net/conns.rs:836,1132`, `wasm/saves.rs:200` | Same connector |
| Missing-id condition | `invariants.rs:674-676` on touched joints | I6 owns the rule. New `unstored_joint` owns the whole-build search |
| Final network | `../bin/realsave.rs:630-631,655-666,672` | `realsave::main` |

## Deletes

Delete `synth`’s private copy of initial storage and the writer’s path to serialization without it. No replaced save model. Keep existing conversion and compatibility reads. Do not resave old cities as a substitute for rebuilding.

## Edit time and derived state

Two build-time verification scans and one initial batch, outside line, stop and pair loops. No edit, preview, pricing or cache changes. No new derived state. The ordinary batch updates stored ids, pairs and compiled connectivity.

## Production files

- `trainworld/sim/src/bin/realsave.rs#main`
- `trainworld/sim/src/track/world/reroute.rs#store_initial_joins` (new)
- `trainworld/sim/src/track/net/conns.rs#unstored_joint` (new)
- `trainworld/sim/src/track/bench.rs#synth`
- `trainworld/sim/src/track/invariants_tests.rs#synthetic_network_lines_hold_and_time`

## Done command, fixture and budget

- Extend `synthetic_network_lines_hold_and_time` (`trainworld/sim/src/track/invariants_tests.rs:530-539`). Its existing `bench::synth` double-track fixture must have joints, none unstored, and a second initial storage pass must leave ids and pairs unchanged. Keep its existing timing work separate. No new track test.
- Existing coverage includes `t6150_a_wider_end_meets_a_narrower_one_in_a_fan`, `t6551_delete_tracks_keeps_straight_joins` and `t6551_old_save_0502_passing_tracks_stay_joined` (`trainworld/sim/src/track/wasm/conns_tests.rs:333,605,701`).
- The synthetic fixture already stores joins on master. It proves the extraction, not the writer bug. The existing Hiroshima build is the failing writer fixture. Confirm its missing ids before the fix. If it does not reproduce in two runs, stop and report the needed shape.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- Trip figures, sim budget. Full Rust suite including binary compilation, no worker game checks, benchmarks or figure diff. No existing game-check results required. The allowlist verdict function returned allowed for Gemini and Claude with the temporary directory supplied explicitly because the read-only shell cannot probe it. The suite itself remains unverified.

## Before rebuilding and shipping

- World data owns the comparison and rebuild. Preserve `artifacts/trainworld/scratch/t8193/out` read-only. I found 61 network files and 61 passing reports, but only 18 reports contain detour results. Measure missing baselines on scratch copies with current `realauto.detours`.
- Start with Hiroshima, Moscow and Hong Kong. Run master and candidate writers on identical existing corridor inputs in separate scratch directories, preserving handedness and slow reporting. Regenerate game saves and reports. Do not rerun extraction or change junction geometry for this comparison.
- Compare identified running lines, ordered stops including repetitions, reload active/mended counts, refused turnbacks, detoured hops and distances, `held_high` and each line’s free and held minutes. Use `trainworld/pipeline/realauto.py:1651-1688,1715-1751` and `trainworld/sim/src/bin/realsave.rs:751-775`. A passing report alone misses detours.
- Stop on a missing id, failed batch, lost line, changed stop sequence, new detour or unexplained wait or routing difference against same-run master. Report the first affected city, line and hop. Do not loosen the storage rule.
- After landing, rebuild the save and game-save stages for all 61, repeat the comparison, and refresh approved shipped starts through world data. City selection and publishing remain separate.

## Estimate

**45–60 minutes**, one Neon worker, excluding world data’s rebuild. T-8240 took about 75 minutes launch to landing for a larger junction and reporting change (`trainworld/notes/launches.jsonl:2834`, `trainworld/notes/landings.jsonl:2170`). The estimate is uncertain because landing elapsed time includes review.

VERDICT: simplest
