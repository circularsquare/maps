# T-6881 plan: no "Too many tracks meet here" refusal

**Call made mid-build, 12-17 19:07 (orchestrator, to t6881):** Stop here: t6881_an_eight_track_station_takes_an_inlet_on_every_track failed 3 runs in a row. Don't run it again or change more code. In notes/T-6881.md write what the test expects, what it got on the last run (the assert lines), what you changed so far, and your read of why it still fails. Then report with Fate: left. A diagnosis takes it from there.

**Call made mid-build, 12-17 19:18 (orchestrator, to t6881):** Diagnosis (Opus, notes/T-6881-diagnosis.md in your tree): no port limit is left; the failure is the test's setup. Fix only trainworld/sim/src/track/wasm/conns_tests.rs: line 101 add_station(10, far, ...) -> add_station(1, far, ...), and line 103 &[10, st] -> &[far, st]. Then run that test once, the full suite (agent_cargo.py test --full), agent_cargo.py wasm, typecheck, gates.mjs --change fix, and report. Ask with question.py before changing any other test's expected result or loosening a check.

## Calls from the plan check (orchestrator 15, 12-17, notes/T-6881-check.md)
- `ports_at` keeps the `n + 2` layout: the host's two codes are written into the two tail slots after the `n` piece ends, exactly where `derive_node` and the readers (`port_end`, `compiled_port_side`, `port_links`, `one_sided`) expect them, never pushed past them.
- Widen the compiler-caught `u8` sites too: the `.moves` closures in `compile.rs` `drop_moves`, `wasm/conns_tests.rs` `has_crossing_move`, `wasm/crossover_tests.rs` `moves`, and `MeetEnd.port` in `net/conns.rs` `nearest_pairs`.

Written 12-17 against master 3ca7affac. Read-only: nothing here was run. Paths are under `trainworld/sim/src/track/`
unless they start with `app/` or `docs/`.

**Goals check (Track 4, Track 9):** removing the refusal adds no new refusal, rollback or "edit is undone" anywhere.
Nothing else stands in for it: every reader of the cap becomes a growable list. Goal Track 4 gets truer; no goal gets
less true.

## Diagnosis
- **The only place it is raised:** `net/edit.rs` `Network::set_edge` (edit.rs:304-305): an edge end may not join a
  node that already has `MAX_PORTS` (8) piece ends, counted by `port_count` (edit.rs:48-49), where a blueprint
  host's piece counts 2. The issue is `Issue::TooManyPorts` (net.rs:918), named in wasm/copy.rs:88 and
  wasm/rebuild.rs:944, shown by app/src/game/issues.ts:36 as "Too many tracks meet here."
- **What it counts:** piece ends at one node, not tracks. A piece holds up to 16 tracks (R2, `tracks.rs`
  `MAX_TRACKS`), so 8 pieces could already bring 128 track ends.
- **Why the cap exists:** implementation only (notes/T-3790.md "Why 8"; no rule in SPEC, docs, track-rules or wiki).
  `Ports` (net.rs:100-106) keeps a node's piece ends, sides and ranks in fixed arrays of 8, `Ports::add` (net.rs:119)
  stops at 8, and per-node scratch tables and two `u8` bit sets are sized to 8. Without the check, a 9th end would
  index past those arrays and panic, or shift a bit off a `u8`.
- **What else breaks without it:** the compiled moves are `(u8, u8)` indices into a node's track ends
  (compile.rs:155, :710, :714). Fine up to 255 ends, which 8 pieces can't pass; uncapped pieces could, and the
  `as u8` would wrap silently. `PortIx(u8)`, `EndAt.port`, `MeetEnd.port` and `rank` are `u8` too.
- **A player hits it today:** an eight-track station's piece ends at a node; the player draws a single inlet to each
  of its eight track ends there. That is 1 + 8 = 9 piece ends, so the 8th inlet is refused (the ghost turns red
  with the tag, the click does nothing; T-3790's probe, artifacts/trainworld/t3790/limitcheck/ninth-1.png). Same for
  any junction where a 9th piece meets one point, and 2 sooner on a node a blueprint piece passes through. The
  real-network import (`realauto`) also silently drops edges refused this way (notes/T-3790.md "Cause").
- **Saves:** ports aren't saved (derived from edges at load), so no save format change.

## Simplest model and invariant
- **Invariant:** a node's ports are a list as long as the piece ends that meet it; nothing in the track model holds a
  node's ports, its track ends or the moves between them in a fixed-size array or a fixed-width bit set.
- **Model:** keep `Ports` exactly as it reads today, with growable lists in place of the arrays. `end`, `side`, `rank`
  become `Vec`s; `n` stays the physical end count (widened to `u16`). The lists always have room for `n` plus a
  host's two ends, as the arrays always had: `derive_node` keeps the host ends' side and rank in that tail, and
  `compiled_port_side`, `port_links` and `one_sided` read it. `Ports::default` and `Ports::add` keep that room;
  `remove` leaves the tail as it is now. This keeps all ~270 `p.end[j]` / `p.side[j]` / `p.rank[j]` sites and the
  ~115 `.n` sites as they are, so the diff is the arrays, the masks and the index widths.
- **Indices widen to `u16`:** `PortIx`, `EndAt.port`, `MeetEnd.port`, `Ports.rank`, `NodeTracks.moves` and `.turns`.
  The `as u8` casts go. 65,535 piece ends or track ends at one node is past what a save can hold, so it is no cap.
- **`ports_at` returns `Cow<Ports>`:** borrowed on nodes with no blueprint host (nearly all), owned only where it
  appends the host's two ends. Copying a `Vec`-backed `Ports` on every call would add three allocations to each of
  99 call sites, some in the reach search that runs on every preview. A caller that holds it across a `&mut self`
  call takes `.into_owned()`.
- **Why nothing simpler:** raising `MAX_PORTS` (16, 32) keeps a refusal, so the goal is still broken, and makes every
  node's inline `Ports` bigger on every save. Moving the host ends into `node_ports` ("store once") would remove the
  derived tail, but changes what `node_ports[..].ends()` means at ~60 readers that expect physical ends only. It's
  worth doing someday as a refactor, not inside a goal fix.

## Track rules
- Rows added 0, removed 0. The cap was never a rule. R9 ("Tracks meet end to end at nodes, and trains take only the
  moves stored there.") keeps its wording, the only sane reading being "any number of them". Its Check column gains
  the new test.

## Changes
- **net.rs:** delete `MAX_PORTS` and `Issue::TooManyPorts`. `Ports`: `n: u16`; `end: Vec<u32>`, `side: Vec<u8>`,
  `rank: Vec<u16>`; drop `Copy`; a hand-written `Default` with room for two host ends. `add` grows the lists and
  returns nothing (it can no longer fail); `remove` as now.
- **net/edit.rs:** `set_edge` loses the port count check. `port_count` returns `u16`. `ports_at` returns `Cow`,
  pushing the host's two codes onto an owned copy. Its `assert!(real <= MAX_PORTS - 2)` goes.
- **net/derive.rs:** `derive_node`: `out` and `lat` become `Vec`s sized to the port count; `rank` stored as `u16`;
  the final `p.n = real` is kept (the host tail stays in `side`/`rank`). `ends_seen`, `built_ends`, `EndSeen`: `u16`
  moves and rank.
- **compile.rs:** `build_node_tracks`: `onto`, `start`, `drawn`, `chords`, `place` become `Vec`s sized to `k`
  (`start` to `k + 1`); `moves`/`turns` pushes cast to `u16`. `NodeTracks.moves`/`.turns` become `Vec<(u16, u16)>`.
  `PortIx(u16)`. `port_links` returns the other-side port indices as an iterator in place of a `u8` mask; `ends_in`
  is deleted.
- **wasm/route_search.rs:** `reach_from_ends` walks `port_links` plus the arriving port (when `turn_end`) in place of
  `on | 1 << arr` and `ends_in`.
- **net/conns.rs:** `EndAt.port`, `MeetEnd.port` to `u16`. `NodeRanks.port_count`, `.non_loose_count` and `auto_rank`'s
  tables become `Vec`s sized to `p.n`. `connector_with`'s `stored` bit set becomes a sorted list of port pairs
  (looked up as a pair, not a bit), with its `< MAX_PORTS` guard gone. `store_joins`' `all_fresh`/`any_fresh` and
  `settle_old_joins`' `port_count` become `Vec`s sized to `p.n`.
- **shunt.rs:** `parallel_host_slot_free` drops its two `>= MAX_PORTS` clauses (a crossover host no longer gives up on a
  crowded node).
- **wasm/copy.rs** `named`, **wasm/rebuild.rs** `culprits`: drop the `TooManyPorts` arm.
- **app/src/game/issues.ts:** drop the `TooManyPorts` line. The key goes with
  `node trainworld/checks/l10n.mjs drop issues.tooManyPorts` (en.json, context.json, every language's messages and
  sources at once; never by hand).
- Every other compile error from dropping `Copy` (legacy.rs:316, net/edit.rs:54, wasm/edits.rs:994,
  world/remap.rs:443, conns.rs:377) is a `&` or `.clone()`, no logic change.
- **docs/track-rules.md** R9: Check column adds the new test. **notes/refusals-2026-12-14.md:** drop "or 8 pieces".

## Readers, from a search (one owner: `Ports`, written by `set_edge` via `add`/`remove` and by `derive_node`)
- **`MAX_PORTS`:** net.rs:24, :103-105, :119; net/edit.rs:57, :304; net/derive.rs:426, :437; compile.rs:20, :232,
  :609, :617, :619, :620, :646; net/conns.rs:117-118, :125-126, :365, :370, :635-636, :812; shunt.rs:160-161.
- **`u8` port bit sets:** compile.rs:231 `ends_in`, :1299-1301 `port_links`; wasm/route_search.rs:381-383;
  net/conns.rs:365-372, :395.
- **`u8` port and end indices:** compile.rs:91 `PortIx`, :129, :155 `moves`, :160 `turns`, :686, :710, :714;
  net/conns.rs:24 `EndAt.port`, :49 `MeetEnd.port`, :236, :246; net/derive.rs:462 `rank as u8`, :666 `EndSeen`,
  :670, :703.
- **Readers of `.moves`/`.turns` indices** (cast `as usize`, compile unchanged): compile.rs:703-721, :985, :992, :1028,
  :1150, :1251, :1284, :1361; net/derive.rs:675; wasm/lines.rs:1238; tests conns_tests.rs:15, :78, :399-400,
  crossover_tests.rs:41, lane_preview_tests.rs:470, trackpaths_tests.rs:55, trackrec_tests.rs:21.
- **`TooManyPorts`:** net.rs:918; net/edit.rs:305; wasm/copy.rs:88; wasm/rebuild.rs:944; app/src/game/issues.ts:36;
  `issues.tooManyPorts` in en.json:1231, context.json:1229 and 17 languages' messages/ and sources/.
- Nothing reaches the app or the save: no port index is sent to JS (`.port.0 as f64` etc.: no hits), and
  save/decode.rs:656 only reads `ends()`.

## Deletes
- `MAX_PORTS`, `Issue::TooManyPorts`, `compile::ends_in`, the `assert!` in `ports_at`, the check in `set_edge`, the
  `MAX_PORTS` clauses in `parallel_host_slot_free`, the two match arms, the issues.ts line, the `issues.tooManyPorts`
  key in every i18n file.

## What the player will see
Connecting tracks at a node is no longer refused for how many meet there: an eight-track station takes a single inlet
on every track, and a junction takes a 9th, 10th or 20th piece. The "Too many tracks meet here." message is gone. No
new control or text. A crossover laid automatically beside a crowded node may now find room it used to skip.

## Not asked for
- None to build. One finding for Anita: R2's per-piece limit (16 tracks on one piece, the `Tracks` refusal) is also not
  on Track 4's list. The track tool can't lay more than 16, but adding a 17th track to a 16-track piece is refused.
  Should that become its own task?
- Idea: once this lands, the next real-network import (`realauto`) keeps the edges it used to drop at a 9th end, so
  some real-world lines that were missing would run. That shows only after a rebuild, not in this landing.

## Edit time
- No whole-world scan added; nothing skips a cache. Per touched node, `build_node_tracks` and `derive_node` allocate
  a few small `Vec`s sized to that node's ports (already doing several). `ports_at` stays allocation-free except on
  hosted nodes (`Cow`). `connector_with` looks pairs up in a short list instead of a bit. All are per node, bounded
  by that node's ends.
- **Memory:** `Ports` goes from 52 bytes inline per node to about 40 inline plus three small heap lists, roughly
  +50 bytes per node. Ask the orchestrator for one `perf_bench` NYC run at landing, judged on memory first. If it
  moves by more than noise, the follow-up is one list of 8-byte port records (one allocation per node).

## Derived state
None new. `Ports` is derived as today (`set_edge` adds and removes physical ends, `derive_node` sets sides and ranks,
including the host tail). The tail rule ("room for `n` plus two") has one owner, `Ports` itself.

## Production files
- trainworld/sim/src/track/net.rs#MAX_PORTS#Ports#Issue
- trainworld/sim/src/track/net/edit.rs#port_count#ports_at#set_edge
- trainworld/sim/src/track/net/derive.rs#derive_node#EndSeen#ends_seen#built_ends
- trainworld/sim/src/track/compile.rs#PortIx#NodeTracks#ends_in#build_node_tracks#port_links#one_sided
- trainworld/sim/src/track/net/conns.rs#EndAt#MeetEnd#NodeRanks#auto_rank#connector_with#store_joins#settle_old_joins
- trainworld/sim/src/track/wasm/route_search.rs#reach_from_ends
- trainworld/sim/src/track/shunt.rs#parallel_host_slot_free
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/wasm/rebuild.rs#culprits
- trainworld/sim/src/track/wasm/conns_tests.rs#t6881_an_eight_track_station_takes_an_inlet_on_every_track
- the `Copy` fallout: legacy.rs, wasm/edits.rs, world/remap.rs (one line each, named by the compiler)
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/i18n/** (only through `l10n.mjs drop`)
- trainworld/docs/track-rules.md (R9 Check column), trainworld/notes/refusals-2026-12-14.md

## Test (one, in wasm/conns_tests.rs, beside R9's `t4826_a_pair_decides_the_move`)
- Fixture: `straight(8, len, &[(mid, "S")])` from wasm/tests/scenes.rs (scenes `straight`), built. Draw a single
  from open ground to each of the eight station tracks' ends at the station piece's end node, the way the track tool
  lays them (`ends(free(..), at_node(..))`, as other conns tests do).
- It must show: all eight draws accepted with no issue; that node has 9 piece ends; each inlet has a compiled move
  onto its own station track (`moves_from`); a line from the 8th inlet's far end to S runs.
- Stop rule: the test passes and the full `agent_cargo.py test` suite passes with no expected result changed. At
  landing, the orchestrator's NYC figure run should match master's total rail trips exactly (no save has a node
  over 8 ends, so any shift means a bug).

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/l10n.mjs drop issues.tooManyPorts`, then `node trainworld/checks/i18n.mjs`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`
- Budget row: "Trip figures, sim" (no `--full`: routes and capacity don't move), plus one `perf_bench` NYC memory run
  at landing (orchestrator's builder).

## Estimate and builder
- About 180-250 lines changed across 12 files, mostly mechanical and compiler-guided, plus one test. T-5852's L1a
  (Neon, +229 lines) took 58 minutes. **About 60-75 minutes, Gemini Neon.** One landing.

VERDICT: simplest
