# Split plan: T-4798 (turnback crossovers) and T-3975 (Build crossovers offer)

Both tasks exceed one 500k-token agent context (compare `notes/agent-tokens.jsonl`: T-3971 real loops took 411k + 385k + 380k across three agents; T-3974 took 335k + 360k + 281k). Each stage below is self-contained, keeps master working, and fits one agent (~150k-380k tokens).

## T-4798: Turnback crossovers laid with the stop edit

### Stage 4798-1: Crossover spot finder and turnback placement on stop edits
- **Context:** Generalize `crossover_ops` for any two slots on 2+ tracks (one-way/two-way, `built` flag, spread-clear) and add a free-spot finder in a new `wasm/crossovers.rs`; stop edits lay a blueprint turnback crossover within 200 m (arrival side first, then far side; buffer-stop stretch set two-way; falls back to internal turn if none fits). Internal turns stay until 4798-2.
- **Goal:** Rust tests pass: stop edits lay a turnback crossover on double/quad/buffer-stop termini, undo removes both, and tight spots fall back cleanly.
- **Files:** `sim/src/track/wasm/crossovers.rs` (new), `wasm/draw.rs`, `wasm/lines.rs`, `wasm/platforms.rs`, `wasm/crossover_tests.rs`.
- **Size:** 50-75 min, ~250-350k tokens (like T-3974 stage 1: 77m / 335k; T-3977: 57m / 289k).

### Stage 4798-2: License turns by crossover, refuse delete, convert old saves
- **Context:** Restrict 2+ track internal turns in `compile.rs` to stops where no crossover fits; keep turning capacity booked as a turn place only; refuse deleting a turnback crossover naming turning lines (or reroute over another nearby); convert old saves free at load (`lay_old_turnbacks`, bumping save level).
- **Goal:** NYC figure diff identical; turning line keeps its figures on a terminus; deleting its crossover refuses or reroutes by name; old save loads with free built crossovers.
- **Files:** `sim/src/track/compile.rs`, `capacity.rs`, `world.rs`, `save.rs`, `wasm/links.rs`, `wasm/crossovers.rs`, `app/src/workers/saveFile.ts`, `pipeline/readsave.py`.
- **Size:** 60-90 min, ~280-380k tokens (like T-3974 stage 2: 77m / 360k; T-4827: 68m / 261k).

### Stage 4798-3: Remove drawn turnback strokes and rebuild sandbox starts
- **Context:** Delete `turnbackStrokes` and its shader/renderer path now that turnbacks are real track (keeping passing-track strokes if T-3972 is still open), rebuild sandbox starts with real turnback crossovers, and update track/map docs.
- **Goal:** Typecheck clean, 1 game run shows real turnback crossovers without drawn fakes, and sandbox starts load cleanly.
- **Files:** `app/src/map/network.ts`, `renderer.ts`, `rendererDraw.ts`, `rendererShaders.ts`, `pipeline/realnet.py` (ship), `docs/ui-map.md`, `docs/track-and-service.md`.
- **Size:** 25-45 min, ~150-220k tokens (like T-4812: 38-45m / 204-236k; T-4828: 44m).

## T-3975: Build crossovers offer (includes T-4793)

### Stage 3975-1: Relaxed search and crossover placer in sim
- **Context:** After a failing hop in `net/paths.rs`, run a relaxed Dijkstra with virtual same-piece track hops (`S_time + 600 s`, skipping purpose-barred tracks) on both runs; reuse 4798-1's spot finder back to the previous stop to plan crossovers (or return no-room stations), plus a single-undo combined apply op.
- **Goal:** Rust tests pass for fifth-track stop, far-track Pick platforms, return-run needs, purpose-barred skips, no-room `(A, B)` refusal, and single-undo apply.
- **Files:** `sim/src/track/net/paths.rs`, `net.rs`, `wasm/crossovers.rs`, `wasm/lines.rs`, `wasm/platforms.rs`, `wasm/vias.rs`, `wasm/crossover_tests.rs`.
- **Size:** 55-80 min, ~250-350k tokens (like T-4909: 97m / 275k; T-4674: 63m / 436k).

### Stage 3975-2: Build crossovers offer UI and blueprint preview
- **Context:** Wire sim crossover offers through the worker (`clockEdits.ts`, `protocol.ts`), `issues.ts`, `tools.ts`, and `ToolNotes.tsx`: show refusal text when no room, or offer modal with blueprint S-curve preview on the map and one-click accept (one undo takes back both crossovers and stop edit).
- **Goal:** Typecheck clean + 1 game run: fifth-track line and far-track Pick platforms each succeed in one click, and Undo reverts both.
- **Files:** `app/src/workers/protocol.ts`, `clockEdits.ts`, `game/issues.ts`, `game/world.ts`, `map/tools.ts`, `map/network.ts`, `ui/ToolNotes.tsx`, `i18n/messages/en.json` (+ `sources/`, `context.json`).
- **Size:** 40-65 min, ~200-300k tokens (like T-4929 app half: 31m / 277k; T-4773: 59m / 348k).

### Stage 3975-3: Crossover offer for a long way around (T-4793)
- **Context:** On a line's own stop/platform/route click (never on reroutes of other edits), run 3975-1's relaxed search on hops between 2+ track pieces; when the actual route is >=1.5x as long or >=2 min slower, offer the planned crossovers with minutes saved and "Keep this way".
- **Goal:** Rust test for the 1.5x / 2 min trigger + 1 game run accepting and declining the detour offer; no extra search during track-edit reroutes.
- **Files:** `sim/src/track/wasm/crossovers.rs`, `wasm/lines.rs`, `wasm/platforms.rs`, `app/src/workers/clockEdits.ts`, `map/tools.ts`, `ui/ToolNotes.tsx`, `i18n/` files.
- **Size:** 30-50 min, ~150-240k tokens (like T-4896: 16m / 266k; T-3982: 34m / 206k).

## Shared code and build order
- **Order:** `4798-1` -> `4798-2` -> `4798-3`, and `4798-1` -> `3975-1` -> `3975-2` -> `3975-3`.
- **Shared seam (`wasm/crossovers.rs`, `wasm/lines.rs`, `wasm/platforms.rs`):** `4798-1` owns the shared spot finder and generalized `crossover_ops`; `3975-1` must start after `4798-1` lands (or go to the same agent). `4798-2` and `3975-1` can run in parallel once `4798-1` lands, as `4798-2` stays in `compile.rs`/`save.rs`/`links.rs` while `3975-1` stays in `net/paths.rs`/`wasm/crossovers.rs`.
- **Same-agent pair:** `3975-2` and `3975-3` share the worker/modal/tools offer flow; run back-to-back or with one agent if under 300k after `3975-2`. `4798-3` is independent of `3975-*` (note: coordinate `network.ts` `turnbacks` buffer with T-3972).

## Calls for Anita
- **Auto-placed S speed (4798-1, 3975-1; what players get built):** Open call #2 in `T-4758.md` — lay auto-placed crossovers for the track's own speed where room allows (~170 m at 160 km/h, shorter down to 40 km/h), or always 80 km/h (~85 m)?
- **Turnback blueprint vs built on stop click (4798-1; price/build behaviour):** Confirm stop edits lay turnback crossovers in the blueprint (priced as single track, paid at Construct) rather than charging immediately on the stop click.
- **New UI text (3975-2, 3975-3; drafts from `04-stops.md` / `T-4758.md`):**
  - `"{line} can't reach that track without a crossover."` / buttons `"Build crossovers"`, `"Cancel"`
  - `"Build {n} crossovers for {price}"` (and whether offer is one-step modal with price or two-step preview then build)
  - `"No room for crossovers between {A} and {B}"`
  - `"A crossover would save {line} {minutes} min here."` / buttons `"Build crossovers"`, `"Keep this way"`
