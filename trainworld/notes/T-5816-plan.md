# T-5816 plan: show a removal that splits a piece as soon as the edit is applied, using the removal's own spans

## 1. Diagnosis: a real delay a player can hit
- Confirming a removal of part of a built piece changes nothing on the map until the network lands. This covers Remove track, and Delete on a stretch between stations. On NYC (bench run c0aa0ac7) the word arrives at 37 ms, but the first visible change comes at 901 ms.
- Cause in the code:
  - `app/src/workers/clockWordPieces.ts:71-74` marks every piece the op names by a part as `cut`.
  - `:79` never hides a cut piece, and `:82` gives it no track count, so the word leaves it as drawn.
  - The new pieces' ids have no strokes in the drawn network. The word's rows (`:21`) carry only tracks, built and levels per id, so they can't say where along the old piece the cut falls.
- The same gap shows up in three more cases:
  - A whole-piece removal whose plan keeps a platform stub keeps the old id, so nothing is hidden. `clockWordPieces.test.ts:160-163` expects that empty hide.
  - A removal through a station (`at`, T-5430) is not treated as a cut at all (notes/T-5442.md, Neon review).
  - A piece that disappears only because the plan joined two pieces back into one is hidden by the row diff (`:79`), although its track stays.
- Her limit is about 1.5 s. NYC is under it, but the wait is the network after an edit, which is about 6 s on Asia (`game/pending.ts:107-110`), so big saves go over. Keep the task open at P2, as she set it.

## 2. Simplest model and the rule after it
- The track model already works out exactly what a removal takes, once: `plan_removal`'s `spans`, each a piece with from and to metres along the drawn piece.
  - The delete tool's red hover draws those same spans (`removal_spans`, `map/toolDelete.ts:443-468`).
  - `t4870_removal_spans_are_what_goes` (`sim/src/track/wasm/anchor_tests.rs:493`) checks they match what goes.
- **Store once.** The removal edit keeps the spans of the plan it actually ran, as part of its answer, next to `last_trains` (`edits.rs:326-383`). A new reader, `removal_done_spans()`, returns them.
  - The "actually ran" part matters: `delete_parts` may fall back to a second, plain plan (`links.rs:562-578`). `delete_station_track` (`oneway.rs:126-137`) keeps its spans the same way.
  - No second planning in the worker.
  - No matching new pieces to the old drawn line by geometry. That was the shape notes/T-5442.md sketched; it is dropped.
- **Word (`pieceWord`).** `removePieces` and `deleteTracks` leave `READS` and get their own branch, which reads only the spans:
  - For each piece, turn its spans into fractions of the piece's `lengthM` (from `posted.edges`) and work out the track count left at each stretch: the count before, minus the spans covering it.
  - A whole piece with nothing left goes in `hideEdges`.
  - Otherwise the piece gets one look, `spans: { from, to, gone?: true, tracks?: n }[]`. `tracks` is set only where `tracksLook` can draw it; 3 -> 2 stays as drawn, as now.
  - The `cut` set and the row diff for removals are deleted. `hideEdges` is still always sent.
- **Page.**
  - `EdgeLook` gets `spans` (`workers/protocolState.ts:668`).
  - In `aheadParts` (`map/lineAhead.ts:229-252`), for an edge whose look has spans, each stroke's midpoint is measured as a fraction along `n.edgePts`, with `fractionAlong` from `stationSnap.ts` (the measure the hover uses).
  - A stroke in a gone span is left out. A stroke in a span with a track count goes through `withLook` with that count. Any other stroke is redrawn as it is.
  - Track and line strokes are treated alike, so line colours stay.
  - `renderer.ts:1022` already hides the network's own strokes on any edge that has a look.
- **Rule after:** ahead of the network, a removal draws exactly its plan's spans on the old drawn pieces, the same as the red hover. Every other stroke, line colours included, stays as drawn.

## 3. What the player will see
After the player confirms a removal of track between stations, the stretch that goes changes in about 50 ms, exactly where the red hover showed. A double made single there is drawn single; a stretch with no track left disappears. The rest of the piece, the stations and every line colour on kept track stay drawn the whole time. A line that used the removed track loses its colour on that stretch at once and appears on its new route when the network lands, as whole-piece removals already do. Removing one track of three or four stays as drawn until the network, as now.

## 4. Files and estimate
- **Production, Rust:**
  - `sim/src/track/wasm/edits.rs`: the field, its reset, the reader.
  - `links.rs`: `delete_parts` keeps the spans.
  - `oneway.rs`: `delete_station_track` keeps the spans.
  - The file holding the `TrackApi` struct: the field.
- **Production, app:** `app/src/workers/clockWordPieces.ts`, `workers/protocolState.ts`, `map/lineAhead.ts`.
- **Tests:**
  - `anchor_tests.rs`, t4870: after the edit, `removal_done_spans` equals the spans asked for before it.
  - `workers/clockWordPieces.test.ts`: the fake api gets `removal_done_spans`, and the split and stub cases now expect span looks.
- **Estimate:** about 90 minutes of one Opus worker, one landing.
  - I read past timings from `notes/agent-tokens.jsonl` directly; I did not run `agent_tokens.py stats`.
  - T-4148 (word looks): 52-89 min. T-4214 runs: 30-80 min. This one adds a WASM build.

## 5. Edit time, derived state, readers
- **Edit time ok.**
  - Rust only keeps a list it already built.
  - The worker makes one WASM call that returns a few numbers.
  - The page measures fractions only on the strokes of edges that have a look, once per compose.
- **Derived state: none lasting.** The kept spans are the edit's answer: set by the removal, cleared wherever `last_trains` is reset, and read in the same worker step.
- **Readers, from a search:**
  - `EdgeLook`:
    - `game/pending.ts:27,56-57,67,168`: merges looks and passes spans through.
    - `game/pieceAhead.ts:110,136`, `game/rebuild.ts:46,109-112,235`: make looks, never with spans.
    - `map/lineAhead.ts:135,157,229`: only `aheadParts` reads spans; `aheadChevrons` reads `oneWay`.
    - `map/renderer.ts:1022`: reads the keys only.
    - `workers/clockWordPieces.ts:80`.
  - `WHOLE_PIECE` / `cut` in the worker: `clockWordPieces.ts:74` only.
  - `plan_removal` callers: `links.rs:100,563`, `oneway.rs:166,169`.

## 6. Test, fixture, done
- **Rust:** extend t4870. For a new case, copy `double_line()` from docs/test-scenes.md and remove the part between West and Mid on `main`. Run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test anchor_tests`, then `agent_cargo.py wasm`.
- **One game run:**
  - On `T-007-real-nyc.save`, take a built double on a running line and use Remove track on the part between two stations.
  - Press at edit_bench's `EDGE_AT` fraction, using `artifacts/trainworld/scratch/t5442/inplace.js`.
  - Expected: a screenshot within 250 ms of the yes shows single track on that stretch with colours kept.
  - If the press misses twice (T-5442's probe did), stop and report.
- **Done:**
  - `npm run check --prefix trainworld/app` and `node trainworld/checks/gates.mjs --change fix`.
  - Then ask the orchestrator for one `edit_bench --only deleteTracks --steps` run on NYC, target under 250 ms.
  - The orchestrator should check the worker is allowed these commands with `tools/worker_allowlist.py`; I did not run it.

VERDICT: PASS (simplest: one owner of what a removal takes, the plan's spans)

Writing files is disabled in this session, so I could not create the plan file or `trainworld/notes/T-5816-plan.md`. The orchestrator needs to save this text there.
