VERDICT: simplest

1. Simplest model: deletes dead `#[cfg(test)]`-only Double up code (`crossings.rs:695-734`, `749-921`, `932-937`; `stroke.rs:492-503`) and its unreachable `Issue::Alongside` variant (`net.rs:1044-1045`, `copy.rs:85`, `rebuild.rs:927`), leaving only the player's path (drawing beside / Add a track) with no fallback or second model kept.
2. edit time ok — only deletes `#[cfg(test)]` code and two unreachable match arms (`copy.rs:85`, `rebuild.rs:927`); no edit-path work added.
3. derived state: none — no cache, table, or synced copy added.
4. visible: as asked — zero player-visible change; all deleted functions are `#[cfg(test)]` and `Issue::Alongside` is only raised in `crossings.rs:814` (`#[cfg(test)]`).
5. limits: ok — stop rules (`T-7454-plan.md:64-67`) use no fixed speed or memory numbers (only the 90-minute agent time cap); no player-reachable refusal, penalty, or track rule row is removed or rewritten.
6. gaps: none
   - Readers checked across `trainworld/sim`, `trainworld/app`, `trainworld/checks`, `trainworld/docs`, and `trainworld/wiki`: every caller of `double_up`, `preview_double_up`, `double_up_op`, `double_up_try`, `double_run`, `double_side`, `pair_kind`, `loose_near`, and `Issue::Alongside` matches the plan's list (`crossings.rs`, `stroke.rs`, `net.rs:1045`, `copy.rs:85`, `rebuild.rs:927`, `double_tests.rs:23`, `bundle_tests.rs:56-57, 84, 108-110`, `architecture.md:304`, `track-and-service.md:602`). Every kept helper (`pair_beside`, `end_bundle`, `express_end`, `express_verts`, `edge_bundles`, `hsr_edges`, `ROOM_REACH_M`, `pair_gap`) is confirmed used by shipped code.
   - Commands (`agent_cargo.py check`, `agent_cargo.py test --full`, `gates.mjs --change refactor`) are allowed by `worker_allowlist.py` (`py_runs` line 277, `checks_scripts` line 292, `codex_rules` lines 476, 498) and match the `Trip figures, sim` budget row (`CLAUDE.md:188`).
   - No new track tests, no game checks, no off-by-default options, no post-edit pricing steps; existing tests cited in `docs/track-rules.md:41-42` (`R1`, `R2`) all remain.
   - Minor orchestrator notes (non-blocking): `TASKS.md:583` (`T-6615`) lists `Alongside` as one of four refusals needing text and can drop it after landing; `## Deletes` uses bullets rather than `symbols: ...`, which is fine for `--change refactor` (`gates.mjs:233`) but would need `symbols:` if `--deletes` is passed at landing (`deletes.mjs:27`).

## Goals
- No goal tag on `T-6455` (`TASKS.md:775`).
- goals: none further away — no shipped behaviour, refusal, or rule changes.

CHECK: PASS
