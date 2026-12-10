VERDICT: simplest
edit time ok
derived state: none (StubTurns.arrivals is rebuilt whole by its single writer compile_stub_turns and reset at net/derive.rs:180 and net/store.rs:67)
visible: as asked
limits: ok
gaps: planned R27 sentence in docs/track-rules.md fails checks/track-rules.mjs (56 words > MAX_WORDS 30, and >1 sentence); all readers, worker done commands, and the new test's failure on master match.

### Findings

1. **Gap — `docs/track-rules.md` R27 edit will fail `gates.mjs` (`track-rules.mjs`):**
   - [T-6018-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6018-plan.md#L64-L66) appends a 27-word second sentence to R27.
   - [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L125) already has 29 words in R27. [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8) enforces `MAX_WORDS = 30` and [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L28-L31) rejects both `words > 30` (would be 56) and `/\.\s+[A-Z]/` (`rule is more than one sentence`).
   - Either keep R27's text unchanged (adding only `` `platgoal.rs` `reachable_places` `` to R27's Code column, per [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L158)), or put the new sentence in its own <=30-word row.

2. **Edit time:**
   - [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L330-L342) calls `exact_plat_exists` per pinned stop (`k > 0`), which will call `reachable_places` -> `side_places` + `stub_arrivals` (`partition_point` binary search, matching `stub_from` at [stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L283-L286)). No whole-network scan is added in `pinned_open` or per edit.

3. **Derived state:**
   - `self.stubs` has one writer: `compile_stub_turns` at [stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L69-L94), called only from [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L220). It is cleared before `compile_piece` at [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L180) and initialized at [store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L67).
   - Minor implementation note: in `stub_at` ([stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L148-L174)), `tracks` is moved into `.zip(tracks)` at line 151 before the far branch at line 168, so capture `let last_t = *tracks.last().expect(...)` beforehand (or call `self.key_track(last)`).

4. **Readers of `exact_plat_exists` and `side_places` (verified by `git grep`):**
   - `exact_plat_exists` ([platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L397)): only caller is `pinned_open` at [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L336). Matches plan.
   - `side_places` ([platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L212)): all 20 non-test call sites match the plan's list:
     - Switched (3): [platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L398) (`exact_plat_exists`), [onetrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/onetrack.rs#L245) and [onetrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/onetrack.rs#L278).
     - Staying (17): [platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L76), `:312`, `:359`, `:385`, `:393`, `:426`, `:432`; [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L658), `:1157`; [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L913); [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L100); [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L61), `:815`, `:1246`; [migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L24), `:150`. (All 8 test files also match.)

5. **Worker allowlist for done commands (Gemini Neon):**
   - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`: allowed by `agy_allow` / `py_runs` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L146), [L183](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L183)); `test --full` does not hit `AGENT_CARGO_REFUSED` ([L36](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L36), [L239](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L239)).
   - `node trainworld/checks/gates.mjs --change fix`: allowed by `agy_checks` / `checks_scripts` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L158-L165), wired in [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L142)).
   - `venv/Scripts/python.exe trainworld/tools/changelog.py add ...`: allowed by `py_runs` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L146)) and not in `REFUSED_SCRIPTS`.

6. **New test fails on master as claimed:**
   - On `t5415_stub_turn_facing_manual`'s layout ([stubturn_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stubturn_tests.rs#L137-L141)), E is an anchor on one-way double track (`south = WAY_AB`, `north = WAY_BA`). Run 0 crosses at 2600->2750 onto the north track and arrives at E wrong-way from side 0.
   - `stand_at` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L47-L56)) resolves `entry_track` via `stubs.legs` and `settle_auto` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L617-L628)) stores `(E, side=0, Some(north_place))`.
   - `side_arriving_tracks(E, 0)` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L724-L731)) returns only `WAY_AB` (south track), so `side_places(E, 0)` excludes `north_place`. `set_line_exact(l, true)` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L147-L171)) therefore fails `pinned_open` -> `exact_plat_exists` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L336)) with `LinePath`.
   - In [conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L865-L873), A and B have 2-track passing loops (single track splitting onto 2 tracks at a Y, handled by `y` in `compile_stub_turns` at [stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L78-L80)), so `StubTurns.arrivals` covers homed `t4860` as well.

7. **File size limits:**
   - All touched files are well under 2,000 lines (`stubturn.rs`: 322, `platgoal.rs`: 438, `wasm/onetrack.rs`: 355, `wasm/stubturn_tests.rs`: 433, `wasm/conns_tests.rs`: 1,184, `docs/track-rules.md`: 160).
