VERDICT: simplest

1. rule: After any edit, every line's trip times match what reopening the save gives; exceptions: none.
   Cause verified line-by-line: in [sections.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/sections.rs#L135-L157), `kidx(key_of(nxt))` (L149) only knows rebuilt keys; in [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L1556-L1614), `he_list` reaches 1 hop from `dn_list`, missing the track past a 2+ piece passing stretch. Sharing one passing-stretch walk between `build_sections` and `update` beside `hot_single_neighbours` ([places.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/places.rs#L98-L127)) is the simplest model.
2. edit time ok
   Walks only runs of lines on `he_list` (already walked by `build_sections` and `build_follow`), marking at most 2 extra sections per hot passing stretch; memory unchanged (no persistent fields).
3. derived state: none
   Reuses the single passing-stretch walk from `build_sections`; no new cache or table.
4. visible: as asked
   No UI or strings. On load, 0 networks change; after an edit beside passing tracks, only lines sharing track across that passing stretch change, to match reopening the save.
5. limits: ok
   No fixed speed/memory threshold, no loosened refusal, 0 track rules in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) touched, 0 tests need new expected results (`an_edit_beside_passing_tracks_changes_nothing` at [overtake/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L235-L242) is extended in place; `agent_cargo.py test --full`, `edit-work.mjs`, and changelog area `scheduling` are all valid and allowed).
6. gaps: three small fixes in [T-8289-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8289-plan.md):
   - Return runs (L17): `net.lines_on_edge(e)` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L686-L695)) indexes only `line_path` (run 0); collect lines from both `net.lines_on_edge(e)` and `self.resources_at(&[e], &[])` as `cand` does ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L1653-L1655)).
   - Hot piece inside a passing stretch (L17–18): checking only hot entry/exit tracks misses an edit strictly inside a 3+ piece passing stretch (e.g. removing a mid-stretch branch so `passes_beside` becomes true); mark both ends hot when either end *or* any passing piece between them is hot.
   - Doc/command nits: sections are in `docs/track-and-service.md` **6.2** ([track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1448-L1452)), not 6.3 (L27); note building WASM (`venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`) before `node trainworld/checks/edit-work.mjs` (L22).

goals: none further away (no `{goal:...}` tag on [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L579)).

CHECK: PASS WITH FIXES
