1.
VERDICT: simplest
One Dijkstra per seed over the sim's own compiled track graph (`moves_from`, `turns_from`, `turn_point`), reusing the Profit view's per-edge `r32f` texture path and storing nothing in the sim.

2. edit time risk: [networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L595) checks `(c.flags & ~LOOK_MASK) === baseFlags0`. The plan ([T-7205-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7205-plan.md#L92)) claims rail 0 adds no bits to `f0`, but for any piece drawn as separate rails (`lp.more?.length`), `flagsOf(0)` encodes `order.indexOf(0) + 1 >= 1` into `c.flags` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L629-L649)), causing a stroke-cache miss on every multi-rail piece on every edit. Mask `~(LOOK_MASK | RAIL_MASK)` at line 595; once fixed, edit time is ok (nothing runs with the mode off, one search after an edit lands with it on).

3. derived state: none
Nothing is stored in the sim; the app caches only the last reach answer keyed by world snapshot and start part.

4. visible: as asked
Eyedropper button in the track bar, one-way-respecting distance colour map with her colour stops and grey for unreachable track, click to keep/unpin, Esc/cross/button to leave; hover readout, legend, and pin mark are explicitly deferred.

4b. limits: [T-7205-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7205-plan.md#L51) has a fixed `150 ms` reporting threshold on Asia (`"Over 150 ms native on Asia: report, don't tune"`); it is a reporting note rather than a stop/fail rule (and no master baseline exists for a new search), so low risk, but note it. No penalty, rule, or test limit is removed, and no `track-rules.md` rows are added or rewritten.

5. gaps:
- **Fragment evaluation & Firefox varying cap ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L248), [L582-L589](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L582-L589), [L679-L694](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L679-L694), [L718-L719](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L718-L719)):**
  - Computing `d` per-vertex in `STROKE_VS` fails on any single-segment straight piece: hovering at 1 km of a 2 km straight gives `d = 1000` at both ends (flat orange instead of white-pink at the pointer), two-way meeting peaks vanish, mid-segment station cuts interpolate instead of jumping, and a single scalar varying cannot split a double drawn as one stroke lengthwise.
  - `STROKE_VS`/`STROKE_FS` already use 32 scalar varying components (8 `vec4` vectors — Firefox's limit, see `T-6829` comment at line 248); adding a new varying will fail shader linking on Firefox.
  - **Fix:** Compute reach in `STROKE_FS` like `profitAt(v_profit, v_profit_at)`, reusing `v_profit` (edge id) and `v_profit_at` (along-piece distance) and packing the rail field into free bits of `v_stroke_flags` (only bits 0..8 are used). This adds zero varyings and handles long straights, cuts, two-way peaks, and lengthwise double splits (`v_cap.z`).
- **`Tools.viaTrack` returns `null` outside line stop-editing ([lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L120)):** `if (!tk.stops?.hasLine() || !w || !n || !at) return null;` will always return `null` while in the track tool. Factor out the track-picking body without the `hasLine()` guard (add `lineTool.ts` to Production files), and ensure busways (`e.kind === 4`) are skipped or return empty in `track_reach` (`edge_busway`).
- **Missing reader/file in plan:**
  - [rendererParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererParts.ts#L163): `TrackPaint` union needs `"reach"` added.
  - [busLayer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busLayer.ts#L1225): `if (s.paint === "direction")` must also match `"reach"` (`out.fill(-2)`), or buses fall through to the profit branch.
  - [ToolNotes.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L176): the cross button calls `live.tools?.exit()` ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L700-L708)), which exits to `"select"` instead of returning to Placing track unless `reachOn` is handled there.
  - **Texture unit < 16 ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L103-L112)):** `STROKE_STATION_UNITS` already reaches unit 15 (WebGL2 minimum `MAX_TEXTURE_IMAGE_UNITS` is 16). Pick a free unit `< 16` (e.g. `10`), or share unit `12` with `profit` (mutually exclusive modes).
- **Cache mask ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L595)):** mask `~(LOOK_MASK | RAIL_MASK)` as noted in item 2.
- Done commands, fixtures (`double_line`, `straight`, `single_loop`, Warsaw save), and `oneWayMarks.ts` / `strokeLod.ts` readers are otherwise sound.

6. Goals ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)):
- `TASKS.md:1224` currently has no goal tag in its head line; the plan proposes `--serves T3`.
- goal T3 still untrue: T-7205 visualises where trains can travel and turn back, rather than changing routing/turning rules; held by other T3 tasks.
- goals: none further away (once `networkEdges.ts:595` masks `RAIL_MASK` so P1/P2 edit time is unaffected; no new refusal or rollback).

### Text pass (against [text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md) and [llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md) §6)

| Key (proposed) | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `toolBar.reachTip` | hover on eyedropper icon button in TrackBar | new | Show how far trains can go from a point | keep (plain, starts with verb, no period; use a short distinct `aria-label` like "Track reach" so hover doesn't repeat it) |
| `toolNotes.simple` (`reach`) | mode descriptor in tool notes | new | Checking how far trains can go | keep (parallel with "Placing track", "Exploring a trip", "Painting fare zones"; no period) |
| `toolNotes.reachHint` (desktop) | hint under descriptor while hovering | new | Click a track to keep this point. | matches `toolNotes.*Hint` (`en.json:2678-2703`): "a track" and trailing period on full sentence (`llm-isms.md` P3) |
| `toolNotes.reachHint` (touch) | hint under descriptor on touch | new | Tap a track to keep this point. | matches `toolNotes.*Hint`: "a track" and trailing period (P3) |
| `toolNotes.reachPinnedHint` (desktop) | hint while point is pinned | new | Click off the track to follow the pointer again. | trailing period on full sentence to match other `toolNotes.*Hint` (P3) |
| `toolNotes.reachPinnedHint` (touch) | hint while point is pinned on touch | new | Tap off the track to clear the point. | touch has no hover/pointer to follow; trailing period (P3) |

All proposed strings pass `llm-isms.md` §6 checks (no dashes, hype, softeners, negative parallelism, significance tails, or interface nouns acting).

CHECK: PASS WITH FIXES
