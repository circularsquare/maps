VERDICT: simplest
Deletes edge `dot`, `edgeTrackJoin`, `inTrackGap`, `DOT_MIN_PX`, `laneOff` stretches and `outerPx` `bd`, unifying bare-track parting under `rnd.laneOffPx` + `u_lane_off` ([T-5836-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5836-plan.md#L20-L44)).
On the edge: lines keep their own opening ramp for Anita's look (under 1 px off, equal once parted); drawing doubles at 4 m always would drop B too but changes her look.

edit time ok
Nothing runs on an edit; per pointer move `nearestPoint` scans only the 1–5 `edgesNear` pieces using the existing `slotLinesCache` `WeakMap` ([trackStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L587)).

derived state: none
`rnd.laneOffPx` is `rnd.laneRailPx` renamed, recomputed every frame ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L219)); no new cache or edit-refresh point.

visible: pointing into the empty middle between two widely parted tracks no longer snaps to the piece, and a click there starts track on open ground.
Flagged in [T-5836-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5836-plan.md#L93); goes to Anita before launch.

gaps: missed `laneRailPx` reader, `railHit` double-offset mismatch, and wrong typecheck prefix
- Callers (`git grep`): `laneRailPx` also appears in [station-geometry.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/station-geometry.mjs#L205) (missed by plan; plan's other readers `renderer.ts:227`, `rendererDraw.ts:219`, `pick.ts:141,155`, `crossoverPick.test.ts:38`, `trackSnap.ts`, `tools.ts:406`, `toolMarks.ts:274`, `reads.mjs:480-482`, `t3162-branch-hit.mjs:118-126` verified). [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L155) is the only other picker sharing `laneOffPx`; sim `End::Edge` already projects ([draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L46)).
- Plan :12 specifies one-stroke doubles at `± lane × laneOffPx` on screen while :23 uses local `slotLines` (`±2 m` via `offsetLaneLine`); make `railHit` explicit (screen-shifted `d.pts[0]` matches shader `kAtY(0)`).
- Done commands ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py)): `npm run check --prefix app` needs `trainworld/app` from repo root ([claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L90-L91), [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L126)); `node trainworld/checks/play.mjs`, `gates.mjs --change fix`, and `npx vite-node` tests are allowed for a Claude worker ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L158-L160)).
