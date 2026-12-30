**Model:** this is the simplest shape that works: stored run rows, one lookup (`stretchOnEdge`), one figure (`dailyRiders`), one row maker (`riderRows`). The three faults from review 2 are fixed. The new faults below are narrow and need no redesign. Everything here is from reading the code; nothing was run. Paths are under `trainworld/app/src/`.

**Faults**
1. **"Not known yet" is treated as "no service here"** (`map/trackHover.ts:79-82`, skipped at `:100`). Two cases return `undefined`:
   - A line with status `owed`.
   - A line still marked running whose run rows are missing. While an edit's train work is owed, `lines_info` reads `svc_any` (`sim/src/track/wasm/snapshot.rs:402-404`), but `line_run_rows` reads `svc_geom`, which is empty once the edit removed track the line ran on (`runrows.rs:178`, `service.rs:1023`).
   - Player sees: after such an edit, on shared track in Level or Speed, a total that silently leaves that line out. Master showed the line's figure, or no row at all. On its own, the line's riders vanish until the trains are worked out, against `docs/ui-map.md:1135` ("stay visible").
   - Fix: return `null` for `owed`, and for a running rail line with no `runRows`, so a partial total is never shown. Fault 3's fallback keeps the Line view figure in the missing-rows case.
2. **Lines that run only at weekends count as 0 trains** (`map/trackHover.ts:79`). `fleetOf` (`game/world.ts:502`) reads weekday trains only (`schedule.rs:439-450`), while weekend counts can be set by hand (`rows.weekend`).
   - Player sees: with 0 weekday trains and some on weekends, Saturday, Sunday and the average day show no riders in Line, Traffic, Level or the diagram, and the line panel's Traffic bar goes plain (`LineInspector.tsx:341`). Master showed them.
   - Fix: also accept any weekend count above 0.
3. **The Line view tag loses riders where the stroke is drawn but no run row covers the point** (`map/trackHover.ts:255-257`, `:134`). Strokes include the ways to a terminus's other platforms (`run0StretchOf`, `workers/railPolylines.ts:267`). Those ways are in `runRows.alt`, which `stretchOnEdge` never reads.
   - Player sees: over a terminus crossover used only by those ways, the line's name with no riders. In Traffic the average load, capacity warning and peak load go too, because of the early return. The same happens just past a line that ends partway along a piece.
   - Fix: when the point finds no stretch, use the picked stroke's own `L.stretch[i]`, as master did.

**(1) One function:** yes, for every tag, the diagram and the line panel. These cases are right: double track, one-way leg (the usual both-ways figure, as documented), loop, turnback, two stretches over one point (each direction once), 0 trains all week, planned or broken beside running, and no trips yet (`null`). Return stretches outside the shared stops are left out, as documented.
**(2) Other readers:** an ordinary line gets the same figures in the line panel, bus and ferry tags, and diagram. Train, queue and bus-stop tags only changed how they look a line up. Points and money code is not in the diff. Buses with no vehicles now drop the riders row in Speed and Profit, as intended.
**(3) Low-zoom picking:** as on master; `topSeg` is unchanged and `pick.ts` changes only lookups. The tag after the pick is worse only as in fault 3, and more often zoomed out, where 7 px covers more ground. The open item can stay separate.
**(4) Per pointer move:** nothing new grows with the network. The line maps are built once per lines list, and the old scans over all lines and strokes are gone. `stretchOnEdge` reads only the rows of lines on the hovered piece, twice in Traffic with a purpose filter.

VERDICT: FIX 3
