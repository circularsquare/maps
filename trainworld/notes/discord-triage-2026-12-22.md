### 1. goccierucci — the game doesn't load
- **Report & version:** After the update (inferred beta 0.5.0.5, shipped 12-20), the game fails to load across several browsers and "map's graphics stopped working."
- **Cause:** Likely WebGL shader link failure in `STROKE_FS` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7414/trainworld/app/src/map/rendererShaders.ts#L766)), which reads `gl_FragCoord.z` on top of 8 varying vectors (32 scalars), exceeding the 8-varying WebGL2 floor on some GPUs/browsers. Checked in `.tw-trees/t7414` vs master; **inferred** as the player's cause (a browser console error would settle it).
- **Status:** Fixed on master by **T-7382** ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L788), `gl_FragDepth = 0.0`); **not** in `.tw-trees/t7414` (0.5.0.6).
- **Reach:** Some (players on 8-varying-vector GPUs/drivers or fingerprinting-restricted browsers).
- **New task:** None (fixed on master; optionally port T-7382's 1-line fix into 0.5.0.6 if desired).

### 2. prize_preference — a balloon loop display breaks when zooming out
- **Report & version:** Constructed a balloon loop on beta 0.5 (0.5.0.5, Android Chrome); zoomed in it looks normal, zoomed out huge spikes shoot off the loop in Traffic view.
- **Cause:** Checked screenshots and [rendererShaders.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7414/trainworld/app/src/map/rendererShaders.ts#L532-L536) (`STROKE_VS`): on 0.5.0.5, round-cap shift extrapolation over short curved segments wasn't bounded by `distance(offset0, offset1)`, shooting wide caps sideways when zoomed out (Android drivers can also miscompile the 33-field `StrokeCtx` struct).
- **Status:** Fixed on master by **T-7254** (closed **T-7133**) and **T-7408** (Android struct removal); T-7254's spike formula is in `.tw-trees/t7414` (0.5.0.6, **T-7414**).
- **Reach:** Many (anyone zooming out on tight curves/loops or shared lines on 0.5.0.5).
- **New task:** None.

### 3. riley — a line's schedules are lost when copied to another save
- **Report & version:** Copying a line to another save (beta 0.5.0.x, screenshot shows Rush 46, Midday 0, Evening 14, Night 8) drops the Midday schedule period.
- **Cause:** Checked `TrackApi::clip` ([copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L113)) and `write_lpd1` ([early.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/early.rs#L1144-L1169)): `clip` creates a temporary `TrackApi` with `rows_default = 3` (`ROWS_MIN`) instead of copying `src.rows_default`, so `write_lpd1` sees `rows(l) == 3` for lines following the default and drops `line_x` (`trains`, `auto`, weekend counts/headways).
- **Status:** Not fixed on master or `.tw-trees/t7414`; no open or archived task covers it.
- **Reach:** Some (any player copying lines between 4- or 5-period saves).
- **New task:**
  - **Title:** Copying a line between saves keeps all periods
  - **Context:** Copying a line from a save with 4 or 5 schedule periods drops midday and afternoon train counts, leaving them 0 after pasting. `TrackApi::clip` builds a temporary `TrackApi` with default 3 rows, so `write_lpd1` skips extra period counts for lines following the game default. Checked in `sim/src/track/wasm/copy.rs` and `save/blocks/early.rs`.
  - **Goal:** A line copied between saves keeps all of its schedule periods and train counts.
  - **Fix under 40 lines:** Yes.

### 4. ttcm — an enlarged station's blueprint can't be selected or constructed from track menu
- **Report & version:** Expanding a built station from the station menu (beta 0.5.0.x) creates blue added tracks attached to the built piece that cannot be selected separately or constructed from the track menu.
- **Cause:** Checked [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L216-L220) (`ConstructPiece`), [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L317-L319) (`BlueprintBar`), and [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L429-L467) (`pickedState`): added tracks are `plannedSlots` on the same built edge (`e.built === true`), so `BlueprintBar` treats the pick as built (showing disabled Rebuild) and hides `ConstructPiece`, even though `TrackApi::construct_ops_with_plan` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L413-L417)) already supports constructing `plannedSlots` on a built edge.
- **Status:** Not fixed on master or `.tw-trees/t7414`; no open task covers it (`T-6172` is multi-selection; `T-7249` is curve drawing).
- **Reach:** Some (anyone widening a built station or built track piece).
- **New task:**
  - **Title:** Construct button shows for added tracks on built pieces
  - **Context:** Expanding a built station adds unbuilt tracks (`plannedSlots`) onto the same built edge. Clicking selects the whole piece as built, and `BlueprintBar`/`ConstructPiece` only check `!e.built`, hiding Construct and showing disabled Rebuild. `TrackApi::construct_ops_with_plan` already builds `plannedSlots` on built edges, so only the selection bar needs to offer Construct.
  - **Goal:** Selecting a built track piece with unbuilt added tracks shows Construct and builds them.
  - **Fix under 40 lines:** Yes.

### 5. Edison — (a) double track run as single track; (b) monorails missing in Japan's real-world map
- **Report (a) & version:** Upgraded a running single-track line to double track on beta 0.5 (Pearl River save, 12-20 screenshot); trains still run both ways on the single track (another player noted unchecking and rechecking a station fixes it).
- **Cause (a):** Checked `add_tracks_on` ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L124-L135)) and `TrackWorld::rederive_ops` ([impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L329-L331), [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L370)): widening keeps the original rail two-way so the old path stays valid, and `rederive_ops` only accepts a `Why::Bridged` reroute if it is at least 1 s faster—double track has equal travel time, so the line stays on one rail.
- **Status (a):** Not fixed on master or `.tw-trees/t7414`; no open task covers it (`T-7168` is a bottleneck beside a double platform).
- **Reach (a):** Many (common workflow when upgrading starter single-track lines).
- **New task (a):**
  - **Title:** Lines move onto double track when single is widened
  - **Context:** When a player upgrades a running single-track line to double track and constructs it, trains keep running both ways on the original single track until a stop is toggled. `add_tracks_on` leaves the old track two-way so the path stays valid, and `rederive_ops` rejects `Why::Bridged` reroutes unless travel time drops by at least 1 s.
  - **Goal:** Constructing a second track beside a running single-track line moves that line onto both tracks.
  - **Fix under 40 lines:** No (needs direction/reroute handling in `addtrack.rs` / `impact.rs` and tests).
- **Report (b):** World data question — Japan's real-world map omits monorails (Naha, Kokura, Osaka, Chiba, Tokyo, Tama, Shonan); covered by open task **T-4335** (stages M6/M8).

### 6. BlackSyX — a piece held to 152 km/h
- **Report & version:** On **live 0.4.7.4** (inferred from Jakarta UI lacking beta badge and Direction button), a visually straight quad-track stretch over East Flood Canal shows 152 km/h max speed while both adjacent stretches show 320 km/h.
- **Cause:** Not found. Checked `geom::limits` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L613-L638)) and `snapshot.rs` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L678)): `vmin` comes from `min(curve_speed, ramp_limits, kind_cap)`, so a hidden short kink (e.g., from snapping to the adjacent real railway) or a small grade ramp could cause 152 km/h, which cannot be seen in the screenshot. **What would settle it:** the save file (or Speed-view inspection of that piece).
- **Status:** Unknown whether it reproduces on master (0.5). No open task covers it.
- **Reach:** Few (isolated report on 0.4.7.4).
- **New task:** None until a save confirms a bug on 0.5.

---

### 7. Other unmatched bug reports (12-19 to 12-21)

Checked all 12-19 to 12-21 reports against `TASKS.md`, `ARCHIVE.md`, and `notes/repeats.md`. Already covered/fixed: `ylik`/`riley`/`ttcm` 1-hour lag (**T-7397**, **T-7414**, **T-7423**); `HWTra`/`Max Xiong` crossover+junction (**T-7400**, **T-7401**); `natteru` rename stops (**T-7402**) & Riyadh passing tracks (**T-7403**, **T-7416**); `秋分` one-way overtaking (**T-7192**); `Noyaxae` line display (**T-7254**, **T-7302**); `pugl` missing `+` (**T-7354**, **T-7387**) & terminal 15 tph (**T-6903**, **T-5456**); `Edison` 12-19 08:31 zero fare on 0.5.0.3 (**T-6879**); `김민석` 18:01 station center shift (**T-7207**, **T-7249**); `Katia` Warsaw routing (**T-7118**). Unmatched reports:

#### 7.1 Extending from an added platform while holding Ctrl snaps to existing parallel track (12-19 14:10)
- **Report & version:** Extending track from an additional station platform on beta 0.5 while holding Ctrl snaps onto the existing parallel track instead of continuing straight.
- **Cause:** Checked `snap` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L51), [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L191)) and `straight` ([trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L534-L536)): `snap` only returns `free` for `tk.freeClick`, not `tk.noSnap` (Ctrl), so nearby parallel track returns `kind: "edge"` and `straight()` immediately bails out on `s.kind !== "free"`.
- **Status:** Not fixed on master or `.tw-trees/t7414`; no open or archived task covers it.
- **Reach:** Some (players extending sidings/parallel tracks from widened stations).
- **New task:**
  - **Title:** Holding Ctrl to draw straight ignores nearby track
  - **Context:** When extending a track from an added station platform beside an existing parallel track, holding Ctrl fails to draw straight and snaps onto the existing track instead. `trackSnap.ts` only suppresses snapping on `tk.freeClick`, not `tk.noSnap`, so `trackDraw.ts::straight` sees a non-free snap and bails out.
  - **Goal:** Holding Ctrl while drawing track from an existing end draws straight without snapping to nearby parallel track.
  - **Fix under 40 lines:** Yes.

#### 7.2 People transferring between faraway stations (12-19 02:40)
- **Report & version:** On beta 0.5.0.3, gray transfer dots appear between faraway stations.
- **Cause:** Not found (no local picture or save; inferred possibly related to the old straight-axis complex rule deleted in **T-7290** on 12-21, or long walk links). **What would settle it:** the save file or a picture showing whether it still occurs on 0.5.0.5+.
- **Status:** Unknown on master; no task specifically matches it.
- **Reach:** Few (single report on 0.5.0.3).
- **New task:** None until confirmed on 0.5.0.5+.

#### 7.3 Parallel tracks in multi-track stations treated as crossing each other (12-19 04:09 & 04:25)
- **Report & version:** On beta 0.5.0.3, parallel tracks in multi-track stations are mistakenly flagged as crossing each other when single tracks are combined into multi-track.
- **Cause:** Not found (no local picture or save; inferred possibly affected by **T-7207** spread-center fix or **T-7286** join cleanup on 12-20/21). **What would settle it:** a save or reproduction steps on 0.5.0.5+.
- **Status:** Unknown on master; no open task covers it.
- **Reach:** Few (single report on 0.5.0.3).
- **New task:** None until reproduced on 0.5.0.5+.

#### 7.4 Station hover waiting count (972) vs train boarding count (123) (12-19 16:11)
- **Report & version:** Hovering a station shows 972 waiting, while following a train in that direction shows only 123 boarding (version unknown).
- **Cause:** Not found (could be normal—station hover sums all lines/directions or train capacity caps boarding—or a display mismatch). **What would settle it:** screenshots of both hovers or the save.
- **Status:** Unknown; no open task covers it.
- **Reach:** Few.
- **New task:** None without confirmation it is a bug.

#### 7.5 Trains getting stuck on a dense loop junction (12-19 23:06)
- **Report & version:** Trains get stuck on a Chicago Loop layout (screenshot shows an orange flat-crossing delay badge on a multi-line loop; version unclear).
- **Cause:** Not found (inferred likely heavy flat-crossing congestion rather than a deadlock, but cannot confirm from a still image). **What would settle it:** the save file.
- **Status:** Unknown; no open task covers it.
- **Reach:** Few.
- **New task:** None without a save showing an actual deadlock.

---

| Report | Status | Next step |
|---|---|---|
| 1. goccierucci (won't load / map graphics) | Fixed on master (T-7382); not in 0.5.0.6 | Ask for console error; optionally port T-7382 to 0.5.0.6 |
| 2. prize_preference (balloon loop spikes) | Fixed on master (T-7254, T-7408) & 0.5.0.6 (T-7414) | Ship 0.5.0.6 / 0.5.1 |
| 3. riley (copy to save loses schedule periods) | Unfixed on master (`copy.rs:113`) | File new task (< 40 lines) |
| 4. ttcm (enlarged station blueprint Construct) | Unfixed on master (`Blueprint.tsx:219,317`) | File new task (< 40 lines) |
| 5a. Edison (widened single runs on one track) | Unfixed on master (`addtrack.rs`, `impact.rs:370`) | File new task |
| 5b. Edison (Japan map missing monorails) | World data question; open **T-4335** | No new task |
| 6. BlackSyX (152 km/h on straight, 0.4.7.4) | Cause not found; old version | Ask for save / check on 0.5 |
| 7.1 Ctrl-straight snaps to parallel track | Unfixed on master (`trackSnap.ts:51`, `trackDraw.ts:536`) | File new task (< 40 lines) |
| 7.2 Faraway station transfers (0.5.0.3) | Cause not found; possibly fixed by T-7290 | Ask if still seen on 0.5.0.5+ |
| 7.3 Parallel tracks crossing in station (0.5.0.3) | Cause not found; possibly fixed by T-7207/T-7286 | Ask for repro on 0.5.0.5+ |
| 7.4 Station waiting 972 vs boarding 123 | Cause not found (may be normal) | Ask for hovers or save |
| 7.5 Trains stuck on Chicago Loop | Cause not found (may be crossing congestion) | Ask for save |
