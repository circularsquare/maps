# Track Rework Status Report (v0.5)

**As of:** 2026-12-01  
**Build state:** `8800` is currently at `944dd470` · `master` is ahead (`T-5049` real turnback crossovers landed & archived at `e7f853db2` with WASM rebuilt; `T-5167` board message feed live at `09143eefd`)  
**Active right now:** Landing queue (`T-5165`, `T-3413` S1, `T-5158`, `T-5159`, `T-4796`, `T-4977`, `T-4932`) · Workers running (`T-5163` instant station ghost, `T-5052` turnback crossover drawing, `T-5160` 4-track island outer platforms) · Both Claude Fable architecture audits completed.

> [!NOTE]
> **Honest bottom line:** Most of the *big* v0.5 track-rework features are built and on `master`/`8800`, so **very few major workflows belong in Bucket 1 yet**. The two newly completed Claude Fable architecture audits confirmed that your 12-01 screenshots (phantom junctions on spread approaches, spurious "no room to spread", station-adjacent crossover refusals, and broken single-track removal) all trace back to two shared structural gaps: the sim's route-drawing path ignores station spreads, and station spreads are re-derived per piece instead of stored per track.

---

## 1. Done & polished
*Landed, tested/verified, and no known bugs, open repeats, or follow-up polish tasks.*

| Theme | What's done | Task IDs |
|---|---|---|
| **Bare track appearance & zoom widths** | Bare double and quad track thicken consistently when zooming out; Level/Speed/Profit overlays stay thin. *(Confirmed by Anita on 8800; repeat closed.)* | `T-5130`, `T-4704` |
| **Track hovers & capacity readouts** | Per-track direction arrow on hover (two-headed when two-way), small arrowheads in Track Picture, trains/hour in flat junction / crossing / full-track hovers, and per-track flat-crossing capacity on 3+ bundles. | `T-4792`, `T-4848`, `T-4794`, `T-4875` |
| **Track counts, spacing & levels** | Advanced `1–16` track count stepper, track count button showing picked count, greyed-out bar controls instead of hiding, Select bar Single/Double on wider bundles, `4–20 m` parallel track spacing, `0.2`-step levels, `-30` to `+30` level setting, and ramps over ramps/fractional levels. | `T-3968`, `T-5047`, `T-5033`, `T-5009`, `T-4865`, `T-4754`, `T-4711`, `T-5118` |
| **Lines & trains drawn on their real track** | Forward/return line strokes, ribbons, and trains follow each run's actual track; standing trains at loop terminals curve along the platform; terminal strokes fill the full platform length. | `T-4809`, `T-4811`–`T-4814`, `T-4816`, `T-5119` |
| **One-way stops, transfers & track purpose** | One-way half-dots match actual service, staggered tram stops past junctions switch cleanly, board/disembark-only stops by direction, 1-minute island platform transfers, and Track Purpose ("Only for chosen lines"). | `T-4817`–`T-4819`, `T-4715`, `T-4333`, `T-3978`, `T-3973` |
| **Station look & convenience** | Faint platform strips inside zoomed-in station boxes, even gaps in Platform Picture, remove-station hover circle centered on the actual box, `Ctrl+click` placement without snapping, and `Copy layout` button. | `T-5092`, `T-5035`, `T-5125`, `T-4070`, `T-3982` |
| **Core model & playtest infra** | `TWT7` model live on master & server (`shonei-server`), 4-track button lays one piece of 4, track-to-track connection storage, saved platform picks (`LPF1`), stations staying clear of track-count changes, HSR keeping its speed when reshaped, wiki AB/AB vs AA/BB guide, and agent playtest / local MCP tools. | `T-4521`, `T-4026`, `T-4770`–`T-4772`, `T-4776`, `T-4757`, `T-4826`, `T-4877`, `T-4914`, `T-4701`, `T-4795`, `T-5151`, `T-5152`, `T-5154` |

---

## 2. Added, not yet checked
*Built and landed (or landing right now), passing automated tests, but not yet verified by Anita on `8800` or post-landing playtest sweeps.*

### Ahead of `8800` (on `master`, waiting for next `8800` rebuild)
- **Real turnback crossovers in sim (`T-5049`, landed at `e7f853db2`):** Removes invisible cross-track station teleports. Termini default to 1 platform + 1 arrival-side crossover (and 2 platforms + X scissors with Terminal upgrade), with curvature-proof placement, multi-crossover gap budgeting (triple-track stagger), far-side fallback, automatic finalize on leaving Edit stops, and free old-save migration. *(App Settings toggle, manual offer UI, and removing old drawn turnback marks are in Bucket 4 / `T-5052` running now.)*
- **Station refusal punctuation & Remove tooltip glitch (`T-5157`, landed at `b43b6ba98`):** Fixes Sweep 1 #7 (combined station refusal reasons running together without punctuation) and #8 (stray control character in Remove tooltip).

### In the landing queue right now (not on `8800` yet)
- **Passing tracks at any station (`T-4796`):** Allows adding passing tracks even where a direction already has 2 platforms (e.g., 4-track `AA/BB` → 6 tracks).
- **Lengthening a single-track loop platform past its loop (`T-4977`):** Extends the loop into adjacent single track instead of refusing.
- **Explicit saved links at passing-loop ends (`T-4932`):** Replaces legacy Auto joins at loop ends with track-to-track links *(passed Claude Opus re-review with all 6 verdicts PASS)*.
- **Silent-knock refusal messages (`T-5158`):** Fixes Sweep 1 #10 — unreachable stop clicks in New Line, rejected waypoint clicks, and refused crossover ghosts now explain why in tool notes.
- **Platform-drag Construct sync & stray standalone station ghost (`T-5159`):** Fixes Sweep 1 #12 & #13 — pending platform drags sync Construct state cleanly, and off-track standalone station ghosts clear after Construct.

### Already on `8800` (`944dd470`), recently landed — awaiting Anita's check / sweeps
- **Real passing tracks (`T-3972`):** Laying passing tracks now builds real outer tracks + platforms in the blueprint (old saves migrate free; old fake drawn passing tracks deleted). *(Automated NYC check passed; `T-4858` real-world overtake audit still open.)*
- **Move built track and stations (`T-4864`, Milestones 1–3):** Unlocking and dragging built track/stations with a move-plan overlay and Construct pricing.
- **Blueprint extension beside built stations & platform edge marks (`T-5066`, `T-4998`, `T-3977`):** Extra platforms added beside a built station land as blueprint; boarding/disembarking edge marks draw on the map from zoom 14.5+.
- **Rail waypoints & Exact stops controls (`T-4929`, `T-4984`, `T-5143`, `T-5141`, `T-2920`):** Drag-move waypoints, touch controls, stop-list rows, per-row add-waypoint / add-stop-after buttons, stop-twice ordering, and stray exact-stop circle fix.
- **4-track Exact stops / crossover path-mismatch fix (`T-5155`):** Fixes Sweep 1 #1 page error (`T-4214` patched line-path mismatch).
- **Bundle branching, flying splits & switchbacks (`T-5121` S1–S2, `T-3969`, `T-4674`, `T-4993`–`T-4994`, `T-5091`, `T-5007`, `T-5117`, `T-4860`, `T-3353`, `T-4727`):** Extending any adjacent tracks off a wider bundle, flying splits with ramp switch, switchback stations, and per-track single-track branching/merging Stages 1–2.
- **Removal ghost & survivor offset (`T-5146`, `T-5006`), Ferry port ghost check (`T-5011`), and line-share UI prep (`T-5002`, `T-3335`):** Removal ghost follows rendered polylines; deleting one track of a double keeps the survivor in place; app UI unified onto parent/share display (sim shares still in Bucket 4).
- **Recent bugfixes on `8800`:** `T-5145` (single branching off shifted/dual-split double), `T-5147` (double-offset extension ghost), `T-4980` (remaining connection-way readers), `T-5128` (extending double off quad side). *(Note: `T-5145`/`T-5147` did **not** fix spread-approach phantom junctions — see Bucket 3.)*

---

## 3. Added, not yet polished
*Implemented and landed/landing, but has known bugs, open repeats, UX lag/confusion, or architectural problems from Anita's 12-01 playtest, Sweep 1, and the two Fable audits.*

| Area | What's broken / rough right now | Linked tasks / source |
|---|---|---|
| **Phantom junctions on spread approaches** | Hovering a spread (island) station snaps the join dot to the *drawn* splayed rail, but the sim's route-drawing code never reads station spread — laying the branch/junction on the *unspread* centerline instead. Also affects standard doubles still using a separate Left/Right path instead of single-track connections. | Anita 12-01 screenshots · **Fable Audit #1** ([track-rework-geometry-arch.md](file:///c:/Users/anita/projects/maps/artifacts/trainworld/claude-reviews/track-rework-geometry-arch.md)) |
| **Spurious `NoRoomToSpread` & station-adjacent `NoRoomForCrossover`** | Station spreads are never stored — they recompute on every nearby edit, and any turnout on *any* track of a bundle acts as a per-piece hard stop. Drawing a branch or parallel track near an existing station can fail with `NoRoomToSpread` (also reused for 4 unrelated errors). Manual crossovers are blocked across the entire spread S-zone + 20 m (~167–228 m past each platform end at 160 km/h). | Anita 12-01 screenshots · **Fable Audit #2** ([track-rework-spread-crossovers-arch.md](file:///c:/Users/anita/projects/maps/artifacts/trainworld/claude-reviews/track-rework-spread-crossovers-arch.md)) |
| **Single-track removal (`One track` / `Shift+click`)** | Frequently refuses with *"station needs this track"* instead of trimming cleanly at the station, fails silently on freshly built track, and `Shift+click` on a platform track deletes the **station without confirmation** (because `Shift` means both "one track" and "skip confirm"). | `T-5164` [P1] · Anita 12-01 · **Fable Audit #2** |
| **Station hover lag (~300 ms)** | Freezing is gone (`T-5124`), but sliding across tracks still lags ~300 ms because in-flight preview checks are discarded on every mouse move and duplicate queries run. | `T-5163` [P1] *(worker running now)* |
| **Open station repeats (on `8800`, unconfirmed)** | **1)** Station ghost box & arrows misaligned with target tracks (`T-5126`). **2)** Island platform at the dead end of a double track not parting the tracks (`T-5127`). Fixes landed on `8800`, staying open until Anita confirms they feel right. | `T-5126` [P1], `T-5127` [P1] ([repeats.md](file:///c:/Users/anita/projects/maps/trainworld/notes/repeats.md)) |
| **Draw-platform polygon tool** | Built in `T-3979`, but only draws rectangle station boxes and isn't worth figuring out for v0.5. Anita called on 12-01 to **hide/disable** it (`T-5162`) and revisit post-0.5 (`T-5166`). *(Tapering Y-junction island platforms from `T-3979` stay.)* | `T-5162` [P1], `T-5166` [P4] (`T-3979`) |
| **4-track station templates & outer side platforms** | `Side platforms` on 4 tracks puts two *inner* platforms and dragging to the outer edges does nothing. `Island platform` on 4 tracks places only 1 center island, leaving outer tracks unserved. | `T-5160` [P2] *(worker running now)* · Sweep 1 #2 & #11 |
| **3-track mixed-way defaults & `Run trains one way`** | Default 3-track bundle puts the two-way track on the *outer* slot instead of the middle, and `Run trains one way` on a two-way track silently does nothing — making `[Westbound, Two-way, Eastbound]` impossible. Also a visual mismatch on 3-track `Side platforms`. | `T-5140` [P1] · Sweep 1 #3 & #4 |
| **Station storage still 2-axis + overflow** | Station internals still split platforms into 2 axis slots + overflow and two picking pipelines: removing a track from a 3-platform station can drop platforms, and non-adjacent station tracks (e.g. 1–2 and 4–5 of 5) draw one giant box swallowing the bare middle track. | `T-5041`, `T-5062`, `T-5063` [P1] |
| **Degenerate curved crossovers & crossovers inside stations** | Tight curved crossovers can silently snap both ends to the same track (laying an overlapping duplicate rail for full price), and crossovers starting inside a built 4-track station are accepted instead of refused (adding an overlapping 5th track). | `T-5156` [P1] · Sweep 1 #5 & #6 |
| **Exact stops direction hints & flexibility** | Unassigned tracks don't stay flexible with all `2n` green stop buttons yet, and occupied platforms don't yet show small gray line symbols + arrow with the opposite-direction bubble grayed out. | `T-5140` [P1] · Anita 12-01 |
| **Flying junction rejoin UX** | Rejoining two single-track flyover legs into a double-track branch end has poor per-slot snapping/preview at medium zoom, easily crossing tracks into a pretzel. | Sweep 1 #9 (`T-5153`) |
| **Passing-track overtakes edge cases** | Real passing tracks landed (`T-3972`), but 7 player reports of locals/expresses not overtaking as drawn and extra queueing on timed overtake pairs still need to be checked and fixed on the new real tracks. | `T-4858` [P2], `T-2240` [P3] |
| **Smaller multi-piece / cleanup edge cases** | Platform picks at stand-ins aren't saved yet (`T-4910`), tapping a second node of a multi-piece station serving the same way doesn't pick it (`T-4938`), and 3+ track with hand-set two-way stays split after turnback crossover cleanup (`T-5148`). | `T-4910`, `T-4938`, `T-5148` [P3] |

---

## 4. Not added yet
*Open track-rework tasks not yet built, grouped by dependency.*

### A. Unblocked right now (unlocked by `T-5049` landing at `e7f853db2`)
- **Crossovers UI, settings & cleanup:**
  - `T-5054` [P1] — `"Auto-build crossovers"` setting (default ON), cost/blueprint toasts when leaving Edit stops, manual `"Build crossovers"` offer modal with S-curve preview, and canonical `1, 2, 3…` track numbers across map hovers & panels.
  - `T-5052` [P1] *(worker running now)* — Remove legacy drawn turnback marks and rebuild sandbox starts with real crossovers.
  - `T-5055` [P2] *(after `T-5054`)* — Crossover offer when a line takes a long detour (≥1.5× length or ≥2 min slower) for want of a crossover.
  - `T-4863` [P1] — Explicit tail tracks trains turn back on *(core far-side fallback already in `T-5049`; confirm what remains vs close)*.
- **Manual crossovers Stages 3–4 (`T-5121` [P1]):**
  - **Stage 3:** Non-adjacent crossovers (e.g. track 1 to track 3), multi-piece crossovers spanning plain joints, and scissors crossovers on shared nodes.
  - **Stage 4:** Per-track crossover diamond flat-crossing conflicts, map `X` conflict icon, and docs.
- **Line shares replacing hidden twins (`T-4986` [P1] chain):**
  - `T-5003` [P1] — Generate one hidden share per platform the line's way (e.g. 3 shares on 6 tracks) behind a switch.
  - `T-5004` [P1] *(after `T-5003`)* — Save share rates/phases and migrate old twins on load.
  - `T-5005` [P1] *(after `T-5004`)* — Turn shares on by default and remove legacy hidden twin code.
- **Post-`T-5049` fixes:**
  - `T-5140` [P1] — Flexible unassigned track directions, `2n` exact-stop buttons, occupied-platform gray line/arrow hints, and fixing `Run trains one way` silent no-op.
  - `T-5156` [P1] — Refuse duplicate curved same-slot crossovers and crossovers inside built stations.
  - `T-5148` [P3] — Rejoin split 3+ track with hand-set two-way after turnback cleanup.

### B. Waiting on Anita's sign-off from the two completed Claude Fable architecture audits
*(Both audits converged on clean 5-slice v0.5 plans to eliminate the Bucket 3 root causes instead of piling on workarounds.)*
- **Unified single-track geometry (Fable Audit #1 — 5 slices, no save change):** One spread-aware position evaluator in sim (`track_off_at`), one track-drawing rule, one ghost pipeline, map picks sending track identity instead of re-guessing from coordinates, and track-to-track joins on standard doubles too.
- **Stored spreads, per-track obstacles, station-adjacent crossovers & unified removal (Fable Audit #2 — 5 slices, adds one stored-spread save field with automatic old-save migration, folds `T-5164`):** Store station spreads once at station/platform edit time (so unrelated edits never trigger `NoRoomToSpread`), trace each track individually across nodes, allow crossovers right past platform ends (inside the S), keep parallel track beside side platforms from spreading the station, and replace 6 removal paths with 1 per-track removal rule.

### C. Unblocked now (independent of `T-5049`)
- **Single-track station storage & placement (`T-5041` → `T-5062` → `T-5063` [P1]):** Flat per-track platform list in sim (`T-5041`), unified single-track station picking/placement (`T-5062`), and separate platform boxes for non-adjacent station tracks leaving bare middle tracks visible (`T-5063`).
- **Ready P1/P2 fixes:**
  - `T-5162` [P1] — Hide/disable Draw-platform button and shortcut for v0.5.
  - `T-5160` [P2] *(worker running now)* — Fix 4-track `Island platform` template to serve outer tracks *(plus Sweep 1 #2: outer `Side platforms` on 4-track stations)*.
  - `T-4858` [P2] *(closes `T-2240` [P3])* — Replay & fix the 7 player overtake reports on real passing tracks.

### D. Verification & closure gates (before v0.5 ships)
- `T-5153` [P1] — Claude MCP playtest sweeps and post-`T-5049` playtest sweeps.
- `T-4830` [P1] — Read-only audit across master for any leftover rules branching on track count (`tracks == 1|2|4`).
- `T-4163` [P2] — Sweep for any remaining drawing cases that trip the alignment refusal check.
- Umbrella trackers `T-4758` [P1] and `T-3444` [P2] close when the stages above land.

### E. Post-v0.5 (P3) & Deferred (P4 / Someday)
- **P3 (later):** Track across the 180th meridian (`T-4248`, Stage 1 sim geometry landed off, Stages 2–5 paused), toggleable Bezier track (`T-3692`, design first), exact stops with non-overlapping out/back routes (`T-4897`), singles joined to custom-way doubles (`T-4039`), stand-in platform picks (`T-4910`), multi-piece sister-node platform picking (`T-4938`), node-drag lead-in cap (`T-1948`), street-gap debug overlay (`T-3036`), and Safari station-ring confirmation (`T-4724`).
- **P4 (deferred / Someday):** Rework & re-enable Draw-platform tool (`T-5166`, deferred 12-01), three-speed lines with passing tracks (`T-2241`), building demolition cost (`T-3860`), departure spacing at flat crossings (`T-1937`), plus older someday track/station edge cases (`T-248`, `T-430`, `T-623`, `T-666`, `T-668`, `T-702`, `T-755`, `T-914`).
