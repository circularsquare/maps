VERDICT: simplest
Evidence: `anchor_continues_across` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1562-L1621)) already knows the exact refusal cause and currently discards it as `None`, forcing `check_anchor` (`:1188-1201`), `check_station` (`:1118-1127`), and `stationSnap.ts` (`:170-175`) to re-guess from port counts. Returning `Result<.., Meets>`, storing `meets` on `PlatformStop` (`:1717-1721`), and folding the four `Issue` variants ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L965-L972)) into one `PlatformRoom` removes duplicate classification and four-way matches across `copy.rs`, `rebuild.rs`, `history.rs`, and `wasm/stations.rs`. Disjoint from `T-6017`.

2. edit time ok
Evidence: `platform_walk_from` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1284-L1311)) does no extra work on accepted placements; the extra single-side walk in `room_issue` runs only on a refusal and is bounded by `clear + short`. Page guess adds one `nodes.get(at)` + `toLocal` lookup, no new walk or whole-world scan.

3. derived state: none
Evidence: `Meets` is computed during the walk and lives only in `PlatformStop` and `Issue::PlatformRoom`, never stored on `Network` or synced after edits.

4. visible: as asked
Evidence: Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L192-L194) — names what is in the way, gives move distance / fitting platform length (or straighter stretch for tight curve), and marks the stop node with the red dot; track edits under an existing platform show only the "what" sentence.

4b. limits: ok
Evidence: Stop rule ([T-6067-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6067-plan.md#L161-L162)) checks refusal classification (`Joint` vs named `Meets`), with no fixed speed/memory numbers and no removed penalties or test limits.

5. gaps: three small app-side gaps (all Rust readers, tests, docs, and done commands match master; no pricing/charging step added):
- **`stationSnap.ts` purity vs importing `roomKind` from `issues.ts`:** [stationSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationSnap.ts#L2-L3) is pure (zero imports) so [t671-station-snap-check.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t671-station-snap-check.mjs#L6) runs it in Node. Putting `roomKind` in [issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L4-L10) and importing it from `stationSnap.ts` pulls `world.ts`, `ui.ts`, `i18n`, and Preact signals into the Node check. Keep `roomKind` in `stationSnap.ts` (or a pure helper).
- **Anchor-station hit in `stationSnap.ts` marks the wrong node:** in `joinThrough` ([stationSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationSnap.ts#L205-L214)), `anchorAhead` returns `[gap, reach]` without the anchor's node id, so `node` there is the piece's end node (`e0.a`/`e0.b`), not the anchor station. Emitting `roomKind("Station", node)` would put the first-frame dot on the piece endpoint. Pass `u32::MAX` (no node) for anchor hits in the guess, or include `n.id` in `anchorsOn` ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L996-L1003)).
- **Missing `mark` checks and prefix match in `stationTool.ts` / `issues.ts`:** `checkGhost` ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L975)) and `refreshGuess` (`:985`) must also compare `mark` so the dot redraws when `mark` changes with the same `why`; the held-refusal branch (`:930`) must preserve `was.mark`; `stationTool.ts:962` (`LAYOUT_ISSUES.has(i)`) needs the colon-prefix match; and `describeIssue` ([issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L154)) needs an optional `station = false` parameter passed from `describeIssues` (`:184`).

CHECK: PASS WITH FIXES

---

### Player-text pass (`What the player will see`)

Checked against [text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md), [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L43-L60), [llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L481-L502) §6, and existing [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1200-L1235) strings. Tram forms use `stop` for `platform`.

| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `issues.platformJoint` | station refusal tag | The track changes partway along the platform. | keep (reused) | reused |
| `issues.platformTooLong` | station refusal tag | The platform would run past the end of the track. | keep (reused) | reused |
| `issues.platformStation` | station refusal tag | The platform would overlap another station. | keep (reused) | reused |
| `issues.platformJunction` | station refusal tag | The platform would reach a junction. | keep (reused) | reused |
| `issues.platformCount` | station refusal tag | new | keep: The number of tracks changes partway along the platform. | plain, matches `issues.platformJoint` |
| `issues.platformKind` | station refusal tag | new | keep: The track type changes partway along the platform. | matches game term "track type" (`en.json:250, 2614`) |
| `issues.platformBuilt` | station refusal tag | new | keep: Built and blueprint track meet partway along the platform. | word list: `built`, `blueprint` |
| `issues.platformShift` | station refusal tag | new | The tracks shift sideways partway along the platform. -> The track shifts sideways partway along the platform. | matches singular "The track" in `platformJoint`/`platformKind` and fits single-track tapers too |
| `issues.platformMove` | station refusal tag | new | Move it at least {distance} away. -> Move the station at least {distance} away. (tram: Move the stop at least {distance} away.) | "it" is ambiguous after "Built and blueprint track meet..." or "The number of tracks changes..."; matches `issues.platformCrossing` naming the object |
| `issues.platformFit` | station refusal tag | new | keep: Make the platform {length} or shorter. | plain, short, direct action |
| `issues.platformNoRoom` | station refusal tag | new | There's no room for a platform here. -> No room for a platform here. (tram: No room for a stop here.) | shorter, matches `issues.noRoomForCrossover` and `issues.noRoomToSpread` (`en.json:1221, 1223`, correction #25) |
| `issues.stationCurveTight` | station refusal tag | The track curves too tightly here for a station. | keep: The track curves too tightly here for a station. Place it on a straighter stretch. | plain, short, no dashes or softeners |

Changelog item (plan:110): `a refused station says what is in the way, how far to move it, and marks the spot.` -> **keep** (plain, factual, lowercase, 17 words).
