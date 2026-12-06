# T-5501 Prep — Retiring Dead Track-Purpose (`track_open` / `TrackRec::only`) Code

Read-only trace on branch `tw/t5501-purpose-trace` (post-`T-5414`, post-`f1705462c` app slice).
Decision (`DECISIONS.md` 2026-12-05): retire dead `trackPurpose` / `setTrackPurpose` while keeping **all old saves** with `PURPOSE_BODY_LEVEL` (level 9) track-purpose bytes loadable (skip old purpose bytes on decode; write 0 line sets on encode).

> **Note on `TrackInspector.tsx`:** `purposeOf` and `OnlyFor` (`TrackInspector.tsx:89-107`) only read `e.purpose` from `TrackApi::track_purposes()`. Once `TrackRec::only` / `Network::only_sets` are deleted and old saves skip purpose bytes on decode, `e.purpose` is always absent, so `purposeOf`, `OnlyFor`, both `<OnlyFor>` renders, and the `trackInspector.onlyFor` i18n key are completely dead and safe to delete.
>
> **Note on `StopRules::line` / `CycleInput::line` / `HopEnds::line`:** **KEEP these fields!** They are still live for `partway_turn_s(line)` (`paths.rs:824`), `aimed_platform(..., line)` (`platgoal.rs:304`, `cycle.rs:614`), and `net.line_exact[l]` (`wasm/lines.rs:1275`). Only update the stale `T-3973` doc comments on `StopRules::line` (`net.rs:670,684`) and `rule_line` (`net/store.rs:976`).
>
> **Note on `LineData::only` / `BusRoute::only` / `LineService::only`:** **DO NOT TOUCH!** Those are board-only / alight-only stop flags (T-4013), unrelated to track purpose.

---

## 1. Must KEEP (Save Compatibility)

| File | Lines | Exact Behaviour to Keep |
| :--- | :--- | :--- |
| `trainworld/sim/src/track/save.rs` | `:233-236, 254-258` | Keep `const PURPOSE_BODY_LEVEL: u64 = 9;` and its compile-time assert (`BODY_LEVEL as u64 >= PURPOSE_BODY_LEVEL`). Update doc comment to note purpose bytes are skipped on decode and never written. |
| `trainworld/sim/src/track/save/decode.rs` | `:16` | Keep `PURPOSE_BODY_LEVEL` import. |
| `trainworld/sim/src/track/save/decode.rs` | `:1575-1587` | **Skip line-set table:** read `let n_sets = r.u()?;`, loop `0..n_sets`, read `for _ in 0..r.u()? { r.u32()?; }`. If `level >= PURPOSE_BODY_LEVEL`, increment `n_purposes += 1`; else `*unknown += 1`. Do **not** call `net.only_id(&set)`. |
| `trainworld/sim/src/track/save/decode.rs` | `:1614-1620, 1655-1657` | **Skip per-track purpose index:** keep `let purpose = level >= PURPOSE_BODY_LEVEL && v >> 2 & 3 == 1;`. If `purpose`, read `let only = r.ux()?;` to advance the cursor and if `only >= n_purposes { *unknown += 1; }`. Keep `if v >> 2 & 3 != 0 && !purpose { *unknown += 1; }` (still detects unknown bits `2 << 2` / `3 << 2` or purpose at `level < 9`, asserted by `save/tests.rs:301`). |
| `trainworld/sim/src/track/save/encode.rs` | `:1380-1413` | Replace the entire `lines`/`line_ix`/`used`/`table`/`place` builder with `w.u(0);` (0 line sets in TWT7 body). Drop `PURPOSE_BODY_LEVEL` import at `:12`. |
| `trainworld/sim/src/track/save/encode.rs` | `:1441-1445` | Always write purpose bits `0`: `w.u(way as u64 | (offset(t).is_some() as u64) << 4 | partner.map_or(0, |p| p as u64 + 1) << 5);` and drop the `if set != 0 { w.u(set - 1); }` write. |
| `trainworld/sim/src/track/save/tests.rs` | `:301` | Keep `assert_eq!(edit(&tweak(first_track, 2 << 2)), Ok(1), "a purpose no build writes");` passing. |
| `trainworld/sim/src/track/save/tests.rs` | (new test) | **Add** a dedicated `purpose_bytes_skipped_on_decode` test: splice a non-empty line-set table + a track varint with `1 << 2` and set index `0` into a `BODY_LEVEL` TWT7 save and assert `decode_read` returns `Ok((_, 0))` (0 unread, re-encodes with 0 sets), and that an out-of-range set index returns `Ok((_, 1))`. |

---

## 2. Safe to DELETE (1-Shot Deletion Plan)

### A. Rust Whole-File Deletions (-279 lines)
1. **Delete** `trainworld/sim/src/track/wasm/purpose.rs` (116L: `set_tracks_purpose`, `track_purpose_effects`, `track_purposes`, `purpose_strip`, `purpose_plan`).
2. **Delete** `trainworld/sim/src/track/wasm/purpose_tests.rs` (163L).

### B. Rust Core & WASM Edits (~ -242 lines net)
| File (lines) | Exact Lines / Symbols to Remove or Simplify |
| :--- | :--- |
| `sim/src/track/tracks.rs` (699L) | Delete `TrackRec::only: u16` + doc (`:125-127`). Remove `only: 0,` from `TrackRec { ... }` literals (`:170, :337, :460, :647`). |
| `sim/src/track/compile.rs` (1,222L) | Delete `Track::only: u16` + doc (`:61-62`), `only: 0` in `NO_TRACK` (`:72`), `only: r.only` (`:569`). Delete `only_id`, `trim_only_sets`, `only_lines`, `open_to`, `key_open_to` (`:212-267`). Collapse `passes_beside_for` (`:963-968`) and `passes_beside_track_for` (`:977-995`) back into `passes_beside` / `passes_beside_track` (drop `line: Option<u32>` and `open` closure). |
| `sim/src/track/net.rs` (1,670L) | Delete `Issue::PurposeLine { line: u32 }` + doc (`:979-980`). Delete `Network::only_sets: Vec<Vec<u32>>` + doc (`:1168-1170`). Update doc comments at `:670, :684-685`. |
| `sim/src/track/net/store.rs` (1,047L) | Delete `only_sets: vec![],` (`:82`). Update `rule_line` doc comment (`:976-977`). |
| `sim/src/track/net/corridor.rs` (367L) | Remove `r.only` from `alike_across` tuple (`:325`) and `purpose (T-3973)` from doc (`:317`). |
| `sim/src/track/net/cycle.rs` (887L) | Simplify `Pass::barred` (`:403`): drop `|| !self.net.open_to(p, self.c.line)`. |
| `sim/src/track/net/paths.rs` (1,568L) | `back_watch` (`:542-551`): drop `|| !self.only_sets.is_empty()` and simplify `partner_entry(p).map_or(true, |q| !self.open_to(...))` to `partner_entry(p).is_none()`. Drop `|| !self.open_to(p, ...)` at `:736`, `:853`, `:1324` (and stale T-3973 comments at `:542, :655, :849, :1322`). |
| `sim/src/track/net/validate.rs` (573L) | `pinned_open` (`:288-295`): drop `open` local, `&& self.place_open_to(...)` (`:292`), pass no `open` to `exact_plat_exists` (`:294`). `kept_back` (`:305`): drop `&& b.path.iter().all(|&p| self.open_to(...))`. `check_route_back` (`:378-381`): delete `if path.iter().any(|&p| !self.open_to(p, rules.line)) { return Err(Issue::PurposeLine { line: l }); }`. |
| `sim/src/track/perdir.rs` (1,199L) | `partner_back` (`:876-878`): drop `b.iter().all(|&p| self.open_to(p, rules.line)) &&`. `partner_return` (`:928`): simplify `self.partner_entry(p).is_some_and(|q| self.open_to(q, rules.line))` to `self.partner_entry(p).is_some()`. |
| `sim/src/track/platgoal.rs` (605L) | Delete `place_open_to` (`:506-515`). Drop `open: Option<u32>` param from `exact_plat_exists` (`:502-504`) and its caller at `:540`. |
| `sim/src/track/overtake.rs` (769L) | Delete `passing_at_for` (`:47-50`); call `passing_at(net, node, ...)` at `:163, :252, :274` (using `net.passes_beside(x)`). |
| `sim/src/track/world/impact.rs` (333L) | Drop `&& net.open_to(p, rules.line)` (`:166`) and `|| !net.open_to(q, net.line_rules(l).line)` (`:209`). |
| `sim/src/track/loops.rs` (397L) | Remove `only: 0` / `only: to.only` / `only: tn.only` from `TrackRec` literals (`:188, :285, :286`) and stale comment (`:186`). |
| `sim/src/track/passing.rs` | Remove `only: 0,` at `:140`. |
| `sim/src/track/save.rs` (600L) | Remove `only: 0,` at `:462`. |
| `sim/src/track/save/decode.rs` (1,928L) | Delete `net.trim_only_sets(...)` (`:141`), twin `only_sets` strip block (`:1319-1337`), `mut onlys` vec (`:1605`), and `t.only = o;` (`:1691-1692`). |
| `sim/src/track/wasm.rs` (721L) | Delete `mod purpose;` (`:510`) and `Issue::PurposeLine { line } => ...` (`:566`). |
| `sim/src/track/wasm/copy.rs` (418L) | Remove `| PurposeLine { line }` (`:96`) and delete `d.tracks.recs_mut()...t.only = 0` + comment (`:307-308`). |
| `sim/src/track/wasm/crossings.rs` | Remove `only: 0,` at `:291`. |
| `sim/src/track/wasm/lines.rs` (1,611L) | Delete `purpose_strip` call (`:1004-1008`). Drop `|| !net.key_open_to(...)` (`:1152`) and `&& net.key_open_to(...)` (`:1179`). |
| `sim/src/track/wasm/platforms.rs` (1,170L) | `place_flexible` (`:74-80`): drop `open_line` param and `if !net.key_open_to(...)` check; update `exact_places_for_side` (`:89-90`). `line_platforms` (`:1145-1150`): drop `places.into_iter().filter(|&p| net.place_open_to(...))` (and now-unused `all` / `open` if unused elsewhere in fn). |
| `sim/src/track/wasm/tests.rs` | Delete `#[path = "purpose_tests.rs"] mod purpose_tests;` (`:168-169`). |
| `sim/src/track/overtake/tests.rs` (796L) | Delete `t4858_track_purpose_respected_by_overtakes` (`:751-778`); remove `only: 0,` at `:505, :532, :585`. |
| `sim/src/track/wasm/exact_tests.rs` (2,474L) | Delete Case 2 (`set_tracks_purpose` block, `:716-725`). |
| `sim/src/track/wasm/slot_parity_tests.rs` (145L) | Delete `t5445_closed_track_no_platform_at_slot_station` (`:115-145`); remove `only: 0,` at `:19`. |
| `sim/src/track/save/tests.rs` (1,870L) | Delete `only_sets` setup/asserts in `ltw2_twin_saves_fold_into_plain_lines` (`:794-798, :831-832`, update doc `:776`). |
| Test `TrackRec` literals (10 files) | Remove `only: 0,` in `capacity/tests.rs:1028`, `wasm/anchor_tests.rs:344,412,439,670`, `wasm/platpic_tests.rs:365`, `wasm/plats_tests.rs:234,276,315,686`, `wasm/rebuild_tests.rs:892`, `wasm/trackdraw_tests.rs:55`, `wasm/trackflip_tests.rs:625,661,701,737`, `wasm/trackpaths_tests.rs:59,153`, `wasm/trackplat_tests.rs:53`. |

### C. App Worker / Protocol / UI Edits (~ -49 lines net)
| File (lines) | Exact Lines to Delete |
| :--- | :--- |
| `app/src/workers/clockEdits.ts` (843L) | `:259-260` (`case "trackPurpose": return { r: a.set_tracks_purpose(...) };`). |
| `app/src/workers/clockQueries.ts` (108L) | `:45` (`trackPurpose: (a, q) => ...a.track_purpose_effects(...)`). |
| `app/src/workers/editTraits.ts` (195L) | `:75` (`trackPurpose: {},`). |
| `app/src/workers/protocolEdits.ts` (625L) | `:144-146` (`{ op: "trackPurpose"; ... }` + doc), `:606` (`{ what: "trackPurpose"; ... }`). |
| `app/src/workers/protocolState.ts` (930L) | `:209-211` (`ClockEdge.purpose?: number[]` + doc). |
| `app/src/workers/stateRowsParts.ts` (572L) | `:370-376` (`a.track_purposes()` + `purpose` map), `:384` (`purpose` from return), `:422` (`cmp(was.purpose, ...)`), `:428,431` (`pu` / `purpose`), `:448` (`sameNumbers(r.purpose ...)`). |
| `app/src/workers/clockSnapshot.ts` (622L) | `:215` (`...(e.purpose ? { purpose: e.purpose } : {}),`). |
| `app/src/game/types.ts` (572L) | `:158-159` (`TrackEdge.purpose?: number[]` + doc). |
| `app/src/game/issues.ts` (192L) | `:131-134` (`export function purposeLine`), `:169` (`if (kind.startsWith("PurposeLine:")) ...`). |
| `app/src/ui/inspector/TrackInspector.tsx` (139L) | `:6` (remove unused `tList` import), `:51` (`<OnlyFor rows={whole} />`), `:88-107` (`purposeOf` + `OnlyFor`), `:130` (`<OnlyFor rows={rows} tracks={tracks} />`). |

### D. i18n Key Deletions (-160 lines across 32 files)
Remove these **5 dead keys** from `trainworld/app/src/i18n/context.json`, all **16** `trainworld/app/src/i18n/messages/*.json` (`ar, ca, de, en, es, fr, id, it, ja, ko, pl, pt, ru, tr, zh-Hans, zh-TW`), and all **15** `trainworld/app/src/i18n/sources/*.json`:
1. `issues.purposeLine`
2. `trackPurpose.toggle`
3. `trackPurpose.question`
4. `trackPurpose.yes`
5. `trackInspector.onlyFor`

---

## 3. Line-Delta & 2,000-Line Cap Audit

- **Estimated net delta:** **~ -730 lines** (~ -521 Rust, ~ -49 TS/TSX, -160 i18n JSON).
- **2,000-line cap check on every touched file:**
  - `sim/src/track/save/decode.rs`: 1,928L -> ~1,902L (shrinks further below cap).
  - `sim/src/track/save/tests.rs`: 1,870L -> ~1,888L (stays safely below 2,000L after -7L / +25L).
  - `sim/src/track/wasm/exact_tests.rs`: 2,474L -> 2,464L (pre-existing >2,000L test file; shrinks by 10L).
  - All other touched files are <= 1,670L and shrink.

---

## 4. Verification Commands (for the Implementing Worker)

1. `python trainworld/tools/agent_cargo.py test` — full Rust unit test suite including `save::tests::fields_for_later_stages_count_as_unread`, `save::tests::ltw2_twin_saves_fold_into_plain_lines`, and the new `purpose_bytes_skipped_on_decode` test.
2. `python trainworld/tools/agent_cargo.py wasm` — rebuild WASM bindings after deleting `set_tracks_purpose`, `track_purpose_effects`, `track_purposes`.
3. `npm run check --prefix trainworld/app` — TypeScript typecheck against regenerated WASM `.d.ts` (catches any missed `a.track_purposes()` / `purpose` / `trackPurpose` reference).
4. `node trainworld/checks/i18n.mjs` — verifies key parity across all 16 locales + `sources/*.json` + `context.json` and no dangling `t(...)` keys.

---

## 5. What Could Go Wrong & Undo Cost

- **Save-decode stream desynchronization (highest risk):** If `save/decode.rs` forgets to consume either the line-sets table (`:1577-1587`) or the per-track `r.ux()?` set index (`:1615-1616`) when `level >= PURPOSE_BODY_LEVEL && v >> 2 & 3 == 1`, every subsequent byte of an old save with track purposes shifts out of alignment and fails to load. **Mitigation:** Keep exact cursor-advancing reads in `decode.rs` and add the synthetic `purpose_bytes_skipped_on_decode` test covering both valid (`unknown == 0`) and out-of-range (`unknown == 1`) purpose indices plus `2 << 2` (`save/tests.rs:301`).
- **Over-deleting `StopRules::line`:** Removing `StopRules::line` / `CycleInput::line` / `HopEnds::line` would break `partway_turn_s`, `aimed_platform`, and `line_exact`. **Mitigation:** Leave `line: Option<u32>` intact; only delete `open_to` / `key_open_to` / `place_open_to`.
- **Confusing `LineData::only` with `TrackRec::only`:** `LineData::only` / `BusRoute::only` / `LineService::only` are board/alight-only stops (T-4013). **Mitigation:** Only touch `TrackRec::only` / `Track::only`.
- **i18n parity failure:** Deleting keys from `en.json` without deleting them from all 15 other `messages/*.json`, 15 `sources/*.json`, and `context.json` fails `i18n.mjs`. **Mitigation:** Remove all 5 keys across all 32 files and run `node trainworld/checks/i18n.mjs`.
- **Merge-conflict overlap:** Touches `world/impact.rs`, `wasm/lines.rs`, `perdir.rs`, `net/paths.rs`. Run solo after `T-5496`/`T-5499` (and `T-5472`/`T-5484` if queued).
- **Undo cost:** Low — pure single-commit deletion of a dead feature with zero wire-format breakage; `git revert` restores cleanly if ever needed.
