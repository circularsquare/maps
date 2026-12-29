VERDICT: simplest

1. **Simpler model & player rule**
   - One country entry in [realauto.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realauto.json) built by the existing pipeline in one go is the simplest model: no zone-picking UI, no browser-side cut, no save-format or sim changes, and no old/new save fallback. Keeping `register_locals` beside `infra_candidates` in [realtracks.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realtracks.py) avoids disturbing the 35 existing cities (which would otherwise gain 322 broken locals).
   - rule: Every rail line in Taiwan with passenger trains is there, with a local train on all of it (metro-like lines every half hour, regional/main-line rail once an hour; high speed one line per stopping pattern on its own track); exceptions:
     - Tourist railways (Alishan, Zhushan) left out — **keep** (matches every other real-network start).
     - Hsinchu–Keelung local uses a hand-stated `tph` (5/4/0.5) instead of the 1/hr floor — **keep** (busiest commuter trunk; without it, Taipei–Hsinchu drops to 1 train/hr; Landing C verifies against the timetable).
     - Magong and Jincheng stay closed dots until built — **keep** (offshore islands with no rail).

2. **Edit time**
   - edit time ok
   - Landing A is offline pipeline Python; Landing B only touches new-game selection and load setup ([NewGame.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/NewGame.tsx), [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts), [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts)). Nothing runs on edits.

3. **Derived state**
   - derived state: none
   - No in-game caches or derived tables are added; [realNetworks.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/realNetworks.json) is build output written by `realauto.py ship` as today.

4. **Unasked visible extras**
   - visible: as asked
   - Only adds Taiwan to the sandbox Real world network list, reuses existing strings with `"Taiwan"`, and opens on Taipei with the 10 rail zones open.

5. **Limits, stop rules & track rules**
   - limits: ok
   - No fixed speed/memory stop rules, no track rules changed, and no penalties, refusals or test limits loosened.

6. **Gaps**
   - gaps: six fixes needed before launch:
     1. **Saved slot name (`Taipei sandbox` instead of `Taiwan sandbox`):** [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1460-L1467) `newGameName(slots, spec)` names a new slot from `spec.start` (`"tai"`), ignoring `spec.realId`. Starting Taiwan will name the slot `"Taipei sandbox"` even though the button says `"Start in Taiwan"`. Fix in Landing B: pass the real start's display name (or resolve `spec.realId` via country/realNetworks) in `newGameName`.
     2. **`t3225-real-load.mjs` breaks on the new `realNetworks.json` shape:** [t3225-real-load.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3225-real-load.mjs#L16-L17) reads [realNetworks.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/realNetworks.json#L1) as bare string ids and passes them to `selectOption` ([t3225-real-load.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3225-real-load.mjs#L32)). Landing B names it as a reader but omits updating it to map `x.id`. Also in Landing C, `t3225-real-load.mjs tw` is wrong: `process.argv[2]` is `url` ([t3225-real-load.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3225-real-load.mjs#L15-L17)), so it must be `node trainworld/checks/t3225-real-load.mjs <url> tw`.
     3. **`auto_city` and `cmd_net` would overwrite/clip to Taipei if `id` and `pack` are conflated:** [realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L1540-L1546) `auto_city(pack, region)` uses `pack` for `"out"` (`f"{pack}_real.json"`) and `"file"` (`f"osm_{pack}.json"`), and [realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L860) `cmd_net` calls `boundary(cfg["pack"])`. Landing A must keep `city` (`"tw"`) separate from frame `pack` (`"tai"`) for file paths and call `boundary(city)` (or pass `cfg["boundary"]`) so `tw` neither overwrites `tai_real.json` nor clips to Taipei.
     4. **Search box text on country pick:** In [NewGame.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/NewGame.tsx#L167-L176), `pick("tai")` puts `"Taipei"` into the "Find a city" input (`text`). Landing B should leave `text` empty (or set it to the country name) when a country row is picked.
     5. **Landing B done command & `realauto.py` overlap:** `npx --prefix trainworld/app tsc --noEmit` is refused to Gemini workers ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L154)); use `npm run check --prefix trainworld/app` instead (allowed for both Claude and Gemini, [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L91)). Also, both Landing A and Landing B edit [realauto.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realauto.py#L1837) (`write_app_list`); ensure `write_app_list` reads `listed()` directly (not Landing A's new `entry()`) if B can land before A.
     6. **Docs citation in `test_realcorridors.py`:** [test_realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_realcorridors.py#L1) does not yet cite `docs/architecture.md "Real networks"` (unlike [test_realauto_places.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_realauto_places.py#L1) and [test_realauto_rates.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_realauto_rates.py#L1)); cite it on the new test.
   - Verified claims on master:
     - **Zones, camera, money, difficulty, scoreboard:** Sandbox-only real starts never rank on leaderboards ([NewGame.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/NewGame.tsx#L163), [account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L506)); `fresh` resets cash/ledger/loans ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L356)); `TierWord` only renders on search hits ([NewGame.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/NewGame.tsx#L246)); camera opens on the zone with the most built stations ([locate.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/locate.ts#L98-L122)); built stations open their zones via `stationsAhead` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L381)).
     - **HSR own track & trains:** `line_class`/`line_key` returning `"hsr"` separates corridors ([realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realcorridors.py#L137-L141), [realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realcorridors.py#L218-L221)), and [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L266-L275) + [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L471-L473) already give `hsr`-only edges high-speed track and trains.
     - **Other master claims:** `TW` is in `LEFT_RAIL` ([runningSide.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/runningSide.ts#L16)); `riders_check.py` `before[z]` raises `KeyError` for non-zone starts ([riders_check.py](file:///C:/Users/anita/projects/maps/trainworld/tools/release/riders_check.py#L36)); `realtracks.py` docstring vs code mismatch is real ([realtracks.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realtracks.py#L17), [realtracks.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realtracks.py#L584)); changelog area `other` exists ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)); Landing A done command is allowed for both Gemini and Claude workers ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L278)).
     - **Expresses behind locals & second country:** Both are honestly documented in "Not settled" and "The present cities" (no hidden assumption that Japan/Korea work without verifying their registers and Shinkansen/private-rail rates).

## Goals
- T-8215 has no goal id in its head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L407)).
- goals: none further away

CHECK: PASS WITH FIXES
