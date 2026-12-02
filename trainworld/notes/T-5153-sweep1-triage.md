# T-5153 Sweep 1 Triage & UI Fixes (`sweep1-ui-fixes`)

Audit of all 13 findings from `notes/T-5153-sweep1.md` against current `master` (`4db6b065a`), `TASKS.md`, and `ARCHIVE.md`.

## Status of Sweep 1 Findings (#1–#13)

| # | Finding | Current Status on `master` / Board | Action |
|---|---|---|---|
| 1 | `T-4214` patched line-path mismatch on 4-track Exact stops / crossover | **Fixed & archived** in **T-5155** (`944dd4701`, `notes/T-5155.md`) | None (already closed) |
| 2 | 4-track outer side platforms impossible (`Side platforms` places inner `3:1`/`3:3`; outer `3:0`/`3:4` unplaceable) | Wrong-gap drop now refuses (`7779b7f67`), but outer side platforms on 4-track are not covered explicitly by `T-5041`/`T-5062` | File **T-5183** (`{after:T-5062}`) |
| 3 | 3-track default `[Two-way, W, E]` & `Run trains one way` silent no-op | **Fixed** in **T-5140** (`49b7787bd`, `notes/T-5140.md`) | None (already fixed) |
| 4 | 3-track `Side platforms` map box vs `PlatformPicture` mismatch | Not covered by `T-5063` (non-adjacent boxes) or `T-5126` (ghost alignment) | File **T-5184** (`{after:T-5062}`) |
| 5, 6 | Tight curved crossover same-slot duplicate; crossover inside built 4-track station | **Already filed** as **T-5156** (`{after:T-5049}`) | None |
| 7, 8 | Station refusal missing punctuation; `tipMuted` raw `\b` sentinel | **Landed** in `b43b6ba98` (**T-5157**, `notes/T-5157.md`); `TASKS.md` still shows `taking` | Orchestrator: archive **T-5157** |
| 9 | Flying junction rejoin into multi-track end node lacks per-slot snap target / direction preview | Not covered by `T-5121` (mid-track crossovers/branching) | File **T-5185** |
| 10 | Silent knocks / `#tool-notes` for unreachable stop, waypoint hint/bad click, refused crossover ghost | **Landed** in `ebf84586e` (**T-5158**, `notes/T-5158.md`); `TASKS.md` still shows `taking` | Orchestrator: archive **T-5158** |
| 11 | 4-track `Island platform` places 1 center island (`2:2`); default 4-track directions `W,E,W,E` vs `W,W,E,E` | **T-5160** already filed for 4-track `Island` template, without `{waits:Anita}` or direction-pairing question (`49b7787bd` kept unassigned tracks flexible) | Update **T-5160** or file **T-5186** with `{waits:Anita}` |
| 12 | Dragged platform pending `Construct station` vs disabled `Construct blueprints` | **Landed** in `4338a9565` (**T-5159**, `notes/T-5159.md`); `TASKS.md` still shows `taking` | Orchestrator: archive **T-5159** |
| 13 | Standalone station ghost lingering on Construct blueprints or tool exit | **Landed** in `4338a9565` (**T-5159**), plus **1 remaining edge case fixed here**: `app/src/map/tools.ts:219` called `freeCancel(this)` without `this.place()` after line 217's `this.place()`, leaving `.station-ghost` SVG visible when switching `stationKind` (e.g. rail -> bus) or `stationTemplate` (`draw`) | Fixed in `app/src/map/tools.ts:219` (`this.cancelFreeStation()`) |

## Proposed `tasks.py add` Commands (for orchestrator, since `tasks.py` is disallowed in this run)

```powershell
# Finding #2
venv\Scripts\python.exe trainworld/tools/tasks.py add T-5183 --line station-placement --priority P2 --after T-5062 --title "Outer side platforms on 4-track stations" --context "Sweep 1 (notes/T-5153-sweep1.md #2): Side platforms on 4-track corridors places inner 3:1 and 3:3 platforms, leaving outer gaps 3:0 and 3:4 unplaceable for express-local stations." --goal "4-track Side platforms places outer platforms on 3:0 and 3:4 and allows dragging platforms onto outer faces." --other "notes/T-5153-sweep1.md"

# Finding #4
venv\Scripts\python.exe trainworld/tools/tasks.py add T-5184 --line station-placement --priority P2 --after T-5062 --title "Align 3-track Side platforms map box with PlatformPicture" --context "Sweep 1 (notes/T-5153-sweep1.md #4): on a 3-track Side platforms station, the map draws Track 0 bypassing outside the box while PlatformPicture shows a platform in gap 3:1 between tracks 0 and 1." --goal "Map station box and track spread match PlatformPicture gaps on 3-track Side platforms stations." --other "notes/T-5153-sweep1.md"

# Finding #9
venv\Scripts\python.exe trainworld/tools/tasks.py add T-5185 --line track-drawing --priority P3 --title "Per-slot snap targets when merging into multi-track ends" --context "Sweep 1 (notes/T-5153-sweep1.md #9): rejoining two single-track flyover legs into a double-track end node snaps both to the shared node with sub-2px slot separation, easily crossing tracks into a loop." --goal "Hovering a multi-track end node with single-track shows clear per-slot snap targets and direction match." --other "notes/T-5153-sweep1.md"

# Finding #11 (design call for Anita; alternatively amend existing T-5160 with {waits:Anita})
venv\Scripts\python.exe trainworld/tools/tasks.py add T-5186 --line station-placement --priority P2 --title "4-track Island template and default direction pairing" --need "Should 4-track Island platform place two islands (between tracks 0-1 and 2-3, recommended) or one center island, and should default 4-track directions pair W,W,E,E (recommended) or W,E,W,E?" --context "Sweep 1 (notes/T-5153-sweep1.md #11): 4-track Island platform currently places one center island (2:2) leaving outer tracks unserved, and default directions are W,E,W,E. Overlaps T-5160." --goal "Implement Anita's chosen 4-track Island platform layout and default direction pairing." --other "notes/T-5153-sweep1.md"
```

## Bookkeeping for Orchestrator
- `T-5157`, `T-5158`, `T-5159` already landed (`b43b6ba98`, `ebf84586e`, `4338a9565`) and can be marked done/archived in `TASKS.md` / `ARCHIVE.md`.
- `T-5153` stays open for post-landing Claude and Gemini playtest sweeps.
