# Changelog style & review guide

Rules for writing, organizing, and auditing Trainworld release notes (`trainworld/changelog/next.json`).
General player-text vocabulary lives in `docs/text-style.md` (section 3) — this doc covers the changelog pipeline, voice, banned LLMisms, 3-tier bug triage, grouping, and batch ops.

## Workflow

1. **Dev capture (Claude or Gemini):** Log 1–3 plain factual sentences describing the player-visible change:
   `venv\Scripts\python.exe trainworld/tools/changelog.py add "<text>" --area <area> [--fix] [--note "<provenance>"] --task T-#### --by <tree>`
   What gets an item: a change a player would notice (a new control, a changed number, a fixed bug they'd have met). When in doubt, none.
   None for internals, tools and docs; for a change too minor or fiddly to describe to a player; or for a change that is only a tooltip, an alert's wording or diagnostic text.
   Area: the closest one (schematic is the map and schematic, community is accounts and sharing). A fix takes its area plus `--fix`; `bug` only when no area fits.
   Use `--note` for dev-only provenance that helps the reviewer fold or hide noise later (e.g. `supersedes c042`, `fixes unreleased T-5120`, `reverts c019`). Don't agonize over prose polish here — the batch pass writes final player prose.
2. **Batch organization & rewrite (Neon):** Dump `next.json` + `git log <last-tag>..HEAD --oneline` to `artifacts/trainworld/gemini/cl-in.json` and run a fresh stateless `gemini_audit.py` against this guide. It emits JSON ops applied on master with `changelog.py batch <ops.json>` (which skips any item where `edited != null` so Anita's board edits always win, and stamps `reviewedRev`). Log what was hidden and why in `trainworld/notes/changelog-review.md`.
3. **Blind railfan audit:** Render the player-facing changelog with `changelog.py preview --md` and pass it to `gemini_audit.py --no-tools` (persona: a transit-sim railfan who knows zero Trainworld internals). Fix any jargon or confusing lines in a targeted reword pass, checking rewrites against the word list in `docs/text-style.md`.
4. **Board sign-off & publish:** Anita adjusts wording, order, stars, and collapse state on `twboard` and approves new player text; then `changelog.py publish --version vX.Y.Z` writes `updates.ts`, `en.json`, and `context.json`.

## Voice & phrasing

- **Plain lowercase bullet**, aiming for **~15 words or fewer** in published prose (dev capture may be 1–3 factual sentences).
- **Tense:** past tense for the change (`added ...`, `fixed ...`), present tense for how the game works now (`trips are calculated 2x faster`, `bus stops and BRT stations can be placed on busways`).
- **Trainworld vocabulary** (`docs/text-style.md` section 3): `trips` (demand) vs `rides`/`riders` (on the player's system), `manually` (never `by hand`), `disembark` (never `get off`), `segment` (never `run`), `reverse`, `turn around` (American), `loads`, `shows up`, `calculating trips`, `uses N MB less memory`.
- **Memory rule:** never include a `"uses less memory"` line if overall release memory rose against the last publish (`perf_bench`).
- **A demand change** (more or fewer riders, a different fare or cost) may get a changelog item, never a card, notice or warning in the game: demand changes sometimes, and we do not have to foresee or explain each one.
- **ICU safety:** never use curly braces `{}` (read as placeholders); straight apostrophes become curly at publish.
- **No hardcoded counts in group titles:** write `"track bug fixes"`, not `"45 track bug fixes"` — hiding an item on the board would make the number stale. The game UI renders `(N)` from `sub[k].length`.

## Banned LLMisms & anti-patterns

Reject or rewrite any line containing:
- **Buzzwords and filler:** `seamlessly`, `streamlined`, `intuitive`, `under the hood`, `ensuring`, `robust`, `enhanced`, `leveraging`, `comprehensive`, `smoother experience`, `refined`, `polished`, `optimized`, `improved overall`.
- **Em-dashes and spaced en-dashes** (`—`, ` – `) joining clauses: use a comma, a colon, or split into two short clauses.
- **Noun-stacking & internal jargon:** `solver pass`, `render pipeline`, `graph invalidation`, `re-indexing`, `state sync`, `WASM worker`, `debounce`, `viewport culling`, `hydration`. Name what the player sees or clicks instead.
- **Awkward subjects / dropped words:** avoid objects or colours as subjects (`grey fills`) and dropped prepositions (`from street zooms`).

## 3-tier bug rule

Don't bury fixes that players have been waiting for, and don't clutter the changelog with WIP churn:

1. **Tier 1 — top-level (`fix: true`, no parent):** Fixes for bugs in the **live published version** that players actually hit or reported. Keep these visible at the top level of their area.
2. **Tier 2 — collapsed group (`<area> bug fixes`, `group: true, fix: true, collapsed: true`):** Minor, visual, or edge-case fixes against the live version. Group them under `<area> bug fixes` so curious players can expand them without burying features.
3. **Tier 3 — hidden (`hidden: true`):** Fixes for **unreleased WIP regressions** (bugs introduced after the last publish and fixed before shipping), reverted or superseded work, internal/tool/doc changes, and changes that are only a tooltip, hover detail, or alert wording. Hidden items are excluded from counts too.

## Grouping, collapse defaults, highlights, and sections

- **Feature groups** (e.g. `"track rework!"`): `group: true, fix: false, collapsed: false` (expanded by default), holding major capability/removal subitems.
- **Bug-fix groups** (e.g. `"track bug fixes"`): `group: true, fix: true, collapsed: true` (collapsed by default).
- **Highlights:** when a release has ~20+ shown items, pick 1–8 of the biggest player-visible changes (`highlight: true`, top-level items or groups only). Highlights move out of their area rather than duplicating; any area left with 0 remaining items is omitted.
- **Area sections:** `changelog.py publish` emits `sections: true` automatically when initially-open lines (`len(vis) + sum(len(kids) for i, kids in vis if not is_collapsed(i))`) >= 20, and emits `collapsed: [...]` for groups with `collapsed: true`.
- **Never overwrite `edited != null`:** items with Anita's board edit keep her wording and status untouched (`changelog.py batch` enforces this).

## Examples from v0.4.7

Real before → after tightenings from `trainworld/changelog/v0.4.7.json` (agent draft → Anita's published line):

| Agent draft | Published line | Why it improved |
|---|---|---|
| `the time left while a big game loads is closer to the real wait` | `better game load time estimate` | 5 words instead of 13; says the same thing |
| `named bus stops: rename one in its panel, and the name shows in the stop's hover and its line's stop list` | `can set names for bus stops` | Drops UI placement detail players see immediately |
| `added remove buttons on passages and station connections while placing a passage` | `added ability to remove station connections/passages` | Plain capability, not button mechanics |
| `added R to rename the open station` | `added R hotkey to rename station` | Clearer ("hotkey") |
| `fixed dragging station building corners on phones; clicking an empty building opens it to remove` | `fixed station building construction on mobile` | Summarizes the player problem instead of two implementation details |
| `a line group's timetable lists every station of its lines, branches included` | `added timetable for line groups` | Direct feature headline |
| `added renaming a line's stations together from its panel, or by pasting a list of names` | `added bulk station renaming for a line` | Concise |
| `added a speedometer to a running train's panel` | `added speedometer for trains` | Concise |
| `fixed big games restarting their load after 10 minutes while trips were still being calculated` | `fixed large games restarting initial load` | Drops internal 10-minute timer detail |

Good lines kept unchanged in v0.4.7:
- `bus stops and BRT stations can be placed on busways`
- `saves with many bus lines load much faster`
- `fixed apply to all lines leaving some lines' weekend service unchanged`
- `fixed weekend trains sometimes not running after a period's hours were moved`

Good hides in v0.4.7 (from `notes/changelog-review.md`):
- `trips are calculated about 7% faster in big cities` — too small for a player to notice
- `added a profit percent row to the profit hover in the Lines and Cities views` — hover/tooltip detail only
- `fixed loading bars stuck near 90%: they pass half only once the time left is known` — too fiddly
- `fixed a city's bubbles waiting minutes after an edit on big networks` — folded into a broader edit-speed item

## Batch ops JSON format (`changelog.py batch <ops.json>`)

Pass a JSON array of ops (or `{"ops": [...]}`). Every mutating op skips items where `edited != null` and stamps `reviewedRev` on touched items. Groups/items created in the batch may set `"ref": "$name"` so later ops in the same file can target them.

```json
[
  {"op": "group", "text": "track bug fixes", "area": "track", "fix": true, "collapsed": true, "ref": "$track_fixes"},
  {"op": "reword", "id": "c012", "text": "added timetable for line groups"},
  {"op": "hide", "ids": ["c014", "c019"]},
  {"op": "move", "id": "c021", "under": "$track_fixes"},
  {"op": "highlight", "ids": ["c002", "c018"]},
  {"op": "set", "id": "c030", "area": "scheduling", "fix": false},
  {"op": "sort"},
  {"op": "review", "all": true}
]
```

Supported ops: `group`, `add`, `reword`, `hide`, `show`, `highlight` (`off: true` to clear), `set`, `move` (`before`, `under`), `review` (`id`/`ids`/`all: true`), `sort`, `line`.
