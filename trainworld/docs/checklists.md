# Trainworld Checklists ("When X Changes, Update Y")

One index of every recurring obligation triggered by another change, and **how** it is actually enforced (Anita 2026-12-05).
Rule: **prefer script-enforced gates over prose-only rules**; retire any prose obligation that overlaps a mechanical check.

## 1. Script-enforced on landing (`checks/agent-tree.mjs finish`)
| Trigger ("when X changes") | What must happen ("do Y") | Enforced by |
|---|---|---|
| Any UI string added or changed (`app/src/i18n/messages/en.json`) | Update `i18n/context.json` (and translations for publish); list old → new English strings for Anita | `checks/i18n.mjs` |
| Any non-test source file edited | No file > 2,000 lines may grow; net branch delta is held against `--change` (required on `finish`: `fix`/`feature`/`delete`/`refactor`/`docs`/`tooling`): a broken rule warns, and past +10 net decisions refuses unless `--branches-why` gives a logged reason (`tooling` touching `sim/` or `app/` source refuses at any size; a feature without `--max-branches` breaks its rule at any size); the landing's gross counts go to `notes/landings.jsonl` | `checks/line-limit.mjs`, `checks/branch-delta.mjs` |
| Deletion-defined task (`--change delete`) | Zero whole-word hits on deleted symbols, listed files gone, net non-test lines meet target, no rename dodge | `checks/deletes.mjs` |
| Any `sim/` constant or formula referenced by wiki | Rebuild `wiki/html` and verify figures match | `wiki_build` in `finish` |
| Any `sim/` code changed | Full Rust suite passed on exact `sim/` tree (`tw-sim-tested`) + `cargo check` + main-tree WASM rebuilt | `agent_cargo.py tested/check`, `finish` |
| Any `app/src/(map\|ui)` or `main.ts` changed | TypeScript 0 errors + headless WebGL `boot-smoke` (waits for cores; run once more after a machine error) | `tsc --noEmit`, `checks/boot-smoke.mjs` |
| Any track/routing/platform behavior changed *(report-only now; enforces after `T-5484`)* | Update `docs/track-rules.md` (<= 30 words, single-clause row, live `Code`/`Check` links); `>= cap` files one non-blocking 10%-hysteresis review task | `checks/track-rules.mjs` (`T-5492`, `--enforce` post-`T-5484`) |

## 2. Orchestrator-run on landings / `8800` waves
| Trigger | What must happen | How |
|---|---|---|
| Any landing on `master` | Archive or `--left` task in `TASKS.md`/`ARCHIVE.md`, record complexity row in `notes/line-counts.jsonl` | `agent-tree.mjs finish`, `board/linecounts.py record` |
| Any lasting design choice or Anita call | Record <= 50-word entry in `DECISIONS.md` (and alert Anita before any divergence from standard rail sims) | Orchestrator bookkeeping |
| Player-visible bugfix or feature | Add plain factual entry to `changelog/next.json` | `tools/changelog.py add` |
| `8800` build refreshed (`snap8800.py`) | Trigger non-blocking `load-invariants.mjs due` and `walk.mjs due` alongside `8800` (never blocking `8800`) | `tools/ops/snap8800.py` |
| Any new save block or header field | Bump `LEVEL` in `sim/src/track/save.rs` AND `SAVE_LEVEL` in `app/src/workers/saveFile.ts`; note `shonei-server` `twSaveLevel` before deploy | `the_app_knows_this_level` Rust test + release checklist |

## 3. Release / periodic only (NOT per commit)
| Trigger | What must happen | When |
|---|---|---|
| Publish (`v0.x.y`) | Translate all missing/stale keys (`i18n.mjs --stale`), review every new/changed English string with Anita, update `updates.ts` + `changelog/v*.json`, run `smoke.mjs` + 3-save `perf_bench`, sync wiki prose & `SPEC.md` if major, wait for Anita's publish word | Release prep |
| Every ~2 weeks or per publish | Read-only drift audit comparing `docs/track-rules.md` against `sim/src/track/` for undocumented behavior | Periodic audit |
| Data / country rebuild | Update `docs/data-register.md` for changed countries; verify pack integrity (`snap8800`/preflight) | Pipeline runs |

## 4. Retired prose-only rules (do NOT require per commit)
- Routine per-commit updates to `SPEC.md` and `docs/track-and-service.md` on track edits — superseded by mechanically checked `docs/track-rules.md` (after `T-5484`; `track-and-service.md` stays reference formulas only).
- Routine per-commit updates to `wiki/read/*.md` prose and `checks/INDEX.md` (moved to release/periodic sweeps; wiki *figures* remain script-enforced).
