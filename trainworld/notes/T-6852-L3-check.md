VERDICT: simplest

1. Uses the existing split—[demand-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-rules.md) for behaviour rows, [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md) for calculations, [country-data.md](file:///C:/Users/anita/projects/maps/trainworld/docs/country-data.md) for data prep, [demand-views.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-views.md) for views, and one notes file `notes/demand-checks.md` for worldwide checks—and deletes `demand-mode.md` and `demand-kernel.md` with no second explanation or `demand-engine.md` ([T-6852-plan3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852-plan3.md#L3-L9)).
   rule: none (docs consolidation only; no gameplay rule changes); exceptions: none.

2. edit time ok
   Docs, wiki citations, and comments only; no runtime or sim logic changes.

3. derived state: none
   `wiki/read/*.md` is already generated from `wiki/*.md` by [wiki_build.py](file:///C:/Users/anita/projects/maps/trainworld/tools/wiki_build.py#L286-L325), which the plan rebuilds and checks with `--check` ([T-6852-plan3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852-plan3.md#L99)).

4. visible: as asked
   No in-game UI or gameplay changes; only wiki `Exact rule:` lines update to the moved headings.

5. limits: ok
   No speed/memory caps, penalties, refusals, or track rules touched. Preserves the 30-word / one-sentence / one-condition row limit ([demand-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-rules.md#L34)) and the 150-line leaf-section limit ([doc_lint.py](file:///C:/Users/anita/projects/maps/trainworld/checks/doc_lint.py#L36), [doc_lint.py](file:///C:/Users/anita/projects/maps/trainworld/checks/doc_lint.py#L78-L89)).

6. gaps: too large for one builder (split into 3a and 3b); missing `## Production files`; Rust comment edits trigger sim/track gates; open questions 2, 3, 5, 6 need a default rule; `TASKS.md` refs are orchestrator-only.
   - **Verified accurate (no gaps):**
     - **No rule lost:** The 25 checklist groups ([T-6852-plan3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852-plan3.md#L116-L142)) account for `demand-mode.md` (including T-3744's fare-per-stop details in [.tw-trees/t3744/trainworld/docs/demand-mode.md](file:///C:/Users/anita/projects/maps/.tw-trees/t3744/trainworld/docs/demand-mode.md#L71-L83)), `demand-kernel.md`, and `demand-worldwide.md:26–596`.
     - **Cuts really stand elsewhere:** Confirmed in [.tw-trees/t3744/trainworld/docs/track-and-service.md](file:///C:/Users/anita/projects/maps/.tw-trees/t3744/trainworld/docs/track-and-service.md#L2975-L3129) (fares, line multiples, stop fares), [regional.md](file:///C:/Users/anita/projects/maps/trainworld/docs/regional.md#L283-L295) (cross-zone commute/outing drives), [zones.md](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L453-L461) (long commutes) and [zones.md](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L544-L554) (cross-pack airports), [demand-views.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-views.md#L7-L48) (purpose loads & transfers), and [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L102-L130) (kinds of day).
     - **Links and code comments complete:** `git grep` over `trainworld/` (excluding `notes/`, `research/`, `ARCHIVE*`) matched every `demand-mode.md`, `demand-kernel.md`, and `demand-worldwide.md` reference listed in [T-6852-plan3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852-plan3.md#L55-L90), and confirmed 5 (not 6) leftover `sim/src/` refs to `demand.md`/`demand-timing.md` ([demand.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/demand.rs#L1) points to `notes/T-3444-design/06-demand.md`).
     - **Commands allowed:** `node trainworld/checks/gates.mjs --change docs`, `venv/Scripts/python.exe trainworld/tools/wiki_build.py [--check]`, and `venv/Scripts/python.exe trainworld/checks/doc_lint.py --base <into>` are all permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L281) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L295-L305).
   - **Fixes needed before launch:**
     1. **Split into two landings (3a and 3b):** One landing is too much for one builder—21,994 → ~10,010 words across 5 destinations, 2 deletions, 13 wiki pages + `wiki/read/`, ~10 other docs, 3 pipeline files, and 22+ Rust files (~50+ files, 2–3× Landing 2's volume in [T-6852.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852.md#L24-L45)), while verifying ~55–70 new rows against code and keeping every new section ≤150 lines. Split cleanly into **3a** (`demand-mode.md` + `demand-kernel.md` → `demand-rules.md` / `demand-runtime.md` / `demand-views.md`, `SPEC.md` trims, `track-and-service.md`, other docs, and the 13 wiki pages) and **3b** (`demand-worldwide.md:26–596` → `notes/demand-checks.md` indexed by 3a's final M-numbers + `country-data.md`, remaining doc/pipeline links).
     2. **Add `## Production files`** for each split landing (missing from [T-6852-plan3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852-plan3.md)).
     3. **Rust comment edits:** Editing 22+ `sim/src/` files ([T-6852-plan3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852-plan3.md#L85-L90)), including `sim/src/track/span.rs` and `sim/src/track/span/gaps.rs`, triggers `checksTrackRules` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8), [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L173-L195)) and a sim/WASM rebuild at landing. Either defer Rust comment edits as Landing 2 did ([T-6852-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852-plan.md#L215-L216)) or add `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check` to the done commands.
     4. **Settle open questions 2, 3, 5, 6** ([T-6852-plan3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852-plan3.md#L101-L109)): Q1 is already decided in [T-6852-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852-plan.md#L108-L109) ("Keep the queue") and Q4 is landing 4; state Landing 2's rule ("code wins, report doc/code disagreements", [T-6852-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6852-plan.md#L208-L209)) for Q2, Q3, Q5, Q6 so the builder does not stall.
     5. **Mark `TASKS.md:16` and `TASKS.md:156` orchestrator-only:** workers may not edit `TASKS.md` ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L47), [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L63)).

## Goals

No goal id in T-6852's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L27)).
goals: none further away

CHECK: PASS WITH FIXES
