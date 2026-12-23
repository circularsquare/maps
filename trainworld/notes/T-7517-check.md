VERDICT: simplest

1. Replacing proportional re-sharing with first-come, first-served uses already-saved `line_tph` / `line_tph_rest` (read from `RunSnap`) as the base, runs `Capacity::fill` ([fill.rs:9-82](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/fill.rs#L9-L82)) twice, snaps stored schedules to what runs, converts old saves on load, and deletes the old re-sharing, `TrackFull` refusal, `cap_counts`, and second-line UI code with no parallel old model kept.
   rule: A line keeps the trains it runs, while a new line or one asked to run more gets only the room that is left and its box shows what it got; exceptions:
   - Room shrinks (track/platform deleted) cuts lines there by the same percentage and updates their boxes: **keep** (otherwise track overflows or one line arbitrarily loses everything).
   - Several lines start in one edit share leftover room by the same percentage: **keep** (deterministic tie-break when no line was first).
   - Exact daily timetables take room first and are never cut: **keep** (preserves exact timed schedules).
   - Last train of a row may wait at the ends because trains are whole: **keep** (discrete fleet).
   - Blueprints keep their set headway until constructed, then snap: **keep** (otherwise planned lines would wipe to "none").
   - Weekend percent that doesn't fit converts that line's weekend rows to manual: **keep** (avoids showing a percent that isn't running).
   - Tiny slivers past 240 min store as none / 0: **keep** (box max is 240 min).

2. edit time ok
   `Capacity::fill` ([fill.rs:9-19](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/fill.rs#L9-L19)) stays scoped via `read_lines(&lines, ...)`; the snap runs only on edited, constructed, or cut lines; deleting `reshare_full` ([settle.rs:1305-1467](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L1305-L1467)) and `shared_caps_of` / `cap_fell_below` ([history.rs:126-130](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L126-L130)) removes multi-pass resharing and per-edit shared-cap queries.

3. derived state: none
   No new cache or synced table is added; the pre-edit base comes from the existing `RunSnap` ([world.rs:237-259](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L237-L259)), `LineRates` ([world.rs:173-187](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L173-L187)) extends undo snapshots with primary schedule fields, and `settle_reshare*`, `cap_lines`, `PaceIn.full`, and `scheduleEditPending` are removed.

4. visible: as asked
   Matches Anita's words in [TASKS.md:757-760](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L757-L760) (box shows what runs and snaps, hover names only the limit, first come first served); the rule's consequences (second line at a full terminal gets none, lines don't auto-speed-up when track frees) are already filed as `Ask Anita: ack:` in [T-7517-plan.md:193](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7517-plan.md#L193).

5. limits: ok
   No stop rule ([T-7517-plan.md:177-184](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7517-plan.md#L177-L184)) uses a fixed speed or memory figure (`edit-work.mjs` compares against master in the same run). Removing `Issue::TrackFull` (a schedule refusal, not track placement) and `train_cap`'s +1 held train explains what they held up and lists every affected test. No `docs/track-rules.md` rows are added or rewritten.

6. gaps: three small gaps to fix before launch:
   - **`LineTables::line_moved` ([net/service.rs:77-97](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L77-L97)):** `line_auto`, `line_weekend`, and `line_x` are currently checked in `setup`, not `rates` (line 77 explicitly states anything the settle writes belongs in `rates` and `world::LineRates`). Add `net/service.rs` to Landing 1's file list and move the snapped fields to `rates` so `RunSnap::same_rates` catches snap-only changes on undo/redo.
   - **Minor unlisted readers of deleted state:** deleting `cap_lines` / `der.own_lines` also touches [world/reroute.rs:683](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L683); deleting `TrackFull` also leaves dead `need === null` / `fullTip` branches at [world.ts:196](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L196) and [schedule.tsx:170](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L170).
   - **Master result for `held-saves.mjs`:** [T-7517-plan.md:145](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7517-plan.md#L145) tells the worker to run `held-saves.mjs` "with master's result first" rather than recording master's result in the plan. (Also note T-7499, which Landing 1 depends on, is still `taking` in [TASKS.md:753](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L753).)
   - Verified ok: all other readers of deleted symbols (`reshare_full`, `PACE_FULL_RHO`, `TrackFull`, `train_cap`, `count_caps`, `headwayPrinted`, `scheduleEditPending`, `schedule.runsEvery`, `schedule.limitWait`) match the plan; `wasm/t1071_tests.rs` is in `UNKEYED` ([track-rules.mjs:154](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)); all commands match [worker_allowlist.py:271-306](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L306) and their budget rows; changelog area `scheduling` ([changelog.py:58](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)) and IDs `c970`/`c1011` ([next.json:54](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L54), [next.json:555](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L555)) exist; snap runs inside settle before `commit_edit` prices `extra(self)` ([history.rs:127-140](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L127-L140)), and panel clamping runs before `rowHeadwayTrains` / `trainBuyCheck` ([world.ts:560-586](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L560-L586)).

## Goals

- T-7517 carries no goal tag in [TASKS.md:757](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L757).
- goals: none further away (no track/station refusal is added, `Issue::TrackFull` is removed, edit work decreases, and 0.4 saves keep proportional shrinkage on converted track so Saves 1 in [GOALS.md:42](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L42) holds).

CHECK: PASS WITH FIXES
