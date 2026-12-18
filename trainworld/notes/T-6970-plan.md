# T-6970 plan: Snap beside lays the drawn route, never "no clean line"

**Call made mid-build, 12-18 11:50 (orchestrator, to t6970):** review findings: artifacts/trainworld/claude-reviews/t6970-review.md (FIX - 1, no plan change). Fix it, then run your full tests (agent_cargo.py test, and the full suite since this moves what routes are laid), changelog, gates --change fix, and report. A failing test: fix your own code; ask before changing an expected result, loosening a check or changing a rule. Then T-6971 in the same tree, per its plan.

Written 12-18 by a read-only planner (p6970) against master 47844fd47, after T-6905 landed. Paths are under
`trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run. Her words (a-2026-12-18-8):
"what is a clean line? we should not refuse." Her follow-up: a curve tighter than the spacing may be refused, but as
the normal "curve too tight" refusal; otherwise lay the route as drawn.

**Goal T4 gets truer.** T4 lists the only refusals a drawn track may meet; `BesideNoRoom` ("There is no room to draw
beside the track here.") is not on it. This plan deletes it. The one refusal left on this path is "curve too tight",
which T4 lists. No goal is made less true.

## How it works today (wasm/route.rs `route_op_plain`, wasm/beside.rs `beside_ends`)
1. `beside_ends` builds the line one gap out (`express_verts`, concentric corners). It returns None when the line
   itself crosses the followed run (on the line), or when no turn-in place is clear of the run (coming in).
2. If its route crosses the run anyway (a lead-in), it is dropped.
3. Either way the plain route (start to pointer, no PIs) is tried, and if that crosses the run: `BesideNoRoom`.

notes/T-1916.md measured why the line crosses the run: in all 30 real-save cases it was the line folding on the inside
of a curve tighter than the gap (radius minus gap goes negative, `express_verts` floors it to 1 m, the corner flips
across the track). Real imported NYC track has such curves (1-12 m radius).

## Simplest model and invariant
- **Invariant: Snap beside only chooses the shape. Every refusal a beside route meets is one the ordinary route checks
  give (the T4 list).** The shape is the beside line where there is one, else the plain route as drawn.
- **A fold is a curve too tight.** A concentric line on the inside of a curve has radius R minus the gap. Today a
  corner that comes out under the kind's smallest radius is already refused "curve too tight" by the ordinary check.
  A fold is the same thing at its limit (R minus gap at or below zero), so it gets the same refusal, the same
  `Issue::Geom { RadiusTooSmall }` that `route_op_as` already returns for a wide piece's tight corner. One rule
  covers both, with no jump where the radius passes the gap.
- **Everything else is laid.** When no turn-in place is clear, or a lead-in crosses the run, the plain route is laid
  with the ordinary checks: crossing the run on one level is a flat crossing (R10), on another it ramps (R11), an
  overlap or a platform is refused as for any track (T4).
- **Why nothing simpler works.** Deleting only the `BesideNoRoom` branch would lay a straight chord across the track
  at every fold (the Canal St case T-1916 fixed), and a curve slightly gentler than the gap would be refused "curve too
  tight" while a tighter one is laid: two answers for one shape. Detecting folds by radius would add new geometry;
  the crossing test already in `beside_ends` is the fold test (T-1916's evidence).
- **Track rules:** enforces R5 (the ghost of a refused route still starts at the click), R6 (follows the drawn line),
  R10, R11. Rows added 0, removed 0, changed 0: "refused only with an ordinary reason" is T4 itself, not a row.

## Choice made (her follow-up allows it)
One shape laid today becomes a refusal: on the inside of an imported curve tighter than the spacing, where the plain
straight route happened not to cross the track, today's game lays that straight route; after this it says the curve
is too tight. "Curve too tight" is on T4's list and is what her follow-up names. The other choice (always lay the plain
route at a fold, crossing or not) is in "Not asked for".

## Changes
1. **wasm/beside.rs `beside_ends`**: its answer becomes one of three: the line (as now), "folds" (with the corner
   index), or none.
   - On the line: the line crossing the run is "folds" (was None).
   - Coming in: candidates are judged as now (a crossing candidate is skipped; that is a shape choice). When none
     qualifies, test the line from the nearest turn-in place (`near`) alone against the run, once: crossing is
     "folds", else none. This test runs only when no candidate qualified.
   - The doc comment says the three answers.
2. **wasm/route.rs `route_op_plain`**, the beside branch:
   - The line: as now, including the lead-in `crossed` fallback to the plain route.
   - "folds": release nothing new, return `Issue::Geom { edge: u32::MAX, issue: GeomIssue::RadiusTooSmall(j) }`. Only
     the kind is read (wasm.rs issue kinds), so `j` is any corner index the fold gives.
   - None, or the lead-in fallback: the plain route from `route_op_ramped`, returned as it comes. The `beside_run(eb,
     eb)` lookup and the second `crossed` match go.
   - The comment above the fallback says: a fold is a curve too tight; anything else lays the plain route.
3. **net.rs `Issue`**: the `BesideNoRoom` variant goes.
4. **app/src/game/issues.ts `TEXT`**: the `BesideNoRoom` entry goes.
5. **i18n**: `node trainworld/checks/l10n.mjs drop issues.besideNoRoom` (en.json, context.json, every messages/ and
   sources/ file at once; never by hand).
6. **docs/track-and-service.md** "A route beside track": the sentence "A route that would still cross the run ...
   refused, `BesideNoRoom` ..." becomes: a line that would fold on the inside of a curve tighter than the spacing is
   refused as a curve too tight (`RadiusTooSmall`); when no way onto the line is clear of the run, or a lead-in crosses
   it, the plain route is laid as any route is. Keep "holding Ctrl draws it free of the track".
7. **DECISIONS.md**, one line: 2026-12-18 (T-6970): Snap beside never refuses on its own; a fold is "curve too
   tight", anything else lays the plain route (her 12-18: "what is a clean line? we should not refuse").

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `Issue::BesideNoRoom` | net.rs:896; wasm/route.rs:240; app/src/game/issues.ts:33 | gone |
| `issues.besideNoRoom` | app/src/i18n/messages/en.json:1228; context.json:1226; 16 `messages/*.json` and 16 `sources/*.json` (ar ca de es fr id it ja ko pl pt ru tr zh-Hans zh-TW) | gone (`l10n.mjs drop`) |
| `beside_ends` | wasm/route.rs:218 (only caller) | `beside_ends` |
| `crosses` in `beside_ends` | wasm/beside.rs:73, :76, :94 | `beside_ends` |
| `crossed` closure | wasm/route.rs:213-217, used :224 (stays), :237 (goes) | `route_op_plain` |
| `beside_run(eb, eb)` in the fallback | wasm/route.rs:234 | gone |
| Docs | docs/track-and-service.md:608-611 | |

## Deletes
```
net.rs: Issue::BesideNoRoom
wasm/route.rs route_op_plain: the beside_run(eb, eb) lookup, the second crossed match and Err(Issue::BesideNoRoom)
app/src/game/issues.ts: the BesideNoRoom line
i18n: issues.besideNoRoom everywhere (l10n.mjs drop)
docs/track-and-service.md: the BesideNoRoom sentence (rewritten)
```

## What the player will see
With Snap beside on, a drawn track is never refused with "There is no room to draw beside the track here." On the
inside of a curve tighter than the spacing (only imported real track has those) the ghost turns red with the normal
"The curve is too tight. Curves need a radius of at least 25 m." Where the game can't find a way onto the line, the
track is laid as drawn, crossing the followed track flat if it has to, like any track. No new text or control.
Strings: removed `issues.besideNoRoom`; reused `issues.radiusTooSmall` (already in the game). Changelog: one item,
tracks area, `--fix`: "Snap beside no longer refuses with 'There is no room to draw beside the track here'. Inside a
curve too tight for the spacing it says the curve is too tight."

## Not asked for
- Should a fold lay the plain straight route instead of refusing (no refusal at all on this path)? It would lay a
  straight track across the followed one at hairpins like Canal St. I'd keep the refusal, as her follow-up allows.
- Idea: at a fold the line could step out to the spacing that clears the curve (gap at least the radius plus the
  kind's smallest radius) for that stretch, then back in. That is a rule change for Snap beside; only if she wants it.

## Edit time
No whole-world scan, no skipped cache, no whole-save work. One extra `route_crosses` of the line against the run, and
only on a preview where no turn-in place qualified; the fallback loses one `beside_run` walk and one crossing test.

## Derived state
None.

## Production files
- `trainworld/sim/src/track/wasm/beside.rs#beside_ends`
- `trainworld/sim/src/track/wasm/route.rs#route_op_plain`
- `trainworld/sim/src/track/net.rs#Issue`
- `trainworld/app/src/game/issues.ts#TEXT`
- `trainworld/app/src/i18n/messages/*.json`, `trainworld/app/src/i18n/sources/*.json`, `trainworld/app/src/i18n/context.json` (through `l10n.mjs drop` only)
- Tests: `trainworld/sim/src/track/wasm/beside_tests.rs#beside_ends_inside_a_curve`
- Docs: `trainworld/docs/track-and-service.md`, `trainworld/DECISIONS.md`

## Tests (no new test names, so docs/track-rules.md is not touched; T-6609 is editing it)
- **`beside_ends_inside_a_curve` gains a fold block.** A regular single with one set corner of radius 26 m (above the
  25 m `MIN_RADIUS`), Track spacing 20 m, Snap beside a double on the inside (gap 20 + 0 + 10 = 30 m, more than 26):
  the preview and `add_route` are refused, `issue_kinds()` is "Geom:RadiusTooSmall", nothing is added. The same shape
  at 4 m spacing (gap 6 m, concentric 20 m, under 25) gives the same kind, so a fold and a tight corner read alike.
  On the outside at 20 m spacing the line is laid at the gap, as the test's existing rows check.
- The plain-route path that used to refuse is a deletion; T-1916 saw no real case of it apart from folds, so no shape
  is invented for it. `t6904_beside_past_a_branch_keeps_the_start_side` and `beside_start_stays_put` must still pass.
- **Stop rule:** if the fold shape gives a laid line (no fold) in two tries, stop and report the shape and the line's
  corner radii. Any other test whose expected result moves is a stop-and-ask (CLAUDE.md "A failing test").

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full` (routes and capacity untouched), no figure diff, no game run.
- Overlap: none with T-6973 (pair_walk.rs, wasm/crossovers.rs) or T-6609 (checks/, docs/track-rules.md). T-6971 also
  edits `beside_ends` (one call line): T-6970 lands first.

## Estimate and builder
Similar: T-6762 43 min (+123/-52), T-6904 about 65 min wall (+145/-38, with a WASM build and game run). This is about
+50/-35 lines plus one test block, a tool-run key drop and two doc lines, no WASM: **about 40 min, Gemini Neon**.

VERDICT: simplest
edit time ok
derived state: none
visible: no more "no room to draw beside" refusal; folds say "curve too tight"; otherwise the route is laid
