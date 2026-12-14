## Plan check: T-6456 landing 3 (one draw-tool interface, shared loop-route functions)

The plan reads today's master. Every line it cites in `busDraw.ts` and `ferryDraw.ts` matches master now: the finish checks at busDraw :947/:950/:976/:1411 and ferryDraw :626/:838/:1343, `openAt` at :1007-1010 and :875-877, and the collapse step in `begin` at :260-268 and :240-248. So the T-6446 and T-6453 edits are already in what it read. The plan's file length for busDraw is off (1,448 stated, about 1,435 on master), which doesn't matter.

**1. Simplicity**

simpler exists (small): a `drawTool(t)` getter that picks among the three existing fields (`t === "bus" ? this.bus : t === "ferry" ? this.ferry : t === "building" ? this.building : undefined`). It replaces the stored `drawTools` map, which is a second copy of the same three references. The stateless loop functions that take a `same` comparison are the right model. Keeping `loopBack` separate in each class is right too: bus reverses only the way out (busDraw.ts:1040-1041), ferry reverses the whole list (ferryDraw.ts:887-890).

**2. Edit time**

edit time ok. Dispatch is one lookup, and the loop helpers do the same scans as today.

**3. Derived state**

derived state: none added. Whether a route is a loop or loops back is still worked out from point equality on every call, as today. Storing that is a model change and out of scope for a code health run.

**4. Visible**

visible: as asked.

**4b. Limits**

limits: ok, as long as the classes don't keep one-line private wrappers such as `private looped() { return looped(this.pts, samePt) }`. Those would cancel most of the line savings. The plan should give the expected line change per file.

**5. Gaps**

gaps:
- **Field order bug.** The tsconfig target is ES2022 (`app/tsconfig.json:3`). With that target, a field initializer `drawTools = { bus: this.bus, … }` runs before the constructor body, and `this.bus` is only assigned at tools.ts:189. Every lookup would get `undefined`, and bus, ferry and building events would fall through to the track code. The typecheck may not catch this. Use the getter, or build the map after tools.ts:193.
- **Clear-on-leave effects (tools.ts:190-194).** Merging the three effects into one changes behaviour. Any signal that any `clear()` reads becomes a trigger for all three clears. And if one `clear()` throws, the others are skipped. Keep one effect per tool, created in a loop.
- **Fallback trap.** At toolTouch.ts:147 the code must branch on the tool itself: `d ? d.touchPoint() : tk.touchAt ?? …`. Writing `d?.touchPoint() ?? tk.touchAt` instead changes behaviour: a bus or ferry draft with no points would put the touch bar at the track tool's stale `touchAt`. The same rule applies to `touchConfirm`, `touchBack` and `touchState`: branch on `d`, not on the returned value.
- **finishesAt.** It should include the `n >= 2` check. The plan should say that busDraw.ts:950 keeps its outer `this.pts.length >= 2 &&` around the negated call.
- **Collapse step in `begin`.** Using the ferry's form for bus is safe, and the plan should record why:
  - Bus last point: the bus last point becomes the `pts[k]` object instead of `pts[last-k]`, which has the same coordinates. Bus code compares points by coordinates only (`samePts` at :86), and `moveSeam` and `moveJoin` assign new objects (:773, :787), so nothing depends on which object it is.
  - Ferry comparison: ferry used `.node ===`, and `samePort` gives the same answer because saved ports always have a numeric node (protocolState.ts:476).
- **Done checks.** `t3084-bus-edit`, `t2194-ferry-tool` and `t2217-buildings` contain no loop, right-click or touch steps. Use instead:
  - `checks/t2899-loops.mjs`: bus and ferry loops closed by right click, and a save that reloads with the loop.
  - `checks/t3149-clicks.mjs`: bus and ferry clicks, plus the touch bar's Back and Loop buttons.
  - `checks/t3109-loopclick.mjs`: a bus route looped back by right click, and the touch Loop button. Run it if the budget allows.
  - `t2217-buildings`: keep it for the building tool.
- **Not covered by any existing check:** the collapse step, which only runs when a looped-back line is reopened for redrawing. Add one `play.mjs` step that reopens a looped-back bus line and a looped-back ferry line and compares the point count before and after.
- **Production files list:** complete.

VERDICT: PASS WITH FIXES: use a `drawTool(t)` getter (or build the map in the constructor after tools.ts:193); keep one clear effect per tool; branch on the tool, not on `?? ` fallbacks, in toolTouch/toolMarks; put `n >= 2` inside `finishesAt` and keep busDraw.ts:950's outer check; write down why the bus and ferry collapse is safe; no private wrappers, with line counts per file; swap the done checks for t2899-loops + t3149-clicks (+ t3109-loopclick) + t2217-buildings, plus a reopen step for one looped-back line in each tool.
