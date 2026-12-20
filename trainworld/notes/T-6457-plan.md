# T-6457 plan: the line panel's stop strip ends at the last stop

**Call made mid-build, 12-20 09:06 (orchestrator, answering t6457's question 1):** Yes to both: the DOM copy with PlainStops loop cap markup beside the screenshot is fine. Changelog: use the closest existing area for the line panel (a lines area if changelog.py has one, else scheduling) with --fix. Question: "T-6457: NYC has no lineStats.loop lines and loop caps are off while editing. For the one plain last-hidden screenshot I would include a DOM copy with the PlainStops loop cap markup alongside to check shared CSS, unless you prefer another fixture. Changelog has no line panel area, I would use scheduling --fix. OK?"

**Call made mid-build, 12-20 09:07 (orchestrator, answering t6457's question 2):** Open it again yourself: node trainworld/checks/play.mjs (how-to at its top) starts a hosted game on your port the same way you did for the pre-edit repro; a game closing after idle is normal. If play.mjs refuses to open one, report the exact command and its output. Question: "T-6457 hosted game on 6189 disappeared after pre-edit repro and typecheck. play.mjs status --port 6189 says no games open. Please restore the game so I can run the required post-edit probe and screenshot. Pre-edit confirmed 67.56 viewport px overrun for three 22.5px rows."

**Call made mid-build, 12-20 09:08 (orchestrator, answering t6457's question 3):** Right, don't start one yourself. Finish your edit and typecheck, then report with Fate: left: post-edit probe and screenshot. I'll resume you at once, and the resume opens a fresh game on your port. Question: "Launch explicitly says do not run play.mjs start or serve, a process you start in a tool call ends with the call. Pre-edit I only used reload on the game you started. Please restart externally or confirm explicit override of that restriction and how to keep it running."

**Call made mid-build, 12-20 09:10 (orchestrator, to t6457):** Fresh game opened by this resume. Run the post-edit probe and the screenshot from your plan (copy the screenshot to artifacts/trainworld/review/t6457-after.png), judge it yourself (gaps above and below the strip), then report Fate: done.

**Call made mid-build, 12-20 09:12 (orchestrator, answering t6457's question 1):** Copied it to artifacts/trainworld/review/t6457-after.png myself; my note was wrong to ask you to. Nothing to verify there: report Fate: done. Question: "Post-edit checks and screenshot passed. The shared review directory is outside my writable roots and worker_copy.py explicitly rejects destinations outside tree, scratch or temp. Please copy artifacts/trainworld/scratch/t6457/plain.png to artifacts/trainworld/review/t6457-after.png from the orchestrator and confirm so I can verify it."

**Call made mid-build, 12-20 09:15 (orchestrator, to t6457):** Opus visual review: artifacts/trainworld/claude-reviews/t6457-visual.md, FIX 1: in the stop list popup in the middle of your screenshot, the blue bracket runs about 20 px past Van Siclen Av (the line's last stop) and hooks left, like the top end. Check against the code whether that bottom hook is the strip-past-the-last-stop your task removes (then fix it so the bottom stops flat at the last stop) or the popup's own bracket style for a line that continues (then say why it is right). New screenshot into your scratch folder; I copy it to review. Report Fate: done.

**Call made mid-build, 12-20 09:18 (orchestrator, answering t6457's question 1):** No new game needed. The line panel on the left of your screenshot already shows the fix in the real UI, and the hook is your probe markup. Report Fate: done, with one line saying the middle popup's hook was probe-only markup. Question: "The loop hook is confirmed intentional probe-only markup. Need fresh hosted game for the clean screenshot. On 6108 reload timed out at 60s, play.mjs do failed reading page of null, status says ready but reload --timeout 160 failed reading close of null. Can you reopen externally now or should I report left for a resume?"

Written 12-20 against master 8d6678300; revised after Neon's check (notes/T-6457-check.md, two build hazards folded in
below). Read only; nothing was run. The code shows a path that gives exactly the report (dots at 25 px steps below the
list, over Schedule, while Edit stops is on), so no save is needed.

## Cause, from the code
- With related lines on, RelatedStops draws one SVG over the list. Its pills, spine and height come from row centres it
  measures (`geo.ys`) in a layout effect, that is, only when Preact renders it.
- A stop click hides the stop's row at once by editing the DOM, outside any render: `guessRow` -> `applyRowGuesses`
  adds `guess-out` (`display: none`) in stopRowGuess.ts. LineInspector re-applies it in its own layout effect on each
  world version, which runs after RelatedStops has measured.
- So the rows below a hidden row move up 25 px and the SVG does not follow. Each stop clicked off and not yet answered
  by the worker leaves one more pill below the list; clicking off a few stops on a big save (edits take a second or more)
  puts several dots and the spine end over Schedule, which sits right under the stops while Edit stops is on.
- When a render does happen with rows still hidden, the measure keeps a hidden row's old centre (`geo.ys[i]`). If it is
  the last row, the spine and the SVG's height still reach its old place.
- The NYC repro (notes/T-6457.md) toggled views but never clicked a stop off, so it could not see this.
- Plain and exact views draw the bar per row in CSS, so they can't run past the list. But their end rules use
  `:first-child`/`:last-child`, so with an end stop hidden the bar runs half a row past the new end dot. Same fault,
  smaller: the drawing's ends follow DOM position, not the rows shown.

## Simplest model and invariant
- **Invariant: every stops view draws from the rows it displays right now. A row that isn't displayed gets no dot, and
  the strip runs from the first displayed stop to the last.**
- Related view: the measured list is the one owner of the drawing's geometry, and it is measured whenever the list's
  size changes, not only on render. A ResizeObserver on the list catches every DOM-only change (a guessed removal, a
  guessed added row, a guess put back after a refusal, a late font) with no knowledge of guesses.
- A hidden row (offsetHeight 0) takes the centre of the nearest displayed row above it (below it for leading hidden rows)
  and is marked hidden. relatedLayout then puts the spine end, and any side column ending there, on a displayed row.
  RelatedStops skips the pill and crossing bars of a hidden row.
- Plain and exact views: the end-cap rules apply to the first and last rows that are not `guess-out`.
- **Why nothing simpler:** clamping pills to the list or clipping the SVG (the 12-14 diagnosis) hides the overrun but
  leaves pills beside the wrong names while a removal is pending. Turning the guesses into panel state that RelatedStops
  renders from would be "store once", but it rewrites T-3232's click path in all three views (placeholder rows by gap,
  flip, turned lines), and the drawing would still miss other DOM-only size changes. Measuring the displayed list is
  smaller and covers both.
- Track rules: none touched. Rows added 0, removed 0.

## Changes
- **app/src/ui/inspector/RelatedStops.tsx `RelatedStops`**
  - Move the measure in the layout effect into one function, called by that layout effect and by a ResizeObserver on
    the `ul` (set up and disconnected like `useTightTimes`'s).
  - Stale closure (check finding 1): the observer is created once, but the measure compares against `geo` and `pad`.
    It must not read them from the closure it was made in: compare inside a functional `setGeo((prev) => ...)`
    updater (return `prev` when the same), and read `pad` from a ref updated each render.
  - `geo` holds, per drawn row, its centre and whether it is displayed. A hidden row's centre is the nearest displayed
    row's, as above; if no row is displayed, nothing is drawn.
  - `rowY` reads the collapsed centres. `listH` is the last displayed row's centre + 13.
  - The pill map and the crossing-bar map skip hidden rows.
  - Keep the `i * 25 + 12.5` fallback in `rowY` for the first render only (the layout effect replaces it before paint).
- **app/src/ui/style-inspector.css**: the `.stops li:first-child::before` and `.stops li:last-child::before` rules
  (bar starts and ends at the dot) also match the first and last rows that are not `.guess-out` (`:has`/`:not`, as the
  builder finds cleanest). Shared by plain and exact views, and by the bus panel's list (BusInspector.tsx:581).
  - Specificity (check finding 2): `:not(...)`/`:has(...)` raise the selector to (0,3,2), above
    `.stops li.loop-end.top::before` and `.bottom::before` (0,3,1), which would clip loop-end caps. Wrap the new
    conditions in `:where(...)` so specificity stays where `:first-child`/`:last-child` had it, or exclude
    `.loop-end`. The screenshot includes a loop line's plain list to show the caps unchanged.
- No change to relatedLayout.ts, stopRowGuess.ts or LineInspector.tsx.

## Deletes
- RelatedStops: the hidden-row fallback to the previous measure's centre (`geo.ys[i]`) and its two-line comment about
  optimistic removals. The new comment says hidden rows collapse onto the displayed row above.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `geo` (ys, width, pad) | RelatedStops.tsx:91, :97, :101, :105-115, :147-148, :153 | RelatedStops |
| `rowY` option | relatedLayout.ts:45, :126, :229-233 (yAt; collapsed equal centres give step 0, no division by it); CrowdingPanel.tsx:457, :465 pass their own, unchanged | relatedLayout's caller |
| `lay.spine` | RelatedStops.tsx:168; relatedLayout.ts:213-217, :286, :298, :308 | relatedLayout |
| `guess-out` | stopRowGuess.ts:18, :20, :28; style-inspector.css:319 | stopRowGuess.ts |
| `li[data-r]` (drawn rows) | RelatedStops.tsx:110 (read), :136 (side rows); LineInspector.tsx:733 (stop rows) | RelatedStops |
| `:first-child`/`:last-child` bar rules | style-inspector.css:302-303; lists: PlainStops (LineInspector.tsx:392), ExactStops.tsx:121 | style-inspector.css |
| `useTightTimes` (same ul, own observer) | RelatedStops.tsx:89; LineInspector.tsx:390 | RelatedStops.tsx |

## What the player will see
While editing a line's stops with related lines shown, a stop clicked off disappears from the list and its dot goes with
it at once; the strip and dots stay beside their names and end at the last stop shown, never over Schedule. In the plain
and exact lists the strip ends at the new end stop's dot when an end stop is clicked off. Nothing else changes. No new
player text. Changelog: one item, area the line panel, `--fix`, "The line panel's stop strip no longer runs past the
last stop while stops are being taken out."

## Not asked for
None.

## Edit time and derived state
- Edit time: no whole-world scan, no cache skipped, no per-edit save work. The measure reads one offset per drawn row
  (tens to about 100), now also on a list resize, which only happens on a guess or a layout change.
- Derived state: `geo` is the only derived copy, of the displayed list; the measure now runs on every size change, so
  it can't go stale.

## Production files
- trainworld/app/src/ui/inspector/RelatedStops.tsx#RelatedStops
- trainworld/app/src/ui/style-inspector.css
- trainworld/changelog/next.json (through `tools/changelog.py add`)

## Done command and check
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- Budget row: App logic (typecheck + 1 game run). No unit test (DOM geometry; not worth one).
- Game run, one probe in the scratch folder, on `trainworld/T-007-real-nyc.save`, line 3 (34 stops), related lines on,
  Edit stops on (the setup notes/T-6457.md used). Hide the last three stop rows the way a stop click does: click them off
  in quick succession, or, if the worker answers before the read, add `guess-out` to those rows in the page (the same
  DOM change `applyRowGuesses` makes). Read: spine end y against the last displayed row's centre, the lowest pill's
  bottom against the list's bottom, pill count against displayed `li[data-r]` rows.
- Stop rule: run the probe once before editing. It must show the spine end about 75 px below the last displayed row;
  if it doesn't, stop and report (the cause is elsewhere). After the change, the spine end is within 1 px of that
  row's centre and no pill is below the list. Repeat once with a middle stop hidden: the pills below it sit beside
  their names. One screenshot of the plain view with the last stop hidden.

## Estimate and builder
About 30 min, Astra (app UI). Similar: T-6059, two panel CSS/markup fixes, about 100 lines, 13 min of work
(landings.jsonl, agent-tokens.jsonl); this is about 30-40 lines plus the probe. Over 20 min, so not a trivial launch.
On landing, close T-6457.

VERDICT: simplest
