## Strings to change

### noritetsu/dist/index.html:451
current: Travel tracker
suggested: My rides
why: synonym cycling ("travel" vs "rides" everywhere else) and mixed grammar with the next button

### noritetsu/dist/index.html:452
current: View all lines
suggested: All lines
why: parallel noun-phrase grammar with "My rides" in the mode toggle

### noritetsu/dist/index.html:463
current: Track which trains you've ridden on!
suggested: Track the trains you've ridden.
why: hype exclamation mark on an intro line and redundant "on"

### noritetsu/dist/index.html:464-466
current: To record a ride, click a line, then in the line diagram pick your start and end points,
    then click "Add ride". You can also record a ride by selecting a station and selecting
    "trace a journey".
suggested: Click a line, pick your start and end stations in the diagram, and click "Add ride". Or click a station and pick "trace a journey".
why: wordy helper framing ("To record a ride", "You can also record a ride by"), repeated "selecting", verb cycling

### noritetsu/dist/index.html:467-469
current: If you don't have an account, rides are saved only in this browser. If you do, they are
    also saved online and can be opened from your other devices, and you can share your map
    with friends. Shared maps leave out ride dates and notes.
suggested: Without an account, your rides stay in this browser. Sign in to sync them across devices and share your map. Shared maps leave out dates and notes.
why: passive voice ("are saved", "can be opened") and chained "and... and..." clause

### noritetsu/dist/index.html:470
current: Line data comes from each country's rail register and OpenStreetMap.
suggested: (remove)
why: repeats the next sentence ("Rail data © OpenStreetMap contributors and national rail registers.")

### noritetsu/dist/index.html:489
current: close
suggested: Close
why: lowercase label inconsistent with sentence-case controls ("Close" at line 462, "Reload", "Rides")

### noritetsu/dist/index.html:490
current: expand
suggested: Expand
why: lowercase label inconsistent with sentence-case controls

### noritetsu/dist/index.html:491
current: Search a line or a station
suggested: Search lines and stations
why: awkward phrasing ("Search a line" instead of "Search lines")

### noritetsu/dist/index.html:498
current: undo
suggested: Undo
why: lowercase label inconsistent with sentence-case controls ("Reload" right above it)

### noritetsu/dist/index.html:1652
current: 'the search index'
suggested: 'search'
why: implementation jargon in a loading message

### noritetsu/dist/index.html:1653
current: `the lines of ${busy.length} countries`
suggested: `lines for ${busy.length} countries`
why: stiff, formal phrasing ("the lines of")

### noritetsu/dist/index.html:1654
current: `the lines of ${busy.join(', ')}`
suggested: `lines for ${busy.join(', ')}`
why: stiff, formal phrasing ("the lines of")

### noritetsu/dist/index.html:2454
current: Could not save. Browser storage may be full or blocked.
suggested: Could not save. Clear some browser storage or allow storage for this site.
why: error guesses a cause without telling the visitor what to do

### noritetsu/dist/index.html:3900
current: 'shrink' : 'expand'
suggested: 'Shrink' : 'Expand'
why: lowercase labels inconsistent with sentence-case controls

## Patterns

1. **Mixed grammar and vocabulary across sibling controls**
   - Example: `Travel tracker` beside `View all lines` ([index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L451-L452)), while the rest of the page calls them `rides`.
   - Why it reads as machine-written: Labeling buttons one at a time produces synonym cycling ("travel" vs "rides") and mismatched forms (a noun phrase next to a verb phrase).
   - How to write it: Pick one term per concept across the whole page and use one grammar for every button in a group (e.g., `My rides` / `All lines`).

2. **Wordy instructional framing and passive voice**
   - Example: `To record a ride, click a line, then in the line diagram pick your start and end points, then click "Add ride". You can also record a ride by selecting a station and selecting "trace a journey".` ([index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L464-L466)).
   - Why it reads as machine-written: Preambles like "To record a ride..." and "You can also..." plus passive verbs ("are saved", "can be opened") pad short instructions into help-doc prose.
   - How to write it: Start with the action verb, keep the visitor as the subject, and cut "You can also..." lead-ins.

3. **Saying the same fact twice in adjacent lines**
   - Example: `Line data comes from each country's rail register and OpenStreetMap.` ([index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L470)) right before `Rail data © OpenStreetMap contributors and national rail registers.` ([index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L471-L472)).
   - Why it reads as machine-written: Models often write a plain prose summary and then a formal credit line that restates it.
   - How to write it: State each fact once; when an attribution line already names the sources, drop the extra sentence.

4. **Inconsistent casing on small utility buttons**
   - Example: `close`, `expand`/`shrink`, and `undo` ([index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L489-L498), [index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L3900)) beside `Close`, `Reload`, `Rides`, `Light`, and `Dark`.
   - Why it reads as machine-written: Separate edits drift between casual lowercase and sentence case, leaving mismatched controls in the same panel.
   - How to write it: Use sentence case for every button and label unless the whole project is lowercase.

5. **Implementation jargon and stiff prepositions in status messages**
   - Example: `Loading the search index and the lines of Germany…` ([index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L1652-L1655)).
   - Why it reads as machine-written: Exposes internal structures ("the search index") and uses stiff phrasing ("the lines of Germany").
   - How to write it: Name what the visitor is waiting for in plain words (`Loading search…`, `Loading lines for Germany…`).

6. **Errors that speculate instead of giving a next step**
   - Example: `Could not save. Browser storage may be full or blocked.` ([index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L2454)).
   - Why it reads as machine-written: Hedged diagnosis ("may be") stops at the symptom and leaves the visitor stuck.
   - How to write it: Say what failed in one short clause, then say what to try.

Read 75 user-facing strings in this part; suggest changing 15.
