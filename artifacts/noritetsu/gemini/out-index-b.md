## 1. Strings to change

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4458):4458
current: Click a line to start recording a trip!
suggested: Click a line to add a ride.
why: hype exclamation mark; "start recording" is wordy and differs from "add" on the buttons

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4462-L4463):4462
current: ${lost} ride${lost === 1 ? '' : 's'} not found in the current data.
suggested: ${lost} ride${lost === 1 ? '' : 's'} not in the current map data
why: period on a fragment; "current data" is vague

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4516):4516
current: loading its lines
suggested: loading lines
why: stiff possessive "its"

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4521):4521
current: Loading its lines…
suggested: Loading lines…
why: stiff possessive "its"

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4532):4532
current: No operator started yet.
suggested: No operators yet
why: awkward "started" metaphor for an operator; period on a fragment

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4539):4539
current: No line started yet.
suggested: No lines yet
why: awkward "started" metaphor; period on a fragment

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4743):4743
current: unfinished longest first
suggested: sort by unfinished, longest first
why: breaks the verb-led grammar of the other two sort buttons (`sort by length`, `sort by distance ridden`)

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5036):5036
current: trace a journey
suggested: Trace a trip
why: lowercase beside sentence-case buttons (`Export`, `Import`, `Poster`, `Share link`); synonym cycling ("journey" instead of "trip")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5059):5059
current: all
suggested: whole line
why: bare "all" is vague beside a distance

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5061):5061
current: , the other way round
suggested: , the other way around
why: stiff British phrasing ("round" for "around")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5087):5087
current: remove
suggested: remove leg
why: button doesn't name what it removes, beside a separate `delete` button for the whole trip

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5093):5093
current: note
suggested: Note
why: lowercase placeholder while the search box uses sentence case

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5099):5099
current: delete
suggested: delete trip
why: generic button doesn't name the object it deletes

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5152):5152
current: Delete this trip, all ${t.rides.length} legs?\n\n
suggested: Delete this ${t.rides.length}-leg trip?\n\n
why: two-part phrasing ("Delete this trip, all N legs?")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5157):5157
current: Removed a trip of ${t.rides.length} legs
suggested: Removed a ${t.rides.length}-leg trip
why: stiff "trip of N legs" construction

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5168):5168
current: Changed the ${field} of a trip
suggested: Changed trip ${field}
why: wordy "the X of a Y" phrasing

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5265):5265
current: trace a journey from here
suggested: trace a trip from here
why: synonym cycling ("journey" instead of "trip")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5538):5538
current: Trace a journey
suggested: Trace a trip
why: synonym cycling ("journey" instead of "trip")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5539-L5540):5539
current: Click the stations in the order you passed them, including every change of train.
suggested: Click the stations in order, including where you changed trains.
why: stiff railway-ese ("in the order you passed them", "change of train")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5556):5556
current: No line calls at both.
suggested: No line stops at both.
why: British "calls at" instead of "stops at" used elsewhere (`No lines stop here.`)

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5583):5583
current: Add
suggested: Add trip
why: generic button doesn't name what it adds

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5584):5584
current: remove last stop
suggested: Remove last stop
why: lowercase right beside sentence-case `Add`

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5596-L5597):5596
current: Added a journey to ${stName(last)}, ${rides.length} ride${rides.length === 1 ? '' : 's'}
suggested: Added trip to ${stName(last)} (${rides.length} ride${rides.length === 1 ? '' : 's'})
why: synonym cycling ("journey" instead of "trip"); awkward comma tail

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5700):5700
current: rode every line
suggested: mark every line ridden
why: past-tense statement instead of an action verb; mismatches confirmation (`Mark all ... as ridden?`)

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5719):5719
current: Added all ${todo.length} lines of ${o.key}
suggested: Marked ${todo.length} ${o.key} line${todo.length === 1 ? '' : 's'} ridden
why: stiff "lines of X"; plural bug when `todo.length` is 1; mismatches confirmation verb

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6355):6355
current: remove
suggested: remove leg
why: button doesn't name what it removes, beside `delete` for the trip

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6359):6359
current: delete
suggested: delete trip
why: generic button doesn't name the object it deletes

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6361):6361
current: and ${list.length - 100} older.
suggested: and ${list.length - 100} older
why: stray period on a fragment (other `and N older/more` lines end bare)

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6387):6387
current: rode all
suggested: mark whole line ridden
why: past-tense statement instead of an action verb

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6393):6393
current: operator not stated
suggested: unknown operator
why: stiff bureaucratic phrasing ("not stated")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6542):6542
current: the line continues elsewhere
suggested: continues elsewhere
why: wordy; breaks parallel grammar with `continues in ...` on the line above

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6544):6544
current: continues round
suggested: loops around
why: stiff British "continues round"; "loops around" is clearer

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6582):6582
current: to ${esc(stName(join.to))} by 
suggested: to ${esc(stName(join.to))} on 
why: stilted "by" a line; other continuation rows use `on`

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6610):6610
current: Looking past the junction…
suggested: Loading stops past the junction…
why: vague/anthropomorphic ("Looking"); say what is actually loading

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6613):6613
current: This line does not join those two.
suggested: This line doesn't connect those two stops.
why: stiff uncontracted phrasing with missing noun ("those two")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6627-L6628):6627
current: the other way round, ${run.alt.km.toFixed(1)} km
suggested: the other way around, ${run.alt.km.toFixed(1)} km
why: stiff British phrasing ("round" for "around")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6644):6644
current: by the track drawn
suggested: drawn track
why: stilted inversion ("by the track drawn")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6647):6647
current: not via ${names(viaD)}
suggested: skipping ${names(viaD)}
why: negative framing ("not via") where a positive verb is clearer

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6648):6648
current: by the other track
suggested: other track
why: stilted "by the ..." phrasing

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6650):6650
current: by the other track at ${stName(w.ch.u)}
suggested: other track at ${stName(w.ch.u)}
why: stilted "by the ..." phrasing

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6651):6651
current: by the other track between ${stName(w.ch.u)} and ${stName(w.ch.v)}
suggested: other track between ${stName(w.ch.u)} and ${stName(w.ch.v)}
why: stilted "by the ..." phrasing

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6653):6653
current: the other way round
suggested: the other way around
why: stiff British phrasing ("round" for "around")

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6658):6658
current: clear
suggested: Clear
why: lowercase right beside sentence-case `Add ride`

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L7934):7934
current: That file does not look like a noritetsu export.
suggested: Couldn't read that file. Choose a JSON file exported from noritetsu.
why: stiff uncontracted phrasing; error doesn't say what to do

### [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L8351-L8352):8351
current: Could not load regions.json, so no country knows where it is. Run tools/build_regions.py.
suggested: Couldn't load the country list. Try reloading the page.
why: forced whimsy ("no country knows where it is") and a developer command shown to visitors

---

## 2. Patterns

1. **Stilted railway-guide prose and inversions.**
   - Example: `by the track drawn` ([index.html:6644](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6644)), `No line calls at both.` ([index.html:5556](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5556)), `every change of train` ([index.html:5540](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5540)), `operator not stated` ([index.html:6393](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6393)).
   - Why it reads as machine-written: Claude defaults to a formal, slightly archaic British rail register ("calls at", "by the track drawn", "the other way round") that clashes with plain UI text elsewhere (`No lines stop here.`).
   - How to write it instead: Use ordinary verbs and prepositions (`stops at`, `changed trains`, `drawn track`, `unknown operator`).

2. **Synonym cycling for core concepts.**
   - Example: The tab is `Trips` ([index.html:4481](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4481)), yet the trace buttons and heading call it a `journey` (`trace a journey` at [index.html:5036](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5036), `Trace a journey` at [index.html:5538](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5538)), and completion uses `rode all` / `Added all` / `Mark all ... as ridden`.
   - Why it reads as machine-written: Varying words for the same action across adjacent controls makes readers wonder if "trip", "journey", and "ride" mean different things.
   - How to write it instead: Pick one term per concept (`trip` for traced/grouped trips, `ride` for a single leg, `mark ... ridden` for bulk completion) and reuse it in buttons, headings, confirmations, and undo labels.

3. **Buttons that don't name the action or object.**
   - Example: `Add` ([index.html:5583](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5583)), `remove` and `delete` inside the same trip card ([index.html:5087](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5087), [index.html:5099](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5099)), `rode all` ([index.html:6387](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6387)), `unfinished longest first` ([index.html:4743](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4743)).
   - Why it reads as machine-written: Bare verbs (`Add`, `delete`) leave ambiguity when a card has both legs and a whole trip, and mixing past-tense statements (`rode all`) or noun phrases (`unfinished longest first`) breaks button grammar.
   - How to write it instead: Start every button with an imperative verb plus its specific object (`Add trip`, `Remove leg`, `Delete trip`, `Mark whole line ridden`, `Sort by unfinished, longest first`).

4. **Mixed casing inside the same control row.**
   - Example: `trace a journey` beside `Export`, `Import`, `Poster`, `Share link` ([index.html:5036-5042](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5036-L5042)); `Add` beside `remove last stop` ([index.html:5583-5584](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5583-L5584)); `Add ride` beside `clear` ([index.html:6657-6658](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6657-L6658)).
   - Why it reads as machine-written: Patching new buttons in over multiple sessions leaves half a toolbar lowercase and half sentence case.
   - How to write it instead: Give every button in a row the same casing (sentence case when paired with sentence-case siblings).

5. **Wordy possessives and "of" chains in short status lines.**
   - Example: `Loading its lines…` ([index.html:4521](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4521)), `Removed a trip of ${t.rides.length} legs` ([index.html:5157](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5157)), `Changed the ${field} of a trip` ([index.html:5168](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5168)).
   - Why it reads as machine-written: Over-explicit grammar ("its lines", "the date of a trip") sounds translated or overly careful in tiny status strings.
   - How to write it instead: Drop unnecessary possessives and fold modifiers in front (`Loading lines…`, `Removed a 3-leg trip`, `Changed trip date`).

6. **Inconsistent punctuation on fragments and prompts.**
   - Example: `and ${list.length - 100} older.` ([index.html:6361](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L6361)) vs `and ${list.length - 200} older` ([index.html:5104](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L5104)); `No operator started yet.` ([index.html:4532](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4532)); `Click a line to start recording a trip!` ([index.html:4458](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4458)).
   - Why it reads as machine-written: Stray periods on fragments and peppy exclamation marks on instructions feel pasted together.
   - How to write it instead: End fragments bare, put periods only on full sentences, and skip exclamation marks on UI prompts.

7. **Errors without a next step, or with developer/whimsical phrasing.**
   - Example: `Could not load regions.json, so no country knows where it is. Run tools/build_regions.py.` ([index.html:8351-8352](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L8351-L8352)) and `That file does not look like a noritetsu export.` ([index.html:7934](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L7934)).
   - Why it reads as machine-written: Forced cuteness ("no country knows where it is") and uncontracted refusal without recovery instructions erode trust, and visitors cannot run build scripts.
   - How to write it instead: Say plainly what failed and give the visitor one action they can actually take (`Couldn't load the country list. Try reloading the page.`).

---

## 3. Count

I read 133 user-facing strings in [noritetsu/dist/index.html](file:///c:/Users/anita/projects/maps/noritetsu/dist/index.html#L4300-L8360) (lines 4300–8360) and suggest changing 45 of them.
