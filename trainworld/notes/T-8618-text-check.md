### Part 1 — Track Help window

Sources: [track-window.png](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8618/track-window.png), [T-8618-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8618-plan.md#L14-L59).

**Lines to change:** none. Every panel uses plain words, the game's own terms, and periods on full sentences.

**Sentence count:**
- **Panel 1 (Directions)** is the only panel with sentences that overlap the drawing: "Double track has one track for each direction. Single track is shared by both directions." is largely shown by the `< >` arrows above (and doesn't mention quad track). It is still short and helpful if a player misses the small chevrons, so it does not need cutting.
- **Panels 2–6** each earn their sentences (Panel 2 has four, the most, because it defines "crossover", explains `Auto-build crossovers`, and reuses `endWhy.noTerminal`).

**Fine (keep):**
- Subtitle ("Each line takes the quickest round trip over your track.")
- Panel 1 (Directions)
- Panel 2 (Turning back)
- Panel 3 (Quickest round trip)
- Panel 4 (Platforms)
- Panel 5 (Waypoints and exact stops — desktop and touch forms)
- Panel 6 (Trains per hour each way)

---

### Part 2 — Other new texts

Sources: [newtext1231b.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/newtext1231b.txt), [context.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json), [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json).

**Lines to change:**

| Key | As it is | Proposed | Rule |
|---|---|---|---|
| `blueprint.someTracksTip` | Some tracks can be regular or high speed | Some tracks can be regular or high speed. | full sentence gets a period |
| `blueprint.wholeTypeTip` | Select all tracks to change to this type | Select all tracks to change to this type. | full sentence gets a period |
| `cities.deactivatedHereTip` | Activate it in the Cities tab to see its trips | Activate it in the Cities tab to see its trips. | full sentence gets a period |
| `lineInspector.limitSavingTip` | Lower speed reduces running cost | Lower speed reduces running cost. | full sentence gets a period |
| `marketTrip.mixedRepTip` | Holidays and long trips between the two ends in the {period} | Holiday and long trips between the two ends in the {period} | matches "Holiday trips" and "Long trips" |
| `marketTrip.trainOthersTip` | Trips by transit in the {period}, of every kind, between the two ends | Transit trips of every kind between the two ends in the {period} | plain order; matches "transit trips" and sibling `marketTrip.*RepTip` |

**Fine (keep):**
- `achievements.moreBoth`
- `achievements.moreGoals`
- `advancedFares.perStopTip`
- `community.daily`
- `effectiveTime.changing`
- `effectiveTime.curveHead`
- `effectiveTime.wayFare`
- `friends.asked`
- `friends.intro`
- `friends.keep`
- `guide.bubbleTouch`
- `guide.destinationsTouch`
- `guide.stopsTouch`
- `guide.tripTouch`
- `lineInspector.typeNormalTrack`
- `marketTrip.holidayRepTip`
- `marketTrip.repTip`
- `modesSheet.breakEvenTip`
- `modesSheet.crush`
- `modesSheet.speedTip`
- `modesSheet.stationTip`
- `modesSheet.vehicleTip`
- `remove.busStopEffect`
- `schedulePanel.endStop`
- `schedulePanel.endStopRange`
- `schedulePanel.endStopWhy`
- `schedulePanel.stopMaximum`
- `schedulePanel.stopSteps`
- `statusTag.placeFailTip`
- `stopMarkers.reverseEnd`
- `travel.pinHint`
- `troubleList.below`
- Isochrone map hover (`"{time} to the pin by car or plane"`)

---

### Part 3 — What riders say at stations (just got off a train)

**Nobody would say there (remove/replace):**
- `are we there yet?` — said during the ride before arriving, not after getting off
- `i got a seat!` — said when boarding and taking a seat, not after leaving the train
- `next one maybe` — said when waiting to board and skipping a full train
- `wait for me!` — said running to catch a departing train, not after getting off

**Fine (keep):**
`hi!` / `i'm gonna be late` / `which exit?` / `did i lock the door?` / `so hungry` / `on my way!` / `is this my stop?` / `where's my ticket?` / `wrong exit, oops` / `my phone's at 2%` / `we're here!` / `that was quick` / `made it!` / `right on time` / `love this line` / `finally` / `that took forever` / `so sleepy` / `i fell asleep` / `my legs...` / `so packed` / `excuse me!` / `sorry, sorry` / `ow, my foot` / `need coffee` / `five more minutes...` / `what's for dinner?` / `long day` / `almost home`

VERDICT: CHANGE
