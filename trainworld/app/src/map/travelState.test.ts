// docs/ui-demand-views.md "Travel time to here" (T-3418)
import "../game/testBrowser";
import type { DayDemand } from "../game/demand";
const { activeCity } = await import("../game/cities");
const { demandCovered, demandEdit, demandHeld, demandUpdating, finalWorld, networkWorld, settledDemand } = await import("../game/demand");
const { continueWithoutDemand, gameReady, loadFailed, noTrips, tripsOff } = await import("../game/loading");
const { travelOpen, travelParts, travelPin, travelStatus, travelTarget, travelVersion, watchTravel } = await import("./travelState");

function check(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

demandUpdating.value = demandHeld.value = false;
networkWorld.value = finalWorld.value = -1;
check(travelVersion.value === undefined, "No questions before the first network");
networkWorld.value = finalWorld.value = 1;
check(travelVersion.value === -1, "A settled game without lines can ask bare packs for walks");
settledDemand.value = { view: { version: 7 } } as DayDemand;
check(travelVersion.value === 7, "Use the settled network");
demandEdit.value = 12;
check(travelVersion.value === undefined, "An accepted edit invalidates times before the snapshot arrives");
demandCovered(11);
check(travelVersion.value === undefined, "An earlier edit finishing cannot clear a later one");
demandCovered(12);
check(travelVersion.value === 7, "An edit that needs no snapshot releases the old answer");
demandHeld.value = true;
check(travelVersion.value === undefined, "A paused edit invalidates times even before the world counters change");
demandHeld.value = false;
settledDemand.value = null;
check(travelVersion.value === -1, "Walking remains available after removing all lines");

const point = { city: activeCity.peek(), x: 1, y: 2 };
travelTarget.value = point;
for (const shown of [false, true]) {
  const waiting = shown ? "travel.updating" : "travel.calculating";
  travelStatus.value = null;
  check(!travelPin(null, shown) && travelTarget.value === point && travelStatus.peek() === waiting,
    "A busy worker keeps the pin for the next demand turn");
  const part = Float64Array.of(1, 2, 0, 3);
  travelStatus.value = null;
  check(travelParts([part, null], shown, () => undefined, 9, 10)?.[0] === part && travelStatus.peek() === "travel.updating",
    "A busy city leaves the other city's answer visible and marked as updating");
  check(travelParts([part, null], shown, i => i === 1 ? { res: 9, cells: part } : undefined, 9, 10)?.[1] === part,
    "The waiting city's old cells remain on screen");
  check(travelParts([part, new Float64Array()], shown, () => undefined, 9, 10)?.length === 2, "An empty city is a complete answer");
}
travelPin("noCell", true);
check(travelTarget.value === null, "An explicit miss clears the destination");
const fresh = Float64Array.of(1, 2, 3, 4), kept = new Float64Array(400);
const previous = () => ({ res: 9, cells: kept });
const mixed = travelParts([fresh, null], true, previous, 8, 1);
check(mixed?.[0] === fresh && mixed[1] === undefined && travelStatus.peek() === "travel.updating",
  "A busy city's retained cells must disappear at another resolution");
check(travelParts([fresh, null], true, previous, 9, 1)?.[1] === kept,
  "Retained cells do not coarsen the current answers");
check(travelParts([kept, null], true, previous, 9, 1) === "coarser", "Fresh cells still count against the limit");
check(travelParts([null], true, previous, 8, 1) === null && travelStatus.peek() === "travel.updating",
  "An unanswered redraw at another resolution cannot replace the last picture with a transparent one");

gameReady.value = true;
const stopWatching = watchTravel();
for (const fail of [false, true]) {
  travelOpen.value = true;
  travelTarget.value = point;
  check(!noTrips.value && travelOpen.value, "A functioning pool allows the map to open");
  if (fail) loadFailed("failed", true);
  else tripsOff.value = true;
  check(noTrips.value && !travelOpen.value && travelTarget.value === null,
    "Disabled or failed trips hide the button, close the map and release the pin");
  tripsOff.value = false;
}
continueWithoutDemand();
check(noTrips.value && !travelOpen.value, "Continuing without demand keeps travel times unavailable");
stopWatching();
