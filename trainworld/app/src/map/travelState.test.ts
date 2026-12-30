// docs/ui-demand-views.md "Travel time to here" (T-3418)
import "../game/testBrowser";
import type { DayDemand } from "../game/demand";
const { activeCity, CITIES } = await import("../game/cities");
const { touchInput } = await import("./touch");
const { demandAskTurn, demandCovered, demandEdit, demandHeld, demandUpdating, finalWorld, networkWorld, settledDemand } = await import("../game/demand");
const { continueWithoutDemand, gameReady, loadFailed, noTrips, tripsOff } = await import("../game/loading");
const { travelOpen, travelParts, travelPin, travelStatus, travelTarget, travelPinned, travelSpot, travelNote, travelPicture,
  travelMinutes, travelVersion, watchTravel, travelQuestion, travelHover, travelTag } = await import("./travelState");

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
const other = { ...point, x: 3 };
const note = () => travelNote.value.text;
check(note() === "Travel time to here", "The clock opens without a pin");
travelSpot(point, false);
check(travelTarget.value === point, "A hover chooses the destination");
travelStatus.value = "travel.calculating";
check(note() === "Calculating travel times", "The first picture is pending");
demandUpdating.value = true;
check(note() === "Calculating trips", "Wait for trips before the first picture");
const frame = { point, pinned: false, completeAt: { epoch: 1, askTurn: demandAskTurn.peek() }, minutes: () => 38, area: () => 1 };
travelPicture.value = frame;
check(note() === "Updating travel times", "A network edit marks the last picture immediately");
demandHeld.value = true;
check(note() === "Trips recalculate when you unpause", "A held edit explains the wait");
travelSpot(null, false, {});
check(note() === "Nothing modeled here" && travelPicture.peek() === frame, "A blocked hover leaves the picture");
travelSpot(null, false, { inactive: point.city });
check(note().endsWith(" is deactivated") && !!travelNote.value.tip, "A deactivated city takes precedence");
demandUpdating.value = demandHeld.value = false;
travelSpot(other, false);
travelStatus.value = null;
check(note() === "Travel time to here", "A quick hover keeps the title");
travelStatus.value = "travel.updating";
check(note() === "Updating travel times", "A slow hover explains the previous picture");
const abroad = { ...point, city: CITIES.find(c => c.id !== point.city)!.id };
travelSpot(abroad, false);
check(travelQuestion(1)?.point === abroad, "Matching area numbers across cities cannot skip a download");
travelSpot(other, false);
check(!travelQuestion(1) && travelStatus.peek() === null, "Coming back during a download clears Updating in a complete area");
check(travelQuestion(2)?.point === other, "Zooming after a skip asks for the latest hover");
travelPicture.value = { ...frame, completeAt: null };
check(travelQuestion(1)?.point === other, "A missing city gets a retry within the same area");
travelPicture.value = frame;
travelSpot(null, false);
demandUpdating.value = true;
check(!travelQuestion(2), "An edit from the side panel waits for trips");
demandUpdating.value = false;
check(travelQuestion(2)?.point === point, "A side-panel edit refreshes the displayed point without a hover");
travelSpot(null, false, {});
check(travelQuestion(2)?.point === point, "Panning over water redraws the displayed point");
travelSpot(point, true);
travelSpot(other, false);
check(travelTarget.value === point && Number.isNaN(travelMinutes.value), "The pin wins, but the old dot has no pin time");
travelPicture.value = { ...frame, pinned: true };
check(travelMinutes.value === 38, "The pinned picture answers the hover");
travelSpot(null, false);
check(Number.isNaN(travelMinutes.value) && travelTarget.value === point, "Leaving clears the bar marker only");
travelSpot(other, true);
check(travelQuestion(1)?.point === other && !travelTag(), "Moving a pin in one area cannot show the old pin's time");
touchInput.value = true;
travelSpot(point, true);
check(travelPinned.peek() === point && !travelHover.peek() && !travelTag(), "A tap pins without a hover");
travelSpot(other, true);
check(travelPinned.peek() === other && !travelHover.peek() && !travelTag(), "A second tap cannot label the new place with the old time");
travelPicture.value = { ...frame, point: other, pinned: true };
check(Number.isNaN(travelMinutes.peek()) && !travelTag(), "A completed touch pin has no bar marker or tag");
touchInput.value = false;
check(!travelQuestion(1), "A complete pinned picture skips a repeated question");
demandAskTurn.value++;
const retry = travelQuestion(1);
check(retry?.point === other, "A newly opened city asks again for the same pin without a map move");
travelPicture.value = { ...frame, point: other, pinned: true, completeAt: retry!.view };
check(!travelQuestion(1), "The refreshed picture skips further questions on the same turn");
travelSpot(null, true, {});
check(!travelPicture.value && !travelTarget.value && note() === "Nothing modeled here", "A blocked click clears the picture");
travelSpot(null, false);
check(note() === "Travel time to here", "Leaving clears the blocked note");
travelPinned.value = point;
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
  travelPinned.value = point;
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
