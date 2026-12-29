import { changePurchase } from "../game/shop";
import { checkPlaceLayout } from "../map/linePlace";
// The clock worker (SPEC 6.5, 7; T-025): owns the network (the track model's `TrackApi`, T-040),
// applies edits, runs profiles and the capacity pass, and sends the main thread what it draws:
// track polylines, keyframes (shared phase tables) and each game hour's trips (the hourly
// re-base, SPEC 7). After a service change it also builds the network snapshot demand runs on,
// debounced 0.5 s (SPEC 6.5). notes/T-025.md.
//
// Every edit answers with an "edited" message and, if it applied, a new "state".

import init, { set_heap_step, TrackApi } from "../wasm/track/sim"; // the track model only (T-051)
import trackWasmUrl from "../wasm/track/sim_bg.wasm?url";
import { initWasm } from "./wasmInit";
import { anchor, askedAnchor, setAnchor } from "../map/geo";
import { isCity, zonesTouching } from "../game/cities";
import { setDataBase } from "../game/dataBase";
import { dataFilesFrom } from "../game/dataFiles";
import { blocksTouching } from "../game/terrainBlocks";
import { foldRows, M_PER_DEG, MERC_FRAME_KIND, mercK } from "../game/frame";
import { PERIODS } from "../game/periods";
import { editViolations, invariants } from "../game/invariants";
import { strengths } from "../game/moneyTiming";
import { PLATFORM_POINTS, PLATFORM_WAY_STRIDE, platformWayLine } from "../map/stationGeometry";
import { setDrawParams } from "../map/trackStrokes";
import { checkStrides, railsByPiece } from "./railPolylines";
import { sameNumbers } from "../same";
import { readOutlinesForPlaces } from "../map/coarseOutlines";
import { isBorderPair, isBorderValue, isMercTrack, isNewerError, SAVE_LEVEL, readStored, failReads, StorageReadError, START_CLOCK, writeStored, listSlots, leaseSlot, ORIGINAL_SLOT, SAVE_DAMAGED, NO_CITIES, isDamagedError, unreadableKey, setNetworkCheck, markDamaged, rescueGood, BACKUP_STEPS, newGameName, slotName, backupSlot, readPending, sweepDeleted, readClip, writeClip, deleteClips, refuseSaveBuffers } from "./saveFile";
import type { EditOp, PreviewBox, RouteAsk, StationAt, ToClock } from "./protocol";
import { stampAll } from "./cloud";
import { isMemoryFailure, loadFailKey } from "../game/loadText";
import { autosave, bindSlots, CLOUD_RETRY_MS, initSlotChannel, notePasted, stay, cloudFlush, cloudKick, cloudUp, heldFrom, heldNew, hold, intoNewSlot, intoView, leave, letGoSlot, manageSlot, markEdited, noteUnsaved, pendingGame, pendingName, publishSlots, saves } from "./slots";
import { setChannel } from "../game/trackBuild";
import { setPublished } from "../game/localExtras";
import { rowsFirst } from "./clockWordLines";
import { TRAITS } from "./editTraits";
import { applyColours } from "./protocolState";
import { keepDemandCosts, keepDemandFine } from "../game/inactiveCities";
import { bookCharge, buildSnapshot, demandState, editSteps, nameOnly, scheduleSnapshot, sendTrips, stationsMoved, stepBoarding, turnHour } from "./clockDemand";
import { apply, copyLineShape, cornersArr, designOf, FOLD_SPLIT, holdClip, freeEnds, issues, paidFor, reshapeFor, routeArgs, STATION_KIND } from "./clockEdits";
import { pinFareRef, tidyLineFares, tidyStationFares } from "./clockFares";
import { dropKeptSuperseded, EARLY_WAIT_MS, followUp, followUpState, goesAhead, guardedFollowUp, holdCapped, holdLimitMs, isPreview, isServiceOp, jumpsAhead, keepUntilState, later, passesFollowUp, rowsOwed, sendStale, settleOwedNow, stale, standAside, startNow, takeForced, waitForState, waitsFollowUp, Waiting, whenNoneWaits, whenStateWent } from "./clockFollowUp";
import { blocksIn, blueprintPolylines, ensureBlocks, ensureMasks, ensureStreets, fetchWater, groundForBlueprint, groundState, masksComplete, masksForClip, masksIn, nodePoints, pumpBlocks, retryGroundNow, roadFeed, roadsUnder, routePoints, terrainIndexIntoModel, tintSent, VIEW_MARGIN_M, VIEW_SPAN_M, wakeStale, withMasks, worldWaterIntoModel, zonesOfPoints } from "./clockGround";
import { STATION_BOX_HEADER, STATION_PICK_HEADER, STATION_PICK_STRIDE } from "./infoRows";
import { followSeam, forget, game, mainState, planeToLocal, previewMarkRows, redrawNetwork, restart, rowsCanGo, sendHome, sendOpened, sendRows, sendState, takePlaces, takeTrafficWidths } from "./clockMain";
import { whenPlaced, type PlacePass } from "./linePlaces";
import { bookTrains, canSettle, gameNow, sendCash, sendMoney, serviceLeadS, settle, todayState } from "./clockMoney";
import { regionEntries } from "./ledgerStore";
import { afterLoadPanic, EDIT_UNDONE, failInPlace, kept, keepIfDue, noteApplied, noteUnjournalled, quiet, isPanic, keep, MODEL_DOWN, MODEL_RESTORED, newModel, openFailReason, panicDetail, panicLater, panicNow, panicState, panicWhy, recover, repairPending, SAVE_PANIC, stopModel } from "./clockPanic";
import { wordAfter, wordBefore } from "./clockWord";
import { mapPatch, namePatch, patchMiss, sendOutside } from "./clockPatch";
import { routeEnded, runEnds } from "./clockRunEnds";
import { nameArrived, nameOwed, nameOwedStations, placedNameless, withName } from "./clockNames";
import { postCfg, postDiagram, posted, postWhole } from "./clockPost";
import { AUTOSAVE_MS, cs, editWaitsBehind, lapped, lappedAsync, waitedFor, wallNow, freezeCheckpoint, heldCharges, loadHolidays, loanOp, mode, outlinesGot, outlinesIn, packLocal, peakC, placeLineCountries, pricesOf, queueStop, send, setMode, type StopClick, syncHolidays, withModded } from "./clockState";
import { isRoomMade, loadGame, newGame, outOfRoom, roomFor, roomIsMade, saveBytes, setNewGame, setThumbShade, slotSummary, startClock, whole } from "./clockSaveOpen";
import { handleQuery, stationPicture } from "./clockQueries";
import { startInvariants } from "./clockInvariants";
import { takeFeed } from "./clockWorked";

function queueError(err: unknown, what: string) {
  if (isPanic(err)) panicLater(err, what);
  else send({ kind: "error", message: String(err) });
}

// T-3734: the save slot (slots.ts) and what it needs of the game in hand
bindSlots({ api: () => cs.api, drawings: () => cs.drawings, game: () => game, send, gameNow, saveBytes, slotSummary, roomFor, outOfRoom, loadGame, inQueue: (f) => (cs.messages = cs.messages.then(() => cs.api ? f() : undefined).catch((err) => queueError(err, "slot"))), isPanic, panicLater, openFailed: failInPlace });

addEventListener("error", (e) => {
  if (!isPanic(e.error)) return;
  e.preventDefault();
  panicLater(e.error, "a timer"); // i18n-ignore
});
addEventListener("unhandledrejection", (e) => {
  if (!isPanic(e.reason)) return;
  e.preventDefault();
  panicLater(e.reason, "background work"); // i18n-ignore
});

// ---------------------------------------------------------------- messages

let ready: Promise<void> | null = null;

function viewMasks(): Promise<void> {
  if (cs.api && groundState.viewBlocks.size) void ensureBlocks(groundState.viewBlocks);
  return cs.api && groundState.viewZones.length ? ensureMasks(groundState.viewZones).then(() => {}) : Promise.resolve();
}

/** T-3196: above 0 while the queue waits on a download with the track model at rest (an edit's or a
 * ghost's water masks, Construct's ground): a new hour's trips are sent at once meanwhile, or every
 * train would stop until the download ends */
let parked = 0;
async function parkedOn<T>(p: Promise<T>): Promise<T> {
  parked++;
  try {
    const result = await p;
    if (!cs.api) throw new Error("track model unavailable"); // i18n-ignore
    return result;
  } finally { parked--; }
}
/** the new hour's trips, out of the queue's turn */
function tripsNow(e: number) {
  if (!cs.api || e === cs.epoch) return;
  dropKeptSuperseded({ kind: "epoch", epoch: e });
  cs.epoch = e;
  try { turnHour(); } catch (err) {
    if (isPanic(err)) panicLater(err, "the hour's trips"); // i18n-ignore
    else send({ kind: "error", message: String(err) });
  }
}
/** T-4145: an accepted edit's word with nothing to draw (the money-only, link, building and loan edits), so the page's
 * entry for it is armed and goes with the next state, as every other edit's; `noNet` (T-4214): no network follows (a
 * fare or loan edit), so no map click waits for one */
const plainWord = (seq: number, noNet: boolean) => send({ kind: "applied", seq, word: {}, ...(noNet ? { noNet: true as const } : {}) });
/** T-4145: the newest edit refused since the last one accepted, -1 for none: an undo asked while it was unanswered is
 * refused, so the step under it is not taken back instead */
let refusedLast = -1;
/** T-4114: the rows state stop clicks owe, a task later through the queue: clicks sent meanwhile are applied first and
 * share it, and the newest click's own takes its place */
let rowsGen = 0;
function rowsSoon() {
  const gen = ++rowsGen;
  setTimeout(() => { cs.messages = cs.messages.then(() => { if (gen === rowsGen) rowsOwed(); }).catch((err) => queueError(err, "edit follow-up")); }, 0); // i18n-ignore
}
// T-4272: demand's results kept while a follow-up waited go into the queue, in order, once none waits; one from a game no
// longer in hand is dropped (the message that ran the follow-up may open another, whose restart clears riders)
// (T-4281: a question kept so is answered empty, as one the model cannot answer is)
whenStateWent((msgs) => { for (const k of msgs) enqueue(k.m, k.game); });
// in the queue and once the game is open, so never inside a load or an edit
whenPlaced((pass) => { cs.messages = cs.messages.then(() => ready).then(() => placesCame(pass)).catch((err) => queueError(err, "line places")); }); // i18n-ignore: diagnostics
function placesCame(pass: PlacePass) {
  if (!cs.api) return;
  if (followUp) return whenNoneWaits(() => placesCame(pass));
  if (takePlaces(pass)) later({ net: true, name: false, service: false, trips: false, path: false, early: false, at: performance.now() }, () => {}, () => {}, null, 0);
}
onmessage = (e: MessageEvent<ToClock>) => {
  const msg = e.data;
  if (msg.kind === "freezeTrace") {
    cs.freezePort?.close(); cs.freezePort = msg.port;
    if (cs.freezeTimer === undefined) cs.freezeTimer = setInterval(() => freezeCheckpoint("pulse"), 1000);
    freezeCheckpoint("pulse");
    return;
  }
  if (msg.kind === "epoch" && parked > 0) return tripsNow(msg.epoch);
  if (msg.kind === "retryGround") return retryGroundNow();
  // T-3478: leaving never waits on a download: not on a game still opening (unless it is a picked file,
  // which would be lost), nor on an edit parked for its ground, whose network is at rest
  if (msg.kind === "leave" && ((parked > 0 && cs.api && !saves.rebuilding) || (ready && !saves.initDone && !cs.initIncoming))) return void leave(msg, !saves.initDone);
  if (msg.kind === "view") {
    mainState.view = [msg.w, msg.s, msg.e, msg.n];
    // outside the queue, so the fetch starts at once; a mask is installed between messages
    const midLat = (msg.s + msg.n) / 2, wide = (msg.e - msg.w) * M_PER_DEG * Math.cos(midLat * Math.PI / 180) > VIEW_SPAN_M;
    const cx = (msg.w + msg.e) / 2;
    const skip = new Set(msg.skip);
    groundState.viewZones = (wide ? zonesTouching(cx, midLat, cx, midLat, VIEW_MARGIN_M) : zonesTouching(msg.w, msg.s, msg.e, msg.n, VIEW_MARGIN_M)).map((c) => c.id).filter((id) => !skip.has(id));
    groundState.viewBlocks = new Set(wide ? blocksTouching(cx, midLat, cx, midLat, VIEW_MARGIN_M) : blocksTouching(msg.w, msg.s, msg.e, msg.n, VIEW_MARGIN_M));
    // the view's blocks are the newest wanted, so the ones the camera left go first
    for (const k of groundState.viewBlocks) {
      if (blocksIn.delete(k)) blocksIn.add(k);
      if (tintSent.delete(k)) tintSent.add(k);
    }
    for (const id of groundState.viewZones) if (!masksIn.has(id)) void fetchWater(id).catch(() => {});
    void viewMasks();
    return;
  }
  if (msg.kind === "shade") {
    setThumbShade(msg.shade);
    return;
  }
  if (msg.kind === "roomMade") return roomIsMade(); // T-3869: a save in the queue waits on it
  if (msg.kind === "roadTiles") {
    roadFeed.setTemplate(msg.template);
    if (cs.api) void roadsUnder(...blueprintPolylines());
    return;
  }
  if (msg.kind === "account") {
    const before = saves.cloudCtx;
    saves.cloudCtx = msg.ctx;
    if (msg.ctx?.on && (msg.settle || !before?.on || before.acct !== msg.ctx.acct)) void cloudKick();
    return;
  }
  // T-2802, T-984: at once, not behind init's queue, which a save's summary can wait on; updated as new realms load
  if (msg.kind === "outlines") {
    latestOutlines = msg.packed;
    outlinesIn(msg.packed);
    if (outlinesInitialized) applyWorkerOutlines(msg.packed);
    return;
  }
  // T-5630: the page's clock as it reports it, and the money up to there (`settle`), without waiting behind the queue's
  // edits, downloads and saves
  if (msg.kind === "clock") {
    clockAsked = false;
    if (msg.game !== game) return; // T-715
    cs.clk = { t: msg.t, rate: msg.rate, at: msg.at };
    lapped("money", liveMoney);
    return;
  }
  // T-3707: at once, so a game loading now is marked too; the queue below marks the game in hand
  if (msg.kind === "moneyFrozen") { cs.moneyFrozen = true; return; } // T-3851
  if (msg.kind === "modded") cs.pageModded = [...new Set([...cs.pageModded, ...msg.why.filter((x) => typeof x === "string")])].slice(0, 16);
  if (msg.kind === "previewStale") {
    followUpState.previewStaleSeq = Math.max(followUpState.previewStaleSeq, msg.seq);
    wakeStale?.();
    return;
  }
  if (isPreview(msg)) demandState.previewAt = performance.now();
  // T-4214: a station's name, taken by its edit if that still waits in the queue
  if (msg.kind === "stationName") nameArrived(msg.ticket, msg.name, msg.game);
  enqueue(msg);
};
// trackVersion also advances on refusal, when a stationary ghost still needs its verdict.
let successfulEdits = 0;
function enqueue(msg: ToClock, keptGame?: number, previewAtEdit?: number) {
  let clicks: StopClick[] | undefined;
  if (msg.kind === "edit") {
    if (msg.rows && msg.op.op === "toggleStop") {
      clicks = queueStop(msg as StopClick);
      if (clicks.length > 1) return;
    } else cs.waitingStop = undefined;
    cs.editsQueued++;
  }
  cs.queued++;
  cs.messages = cs.messages.then(async () => {
    cs.queued--;
    if (msg.kind === "edit") cs.editsQueued--;
    if (clicks && clicks === cs.waitingStop) cs.waitingStop = undefined;
    if (clicks && clicks.length > 1) return processStops(clicks);
    if ((keptGame !== undefined && keptGame !== game) ||
        (previewAtEdit !== undefined && previewAtEdit !== successfulEdits)) return failAnswer(msg, []);
    if (msg.kind === "previewStation" && await editWaitsBehind()) return enqueue(msg, game, successfulEdits);
    return lappedAsync(msgLap(msg), () => processMessage(msg));
  }).then(pumpBlocks).catch(err => queueError(err, msgLap(msg)));
}
async function processStops(clicks: StopClick[]) {
  const first = clicks[0], { line, autoFast } = first.op;
  const fold = { clicks, split: false };
  cs.stopFolds.set(first.seq, fold);
  // (the last click's sign: each click called off the one before it)
  const msg: ToClock = { ...first, sign: clicks[clicks.length - 1].sign, op: { op: "toggleStops", line, autoFast, stations: clicks.map(c => c.op.station) } };
  await lappedAsync(msgLap(msg), () => processMessage(msg));
  if (!fold.split) return;
  cs.stopFolds.delete(first.seq);
  for (const click of clicks) await lappedAsync(msgLap(click), () => processMessage(click));
}
/** T-4281: a message's name as a task an edit waited behind */
const msgLap = (m: ToClock) => m.kind === "query" ? "question " + m.q.what : m.kind === "edit" ? "edit " + m.op.op : m.kind;
/** T-4281: when the message being processed began (wall ms) */
let msgBegan = 0;
let outlinesInitialized = false;
let latestOutlines: Parameters<typeof readOutlinesForPlaces>[0] | null = null;
function applyWorkerOutlines(p: Parameters<typeof readOutlinesForPlaces>[0] | null) {
  if (p) readOutlinesForPlaces(p);
  if (!cs.api) return;
  placeLineCountries();
  pinFareRef();
  if (syncHolidays()) sendTrips();
}
async function processMessage(msg: ToClock) {
  try { await dispatch(msg); } catch (err) {
    if (isPanic(err)) {
      const edit = msg.kind === "edit", preview = jumpsAhead(msg);
      await recover(err, msgLap(msg), edit ? EDIT_UNDONE : MODEL_RESTORED, edit, preview);
      if (preview) return failAnswer(msg, []);
    } else send({ kind: "error", message: String(err) });
    failAnswer(msg);
  }
}

async function dispatch(msg: ToClock) {
  msgBegan = wallNow();
  if (msg.kind === "init") {
    setPublished(!!msg.published);
    setChannel(msg.channel);
    initSlotChannel();
    if (msg.patch) postCfg.patchMode = msg.patch;
    groundState.packBase = msg.pack;
    groundState.terrainBase = msg.terrain;
    setDataBase(msg.data);
    dataFilesFrom(msg.files);
    cs.outlinesRead = outlinesGot.then(() => {
      outlinesInitialized = true;
      applyWorkerOutlines(latestOutlines);
    });
    // T-3722: a leave that comes before the pending game is read must not skip it (a picked file would be lost)
    cs.initIncoming = !!msg.pending;
    ready = (async () => {
      const t0 = performance.now();
      cs.freezeMemory = (await initWasm(trackWasmUrl, () => init(),"clock worker")).memory; // i18n-ignore
      if (msg.heapStep) set_heap_step(msg.heapStep);
      // T-4014: a track model built from other sources than this page (a stale WASM build) would write saves the page
      // refuses as newer, or label newer bytes as its own
      if (TrackApi.save_level() !== SAVE_LEVEL) console.error(`T-4014: the track model's save level ${TrackApi.save_level()} is not the page's ${SAVE_LEVEL}; rebuild the WASM`); // i18n-ignore: console text
      // T-3395: the save check here also decodes the network (TWT4-7; anything else is left to the load); T-4014: bytes
      // its decoder leaves over are a newer build's, as the load finds them
      setNetworkCheck((track) => !/^TWT[4-7]$/.test(new TextDecoder().decode(track.subarray(0, 4))) ? "intact"
        : TrackApi.save_stations(track).length < 3 ? "damaged" : TrackApi.save_unread(track) > 0 ? "other" : "intact");
      if (msg.seam !== undefined) TrackApi.put_first_seam(msg.seam);
      const model = newModel();
      if (msg.invariants) startInvariants();
      loadHolidays(sendTrips);
      cs.emptyTrack = model.save();
      cs.prices = pricesOf(model.money_params());
      const drawParams = Array.from(TrackApi.draw_params());
      setDrawParams(drawParams);
      checkStrides(TrackApi.polyline_strides());
      checkPlaceLayout(TrackApi.line_place_layout());
      void viewMasks(); // the view sent before the track model was up
      void worldWaterIntoModel();
      void terrainIndexIntoModel();
      send({ kind: "ready", initMs: performance.now() - t0, drawParams });
      // The last game, unless the page asked for a new one (T-029).
      saves.testPage = !!(msg.fresh || msg.testPage);
      cs.guideWanted = msg.guide === true;
      if (msg.backupMs && msg.backupMs > 0) saves.backupSteps = BACKUP_STEPS.map((s) => s / BACKUP_STEPS[0] * msg.backupMs!);
      if (msg.readFails) failReads(msg.readFails);
      if (msg.maskWaitMs !== undefined) groundState.loadMaskWaitMs = msg.maskWaitMs;
      if (import.meta.env.DEV && msg.loadPanic === true) panicState.panicOnLoad = true;
      if (import.meta.env.DEV && msg.saveRoom) { const all = msg.saveRoom === "all"; refuseSaveBuffers((n) => !isRoomMade() && (all || n >= 1 << 20)); }
      // T-1196: the game picked in the saves panel before the page reloaded; a file or backup goes
      // into a slot of its own below (one that fails goes to the start menu, T-3773)
      send({ kind: "loadStep", step: "saves in the browser" }); // i18n-ignore (T-4072)
      const pending = msg.pending ? await readPending(msg.pending) : null;
      await sweepDeleted(); // T-1827's leftovers, if any
      const picked = pending && pending.kind !== "new" ? pending : null;
      if (pending?.kind === "new") {
        msg.newSlot = pending.name || newGameName(await listSlots().catch(() => []), pending.spec);
        msg.game = pending.spec;
      } else if (!pending && msg.pending && msg.game) {
        // T-3478: a new game whose spec is gone from storage is still a new game, never the game left for it
        msg.newSlot = newGameName(await listSlots().catch(() => []), msg.game);
      }
      cs.initIncoming = !!picked;
      if (msg.fresh || picked) {
        // T-320: a new game for a check owns no slot, so nothing it does can reach a saved game; T-6420: nor does a
        // picked file or backup until it has opened, so no other saved game is read for it
        saves.activeSlot = "";
        saves.activeLease = null;
        saves.switching = !!picked;
      } else if (msg.newSlot) {
        saves.activeSlot = "slot-" + crypto.randomUUID();
        saves.newSlotName = { key: saves.activeSlot, name: msg.newSlot };
        hold(await leaseSlot(saves.activeSlot));
      } else {
        saves.activeSlot = msg.slot?.startsWith("slot-") ? msg.slot : ORIGINAL_SLOT;
        if (saves.activeSlot !== ORIGINAL_SLOT && !await readStored(saves.activeSlot)) saves.activeSlot = ORIGINAL_SLOT;
        // a stress page reads the slot but does not take it, so it never writes it
        hold(msg.testPage ? null : await leaseSlot(saves.activeSlot));
      }
      await publishSlots();
      if (picked) {
        const name = pendingName(picked), view = picked.kind === "import" && picked.view;
        try {
          const g = await pendingGame(picked), load = () => loadGame(g.bytes, "file");
          await (view ? intoView(name, load) : intoNewSlot(name, load, true, g.version));
        } catch (err) {
          // T-3773: to the start menu, the game the player came from left as it is in storage
          const panicked = isPanic(err) ? afterLoadPanic(err) : null;
          letGoSlot();
          const from = view ? "view" : picked.kind === "restore" ? "restore" : "file";
          send({ kind: "openFailed", from, slot: picked.kind === "restore" ? backupSlot(picked.key) : undefined, name, ...openFailReason(err, panicked, (err as Error).message) });
        }
        return;
      }
      if (!msg.fresh && !msg.newSlot) await stampAll(null).catch(() => {}); // T-2037
      send({ kind: "loadStep", step: "reading the save" }); // i18n-ignore
      const stored = msg.fresh || msg.newSlot ? null : await readStored(saves.activeSlot);
      if (!stored && saves.activeSlot) saves.unwritten = saves.activeSlot;
      if (stored) heldFrom(stored); else heldNew();
      if (msg.fresh || msg.newSlot) {
        // T-728, T-731: the start menu's choice; a real network is written to its slot at once
        if (msg.game?.real) {
          try {
            await newGame(msg.game);
            saves.dirty = true;
            void autosave();
            return;
          } catch (err) {
            if (msg.newSlot) {
              // T-3788: a start from the menu that fails leaves no empty slot behind: back to the start menu, as an open that failed
              const panicked = isPanic(err) ? afterLoadPanic(err) : null;
              letGoSlot();
              send({ kind: "openFailed", from: "new", name: msg.newSlot, ...openFailReason(err, panicked, loadFailKey(String(err))) });
              if (panicked === null) console.error("real network did not load:", err);
              return;
            }
            if (isPanic(err)) {
              const why = afterLoadPanic(err);
              if (!cs.api) throw err; // out of memory: no empty game goes on in its place
              send({ kind: "loaded", from: "new", clock: START_CLOCK, error: SAVE_PANIC, why, game });
            } else send({ kind: "loaded", from: "new", clock: START_CLOCK, error: (console.error("real network did not load:", err), loadFailKey(String(err))), game });
          }
        }
        const empty = msg.game && { ...msg.game, real: undefined };
        // a start on another clock than New York's starts again at its own morning
        if (startClock(empty) !== START_CLOCK) { await newGame(empty); return; }
        setNewGame(empty);
        cs.api!.set_right_hand(empty?.rightHand ?? true);
      }
      if (stored) {
        try {
          const converted = await loadGame(stored.bytes, "autosave");
          if (converted && saves.activeLease) { saves.dirty = true; await autosave(); }
          return;
        } catch (err) {
          // T-2820: first, so a panic's stopped model is out of the way of everything below
          const panicked = isPanic(err) ? afterLoadPanic(err) : null;
          const key = saves.activeSlot;
          // Keep the unreadable save aside (T-743), its slot as it is; T-3948: a newer version's save is not
          // unreadable, only not readable here, so it stays in its slot alone
          if (!isNewerError(err)) await writeStored(unreadableKey(key, stored.at), stored).catch(() => {});
          // T-3395: a damaged slot is marked so (never uploaded) and its last good copy found
          const damaged = isDamagedError(err);
          if (damaged && saves.activeLease) { await markDamaged(key, stored.at).catch(() => {}); await rescueGood(key).catch(() => {}); }
          // T-3773: no game of its own takes over (an empty one read as the save lost): the page goes to the start
          // menu, holding no slot meanwhile
          letGoSlot();
          send({ kind: "openFailed", from: "slot", slot: key, name: slotName(key, stored), ...openFailReason(err, panicked, damaged ? SAVE_DAMAGED : loadFailKey(String(err))) });
          if (panicked === null && !isNewerError(err)) console.error("last game did not load:", err);
          return;
        }
      }
      keep();
      sendOpened();
      sendHome();
      sendState();
      send({ kind: "snapshot", snapshot: buildSnapshot(), why: "start" });
    })().then(() => send({ kind: "openEnded" }), (err) => {
      // T-2703: a start that failed writes no slot
      const slot = saves.activeSlot;
      letGoSlot();
      // T-6420: the saved game being opened is the only record whose failed read gets here: to the start menu, as any
      // game that does not open, where its copies are
      if (err instanceof StorageReadError) return send({ kind: "openFailed", from: "slot", slot, name: slotName(slot), ...openFailReason(err, null, err.message) });
      // T-2820: after a panic nothing more is asked of the model, and the error is the first one
      const panic = isPanic(err);
      const error = panic ? panicWhy(err) : String(err);
      send({ kind: "failed", error, detail: panic ? stopModel(isMemoryFailure(error) ? error : "startup",panicDetail(err, "init")) : undefined });
    });
    // T-988: the game in hand claimed on the account, the other slots settled
    void ready.then(() => { saves.initDone = true; if (import.meta.env.DEV && msg.loadPanic === "late") panicState.panicOnLoad = true; void cloudKick(); });
    addEventListener("online", () => { void cloudKick(); if (saves.cloudRetryAt) void cloudUp(saves.activeSlot); });
    setInterval(() => lapped("tick", tick), 1000);
    setInterval(() => { if (cs.api && cs.clk.rate > 0 && !clockAsked) { clockAsked = true; send({ kind: "clockAsk" }); } }, LIVE_MONEY_MS);
    return;
  }
  await ready;
  if (followUp && msg.kind === "edit" && TRAITS[msg.op.op].tidyUp) await waitForState();
  if (!cs.api) await repairPending();
  // T-4214: a name its stations took when applied (or for a station refused, or another game's) has nothing left to do
  if (msg.kind === "stationName" && !nameOwed(msg.ticket, game)) return;
  // Past the limit an edit neither joins the follow-up nor goes ahead of it, so new trips come before the drawn ones run
  // out and the edits held stay few. Otherwise the follow-up waits for a pause in the clicks (Anita 12-24).
  const due = !!followUp && holdCapped(msg) && performance.now() - followUp.ask.at >= holdLimitMs(cs.clk.rate);
  // T-4272: demand's results wait for the state; the page's money figures and the clock pass
  if (followUp && waitsFollowUp(msg, { epoch: cs.epoch })) return keepUntilState(msg);
  if (followUp && !jumpsAhead(msg) && !passesFollowUp(msg)) {
    // T-3803: an edit goes ahead of a follow-up's state still to come or between its pieces
    if (!due && cs.api && goesAhead(msg, followUp)) standAside(followUp);
    else {
      dropKeptSuperseded(msg);
      await guardedFollowUp(due ? "due" : msg.kind === "query" ? "query:" + msg.q.what : msg.kind);
    }
  }
  if (msg.kind === "leave") {
    finalizeBeforeSave(msg.finalizeLine);
    return await leave(msg);
  }
  if (msg.kind === "stay") return await stay();
  if (panicState.modelDown) {
    if (msg.kind === "import" || msg.kind === "newGame") return send({ kind: "loaded", from: "file", clock: gameNow(), error: MODEL_DOWN, game });
    if (msg.kind === "saveSlot") {
      if (msg.action === "save") send({ kind: "savedByHand", error: MODEL_DOWN });
      if (msg.action === "delete" && msg.key === saves.activeSlot) send({ kind: "left", error: MODEL_DOWN });
      return await publishSlots(MODEL_DOWN);
    }
    // T-4109: the page's notice says it; a download still works, from the network kept after the last edit
    if (msg.kind === "export" && !msg.share && kept) return await whole(msg);
    if (msg.kind === "export" || (msg.kind === "edit" && !panicState.downTold)) { panicState.downTold = true; send({ kind: "refused", notice: MODEL_DOWN }); }
    failAnswer(msg, []);
    return;
  }
  if (!cs.api) return failAnswer(msg, []);
  // T-3734: a message made in a game no longer in hand (a queued stop edit) is dropped here; an edit is
  // answered as refused with nothing to say, so nothing waits on it
  if ((msg.kind === "edit" || msg.kind === "demandFeed" || msg.kind === "riders" || msg.kind === "transfers" || msg.kind === "trafficWidths") && msg.game !== undefined && msg.game !== game) {
    if (msg.kind === "edit") send({ kind: "edited", seq: msg.seq, ok: false, issues: [], charge: 0 });
    return;
  }
  if (isPreview(msg) && stale(msg.seq)) return sendStale(msg.seq);
  if (panicState.previewsOffAt === cs.trackVersion && jumpsAhead(msg)) return failAnswer(msg, []);
  const changes = !isPreview(msg) && msg.kind !== "query";
  if (changes) todayState.todayGen++;
  try {
    if (msg.kind === "edit") panicState.lastEdit = msg.op.op;
    if (msg.kind === "saveSlot") return await manageSlot(msg);
    if (msg.kind === "import" || msg.kind === "export" || msg.kind === "newGame") return await whole(msg);
    await handle(msg);
    // T-1407: an edit's follow-up after the previews asked so far
    // (one still stepping goes on in its own tasks)
    if (followUp && !followUp.step && !followUp.job && jumpsAhead(msg)) startNow(followUp);
  } finally {
    // T-3803: a follow-up an edit went ahead of and no edit's took in (the edit refused, or one with no state) goes
    // on its own
    if (followUp?.carry) {
      followUp.carry = false;
      startNow(followUp);
    }
    if (changes) todayState.todayGen++;
    if (msg.kind === "edit" || (msg.kind === "saveSlot" && msg.action !== "save") || msg.kind === "import" || msg.kind === "newGame" || msg.kind === "flipSide") cs.trackVersion++;
  }
};

let maskedRoute = "";
const routeKey = (r: RouteAsk) => `${cs.trackVersion}|${JSON.stringify([r.from, r.to, r.pis, r.tracks, !!r.through, designOf(r), r.flyover ?? null, r.spacing ?? null, r.ways ?? null, r.track ?? 0, r.streetLine ?? null, !!r.ramp, r.beside ?? null, r.pick ?? null])}`;

/** An answer for a message the track model could not work out, so nothing waits on it for ever. */
function failAnswer(msg: ToClock, issues: string[] = ["Internal"]) { // i18n-ignore
  if (msg.kind === "edit") send({ kind: "edited", seq: msg.seq, ok: false, issues, charge: 0 }); // i18n-ignore
  if (msg.kind === "copyTo") send({ kind: "copied", seq: msg.seq, ok: false, left: 0, why: [] });
  if (msg.kind === "export" && msg.share) send({ kind: "exported", share: true, day: 0 });
  if (msg.kind === "leave") send({ kind: "left", error: "clockWorker.couldNotSaveLeaving" });
  if (msg.kind === "previewStation") send({ kind: "stationCheck", seq: msg.seq, ok: false, issues, cost: 0 }); // i18n-ignore
  if (isPreview(msg)) send({ kind: "preview", seq: msg.seq, ok: false, cost: 0, lengthM: 0, mult: 0, issues, verts: new Float64Array(0), pts: new Float32Array(0) });
  if (msg.kind === "query" || msg.kind === "flipSide") send({ kind: "answer", seq: msg.seq, data: new Float64Array(0) });
}

/** Once a wall second: autosave when due. */
/** wall ms of the tick that first saw the game unsaved (0: saved): the three-period fallback counts from it, so the
 * first edit after a long quiet stretch still waits for a quiet moment */
let unsavedSince = 0;
function tick() {
  // T-4272: nor while answered edits owe their services, or the cars bought for them are off the ledger (an edit's
  // follow-up works them out and books them within a few tasks)
  if (!cs.api || cs.api.owed_left()) return;
  // T-4457: the crash copy and the autosave go at a quiet moment, so no click waits behind them; a game edited without a
  // pause for three autosave periods saves anyway
  keepIfDue();
  if (!saves.dirty) unsavedSince = 0;
  else if (!unsavedSince) unsavedSince = Date.now();
  const due = saves.due || Date.now() - saves.savedAt >= AUTOSAVE_MS;
  if (saves.dirty && due && (quiet() || Date.now() - unsavedSince >= 3 * AUTOSAVE_MS)) void autosave();
  else if (saves.cloudRetryAt && Date.now() >= saves.cloudRetryAt) { saves.cloudRetryAt = Date.now() + CLOUD_RETRY_MS; void cloudUp(saves.activeSlot); }
  noteUnsaved();
}

/** T-284: how often the page is asked its clock while it runs, for the cash to be settled and sent, wall ms: 15 game
 * seconds at normal speed, 4 game minutes at the fastest. */
const LIVE_MONEY_MS = 250;
/** a "clockAsk" is unanswered: a page too busy to answer is not asked again meanwhile */
let clockAsked = false;
function liveMoney() {
  if (!canSettle()) return;
  if (settle()) sendMoney();
  else sendCash();
}

// T-4457: after a panic the crash copy's journalled edits are made again here, with the masks their geometry needs
panicState.replayEdit = async (op, at) => {
  const a = cs.api!;
  await worldWaterIntoModel();
  // a fetch that hangs stops the replay (the edit and the ones after it are lost, and the player told) rather than hold
  // every message behind it
  let timer = 0;
  const fetched = await Promise.race([masksFor(op, true).then(() => true), new Promise<boolean>((r) => { timer = setTimeout(() => r(false), REPLAY_MASK_MS) as unknown as number; })]);
  clearTimeout(timer);
  if (!fetched) return false;
  a.set_now(at);
  const r = apply(op).r;
  a.take_trains_bought();
  a.take_service_moved();
  return r === 0;
};

const REPLAY_MASK_MS = 20_000;

/** Before an edit that makes new track: the masks its geometry needs (worked out as its preview). `fresh`: on a model
 * the last preview was not made on (a panic replay), so its masks are not taken as in. */
async function masksFor(op: EditOp, fresh = false) {
  const a = cs.api!;
  if (op.op === "route" && !fresh && maskedRoute === routeKey(op)) return;
  if (op.op === "route") await withMasks(() => a.preview_route(...routeArgs(a, op)), routePoints);
  else if (op.op === "edgePis") await withMasks(() => (reshapeFor(a, op), a.preview_edge(op.edge, cornersArr(op.pis))), routePoints);
  else if (op.op === "moveNode") await withMasks(() => (reshapeFor(a, op), a.preview_move_node(op.node, op.x, op.y)), nodePoints);
  else if (op.op === "moveNodes") await withMasks(() => (reshapeFor(a, op), a.preview_move_nodes(new Uint32Array(op.nodes), op.dx, op.dy)), nodePoints);
  // T-1577: a bus is timed from the street speeds of the zones it crosses
  else if (op.op === "addBusLine" || op.op === "busRoute") await ensureStreets(zonesOfPoints(op.route, 3));
}

async function handle(msg: ToClock) {
  const watched = msg.kind === "edit" || msg.kind === "query";
  const detail = msg.kind === "edit" ? { kind: msg.kind, seq: msg.seq, op: msg.op.op }
    : msg.kind === "query" ? { kind: msg.kind, seq: msg.seq, q: msg.q.what, line: "line" in msg.q ? msg.q.line : undefined } : null;
  if (watched) freezeCheckpoint("handle-start", detail);
  try { return await handleMessage(msg); }
  finally { if (watched) freezeCheckpoint("handle-end", detail); }
}
/** T-4652: what a setting edit did (`settingEdit`): whether it went through, what its answer says, and whether the drawing
 * changed too (its state goes to the page, not only the money) */
interface Setting { ok: boolean; issues: string[]; charge: number; node?: number; drawn: boolean; tidied?: boolean }

/** The model or worker state change of an edit with `ownState` (editTraits.ts): the part that differs between them */
function runSetting(op: EditOp): Setting {
  const a = cs.api!;
  const applied = () => { const r = apply(op).r; if (TRAITS[op.op].journal === "unjournalled") noteUnjournalled(); return r; };
  const plain = (ok: boolean): Setting => ({ ok, issues: [], charge: 0, drawn: false });
  switch (op.op) {
    case "fares": case "fareScale": case "fareCityScale": case "fareByCity": case "fareRail": case "fareFerry": case "fareBus": case "fareTransfer": case "fareLine": case "fareZones": {
      // T-3567: a line's own multiple for a line that is gone is refused
      const ok = applied() === 0 || op.op !== "fareLine";
      // T-3740: a removed area's stations come out of it, which the map and panels show
      const tidied = ok && op.op === "fareZones" && tidyStationFares(a) > 0;
      return { ...plain(ok), drawn: tidied, tidied };
    }
    case "border": {
      // T-4617: a sandbox's border multiplier, a setting outside the undo history (game/fareUndo.ts keeps its steps);
      // demand is asked again by the page, which turns the values into the workers' table
      const { pair, value } = op;
      const ok = mode === "sandbox" && isBorderPair(pair) && (value === null || isBorderValue(value));
      if (ok) {
        const next = { ...cs.borders };
        if (value === null) delete next[pair]; else next[pair] = value;
        cs.borders = next;
      }
      return plain(ok);
    }
    // T-2679: no fare changes, so demand is not asked again
    case "fareRef": return plain(applied() === 0);
    case "borrow": case "repay": return plain(loanOp(op) === 0);
    case "link": {
      // T-197: a setting outside the undo history, like fares; the complexes change, so the
      // drawing (links in the state) and demand (the snapshot's complexes) both follow
      const r = applied();
      // T-1281: a passage between constructed stations is paid at once
      return { ok: r === 0, issues: r === 0 ? [] : op.on ? issues() : [], charge: r === 0 && op.on ? a.link_charge() : 0, drawn: true };
    }
    case "addBuilding": case "reshapeBuilding": case "renameBuilding": case "removeBuilding": {
      // T-2218: as a passage: outside the undo history and paid at once; the complexes change with
      // the outline, so the drawing and demand both follow
      const r = applied();
      const charge = r === 0 && (op.op === "addBuilding" || op.op === "reshapeBuilding") ? a.building_charge() : 0;
      return { ok: r === 0, issues: r === 0 ? [] : issues(), charge, node: r === 0 && op.op === "addBuilding" ? a.last_building() : undefined, drawn: true };
    }
    default: throw new Error(`T-4652: no setting for ${op.op}`); // i18n-ignore
  }
}

/** An edit with `ownState`: it posts its own money or state and answers at once, after any follow-up */
function settingEdit(seq: number, op: EditOp) {
  const t = TRAITS[op.op], s = runSetting(op);
  cs.changes++;
  if (s.ok) {
    plainWord(seq, !s.drawn);
    markEdited();
    if (s.charge > 0) bookCharge(seq, s.charge, 0);
    if (s.tidied) forget();
    if (s.drawn) {
      successfulEdits++;
      sendState();
    }
    if (!s.drawn || s.tidied) sendMoney();
    if (t.snapshot) scheduleSnapshot("edit " + op.op);
    if (t.journal === "kept") keep();
    if (t.autosaves && s.charge > 0) void autosave();
  }
  send({ kind: "edited", seq, ok: s.ok, issues: s.issues, charge: s.charge, node: s.node });
}

/** T-5049: finalize temporary auto-placed blueprint crossovers on `line` before writing a save on leave/reload/close. */
function finalizeBeforeSave(line: number | undefined) {
  if (line === undefined || !cs.api || panicState.modelDown) return;
  cs.edited = true;
  const res = cs.api.finalize_line_crossovers(line);
  bookTrains(cs.api.take_trains_bought());
  if (res.length >= 6 && (res[0] > 0 || res[5] > 0)) {
    const charge = cs.api.last_charge();
    if (charge > 0) bookCharge(0, charge, cs.api.last_train_charge());
    markEdited();
  }
}

async function handleEdit(msg: Extract<ToClock, { kind: "edit" }>) {
  cs.edited = true;
  if (TRAITS[msg.op.op].ownState) return settingEdit(msg.seq, msg.op);
  // T-4214 stage D: a track run's segment sent on from the one before starts at that one's end node
  if (msg.op.op === "route") {
    const r = runEnds(msg.op);
    if (!r) {
      routeEnded(msg.seq, undefined);
      refusedLast = msg.seq;
      return void send({ kind: "edited", seq: msg.seq, ok: false, issues: [], charge: 0 });
    }
    msg.op = r;
  }
  // T-1447: a clip is read before its edit, only in the tab that saves the game, and the masks under it are in first
  if (msg.op.op === "pasteClip") {
    const c = await readClip(msg.op.key);
    if (!c || !saves.activeLease) return void send({ kind: "edited", seq: msg.seq, ok: false, issues: [c ? "ClipNotHere" : "ClipGone"], charge: 0 }); // i18n-ignore
    const conv = isMercTrack(c.bytes) ? c.bytes : TrackApi.convert_save_frame(c.bytes, MERC_FRAME_KIND);
    const clip = conv.length ? { ...c, bytes: conv } : c;
    holdClip(clip);
    await parkedOn(masksForClip(clip.bytes));
  }
  await parkedOn(worldWaterIntoModel());
  await parkedOn(masksFor(msg.op));
  const ground = groundForBlueprint(msg.op);
  if (ground) {
    const missing = await parkedOn(ground);
    if (missing) return void send({ kind: "edited", seq: msg.seq, ok: false, issues: [missing], charge: 0 });
  }
  const a = cs.api!;
  const waited = waitedFor(msg.sent, msgBegan), tA = performance.now(), forced = takeForced();
  // T-2763: blueprint track taken out carries no train, as a segment put in (T-1780)
  const bpRemove = msg.op.op === "removeEdge" && posted.edges.get(msg.op.edge)?.built === false;
  // T-1071: a train count takes effect a moment ahead, once its trips are on screen
  // T-1073: so is an undo or redo of one
  const service = isServiceOp(msg.op);
  if (service) {
    a.set_now(gameNow());
    a.set_edit_lead(cs.clk.rate * serviceLeadS());
  }
  const named = nameOnly(msg.op);
  // T-4145: an undo asked while the edit it meant was out, and that edit refused: nothing taken back (no notice)
  if ((msg.op.op === "undo" || msg.op.op === "redo") && msg.op.after !== undefined && refusedLast >= 0 && refusedLast <= msg.op.after) {
    refusedLast = -1;
    a.set_edit_lead(0);
    return void send({ kind: "edited", seq: msg.seq, ok: false, issues: [], charge: 0 });
  }
  msg.op = withName(msg.op, game);
  const before = wordBefore(a, msg.op, posted);
  a.take_service_moved(); // T-4249: what the previews asked meanwhile moved and put back does not count
  const applied = apply(msg.op);
  if (msg.op.op === "toggleStops" && applied.r === FOLD_SPLIT) {
    cs.stopFolds.get(msg.seq)!.split = true;
    return;
  }
  const applyN = noteApplied(), appliedAt = gameNow();
  cs.changes++;
  // T-4272: trains owed services needed, bought as the edit began (their services worked out first)
  const purchase = bookTrains(a.take_trains_bought(), applied.r === 0 && TRAITS[msg.op.op].constructionNotice);
  const moved = a.take_service_moved();
  const { r, noop, dirty, line, node, stations, skipped, charge: charged, trainCharge, why, pasted, crossovers, autoSpaceWhy, clickTier } = applied;
  if (noop) {
    refusedLast = -1;
    a.set_edit_lead(0);
    const tB = performance.now();
    cs.timing = {};
    send({ kind: "applied", seq: msg.seq, word: { noUndo: true }, noNet: true });
    return void send({ kind: "edited", seq: msg.seq, ok: true, issues: [], charge: 0, ms: { apply: tB - tA, ...cs.timing, ...forced, ...waited, total: performance.now() - tA } });
  }
  // T-1447: a pasted clip goes once a slot write holding the paste has gone through (slots.ts `autosave`); one that put
  // nothing in or does not read goes now; one a newer build wrote waits
  if (msg.op.op === "pasteClip") {
    if (r === 0) notePasted(msg.op.key);
    else if (why?.[0] !== "ClipNewer" && why?.[0] !== "ClipGone") void deleteClips([msg.op.key]);
  }
  refusedLast = r === 0 ? -1 : msg.seq;
  if (msg.op.op === "route") routeEnded(msg.seq, r === 0 ? node : undefined);
  a.set_edit_lead(0); // a refused edit leaves it set
  if (import.meta.env.DEV && panicState.panicAfterEdit) { panicState.panicAfterEdit = false; panicNow(); }
  const tB = performance.now();
  cs.timing = {};
  // an op of two edits (T-1899) says what both charged
  const charge = r === 0 ? charged ?? a.last_charge() : 0;
  const op = msg.op, seq = msg.seq;
  // Capture refusal issues synchronously before `later()` yields so a preview in between cannot clobber them.
  const editIssues = why ?? (r === 0 ? [] : issues());
  const issueNodes = r !== 0 && TRAITS[op.op].constructionNotice ? Array.from(a.issue_nodes()) : undefined;
  for (const v of editViolations(msg.op.op, msg.seq, r, editIssues)) invariants.event(v);
  // The first read can search for a shorter route. Post the line first, but read before yielding to another edit.
  const readOffer = () => {
    if (r !== 0 && !editIssues.some((k) => k.startsWith("NeedCrossovers:"))) return;
    const info = a.crossover_offer_info();
    const savedS = a.crossover_offer_saved_s();
    if (info.length < 3 || (r === 0 && !(savedS > 0))) return;
    return { line: info[0], count: info[1], price: info[2], verts: foldRows(Array.from(a.crossover_offer_verts()), 4), ...(savedS > 0 ? { savedS } : {}) };
  };
  let crossoverOffer: ReturnType<typeof readOffer>;
  const answer = (early?: boolean) => send({ kind: "edited", seq, ok: r === 0, issues: editIssues, issueNodes, charge, purchase, line, node, stations, paid: paidFor(op), skipped, pasted, crossovers, crossoverOffer, autoSpaceWhy, clickTier, ms: { apply: tB - tA, ...cs.timing, ...forced, ...waited, total: performance.now() - tA }, early }); // i18n-ignore
  if (r !== 0 && !dirty) {
    crossoverOffer = readOffer();
    return answer();
  }
  if (r === 0) successfulEdits++;
  placedNameless(a, msg.op, game);
  const cutMoved = followSeam();
  // T-4145: what the page can show of the edit, before its rows and network (a stop click's line path, T-4114)
  // T-4170: and whether a network follows (`later`'s `net` below: none for a service edit or a rename sent as rows)
  const word = wordAfter(a, op, applied, posted, before, charge);
  // A copy still being drawn ahead needs its colour until the shared network arrives.
  const noNet = service || (named && !msg.early && !msg.rows && rowsCanGo() && !followUp?.ask.net);
  // Redo can arrive before undo's network. Compare against the colour sent with its word.
  applyColours(posted.net, word);
  // T-4214: and the records it touched, which the page patches the map its tools click on with (none for an edit whose
  // network is not drawn, a service edit's, a rename's or a stop click's: no click waits for a stop click, and its rows
  // follow at once)
  const tP = performance.now();
  let settled = false;
  // A new line needs settled services for a full map patch. Its word and panel rows can go ahead.
  const owedRows = TRAITS[op.op].rowsFirst && a.owes();
  const skipPatch = cutMoved || service || named || msg.rows || owedRows;
  // The line's stops and path go ahead of the trains it owes, and the answer with them: a stop click, and an undo or redo of one
  // whose trains aren't worked out.
  const stopsFirst = !!TRAITS[op.op].lineStops || (op.op === "undo" || op.op === "redo") && a.owes_trains();
  const patch = skipPatch ? undefined : mapPatch(a, [], stopsFirst ? undefined : () => { settled = settleOwedNow(); }, cs.timing);
  cs.timing.patch = performance.now() - tP;
  if (!patch) cs.timing.noPatch = 1;
  if (import.meta.env.DEV && !patch && !skipPatch) console.debug(`T-4214: no patch for ${op.op}: ${patchMiss}`);
  const picture = msg.picture;
  if (patch && picture && (patch.nodes.some(n => picture.stations.includes(n.id)) || patch.goneNodes.some(id => picture.stations.includes(id)))) {
    word.picture = { id: picture.id, data: stationPicture(a, picture.node) };
  }
  const patchFirst = !!patch && TRAITS[op.op].patchFirst;
  if (patchFirst) word.canRedo = a.can_redo();
  send({ kind: "applied", seq, word, ...(noNet ? { noNet: true as const } : {}), ...(patch ? { patch } : {}) });
  crossoverOffer = readOffer();
  markEdited();
  if (op.op === "copyLine" && line !== undefined) copyLineShape(op.line, line);
  // T-3581: a line deleted or brought back by an undo or redo has its fare multiple dropped or given back in the
  // state this edit sends, not only at the next network for demand
  if (op.op === "removeLine" || op.op === "undo" || op.op === "redo") tidyLineFares(a, op.op === "removeLine" ? op.line : undefined);
  if (op.op === "undo" || op.op === "redo") tidyStationFares(a);
  if (charge > 0) bookCharge(seq, charge, trainCharge ?? a.last_train_charge());
  forget();
  const demand = a.dirty_demand_lines();
  // T-1780: blueprint track changes no train's run, so the trips and boarding account stand
  // (about 60 ms on New York's real save, more on shared track); T-1805: nor does the
  // junction it pays for when it branches off constructed track; T-4249: nor any edit that
  // rebuilt, rescheduled or re-timed no line (a station on track no line runs over)
  const trips = settled || a.take_settled_running() || (moved && !((op.op === "route" || bpRemove || named) && !demand.length));
  const effectiveAt = service ? a.edit_time() : undefined;
  // T-1407: the track tool's free segment is answered now (its next ghost needs only the model),
  // its state a moment later (a junction it pays for has its money's split read off that state)
  const early = !!msg.early && !trips;
  if (early) answer(true);
  // T-2766: a stop click's rows (the world, its money) and its answer after them, so the next click reads the stops
  // this one left; T-4114: the rows a task later, after the clicks already queued, which share them (`rowsSoon`); the
  // answers go with them (`Waiting.worldSent`). Its network follows at once in pieces (T-4463).
  const stops = !!msg.rows && !early && !service && rowsCanGo();
  if (stops) rowsSoon();
  // T-3795: a change of periods redoes every line's boarding before the full state (about a second on New York's
  // real save), which the schedule window does not need: its rows go first. The answer stays after the full state,
  // and the follow-up is not held as a stop click's is.
  if (!stops && !early && op.op === "setPeriods") sendRows();
  // T-3793: a name edit's rows (the world: labels, panels, lists) now and its answer after them; its state follows
  // unheld. T-3803: that state leaves the renderer's network as it is, as a train count's does (nothing drawn in it
  // has a name, and on a big save building it took most of a second, which the next edit waited behind)
  // T-4147: and a line edit's list and panel entries (`rowsFirst`), its network still to come
  const panelRows = (named || rowsFirst(op)) && !early && !service && !msg.rows;
  const shareRows = panelRows && !!TRAITS[op.op].lineStops;
  const renamed = panelRows && !shareRows && sendRows();
  if (renamed) answer();
  // A map click's patched edit (`click`: a station, a delete, a Construct) is answered now: the map the tools pick on
  // holds it, and paid edits require a non-empty rail patch so `chargeShares` reads an exact patched click-world pair
  // (empty patches and bus/BRT/building edits wait cleanly for their own full state).
  const patched = !!patch && (msg.click || patchFirst) && (charge <= 0 || patch.edges.length + patch.nodes.length > 0) && !early && !panelRows && !stops;
  if (patched) answer();
  // T-1407: the state, the trips and the boarding hour (and the answer, so the world is up to
  // date when it arrives) after the previews asked meanwhile
  // T-3803: answered already, or once a world holding it went (a rows state when an edit comes before its own state);
  // an early answer's money split waits for the next state the page takes
  let answered = early || renamed || patched, shares = early && charge > 0;
  const rest = () => {
    // T-3758: a line's fare mode changes no train's run, yet demand reads it (`snapshot`); T-3892: nor need a boat size (its riders, fares);
    // T-3915: nor BRT on a route with no road in town (its fares); T-3944: which a Construct turns on (`snapshot: "paid"`)
    const snap = TRAITS[op.op].snapshot;
    if (demand.length || snap === true || (snap === "paid" && charge > 0) || stationsMoved(op.op)) scheduleSnapshot("edit " + op.op);
    if (!answered) { answered = true; answer(); }
    keep(charge > 0 ? undefined : { op, n: applyN, at: appliedAt });
    // Paid for something: keep it (T-029, autosave on construct), at the next quiet moment (T-4457)
    if (charge > 0) saves.due = true;
  };
  const waiting: Waiting = { shareRows, owes: () => !answered || shares, worldSent: () => { shares = false; if (!answered) { answered = true; answer(); } } };
  const fail = () => {
    // An early answer can still leave clicks waiting for this edit's network.
    if (answered) send({ kind: "networkAbandoned", seq: msg.seq });
    else { answered = true; failAnswer(msg); }
  };
  later({ net: !service && !(renamed && named), name: renamed && named, service, effectiveAt, trips, path: !!msg.rows || stopsFirst, early, at: tA }, rest, fail, waiting, early ? EARLY_WAIT_MS : 0,
  // the boarding account's lines the edit moved (~1.5 ms a line; a train count on New York's
  // real save moves ~90 of them), a few a task, so a ghost asked meanwhile waits for one step;
  // a service edit's first step only before its state (T-3655)
  trips && a.has_riders() ? editSteps(service) : undefined, msg.sign);
}

async function handlePreviewMove(msg: Extract<ToClock, { kind: "previewNode" | "previewNodes" }>) {
  const a = cs.api!;
  const out = await parkedOn(withMasks(() => (reshapeFor(a, msg), msg.kind === "previewNode" ? a.preview_move_node(msg.node, msg.x, msg.y) : a.preview_move_nodes(new Uint32Array(msg.nodes), msg.dx, msg.dy)), nodePoints, msg.seq));
  if (out) sendNodePreview(msg.seq, out);
  else sendStale(msg.seq);
}

async function handlePreviewTrack(msg: Extract<ToClock, { kind: "preview" | "previewEdge" }>) {
  if (import.meta.env.DEV && panicState.panicOnPreview) { panicState.panicOnPreview = false; panicNow(); }
  const a = cs.api!;
  // T-4214 stage D: a ghost from a run's end still to be answered, read as that end's node (none from a refused one)
  const m = msg.kind === "preview" ? runEnds(msg) : msg;
  if (!m) return sendStale(msg.seq);
  const out = await parkedOn(withMasks(() => m.kind === "preview"
    ? a.preview_route(...routeArgs(a, m))
    : (reshapeFor(a, m), a.preview_edge(m.edge, cornersArr(m.pis))), routePoints, msg.seq));
  if (!out) return sendStale(msg.seq);
  void roadsUnder(routePoints(out));
  if (m.kind === "preview") maskedRoute = masksComplete ? routeKey(m) : "";
  let arc: Float64Array | undefined;
  const ra = msg.kind === "preview" ? a.route_arc() : null;
  if (ra?.length === 3) {
    const [x, y] = packLocal(ra[0], ra[1]);
    arc = new Float64Array([x, y, ra[2], 0]);
  }
  const ok = out[0] === 1, nv = out[3];
  const verts = new Float64Array(nv * 4);
  for (let i = 0; i < nv; i++) {
    const [x, y] = packLocal(out[5 + i * 4], out[6 + i * 4]);
    verts.set([x, y, out[7 + i * 4], out[8 + i * 4]], i * 4);
  }
  const p0 = 5 + nv * 4;
  const pts = new Float32Array(out.length - p0);
  for (let k = p0; k < out.length; k += 3) {
    const [x, y] = packLocal(out[k], out[k + 1]);
    pts.set([x, y, out[k + 2]], k - p0);
  }
  const speeds = a.preview_render_speeds();
  if (speeds.length !== Math.max(0, pts.length / 3 - 1)) throw new Error("Preview speed/point length mismatch");
  const lanes = a.preview_render_lanes();
  if (lanes.length !== speeds.length) throw new Error("Preview lane/speed length mismatch");
  const marks = previewMarkRows(a.preview_marks());
  const ground = msg.kind === "preview" ? Array.from(a.preview_ground()) : undefined;
  const flatJunctions = msg.kind === "preview" ? a.route_flyovers_flat() : 0;
  const ways = msg.kind === "preview" ? a.route_ways() : undefined;
  const slotWays = msg.kind === "preview" ? Array.from(a.route_slot_ways()) : undefined;
  const member = a.preview_member();
  const offLine = msg.kind === "preview" && a.preview_off_line();
  const rows = msg.kind === "preview" ? a.preview_start_rows() : undefined;
  const startRows = rows?.length ? rows : undefined;
  // T-3168: each flyover leg's slowest curve, labelled on the map beside the route's own
  const legRows = msg.kind === "preview" ? a.preview_leg_curves() : new Float64Array(0);
  const legs = new Float64Array(legRows.length);
  for (let k = 0; k + 3 < legRows.length; k += 4) {
    const [x, y] = packLocal(legRows[k], legRows[k + 1]);
    legs.set([x, y, legRows[k + 2], legRows[k + 3]], k);
  }
  // T-3027: each ramp slower than the track's top speed, labelled as a curve is
  const rampRows = a.preview_ramp_labels();
  const ramps = new Float32Array(rampRows.length);
  for (let k = 0; k + 2 < rampRows.length; k += 3) {
    const [x, y] = packLocal(rampRows[k], rampRows[k + 1]);
    ramps.set([x, y, rampRows[k + 2]], k);
  }
  // T-4994: dots on the tracks of a wider piece the route joins (`TrackApi::preview_dots`)
  const dotRows = msg.kind === "preview" ? a.preview_dots() : new Float64Array(0);
  const dots = new Float32Array(dotRows.length);
  for (let k = 0; k + 2 < dotRows.length; k += 3) {
    const [x, y] = packLocal(dotRows[k], dotRows[k + 1]);
    dots.set([x, y, dotRows[k + 2]], k);
  }
  // I-6028: the reshape squares as the trial draws them, pack metres like `edge_pis`' so both reach the map one way
  const corners = msg.kind === "preview" ? undefined : foldRows(a.preview_corners(), 2, 0, undefined, true);
  send({ kind: "preview", seq: msg.seq, ok, cost: out[1], lengthM: out[2], mult: out[4], ground, issues: ok ? [] : issues(), verts, pts, speeds, lanes, startRows, arc, anchor: anchor().version, marks, ...(ways ? { ways } : {}), ...(slotWays?.length ? { slotWays } : {}), ...(member ? { member: true as const } : {}), ...(offLine ? { offLine: true as const } : {}), ...(flatJunctions > 0 ? { noFlyover: true } : {}), ...(legs.length ? { legs } : {}), ...(ramps.length ? { ramps } : {}), ...(dots.length ? { dots } : {}), ...(corners?.length ? { corners } : {}) }, [verts.buffer, pts.buffer, speeds.buffer, lanes.buffer, marks.buffer, ...(startRows ? [startRows.buffer] : [])]);
}

type MessageHandlers = {
  [K in ToClock["kind"]]?: (msg: Extract<ToClock, { kind: K }>) => void | Promise<void>;
};

const MESSAGE_HANDLERS: MessageHandlers = {
  opened: (msg) => {
    cs.opened = [...msg.zones];
    saves.dirty = true;
  },
  demandFine: (msg) => {
    Object.assign(cs, keepDemandFine(cs, msg.zones, msg.built));
    saves.dirty = true;
  },
  demandCosts: (msg) => {
    cs.demandCosts = keepDemandCosts(cs.demandCosts, msg.costs);
    saves.dirty = true;
  },
  lineShape: (msg) => {
    if (msg.shape) cs.lineShapes.set(msg.line, msg.shape);
    else cs.lineShapes.delete(msg.line);
    markEdited();
  },
  newHeadway: (msg) => {
    cs.newLineHeadway = msg.seconds;
    markEdited();
  },
  bindNew: (msg) => {
    cs.api!.set_bind_new(msg.on);
  },
  autoCrossovers: (msg) => {
    cs.api!.set_auto_crossovers(msg.on);
  },
  quadByDirection: (msg) => {
    cs.api!.set_quad_by_direction(msg.on);
  },
  clearCrossoverOffer: () => {
    cs.api!.clear_crossover_offer();
  },
  levelReach: (msg) => {
    cs.api!.set_level_reach(msg.all);
  },
  hideLines: (msg) => {
    cs.hiddenLines = new Set(msg.lines);
    markEdited();
  },
  listOrder: (msg) => {
    cs.api!.set_list_order(msg.list, new Uint32Array(msg.ids));
    markEdited();
  },
  modded: () => {
    const was = cs.modded?.length ?? 0;
    cs.modded = withModded(cs.modded);
    if ((cs.modded?.length ?? 0) === was) return;
    markEdited();
    sendMoney();
    void autosave(); // the mark is in the slot at once
  },
  sandbox: () => {
    if (mode === "sandbox") return;
    setMode("sandbox");
    markEdited();
    sendMoney();
    void autosave(); // the slot's card shows the mark at once
  },
  edit: handleEdit,
  copyTo: async (msg) => {
    // T-1447: the pick as a clip waiting for game `origin`'s next load
    const bytes = cs.api!.clip(new Uint32Array(msg.edges), new Uint32Array(msg.stations));
    const left = cs.api!.clip_left_out(), why = cs.api!.left_why().split("\n").filter(Boolean);
    const ok = bytes.length > 0 && await writeClip({ origin: msg.origin, from: msg.from, at: Date.now(), level: SAVE_LEVEL, bytes });
    send({ kind: "copied", seq: msg.seq, ok, left, why });
  },
  stationName: (msg) => {
    const api = cs.api!;
    if (msg.game !== game || !nameOwedStations(api, msg.ticket, msg.name, game).length) return;
    markEdited();
    lapped("name patch", () => { // i18n-ignore: diagnostics, not shown to players
      sendOutside(namePatch(api));
    });
    later({ net: false, name: true, service: false, trips: false, path: false, early: false, at: performance.now() }, keep, () => {}, null, 0);
  },
  demandFeed: takeFeed,
  shop: ({ action, item }) => {
    if (changePurchase(mode, cs.achievements?.keys() ?? [], cs.bought, action, item)) {
      markEdited();
      sendMoney();
    }
  },
  achieve: (msg) => {
    // T-2124: a sandbox earns none
    if (mode !== "sandbox") {
      const fresh = !cs.achievements, before = cs.achievements?.size ?? 0;
      const now = (cs.achievements ??= new Map()), at = Math.floor(gameNow());
      for (const [k, v] of Object.entries(msg.got)) if (!now.has(k)) now.set(k, { ...v, at });
      if (fresh || now.size !== before) {
        saves.dirty = true;
        sendMoney();
      }
    }
  },
  drawings: (msg) => {
    cs.drawings = msg.lines;
    markEdited();
  },
  guide: (msg) => {
    // T-1835: Settings can start the guide in a game saved without one
    cs.guide = msg.guide;
    saves.dirty = true;
    sendMoney();
  },
  home: (msg) => {
    cs.home = msg.home ?? undefined;
    saves.dirty = true;
  },
  legacyAsked: () => {
    if (!cs.legacyAsked) {
      cs.legacyAsked = true;
      saves.dirty = true;
    }
  },
  typesAsked: () => {
    if (!cs.typesAsked) {
      cs.typesAsked = true;
      saves.dirty = true;
      void autosave(); // persist immediately so closing the tab soon after answering does not re-ask
    }
  },
  lineNotes: (msg) => {
    let added = false;
    for (const [id, v] of Object.entries(msg.notes)) if (!cs.lineNotes.has(id)) { cs.lineNotes.set(id, v); added = true; }
    if (added) {
      saves.dirty = true;
      sendMoney();
    }
  },
  chargeShares: (msg) => {
    // T-531: move a paid edit's charge from "" to the regions it was spent in
    const c = heldCharges.get(msg.seq);
    heldCharges.delete(msg.seq);
    if (c) {
      const move = (shares: [string, number][], v: number, k: "build" | "trains") => {
        if (!v || !shares.length) return;
        for (const x of regionEntries("", c.day, c.hour)) x[k] -= v;
        for (const [z, s] of shares) for (const x of regionEntries(z, c.day, c.hour)) x[k] += v * s;
      };
      move(msg.build, c.build, "build");
      move(msg.trains, c.trains, "trains");
      saves.dirty = true;
      sendMoney();
    }
  },
  riders: (msg) => {
    // a new demand result: the boarding account follows it (T-164), a few lines at a time, one
    // kind of day's riders a message (T-260)
    // an empty one clears the kind (an away day's once none is near, T-264)
    if (peakC[msg.day] && msg.packed.length >= PERIODS.length) peakC[msg.day] = strengths(msg.packed.subarray(0, PERIODS.length));
    cs.api!.set_riders(msg.packed, msg.day);
    if (msg.arrive) cs.api!.set_arrivals(msg.arrive, msg.day);
    stepBoarding();
  },
  trafficWidths: takeTrafficWidths,
  transfers: (msg) => {
    // T-554: when riders changing lines reach their next platform; the account is unchanged.
    // T-1810: the same transfers again change nothing drawn, and while new riders are still being
    // worked through, the step that finishes them sends the hour (a whole hour now would work out
    // every line left at once, ~0.5 s on shared New York)
    if (demandState.xferSet && sameNumbers(msg.packed, demandState.xferSet)) return;
    demandState.xferSet = msg.packed;
    cs.api!.set_transfers(msg.packed);
    if (cs.api!.boarding_step(0)) stepBoarding();
    else sendTrips(true);
  },
  flush: (msg) => {
    finalizeBeforeSave(msg.finalizeLine);
    void autosave().then(cloudFlush);
  },
  debugPanic: (msg) => {
    if (!import.meta.env.DEV) return;
    if (msg.when === "afterEdit") panicState.panicAfterEdit = true;
    else if (msg.when === "preview") panicState.panicOnPreview = true;
    else if (msg.when === "read") cs.api!.edge_polyline(0xffffffff, 0);
    else if (msg.when === "memory") cs.api!.debug_fill_memory();
    else panicNow();
  },
  debugCash: (msg) => {
    if (!import.meta.env.DEV) return;
    cs.api!.set_cash(msg.cash);
    if (msg.fleet) cs.api!.set_fleets(cs.api!.fleet_needed());
    sendMoney();
  },
  flipSide: (msg) => {
    // T-3297: every train, tram and bus to the other side, in place (ids kept); what changes is every figure, so
    // the game goes on as after a rebuilt model: the hour's accounts afresh, demand asked again
    cs.edited = true;
    const data = cs.api!.flip_right_hand();
    restart(gameNow(), "autosave", "sideSwitched");
    saves.dirty = true;
    send({ kind: "answer", seq: msg.seq, data }, [data.buffer]);
  },
  query: handleQuery,
  previewStation: (msg) => {
    const a = cs.api!;
    if (msg.at.kind === "brt" || msg.at.kind === "port") {
      const at = msg.at;
      const r = at.kind === "brt" ? a.preview_brt_station(at.x, at.y, at.heading) : a.preview_port(at.x, at.y, at.bx, at.by);
      send({ kind: "stationCheck", seq: msg.seq, ok: r === 0, issues: r === 0 ? [] : issues(), cost: r === 0 ? a.station_cost() : 0 });
      return;
    }
    const at = msg.at as StationAt;
    a.set_station_one(at.one ? new Float64Array([at.one.x, at.one.y]) : new Float64Array(0));
    const p = at.pick;
    // T-5163, T-5253: single combined WASM check+pick for edge hover previews (returns pick rows even when refused)
    if (at.kind === "edge" && p) {
      const res = a.preview_station_pick(at.edge, at.x, at.y, msg.platform, p.template, p.count, p.x, p.y);
      const ok = res.length > 0 && res[0] === 1;
      const pick = res.length > 1 ? stationPickLocal(res.subarray(1)) : undefined;
      send({ kind: "stationCheck", seq: msg.seq, ok, issues: ok ? [] : issues(), cost: 0, ...(pick ? { pick } : {}), ...previewShape(a) });
      return;
    }
    const r = at.kind === "node" ? (p ? a.preview_station_as(1, at.node, 0, 0, msg.platform, p.template, p.count, p.x, p.y) : a.preview_station(1, at.node, 0, 0, msg.platform))
      : at.kind === "edge" ? a.preview_station(STATION_KIND, at.edge, at.x, at.y, msg.platform)
      : a.preview_free_station(freeEnds(a, at), at.tracks, msg.platform);
    const shape = at.kind === "edge" ? previewShape(a) : {};
    let drawn: { rails: Float32Array[]; offs: Float64Array } | undefined;
    if (at.kind === "free" && r === 0) {
      const rails: Float32Array[] = [];
      for (const pr of railsByPiece(a.preview_rails()).values()) {
        const ord = pr.order.length === pr.tracks.length ? pr.order : pr.tracks.map((_, k) => k);
        for (const idx of ord) rails.push(planeToLocal(pr.tracks[idx]));
      }
      if (rails.length) drawn = { rails, offs: a.preview_slot_offs() };
    }
    send({ kind: "stationCheck", seq: msg.seq, ok: r === 0, issues: r === 0 ? [] : issues(), cost: r === 0 ? a.station_cost() : 0, ...shape, ...(drawn ? { drawn, anchor: anchor().version } : {}) });
  },
  previewNode: handlePreviewMove,
  previewNodes: handlePreviewMove,
  preview: handlePreviewTrack,
  previewEdge: handlePreviewTrack,
  epoch: (msg) => {
    if (msg.epoch !== cs.epoch) {
      cs.epoch = msg.epoch;
      turnHour();
    }
  },
  wholeState: () => {
    // the client could not take a state as changes to the last (T-1029)
    postWhole();
    if (cs.api) sendState();
  },
  diagram: (msg) => {
    postCfg.diagramOn = msg.on;
    postCfg.diagramWhole = !!msg.whole;
    if (postCfg.diagramOn && cs.api) postDiagram();
  },
  diagramCut: (msg) => {
    const cities = msg.cities.filter((c) => c === NO_CITIES || isCity(c));
    if (cities.join() !== cs.diagramCities.join()) { cs.diagramCities = cities; markEdited(); }
    cs.diagramInside = { stations: new Set(msg.stations), stops: new Set(msg.stops) };
    if (postCfg.diagramOn && cs.api) postDiagram();
  },
  anchor: (msg) => {
    // the view travelled far (T-307): every drawn position again, relative to the new anchor
    const a = askedAnchor(msg, anchor(), cs.anchorAhead);
    if (a) {
      cs.timing = {};
      cs.anchorAhead = a.version - msg.version;
      setAnchor(a);
      redrawNetwork();
    }
  },
};

async function handleMessage(msg: ToClock) {
  if (!cs.api) return;
  if (settle()) sendMoney();
  // an edit's new departures start now; trains already running keep their places (T-206)
  cs.api.set_now(gameNow());
  const fn = MESSAGE_HANDLERS[msg.kind] as ((m: ToClock) => void | Promise<void>) | undefined;
  if (fn) await fn(msg);
  // (a preview may move the seam: the network follows it)
  if (cs.api && !cs.midLoad && followSeam()) sendState();
}

/** A node drag's preview (`TrackApi.preview_move_node`, T-093): every edge at the node, its
 * vertices and sim-drawn rails one after another, separated by -1 speeds. */
function sendNodePreview(seq: number, out: Float64Array) {
  const a = cs.api!;
  const ok = out[0] === 1, n = out[2];
  const verts: number[] = [], pts: number[] = [];
  let i = 3;
  for (let e = 0; e < n; e++) {
    const nv = out[i++];
    for (let k = 0; k < nv; k++, i += 4) verts.push(...packLocal(out[i], out[i + 1]), out[i + 2], out[i + 3]);
    const np = out[i++];
    for (let k = 0; k < np; k++, i += 3) pts.push(...packLocal(out[i], out[i + 1]), out[i + 2]);
  }
  const v = new Float64Array(verts), p = new Float32Array(pts);
  const speeds = a.preview_render_speeds();
  if (speeds.length !== Math.max(0, p.length / 3 - 1)) throw new Error("Preview speed/point length mismatch");
  const lanes = a.preview_render_lanes();
  if (lanes.length !== speeds.length) throw new Error("Preview lane/speed length mismatch");
  const marks = previewMarkRows(a.preview_marks());
  const member = a.preview_member();
  send({ kind: "preview", seq, ok, cost: out[1], lengthM: 0, mult: 0, issues: ok ? [] : issues(), verts: v, pts: p, speeds, lanes, ...(member ? { member: true as const } : {}), anchor: anchor().version, marks }, [v.buffer, p.buffer, speeds.buffer, lanes.buffer, marks.buffer]);
}

// T-2710: the script has loaded (every import with it); the page posts its held messages on this
send({ kind: "booted" });

/** T-3963: `TrackApi::preview_station_pick` rows with each track's platform ends in local units (8 numbers a track after header: ends, way, state, offset, face). */
function stationPickLocal(v: Float64Array): number[] | undefined {
  if (v.length < STATION_PICK_HEADER) return undefined;
  const out = Array.from(v);
  for (let k = STATION_PICK_HEADER; k + STATION_PICK_STRIDE - 1 < out.length; k += STATION_PICK_STRIDE) {
    [out[k], out[k + 1]] = packLocal(out[k], out[k + 1]);
    [out[k + 2], out[k + 3]] = packLocal(out[k + 2], out[k + 3]);
  }
  return out;
}

/** `TrackApi::preview_boxes` and `preview_island` of the preview just tried, in local units; no boxes where any of
 * their lines is missing, as their rows are counted box by box. */
function previewShape(a: NonNullable<typeof cs.api>): { boxes?: PreviewBox[]; island?: number[] } {
  const v = a.preview_boxes(), boxes: PreviewBox[] = [];
  let first = 0;
  for (let i = 0; i + STATION_BOX_HEADER <= v.length; ) {
    const [edge, plat, rows, left, right, len] = v.subarray(i, i + STATION_BOX_HEADER);
    const wl = platformWayLocal(v.subarray(i + STATION_BOX_HEADER, i + STATION_BOX_HEADER + len));
    if (!wl) return {};
    boxes.push({ edge, plat, first, rows, left, right, at: wl.wayAt, way: wl.way });
    first += rows;
    i += STATION_BOX_HEADER + len;
  }
  const island = a.preview_island();
  return { ...(boxes.length ? { boxes } : {}), ...(island.length ? { island: Array.from(island) } : {}) };
}

/** T-5770: convert `TrackApi::platform_way` (world frame) to `2 * PLATFORM_POINTS` local `(dx, dy)` offsets from the station's middle, plus that middle `[mx, my]` in local units. */
function platformWayLocal(raw: Float64Array): { way: Float32Array; wayAt: [number, number] } | undefined {
  const ptBase = 1 + Math.round(raw[0] ?? 0) * PLATFORM_WAY_STRIDE;
  if (raw.length <= ptBase + 1) return undefined;
  // T-5827: offsets from a point of the way itself, as world positions (millions of m) lose 0.5 m in float32
  const cx = raw[ptBase], cy = raw[ptBase + 1];
  const wl = platformWayLine(raw, cx, cy, mercK(cy))?.line;
  if (!wl) return undefined;
  const midIdx = ((PLATFORM_POINTS - 1) >> 1) * 2;
  const [mx, my] = packLocal(cx + wl[midIdx], cy + wl[midIdx + 1]);
  const out = new Float32Array(wl.length);
  for (let i = 0; i < wl.length; i += 2) {
    const [qx, qy] = packLocal(cx + wl[i], cy + wl[i + 1]);
    out[i] = qx - mx;
    out[i + 1] = qy - my;
  }
  return { way: out, wayAt: [mx, my] };
}
