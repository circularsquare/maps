// Reactive game-state feeds pushed to the clock worker (extracted from clockClient.ts, T-5109): clock ticks, boarding
// riders, platform transfers and demand's costs. Money, points and stars the worker works out itself (game/demandFeed.ts).

import { effect, signal } from "@preact/signals";
import { clock } from "./clock";
import { AWAY_DAY, awaySoon, BACK_DAY, DAY_KINDS, OUT_DAY, rushSoon } from "./days";
import { demandByDay, demandView, platformTransfers } from "./demand";
import { packArrivals, packRiders } from "./boarding";
import { setDemandCostsSink } from "./openedZones";
import type { ToClock } from "../workers/protocol";
import { laterTask } from "../workers/yieldNow";

export function attachClockFeeds(
  post: (msg: ToClock, transfer?: Transferable[]) => void,
  getGameStamp: () => number,
): { sendClock: () => void; forgetSent: () => void; resendFigures: () => void } {
  setDemandCostsSink((costs) => post({ kind: "demandCosts", costs }));
  // The worker settles money up to the time reported here (T-028, T-284): told each time the clock is set, paused,
  // resumed or sped up, and when it asks ("clockAsk").
  const sendClock = () => post({ kind: "clock", t: clock.now(), rate: clock.ticking ? clock.rate() : 0, at: performance.timeOrigin + performance.now(), game: getGameStamp() });
  clock.onChange(sendClock);
  sendClock();
  // T-2848: bumped after a rebuild, which cleared the worker's riders for a network that gets no new solve
  const resend = signal(0);
  // the view each kind of day's riders were last sent from; the same view is not sent again (T-1209)
  let ridersSent: unknown[] = [];
  // T-715: a load clears the worker's riders; the next round sends them again even when they match the last game's
  const forgetSent = () => { laterTask("clockRiders", null); ridersSent = []; };
  // Demand's riders for the boarding account (T-164): each new result, every kind of day's
  // (T-260); a train reads those of the day whose timetable it runs, a platform the hour's.
  effect(() => {
    // T-264, T-1373: a superholiday's days only while one is soon; an empty message clears them,
    // so the account reads the ordinary day's (track/boarding.rs `kind`)
    void resend.value;
    const soon = awaySoon.value, rush = rushSoon.value;
    const days = demandByDay.value.slice(0, DAY_KINDS.length);
    const game = getGameStamp();
    laterTask("clockRiders", () => {
      if (getGameStamp() !== game) return;
      days.forEach((d0, day) => {
        const own = day === AWAY_DAY ? soon : day === OUT_DAY || day === BACK_DAY ? rush : null;
        const d = own === false ? { view: null } : d0;
        if (own !== null && !d.view) {
          if (ridersSent[day]) post({ kind: "riders", packed: new Float32Array(0), day });
          ridersSent[day] = null;
          return;
        }
        if (d.view && d.view === ridersSent[day]) return;
        ridersSent[day] = d.view;
        const packed = d.view ? packRiders(d.view) : null;
        // T-1255: with the riders who come to the platforms
        const arrive = packed && d.view ? packArrivals(d.view) : null;
        if (packed) post({ kind: "riders", packed, day, ...(arrive ? { arrive } : {}) }, arrive ? [packed.buffer, arrive.buffer] : [packed.buffer]);
      });
    });
  });
  // T-554: the changes between platforms of the solve shown, for when changing riders reach
  // their next platform; one question at a time, asked again if the view moved on meanwhile
  let xferAsked: unknown = null, xferBusy = false;
  const askTransfers = () => {
    const dv = demandView.peek();
    if (xferBusy || !dv || dv === xferAsked) return;
    xferBusy = true;
    xferAsked = dv;
    void platformTransfers().catch(() => null).then((packed) => {
      xferBusy = false;
      // a copy: the answer is cached for other askers of the same round
      if (packed) {
        const own = packed.slice();
        post({ kind: "transfers", packed: own }, [own.buffer]);
      } else xferAsked = null;
      if (demandView.peek() !== dv) askTransfers();
    });
  };
  effect(() => {
    void resend.value;
    if (demandView.value) askTransfers();
  });
  const resendFigures = () => { xferAsked = null; resend.value++; };
  return { sendClock, forgetSent, resendFigures };
}
