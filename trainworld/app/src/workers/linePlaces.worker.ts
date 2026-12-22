// One layout of every line's places (linePlaces.ts), which ends this worker after it.
import { initSync, line_places } from "../wasm/track/sim";
import type { PlaceAsk, Placed } from "./linePlaces";

self.onmessage = (e: MessageEvent<PlaceAsk>) => {
  initSync({ module: e.data.module });
  const placed = line_places(e.data.rows, e.data.widths, e.data.riders);
  const out: Placed = { held: placed.held(), rows: placed.take_polylines(), places: placed.take_places() };
  (self as unknown as Worker).postMessage(out, [out.rows.buffer, out.places.buffer]);
};
