// T-4617: a country's touching and nearest countries (game/countryNear.ts), off the main thread; the worker ends with
// its answer.
import { nearCountries, type NearAsk } from "../game/countryNear";

self.onmessage = (e: MessageEvent<NearAsk>) => {
  (self as unknown as Worker).postMessage(nearCountries(e.data));
};
