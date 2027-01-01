// The isochrone map's pixels (map/travelPicture.ts) off the main thread. It keeps nothing between messages.
import { travelDrawings, type TravelDrawing } from "../map/travelPicture";

export type TravelDrawIn = { [K in TravelDrawing]: { id: number; kind: K; job: Parameters<(typeof travelDrawings)[K]>[0] } }[TravelDrawing];
export type TravelDrawOut = { id: number; drawn: ReturnType<(typeof travelDrawings)[TravelDrawing]> };

self.onmessage = ({ data }: MessageEvent<TravelDrawIn>) => {
  const drawn = data.kind === "picture" ? travelDrawings.picture(data.job) : travelDrawings.edge(data.job);
  (self as unknown as Worker).postMessage({ id: data.id, drawn } satisfies TravelDrawOut, Object.values(drawn).map(a => a.buffer));
};
