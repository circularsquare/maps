// T-5907: the shade's clear shapes as triangles (map/shadeMesh.ts) off the main thread: a zone's own boundary
// can hold tens of thousands of vertices.
import { shadeMesh, type Poly, type ShadeMesh } from "../map/shadeMesh";

export type ShadeMeshIn = { key: string; polys: Poly[] };
export type ShadeMeshOut = { key: string; mesh: ShadeMesh };

self.onmessage = (e: MessageEvent<ShadeMeshIn>) => {
  const mesh = shadeMesh(e.data.polys);
  (self as unknown as Worker).postMessage({ key: e.data.key, mesh } satisfies ShadeMeshOut, [mesh.xy.buffer, mesh.index.buffer]);
};
