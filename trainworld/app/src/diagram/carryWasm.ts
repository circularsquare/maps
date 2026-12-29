// Single WASM accessor for the schematic's solvers (sim/src/diagram.rs, T-2589): loaded once by diagram.worker.ts
// via `loadDiagramWasm()` and read synchronously by the solver modules via `diagramWasm()`.

export type DiagramWasm = typeof import("../wasm/track/sim");

let loaded: DiagramWasm | null = null;
let loading: Promise<DiagramWasm> | null = null;

export function loadDiagramWasm(): Promise<DiagramWasm> {
  if (loaded) return Promise.resolve(loaded);
  return (loading ??= import("../wasm/track/sim")
    .then(async (w) => {
      await w.default();
      loaded = w;
      return w;
    })
    .catch((e) => {
      loading = null;
      throw e;
    }));
}

export function diagramWasm(): DiagramWasm {
  if (!loaded) throw new Error("diagram WASM not loaded");
  return loaded;
}
