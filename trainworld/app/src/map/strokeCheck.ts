// T-7650: on some computers the simplified copies and the gathered buffer (rendererStrokes.ts `pickStrokes`) come out
// empty, with no error, and track and lines vanish. The rule: a set drawn from those that paints nothing is drawn once
// more, in the same view, from the network's own buffers; if that paints, that view keeps to those, and once a second
// view fails the page uses only those (one failure can be a healthy computer's, where a view only grazes the network).
// The card is asked whether anything was painted (an occlusion query), which is answered a frame or more later.

export type StrokeSet = "track" | "lines";
/** draws `draw`, asking whether it paints anything of `set` */
export type Around = (set: StrokeSet, draw: () => void) => void;

/** an answer that hasn't come by then is given up, so that a paused map goes back to sleep */
export const ANSWER_WAIT_MS = 1000;

export class StrokeCheck {
  private pending: { queries: Map<StrokeSet, WebGLQuery[]>; since: number; whole: boolean; view: string } | null = null;
  /** the one view whose second buffers failed so far, and the sets that did */
  private failed: { view: string; sets: Set<StrokeSet> } | null = null;

  /** `wholeOnly`: the second buffers failed in two views of this page, which outlasts a lost context */
  constructor(private gl: WebGL2RenderingContext, public wholeOnly = false) {}

  /** An answer is still to come: the map needs another frame to read it. */
  get waiting() {
    return !!this.pending;
  }

  /** `set` is known to fail in `view` (its zoom and centre): drawn from the network's own buffers. */
  fails(set: StrokeSet, view: string) {
    return this.wholeOnly || (this.failed?.view === view && this.failed.sets.has(set));
  }

  /** Ask about `sets` in the redraw of `view` that starts now, `whole` when it draws them from the network's own buffers. */
  ask(sets: readonly StrokeSet[], whole: boolean, view: string, now: number): Around {
    this.drop();
    const gl = this.gl, queries = new Map<StrokeSet, WebGLQuery[]>();
    return (set, draw) => {
      const q = sets.includes(set) ? gl.createQuery() : null;
      if (!q) return draw();
      let drawn = false;
      gl.beginQuery(gl.ANY_SAMPLES_PASSED_CONSERVATIVE, q);
      try {
        draw();
        drawn = true;
      } finally {
        gl.endQuery(gl.ANY_SAMPLES_PASSED_CONSERVATIVE);
        if (!drawn) gl.deleteQuery(q);
      }
      queries.set(set, [...(queries.get(set) ?? []), q]);
      this.pending = { queries, since: now, whole, view };
    };
  }

  /** The sets to draw again from the network's own buffers, or null. Asked at every draw of the map; `moved`: its
   * picture is about to be drawn anew anyway, so an answer about the last one says nothing. */
  answer(moved: boolean, now: number): StrokeSet[] | null {
    const p = this.pending, gl = this.gl;
    if (!p) return null;
    if (moved || gl.isContextLost()) return this.drop();
    if (![...p.queries.values()].flat().every((q) => gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)))
      return now - p.since > ANSWER_WAIT_MS ? this.drop() : null;
    const empty = [...p.queries].filter(([, qs]) => !qs.some((q) => gl.getQueryParameter(q, gl.QUERY_RESULT))).map(([set]) => set);
    this.drop();
    if (!p.whole) return empty.length ? empty : null;
    const sets = [...p.queries.keys()].filter((set) => !empty.includes(set));
    if (!sets.length) return null;
    if (this.failed && this.failed.view !== p.view) this.wholeOnly = true;
    else this.failed = { view: p.view, sets: new Set([...(this.failed?.sets ?? []), ...sets]) };
    return null;
  }

  private drop() {
    for (const q of [...(this.pending?.queries.values() ?? [])].flat()) this.gl.deleteQuery(q);
    this.pending = null;
    return null;
  }
}
