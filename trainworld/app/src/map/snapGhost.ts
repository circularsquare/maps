import type { ClockClient } from "../workers/clockClient";
import type { Spot } from "./toolParts";

/** A fit can finish after the pointer has moved onto another piece of track. */
export interface SnapPoint {
  px: number;
  py: number;
  lng: number;
  lat: number;
  at: Spot | null;
}

type GhostKind = "route" | "line" | "red" | "none";

export class SnapGhost {
  shown: { kind: GhostKind; seq: number; why: string } | null = null;
  previewSeq = 0;
  private droppedThrough = 0;

  // Only a finished answer sets the age. A temporary line can yield to a price
  // still coming, but the same line left after a failed fit cannot.
  display(kind: GhostKind, seq = this.shown?.seq ?? 0, why = "") {
    this.shown = { kind, seq, why };
  }

  acceptPrice(seq: number) {
    if (this.previewSeq === seq) this.previewSeq = 0;
    if (seq <= this.droppedThrough || (this.shown && seq < this.shown.seq)) return false;
    this.display("route", seq);
    return true;
  }

  drop(seq: number, client: ClockClient) {
    this.droppedThrough = seq;
    if (this.previewSeq) client.dropPreview();
    this.previewSeq = 0;
    this.shown = null;
  }
}
