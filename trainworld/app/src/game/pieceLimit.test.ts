// docs/ui-building.md "The Select tool"
import { keptLimit } from "./pieceLimit";
import { limitCap, TRACK_SPECS } from "./trackKinds";

function kept(k: "regular" | "tram" | "streetTram", kmh: number, want: number) {
  const got = keptLimit(kmh, limitCap({ kind: TRACK_SPECS[k].id }));
  if (got !== want) throw new Error(`${k} asked ${kmh}: got ${got}, want ${want}`);
}

// street tram track keeps a limit up to tram track's 75, over its own 60 at grade
kept("streetTram", 70, 70);
kept("streetTram", 80, 0);
kept("tram", 70, 70);
kept("tram", 80, 0);
kept("regular", 150, 150);
kept("regular", 160, 0);
kept("regular", 0, 0);
kept("regular", 20, 40);
