import { dataUrl } from "../game/dataBase";
import { EARTH_R, makeFrame } from "../game/frame";
import { SHADES } from "../game/shades";
import { shade } from "../game/ui";
import { groundFetch } from "../workers/patientFetch";

const merc = makeFrame({ kind: "merc", lon: 0, lat: 0 });

// The same south-first runs as WorldWater::decode in track/cost.rs. Keep the edges
// rather than expanding the mask to a bitmap of the whole world.
async function readWater() {
  const response = await groundFetch(dataUrl("world.water"));
  if (!response.ok) throw new Error(String(response.status));
  const buffer = await response.arrayBuffer();
  const header = new DataView(buffer), bytes = new Uint8Array(buffer);
  const w = header.getUint32(4, true), h = header.getUint32(8, true), per = header.getUint32(12, true);
  if (header.getUint32(0) !== 0x54575731 || !per || w !== 360 * per || h !== 180 * per || w > 65535) throw new RangeError();
  let offset = 16;
  function gap() {
    let value = 0;
    for (let shift = 0; shift <= 14 && offset < bytes.length; shift += 7) {
      const b = bytes[offset++];
      value |= (b & 127) << shift;
      if (b < 128) return value;
    }
    throw new RangeError();
  }
  const rows = new Uint32Array(h + 1), edges = new Uint16Array(bytes.length);
  let at = 0;
  for (let r = 0; r < h; r++) {
    const n = gap();
    if (n % 2 || n > w + 1) throw new RangeError();
    let col = 0;
    for (let i = 0; i < n; i++) {
      col += gap();
      if (col > w) throw new RangeError();
      edges[at++] = col;
    }
    rows[r + 1] = at;
  }
  return { rows, edges, per, w };
}

let water: ReturnType<typeof readWater> | undefined;
export function regionWater() {
  return water ??= readWater().catch(error => {
    water = undefined;
    throw error;
  });
}

export function drawRegionWater(ctx: CanvasRenderingContext2D, mask: Awaited<ReturnType<typeof readWater>>,
  view: { x: number; y: number; scale: number }, ratio: number) {
  const { land, water } = SHADES[shade.peek()];
  const { rows, edges, per, w } = mask;
  const { width, height } = ctx.canvas;
  const scale = view.scale * ratio, cell = 2 * Math.PI * EARTH_R * scale / w;
  const left = view.x * ratio - w * cell / 2;
  ctx.save();
  ctx.resetTransform();
  ctx.fillStyle = water;
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = land;
  // Sample just the visible scanlines. Pixel-aligned spans leave no seams between rows.
  for (let y = 0; y < height; y++) {
    const lat = merc.toLonLat(0, (view.y * ratio - y - 0.5) / scale)[1];
    const r = Math.floor((lat + 90) * per);
    let x = Math.max(0, Math.round(left));
    for (let i = rows[r]; i <= rows[r + 1] && x < width; i += 2) {
      const end = i === rows[r + 1] ? w : edges[i];
      const right = Math.round(left + end * cell);
      if (right > x) ctx.fillRect(x, y, right - x, 1);
      if (i < rows[r + 1]) x = Math.max(0, Math.round(left + edges[i + 1] * cell));
    }
  }
  ctx.restore();
}
