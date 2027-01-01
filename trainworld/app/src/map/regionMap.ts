import { CITIES, cityById, zoneBox, type City } from "../game/cities";
import { EARTH_R, makeFrame } from "../game/frame";
import { CLICK_PX } from "./dragBox";
import { placeNames } from "./labelLayout";
import { allPackedOutlines, coarseOutlinesNow, forEachRingXY, inOutline, onOutlinesUpdate, packedOutlinesNow, type PackedOutlines } from "./coarseOutlines";
import { canvasGesture, canvasPoint, type CanvasPoint as Point } from "./canvasGesture";
import { drawnRatio } from "./graphicsInfo";
import { drawRegionWater, regionWater } from "./regionWater";

const merc = makeFrame({ kind: "merc", lon: 0, lat: 0 });
const degree = EARTH_R * Math.PI / 180;
const half = 180 * degree;
const MARKER_RADIUS = 12, TOUCH_RADIUS = 20;
type View = { x: number; y: number; scale: number };
type Box = { k: number; left: number; right: number; top: number; bottom: number };
type Paint = {
  level: (city: City) => number;
  tip: (city: City) => string;
  tap?: (id: string) => void;
};
type Options = { colors: string[]; marked?: HTMLElement; openOn?: string[]; around?: string | null };

// The rings are split at the date line. Keep one narrow box, tested at both edges of the world.
function overlaps(b: Box, left: number, right: number) {
  return (b.left <= right && b.right >= left) || (b.right > half && b.right - 2 * half >= left);
}

function boxesOf(p: PackedOutlines | null) {
  const boxes = new Map<string, Box>();
  p?.ids.forEach((id, k) => {
    let w = Infinity, e = -Infinity, n = -Infinity, s = Infinity;
    for (let r = p.zoneRing[k]; r < p.zoneRing[k + 1]; r++) {
      forEachRingXY(p, r, (_, x, y) => {
        w = Math.min(w, x); e = Math.max(e, x);
        n = Math.max(n, y); s = Math.min(s, y);
      });
    }
    if (e - w > 180 * p.q) {
      w = Infinity; e = -Infinity;
      for (let r = p.zoneRing[k]; r < p.zoneRing[k + 1]; r++) {
        forEachRingXY(p, r, (_, x) => {
          if (x < 0) x += 360 * p.q;
          w = Math.min(w, x); e = Math.max(e, x);
        });
      }
    }
    if (w <= e) boxes.set(id, { k, left: w / p.q * degree, right: e / p.q * degree,
      top: -merc.fromLonLat(0, n / p.q)[1], bottom: -merc.fromLonLat(0, s / p.q)[1] });
  });
  return boxes;
}

export function regionMap(canvas: HTMLCanvasElement, { colors, marked, openOn, around }: Options) {
  // Fit the same extent before and after the full outlines arrive.
  const north = merc.fromLonLat(0, Math.max(...CITIES.map(c => zoneBox(c)[3])))[1];
  const south = merc.fromLonLat(0, Math.min(...CITIES.map(c => zoneBox(c)[1])))[1];
  const ctx = canvas.getContext("2d")!;
  const picture = document.createElement("canvas");
  const copy = picture.getContext("2d")!;
  let packed = packedOutlinesNow(), boxes = boxesOf(packed);
  let water: Awaited<ReturnType<typeof regionWater>> | undefined;
  // Interpolate every hundredth of a degree to avoid a logarithm per outline vertex.
  const ys = Float64Array.from({ length: 17801 }, (_, i) => -merc.fromLonLat(0, i / 100 - 89)[1]);
  let width = 0, height = 0, fit = 0, ratio = 1;
  let view: View = { x: 0, y: 0, scale: 0 }, drawn = view;
  let paint: Paint;
  let touch = false;
  const markers = Array.from(marked?.querySelectorAll<HTMLButtonElement>("[data-city]") ?? [], el => {
    const city = cityById(el.dataset.city!);
    const [mx, my] = merc.fromLonLat(...city.center);
    const label = el.firstElementChild as HTMLElement;
    return { city, el, mx, my, w: label.offsetWidth, h: label.offsetHeight };
  });
  // the first in line gets its name shown where two would overlap: the picked ones, not a neighbour's beside their dot
  let toName = markers;
  function project({ mx, my }: typeof markers[number]) {
    return { x: view.x + mx * view.scale, y: view.y - my * view.scale };
  }
  for (const marker of markers) {
    marker.el.onfocus = () => {
      const p = project(marker);
      if (Math.min(p.x, p.y, width - p.x, height - p.y) < MARKER_RADIUS) {
        move(p, { x: width / 2, y: height / 2 }, 1);
        drawRegions();
      }
    };
  }
  let timer = 0, frame = 0;
  const dots: (Point & { city: City; color: string })[] = [];
  const shapes: (Box & { city: City })[] = [];

  function drawRegions() {
    clearTimeout(timer);
    cancelAnimationFrame(frame);
    frame = 0;
    if (!width || !height) return;
    if (packed !== packedOutlinesNow()) {
      packed = packedOutlinesNow();
      boxes = boxesOf(packed);
    }
    const p = packed;
    const { x, y, scale } = drawn = view;
    const style = getComputedStyle(canvas);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = style.getPropertyValue(colors[0]);
    ctx.fillRect(0, 0, width, height);
    const borders = scale >= 1 / 2000 ? new Path2D() : null;
    dots.length = shapes.length = 0;
    if (marked) placeNames(toName, project, width, height);
    const groups = colors.map(() => [] as City[]);
    for (const city of CITIES) groups[paint.level(city)].push(city);
    groups.forEach((cities, i) => {
      const color = style.getPropertyValue(colors[i]);
      ctx.fillStyle = color;
      for (const city of cities) {
        const b = boxes.get(city.id);
        if (!p || !b || Math.max(b.right - b.left, b.bottom - b.top) * scale < 4) {
          const [mx, my] = merc.fromLonLat(...city.center);
          const dx = x + mx * scale, dy = y - my * scale;
          if (dx < -2 || dy < -2 || dx > width + 2 || dy > height + 2) continue;
          dots.push({ city, x: dx, y: dy, color });
          continue;
        }
        if (!overlaps(b, -x / scale, (width - x) / scale) || y + b.bottom * scale < 0 || y + b.top * scale > height) continue;
        shapes.push({ city, ...b });
        if (!i && !borders) continue;
        const path = new Path2D();
        for (let r = p.zoneRing[b.k]; r < p.zoneRing[b.k + 1]; r++) {
          let px = Infinity, py = Infinity;
          forEachRingXY(p, r, (_, lon, lat) => {
            const t = lat * 100 / p.q + 8900, j = Math.floor(t);
            const dx = x + lon * degree / p.q * scale;
            const dy = y + (ys[j] + (ys[j + 1] - ys[j]) * (t - j)) * scale;
            if ((dx - px) ** 2 + (dy - py) ** 2 < 0.7 ** 2) return;
            if (px === Infinity) path.moveTo(dx, dy);
            else path.lineTo(dx, dy);
            px = dx; py = dy;
          });
          path.closePath();
        }
        if (i) ctx.fill(path, "evenodd");
        borders?.addPath(path);
      }
    });
    if (borders) {
      ctx.strokeStyle = style.getPropertyValue("--bg");
      ctx.lineWidth = 0.5;
      ctx.stroke(borders);
    }
    if (water) {
      ctx.fillStyle = style.getPropertyValue("--region-water");
      drawRegionWater(ctx, water, view, ratio);
    }
    for (const dot of dots) {
      ctx.fillStyle = dot.color;
      ctx.beginPath();
      ctx.arc(dot.x, dot.y, 2, 0, 2 * Math.PI);
      ctx.fill();
    }
    copy.clearRect(0, 0, picture.width, picture.height);
    copy.drawImage(canvas, 0, 0);
  }

  function regionAt(x: number, y: number, radius = MARKER_RADIUS) {
    let best = radius ** 2, hit: City | undefined;
    for (const marker of markers) {
      const p = project(marker);
      const d = (x - p.x) ** 2 + (y - p.y) ** 2;
      if (d <= best) { best = d; hit = marker.city; }
    }
    if (hit) return hit;
    const factor = drawn.scale / view.scale;
    const dx = drawn.x + (x - view.x) * factor, dy = drawn.y + (y - view.y) * factor;
    let nearest: City | undefined, distance = (6 * factor) ** 2;
    if (!marked) for (const dot of dots) {
      const d = (dx - dot.x) ** 2 + (dy - dot.y) ** 2;
      if (d <= distance) { nearest = dot.city; distance = d; }
    }
    if (nearest) return nearest;
    const mx = (x - view.x) / view.scale, my = (y - view.y) / view.scale;
    for (let i = shapes.length - 1; i >= 0; i--) {
      const b = shapes[i];
      if (!overlaps(b, mx, mx) || my < b.top || my > b.bottom) continue;
      const g = coarseOutlinesNow().get(b.city.id);
      if (g && inOutline(b.city.id, g, ...merc.toLonLat(mx, -my))) return b.city;
    }
    return undefined;
  }

  function clamp(pos: number, size: number, lo: number, hi: number) {
    return hi - lo <= size ? (size - hi - lo) / 2 : Math.max(size - hi, Math.min(-lo, pos));
  }

  function move(from: Point, to: Point, zoom: number) {
    const scale = Math.min(1 / 300, Math.max(fit, view.scale * zoom));
    const factor = scale / view.scale;
    view = {
      scale,
      x: clamp(to.x + (view.x - from.x) * factor, width, -half * scale, half * scale),
      y: clamp(to.y + (view.y - from.y) * factor, height, -north * scale, -south * scale),
    };
  }

  function preview() {
    frame = 0;
    if (marked) placeNames(toName, project, width, height);
    const f = view.scale / drawn.scale;
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(picture, view.x - drawn.x * f, view.y - drawn.y * f, width * f, height * f);
  }

  function changed() {
    if (!frame) frame = requestAnimationFrame(preview);
    clearTimeout(timer);
    timer = window.setTimeout(drawRegions, 100);
  }

  function resize() {
    const old = { x: width / 2, y: height / 2 };
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    if (!width || !height) return;
    ratio = drawnRatio();
    canvas.width = picture.width = Math.round(width * ratio);
    canvas.height = picture.height = Math.round(height * ratio);
    const previous = fit;
    fit = Math.min(width / (2 * half), (height - 4) / (north - south));
    if (!previous) view = { scale: fit, x: 0, y: 0 };
    move(old, { x: width / 2, y: height / 2 }, previous ? fit / previous : 1);
    if (!previous && openOn) open(openOn);
    drawRegions();
  }

  /** The first view: the picked regions, else in a tall window the map's height (the whole world would be a thin band),
   * so only a slice of the world shows: the one round `around`, or round the middle marker. */
  function open(picked: string[]) {
    let x: number, y: number, scale: number;
    if (picked.length) {
      const bounds = picked.map(id => zoneBox(cityById(id)));
      const [left, bottom] = merc.fromLonLat(Math.min(...bounds.map(b => b[0])), Math.min(...bounds.map(b => b[1])));
      const [right, top] = merc.fromLonLat(Math.max(...bounds.map(b => b[2])), Math.max(...bounds.map(b => b[3])));
      x = (left + right) / 2; y = (top + bottom) / 2;
      scale = 0.9 * Math.min(width / (right - left), height / (top - bottom));
    } else if (height > width) {
      x = around ? merc.fromLonLat(...cityById(around).center)[0]
        : markers.map(m => m.mx).sort((a, b) => a - b)[markers.length >> 1];
      y = (north + south) / 2;
      scale = (height - 4) / (north - south);
    } else return;
    move({ x: view.x + x * fit, y: view.y - y * fit }, { x: width / 2, y: height / 2 }, scale / fit);
  }

  function hover({ x, y }: Point) {
    const city = regionAt(x, y);
    canvas.dataset.tip = city ? paint.tip(city) : "";
  }
  // tip.ts reads the tag from document capture, even on the first move off the sea.
  function beforeTip(e: PointerEvent) {
    if (e.target === canvas && !e.buttons && e.pointerType !== "touch") hover(canvasPoint(canvas, e));
  }
  window.addEventListener("pointerover", beforeTip, true);
  window.addEventListener("pointermove", beforeTip, true);
  const pointer = (e: PointerEvent) => { touch = e.pointerType === "touch"; };
  canvas.addEventListener("pointerdown", pointer);
  canvasGesture(canvas, {
    clickPx: CLICK_PX,
    tap: marked ? ({ x, y }) => {
      const city = regionAt(x, y, touch ? TOUCH_RADIUS : MARKER_RADIUS);
      if (city) paint.tap?.(city.id);
    } : undefined,
    down: hover,
    move(from, to, factor) {
      move(from, to, factor);
      changed();
    },
    leave() { canvas.dataset.tip = ""; },
  });
  canvas.onwheel = e => {
    e.preventDefault();
    const p = canvasPoint(canvas, e);
    move(p, p, Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.002)));
    changed();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  function redraw() {
    if (!frame) frame = requestAnimationFrame(drawRegions);
  }
  const unsubscribe = onOutlinesUpdate(redraw);
  void regionWater().then(mask => {
    if (!canvas.isConnected) return;
    water = mask;
    redraw();
  }, () => { /* The regions are usable without the background. */ });
  void allPackedOutlines();
  return {
    update(next: Paint) {
      paint = next;
      toName = [...markers].sort((a, b) => next.level(b.city) - next.level(a.city));
      drawRegions();
    },
    destroy() {
      window.removeEventListener("pointerover", beforeTip, true);
      window.removeEventListener("pointermove", beforeTip, true);
      canvas.removeEventListener("pointerdown", pointer);
      unsubscribe();
      observer.disconnect();
      clearTimeout(timer);
      cancelAnimationFrame(frame);
      width = height = 0;
      canvas.width = canvas.height = picture.width = picture.height = 0;
    },
  };
}
