// The diagram's painters drawing into an SVG file (docs/ui-diagram.md "The button and key M"): the part of a 2D context they
// use, each call written as an element. Every coordinate and width is written in the picture's px, already transformed.

/** What the diagram's painters may draw with; what a painter needs beyond this is added here and to `SvgContext`.
 * `group` starts a named group of elements in a file, and a canvas has none. */
export type PaintContext = Pick<CanvasRenderingContext2D,
  | "setTransform" | "save" | "restore" | "globalAlpha" | "fillStyle" | "strokeStyle"
  | "lineWidth" | "lineCap" | "lineJoin" | "setLineDash" | "lineDashOffset"
  | "beginPath" | "moveTo" | "lineTo" | "arc" | "roundRect" | "fillRect" | "stroke" | "fill"
  | "font" | "textAlign" | "textBaseline" | "fillText" | "strokeText"
> & { group?: (id: string) => void };

/** a Path2D can't be read back, so what each was made from */
const sources = new WeakMap<Path2D, Float64Array | string>();

/** a Path2D an SVG can hold too, from an SVG path of M, L and Z, or from commands: 0 move to x, y; 1 line to x, y; 2 a
 * quadratic through cx, cy to x, y */
export function toPath(c: Float64Array | string): Path2D {
  const p = typeof c === "string" ? new Path2D(c) : new Path2D();
  if (typeof c !== "string") trace(c, p);
  sources.set(p, c);
  return p;
}

function trace(c: Float64Array, to: Pick<Path2D, "moveTo" | "lineTo" | "quadraticCurveTo">): void {
  for (let i = 0; i < c.length; ) {
    const op = c[i];
    if (op === 2) to.quadraticCurveTo(c[i + 1], c[i + 2], c[i + 3], c[i + 4]), (i += 5);
    else (op ? to.lineTo(c[i + 1], c[i + 2]) : to.moveTo(c[i + 1], c[i + 2])), (i += 3);
  }
}

const num = (v: number) => String(Math.round(v * 100) / 100);
const ENTITY: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" };
/** control characters can't be in an XML file at all, escaped or not */
// eslint-disable-next-line no-control-regex
const escape = (s: string) => s.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\ufffe\uffff]/g, "").replace(/[&<>"]/g, (c) => ENTITY[c]);

const unsupported = (what: string): never => { throw new Error(`the diagram's SVG has no ${what}`); };
const colour = (c: string | CanvasGradient | CanvasPattern) => (typeof c === "string" ? escape(c) : unsupported("gradients"));

/** the file's own caps and joins, left off the elements that have them */
const FILE_CAP = "round", FILE_JOIN = "round";

export class SvgContext implements PaintContext {
  globalAlpha = 1;
  fillStyle: string | CanvasGradient | CanvasPattern = "#000000";
  strokeStyle: string | CanvasGradient | CanvasPattern = "#000000";
  lineWidth = 1;
  lineCap: CanvasLineCap = "butt";
  lineJoin: CanvasLineJoin = "miter";
  lineDashOffset = 0;
  font = "10px sans-serif";
  textAlign: CanvasTextAlign = "start";
  textBaseline: CanvasTextBaseline = "alphabetic";
  private dash: number[] = [];
  /** px a unit across, px a unit down (negative where y is north), and the origin's place */
  private at: readonly [number, number, number, number] = [1, 1, 0, 0];
  private saved: Partial<SvgContext>[] = [];
  private path = "";
  private x = NaN;
  private y = NaN;
  private out: string[] = [];
  private family = "";
  private grouped = false;

  /** `middle`: how far below a font's middle its baseline is, in ems. Inkscape and others don't read an SVG's
   * `dominant-baseline`, so every text is placed by its baseline. */
  constructor(private w: number, private h: number, private middle: number) {}

  setTransform(a?: number | DOMMatrix2DInit, b = 0, c = 0, d = 1, e = 0, f = 0): void {
    // one width for a stroke both ways
    if (typeof a !== "number" || b || c || Math.abs(Math.abs(a) - Math.abs(d)) > 1e-9 * Math.abs(a)) return unsupported("turned or stretched transforms");
    this.at = [a, d, e, f];
  }

  save(): void {
    const { globalAlpha, fillStyle, strokeStyle, lineWidth, lineCap, lineJoin, lineDashOffset, font, textAlign, textBaseline } = this;
    this.saved.push({ globalAlpha, fillStyle, strokeStyle, lineWidth, lineCap, lineJoin, lineDashOffset, font, textAlign, textBaseline, ...({ dash: this.dash, at: this.at } as object) });
  }

  restore(): void {
    Object.assign(this, this.saved.pop());
  }

  setLineDash(dash: Iterable<number>): void {
    this.dash = [...dash];
  }

  group(id: string): void {
    this.out.push(`${this.grouped ? "</g>\n" : ""}<g id="${escape(id)}">\n`);
    this.grouped = true;
  }

  beginPath(): void {
    this.path = "";
  }

  moveTo(x: number, y: number): void {
    (this.x = this.px(x)), (this.y = this.py(y));
    this.path += `M${num(this.x)} ${num(this.y)}`;
  }

  lineTo(x: number, y: number): void {
    const X = this.px(x), Y = this.py(y);
    // a dot is a line too short to see with round caps: it keeps a length, as some programs drop a line of none
    const dot = (X !== this.x || Y !== this.y) && num(X) === num(this.x) && num(Y) === num(this.y);
    this.path += `L${num(dot ? X + 0.01 : X)} ${num(Y)}`;
    (this.x = X), (this.y = Y);
  }

  quadraticCurveTo(cx: number, cy: number, x: number, y: number): void {
    (this.x = this.px(x)), (this.y = this.py(y));
    this.path += `Q${num(this.px(cx))} ${num(this.py(cy))} ${num(this.x)} ${num(this.y)}`;
  }

  /** whole circles, on their own or from a move to their right-hand end */
  arc(x: number, y: number, r: number, from: number, to: number): void {
    if (from !== 0 || to !== 2 * Math.PI) unsupported("part circles");
    if (!this.path) this.moveTo(x + r, y);
    else if (Math.hypot(this.x - this.px(x + r), this.y - this.py(y)) > 0.01) unsupported("circles joined to a line");
    const R = num(this.size(r));
    this.path += `A${R} ${R} 0 1 0 ${num(this.px(x - r))} ${num(this.y)}A${R} ${R} 0 1 0 ${num(this.x)} ${num(this.y)}Z`;
  }

  roundRect(x: number, y: number, w: number, h: number, radii?: unknown): void {
    if (typeof radii !== "number") return unsupported("corners of different radii");
    const [x0, x1] = [this.px(x), this.px(x + w)].sort((a, b) => a - b), [y0, y1] = [this.py(y), this.py(y + h)].sort((a, b) => a - b);
    const r = Math.min(this.size(radii), (x1 - x0) / 2, (y1 - y0) / 2), R = num(r);
    const to = (X: number, Y: number) => `A${R} ${R} 0 0 1 ${num(X)} ${num(Y)}`;
    this.path += `M${num(x0 + r)} ${num(y0)}H${num(x1 - r)}${to(x1, y0 + r)}V${num(y1 - r)}${to(x1 - r, y1)}H${num(x0 + r)}${to(x0, y1 - r)}V${num(y0 + r)}${to(x0 + r, y0)}Z`;
  }

  fillRect(x: number, y: number, w: number, h: number): void {
    const X = [this.px(x), this.px(x + w)], Y = [this.py(y), this.py(y + h)];
    this.out.push(`<rect x="${num(Math.min(...X))}" y="${num(Math.min(...Y))}" width="${num(Math.abs(X[1] - X[0]))}" height="${num(Math.abs(Y[1] - Y[0]))}"${this.filled()}/>\n`);
  }

  stroke(path?: Path2D): void {
    const d = this.commands(path);
    if (d) this.out.push(`<path d="${d}"${this.stroked()}/>\n`);
  }

  fill(path?: Path2D | CanvasFillRule, rule?: CanvasFillRule): void {
    const own = typeof path !== "object", d = this.commands(own ? undefined : path);
    if (d) this.out.push(`<path d="${d}"${this.filled()}${(own ? path : rule) === "evenodd" ? ' fill-rule="evenodd"' : ""}/>\n`);
  }

  fillText(text: string, x: number, y: number, maxWidth?: number): void {
    this.text(text, x, y, this.filled(), maxWidth);
  }

  strokeText(text: string, x: number, y: number, maxWidth?: number): void {
    this.text(text, x, y, this.stroked(), maxWidth);
  }

  /** the whole file, in pieces */
  file(): string[] {
    return [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${this.w}" height="${this.h}" viewBox="0 0 ${this.w} ${this.h}"${this.family ? ` font-family="${escape(this.family)}"` : ""} stroke-linecap="${FILE_CAP}" stroke-linejoin="${FILE_JOIN}">\n`,
      ...this.out,
      `${this.grouped ? "</g>\n" : ""}</svg>\n`,
    ];
  }

  private px(x: number) { return this.at[0] * x + this.at[2]; }
  private py(y: number) { return this.at[1] * y + this.at[3]; }
  private size(v: number) { return Math.abs(this.at[0]) * v; }

  private commands(p?: Path2D): string {
    if (!p) return this.path;
    const c = sources.get(p);
    if (c === undefined) return unsupported("path not made by toPath");
    if (typeof c === "string") {
      if (!/^[MLZ\d. -]*$/.test(c)) unsupported("path commands but M, L and Z");
      return c.replace(/(-?[\d.]+) (-?[\d.]+)/g, (_, x, y) => `${num(this.px(+x))} ${num(this.py(+y))}`);
    }
    // the canvas's own path stays as it is when another is drawn
    const { path, x, y } = this;
    this.path = "";
    trace(c, this);
    const d = this.path;
    (this.path = path), (this.x = x), (this.y = y);
    return d;
  }

  private alpha(of: "fill" | "stroke") {
    return this.globalAlpha < 1 ? ` ${of}-opacity="${Math.round(this.globalAlpha * 1000) / 1000}"` : "";
  }

  private filled() { return ` fill="${colour(this.fillStyle)}"${this.alpha("fill")}`; }

  private stroked() {
    // a dash of no length is a dot, which some programs leave out
    const dash = this.dash.length ? ` stroke-dasharray="${this.dash.map((v) => num(Math.max(0.01, this.size(v)))).join(" ")}"${this.lineDashOffset ? ` stroke-dashoffset="${num(this.size(this.lineDashOffset))}"` : ""}` : "";
    return ` fill="none" stroke="${colour(this.strokeStyle)}" stroke-width="${num(this.size(this.lineWidth))}"${this.alpha("stroke")}`
      + (this.lineCap !== FILE_CAP ? ` stroke-linecap="${this.lineCap}"` : "") + (this.lineJoin !== FILE_JOIN ? ` stroke-linejoin="${this.lineJoin}"` : "") + dash;
  }

  private text(text: string, x: number, y: number, paint: string, maxWidth?: number): void {
    const font = /^(?:(\d+) )?([\d.]+)px (.+)$/.exec(this.font);
    if (!font || maxWidth !== undefined) return unsupported(`text in ${this.font} or squeezed to a width`);
    const anchor = { left: "", center: ' text-anchor="middle"', right: ' text-anchor="end"', start: null, end: null }[this.textAlign];
    if (anchor === null) return unsupported("text set by its reading direction");
    if (this.textBaseline !== "middle" && this.textBaseline !== "alphabetic") return unsupported(`${this.textBaseline} text baseline`);
    const size = this.size(Number(font[2])), family = /\bsans-serif\b/.test(font[3]) ? font[3] : `${font[3]}, sans-serif`;
    this.family ||= family;
    this.out.push(`<text x="${num(this.px(x))}" y="${num(this.py(y) + (this.textBaseline === "middle" ? this.middle * size : 0))}" font-size="${num(size)}"`
      + `${font[1] ? ` font-weight="${font[1]}"` : ""}${family !== this.family ? ` font-family="${escape(family)}"` : ""}${anchor}${paint}>${escape(text)}</text>\n`);
  }
}
