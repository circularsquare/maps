let ctx: CanvasRenderingContext2D | null | undefined;

/** The width of `text` in the page's font, px, without a layout. */
export function textWidth(text: string, px = 12, weight = 400): number {
  if (ctx === undefined) ctx = document.createElement("canvas").getContext("2d");
  if (!ctx) return text.length * px * 0.55;
  // i18n-ignore
  ctx.font = `${weight} ${px}px ${getComputedStyle(document.body).fontFamily || '"Nunito", sans-serif'}`;
  return ctx.measureText(text).width;
}
