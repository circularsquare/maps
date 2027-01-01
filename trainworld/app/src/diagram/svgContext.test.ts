// docs/ui-diagram.md "The button and key M"
import { SvgContext, toPath } from "./svgContext";

(globalThis as { Path2D?: unknown }).Path2D ??= class { moveTo() {} lineTo() {} quadraticCurveTo() {} };

function check(got: string, part: string) {
  if (!got.includes(part)) throw new Error(`no ${part} in ${got}`);
}
function drawn(draw: (c: SvgContext) => void) {
  const c = new SvgContext(100, 50, 0.3);
  draw(c);
  return c.file().join("");
}

const words = drawn((c) => {
  c.font = '700 20px "A&B"';
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.fillText('<a href="x">&\u0001', 10, 20);
});
check(words, '>&lt;a href=&quot;x&quot;&gt;&amp;</text>');
check(words, 'y="26" font-size="20" font-weight="700" text-anchor="middle"');
check(words, 'font-family="&quot;A&amp;B&quot;, sans-serif"');

// layout units, y north, 10 px each, as `paint` sets
const line = drawn((c) => {
  c.setTransform(10, 0, 0, -10, 50, 25);
  c.lineWidth = 0.5;
  c.stroke(toPath(Float64Array.of(0, 0, 0, 1, 1, 1, 2, 2, 1, 2, 0.1234)));
});
check(line, 'd="M50 25L60 15Q70 15 70 23.77"');
check(line, 'stroke-width="5"');

const dots = drawn((c) => {
  c.setTransform(10, 0, 0, -10, 0, 0);
  c.setLineDash([0, 2]);
  c.lineDashOffset = 1;
  c.moveTo(1, 1);
  c.lineTo(1.0001, 1);
  c.stroke();
});
check(dots, 'stroke-dasharray="0.01 20" stroke-dashoffset="10"');
check(dots, 'd="M10 -10L10.01 -10"');
console.log("svgContext ok");
