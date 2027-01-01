// docs/ui-building.md "Building by touch": the figures by a finger's waiting point keep off the bars.
import "../game/testBrowser";
const { placeMapTagRect } = await import("./labelLayout");

// measured at 390 x 844 with the track tool, in the map's px: the view rows, search, pencil, sky, note row, tool bar
const W = 390, H = 407;
const boxes = ([[9, 9, 241, 34], [9, 38, 303, 63], [9, 67, 226, 92], [9, 95, 34, 121], [9, 125, 34, 150], [261, 9, 381, 32],
  [9, 251, 381, 305], [9, 310, 381, 398]] as const).map(([l, t, r, b]) => ({ l, t, r, b }));
const TW = 158, TH = 48;

// every point of the map no bar covers
for (let px = 10; px <= W - 10; px += 10) {
  for (let py = 10; py < 251; py += 10) {
    if (boxes.some((b) => px > b.l && px < b.r && py > b.t && py < b.b)) continue;
    const avoid = [{ l: px - 22, t: py - 22, r: px + 22, b: py + 22 }, ...boxes];
    for (const above of [true, false]) {
      const [x, y] = placeMapTagRect(px, py, TW, TH, W, H, above, avoid);
      const hit = avoid.find((b) => x < b.r && x + TW > b.l && y < b.b && y + TH > b.t);
      if (hit) throw new Error(`figures for (${px}, ${py}) ${above ? "above" : "below"} at (${x}, ${y}) cover ${JSON.stringify(hit)}`);
    }
  }
}
// at 320 wide, measured, nothing is clear of every box: the figures still keep off the buttons
const small = (boxesAt: (readonly [number, number, number, number])[]) => boxesAt.map(([l, t, r, b]) => ({ l, t, r, b }));
const buttons = small([[155, 134, 297, 178]]);
const [x, y] = placeMapTagRect(195, 122, 148, 68, 320, 285, true,
  small([[9, 9, 201, 63], [9, 67, 303, 88], [9, 95, 226, 117], [9, 129, 311, 182], [9, 187, 311, 276]]), buttons);
if (buttons.some((b) => x < b.r && x + 148 > b.l && y < b.b && y + 68 > b.t)) throw new Error(`figures at (${x}, ${y}) cover the buttons`);
console.log("ok");
