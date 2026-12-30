type Pen = CanvasRenderingContext2D;

const OUT = 2.4;
function shape(g: Pen, fill: string, edge: string | null | undefined, path: () => void, w = OUT) {
  g.beginPath(); path(); g.closePath();
  g.fillStyle = fill; g.fill();
  if (edge) { g.strokeStyle = edge; g.lineWidth = w; g.stroke(); }
}
const dot = (g: Pen, x: number, y: number, r: number, fill: string, edge?: string, w = 1.6) => shape(g, fill, edge, () => g.arc(x, y, r, 0, Math.PI * 2), w);
function line(g: Pen, colour: string, w: number, path: () => void) { g.beginPath(); path(); g.strokeStyle = colour; g.lineWidth = w; g.stroke(); }
function both(g: Pen, mx: number, fn: () => void) {
  fn();
  g.save(); g.translate(2 * mx, 0); g.scale(-1, 1); fn(); g.restore();
}
const band = (g: Pen, x: number, y: number, fill: string, edge: string) => {
  line(g, edge, 6, () => g.arc(x, y, 21, Math.PI * 1.17, Math.PI * 1.83));
  line(g, fill, 2.6, () => g.arc(x, y, 21, Math.PI * 1.17, Math.PI * 1.83));
};
function star(g: Pen, x: number, y: number, r: number, fill: string) {
  shape(g, fill, null, () => {
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + (i * Math.PI) / 5, q = i % 2 ? r * 0.48 : r;
      g[i ? "lineTo" : "moveTo"](x + Math.cos(a) * q, y + Math.sin(a) * q);
    }
  });
}

export const drawings = {
  cat(g, x, y) {
    band(g, x, y, "#f79fb8", "#c9607f");
    both(g, x, () => {
      shape(g, "#f79fb8", "#c9607f", () => {
        g.moveTo(x - 21, y - 11);
        g.quadraticCurveTo(x - 24, y - 26, x - 21.5, y - 35);
        g.quadraticCurveTo(x - 20, y - 39, x - 16.5, y - 36.5);
        g.quadraticCurveTo(x - 9, y - 31, x - 4, y - 21.5);
        g.quadraticCurveTo(x - 14, y - 19, x - 21, y - 11);
      });
      shape(g, "#ffe3ea", null, () => {
        g.moveTo(x - 18, y - 19);
        g.quadraticCurveTo(x - 19.5, y - 26, x - 18, y - 31.5);
        g.quadraticCurveTo(x - 13, y - 28, x - 10, y - 23.5);
        g.quadraticCurveTo(x - 14, y - 22, x - 18, y - 19);
      });
    });
  },
  flower(g, x, y) {
    line(g, "#5f9e5a", 5, () => g.arc(x, y + 1, 20.5, Math.PI * 1.13, Math.PI * 1.87));
    const at = (deg: number, r = 21) => [x + Math.cos((deg * Math.PI) / 180) * r, y + 1 + Math.sin((deg * Math.PI) / 180) * r];
    const flower = (deg: number, r: number, fill: string, edge: string) => {
      const [fx, fy] = at(deg);
      const petals = (grow: number, c: string) => { for (let i = 0; i < 5; i++) { const a = -Math.PI / 2 + (i * Math.PI * 2) / 5; dot(g, fx + Math.cos(a) * r * 0.62, fy + Math.sin(a) * r * 0.62, r * 0.52 + grow, c); } };
      petals(1.5, edge); petals(0, fill);
      dot(g, fx, fy, r * 0.42, "#ffd45c");
    };
    flower(-153, 5.8, "#ffffff", "#c9a3b4");
    flower(-27, 5.8, "#ffffff", "#c9a3b4");
    flower(-124, 7.6, "#c9a6f0", "#8d68bd");
    flower(-56, 7.6, "#c9a6f0", "#8d68bd");
    flower(-90, 8.8, "#ff9dba", "#cf5f83");
  },
  bunny(g, x, y) {
    band(g, x, y, "#fffaf5", "#b89a94");
    shape(g, "#fffaf5", "#b89a94", () => {
      g.moveTo(x - 15, y - 17);
      g.bezierCurveTo(x - 22, y - 32, x - 20, y - 49, x - 12.5, y - 49);
      g.bezierCurveTo(x - 5, y - 49, x - 2.5, y - 33, x - 4, y - 20.5);
      g.quadraticCurveTo(x - 10, y - 20.5, x - 15, y - 17);
    });
    shape(g, "#ffb3c6", null, () => {
      g.moveTo(x - 12.5, y - 23);
      g.bezierCurveTo(x - 16.5, y - 33, x - 15.5, y - 43.5, x - 12, y - 43.5);
      g.bezierCurveTo(x - 8, y - 43.5, x - 7, y - 33, x - 8, y - 24);
      g.quadraticCurveTo(x - 10, y - 24.5, x - 12.5, y - 23);
    });
    shape(g, "#fffaf5", "#b89a94", () => {
      g.moveTo(x + 4, y - 20.5);
      g.bezierCurveTo(x + 2.5, y - 32, x + 5, y - 44, x + 13, y - 44);
      g.bezierCurveTo(x + 20, y - 44, x + 19.5, y - 30, x + 15, y - 17);
      g.quadraticCurveTo(x + 10, y - 20.5, x + 4, y - 20.5);
    });
    shape(g, "#ffb3c6", null, () => {
      g.moveTo(x + 8, y - 24);
      g.lineTo(x + 7.6, y - 31);
      g.lineTo(x + 15, y - 31);
      g.lineTo(x + 12.8, y - 23);
      g.quadraticCurveTo(x + 10.5, y - 24, x + 8, y - 24);
    });
    shape(g, "#fffaf5", "#b89a94", () => {
      g.moveTo(x + 6, y - 38);
      g.bezierCurveTo(x + 9, y - 48, x + 20, y - 47, x + 25, y - 39);
      g.bezierCurveTo(x + 29, y - 32, x + 28, y - 25.5, x + 24, y - 26);
      g.bezierCurveTo(x + 18, y - 27, x + 12, y - 31, x + 6, y - 38);
    });
  },
  conductor(g, x, y) {
    shape(g, "#5b7fc0", "#344f86", () => {
      g.moveTo(x - 17, y - 17);
      g.quadraticCurveTo(x - 25, y - 23, x - 24, y - 28);
      g.quadraticCurveTo(x - 22, y - 33, x, y - 34.5);
      g.quadraticCurveTo(x + 22, y - 33, x + 24, y - 28);
      g.quadraticCurveTo(x + 25, y - 23, x + 17, y - 17);
    });
    shape(g, "#f2c14e", "#344f86", () => {
      g.moveTo(x - 18.5, y - 10);
      g.lineTo(x - 17.5, y - 18);
      g.quadraticCurveTo(x, y - 23.5, x + 17.5, y - 18);
      g.lineTo(x + 18.5, y - 10);
      g.quadraticCurveTo(x, y - 16, x - 18.5, y - 10);
    });
    shape(g, "#3d4866", "#262e47", () => {
      g.moveTo(x - 18.5, y - 10.5);
      g.quadraticCurveTo(x, y - 17, x + 18.5, y - 10.5);
      g.quadraticCurveTo(x + 14, y - 6.5, x, y - 7.5);
      g.quadraticCurveTo(x - 14, y - 6.5, x - 18.5, y - 10.5);
    }, 2);
    dot(g, x, y - 25.5, 4, "#ffe08a", "#b98518", 1.8);
  },
  cowboy(g, x, y) {
    shape(g, "#c98d54", "#85532a", () => {
      g.moveTo(x - 16, y - 14);
      g.bezierCurveTo(x - 15, y - 27, x - 14, y - 35, x - 9, y - 35);
      g.bezierCurveTo(x - 5, y - 35, x - 4, y - 32.5, x, y - 32.5);
      g.bezierCurveTo(x + 4, y - 32.5, x + 5, y - 35, x + 9, y - 35);
      g.bezierCurveTo(x + 14, y - 35, x + 15, y - 27, x + 16, y - 14);
    });
    line(g, "#85532a", 4.5, () => { g.moveTo(x - 14, y - 18); g.quadraticCurveTo(x, y - 21, x + 14, y - 18); });
    shape(g, "#dba56b", "#85532a", () => {
      g.moveTo(x - 13, y - 15);
      g.quadraticCurveTo(x, y - 17, x + 13, y - 15);
      g.bezierCurveTo(x + 21, y - 14, x + 22, y - 21, x + 25, y - 21);
      g.bezierCurveTo(x + 30, y - 21, x + 27, y - 9, x + 15, y - 9);
      g.quadraticCurveTo(x, y - 11, x - 15, y - 9);
      g.bezierCurveTo(x - 27, y - 9, x - 30, y - 21, x - 25, y - 21);
      g.bezierCurveTo(x - 22, y - 21, x - 21, y - 14, x - 13, y - 15);
    });
  },
  frog(g, x, y) {
    for (const d of [-11.5, 11.5]) dot(g, x + d, y - 29, 7.4, "#8fd06a", "#4c8f3a", OUT);
    shape(g, "#8fd06a", "#4c8f3a", () => {
      g.moveTo(x - 21.5, y - 8);
      g.bezierCurveTo(x - 23, y - 33, x + 23, y - 33, x + 21.5, y - 8);
      g.quadraticCurveTo(x, y - 14, x - 21.5, y - 8);
    });
    for (const d of [-11.5, 11.5]) {
      dot(g, x + d, y - 29.5, 5, "#ffffff");
      dot(g, x + d, y - 29, 3, "#33402c");
    }
    line(g, "#4c8f3a", 2.2, () => { g.moveTo(x - 7, y - 19); g.quadraticCurveTo(x, y - 14, x + 7, y - 19); });
    for (const d of [-13, 13]) dot(g, x + d, y - 17, 2.6, "#f7a8a8");
  },
  wizard(g, x, y) {
    shape(g, "#8a6fd1", "#523b96", () => {
      g.moveTo(x - 16, y - 13);
      g.quadraticCurveTo(x - 9, y - 27, x - 5, y - 40);
      g.quadraticCurveTo(x - 1, y - 49, x + 9, y - 47);
      g.quadraticCurveTo(x + 17, y - 45, x + 17, y - 38);
      g.quadraticCurveTo(x + 11, y - 41, x + 8, y - 37);
      g.quadraticCurveTo(x + 11, y - 25, x + 16, y - 13);
    });
    shape(g, "#a48ce6", "#523b96", () => {
      g.moveTo(x - 27, y - 9);
      g.quadraticCurveTo(x, y - 21, x + 27, y - 9);
      g.quadraticCurveTo(x + 27, y - 5.5, x + 22, y - 6.5);
      g.quadraticCurveTo(x, y - 14, x - 22, y - 6.5);
      g.quadraticCurveTo(x - 27, y - 5.5, x - 27, y - 9);
    });
    star(g, x - 1.5, y - 25, 6, "#ffd95e");
    star(g, x + 3, y - 39.5, 3.6, "#ffd95e");
  },
  crown(g, x, y) {
    shape(g, "#ffd040", "#b07d12", () => {
      g.moveTo(x - 17, y - 12);
      g.lineTo(x - 20, y - 31);
      g.lineTo(x - 9.5, y - 24);
      g.lineTo(x, y - 36);
      g.lineTo(x + 9.5, y - 24);
      g.lineTo(x + 20, y - 31);
      g.lineTo(x + 17, y - 12);
      g.quadraticCurveTo(x, y - 18, x - 17, y - 12);
    });
    for (const [dx, dy] of [[-20, -32], [0, -37], [20, -32]]) dot(g, x + dx, y + dy, 3.2, "#fff0a8", "#b07d12", 1.8);
    dot(g, x, y - 21.5, 3.8, "#e8557a", "#a52c50", 1.6);
    for (const d of [-10.5, 10.5]) dot(g, x + d, y - 19, 2.4, "#5bb8e8");
  },
} satisfies Record<string, (g: Pen, x: number, y: number) => void>;
