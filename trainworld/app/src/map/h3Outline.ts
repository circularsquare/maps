// Face normals and local x axes from the center cells of each face and their digit-4
// children, and base-cell locations from cell_to_latlng and get_icosahedron_faces
// in Python H3 4.4.1 (Uber H3, Apache 2.0). Axial offsets use half-widths and
// sqrt(3)/2 heights. Rotation is in sixths of a turn.
type Vec = [number, number, number];
type Point = [number, number];
type Base = [face: number, x: number, y: number, rotation: number];
const dot = (a: Vec, b: Vec) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const add = (a: Vec, b: Vec, k = 1): Vec => [a[0]+k*b[0], a[1]+k*b[1], a[2]+k*b[2]];
const cross = (a: Vec, b: Vec): Vec => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const faces = [
  [0.21993077914046, 0.6583691780275, 0.71984753789262, 0.40421480869337, -0.73308947628164, 0.54698282258047],
  [-0.21392348345014, 0.14781718295507, 0.96560179352142, 0.97213741150648, -0.06476823821979, 0.2252863255224],
  [0.10926252787848, -0.48119515728732, 0.86977751212873, 0.54908143033306, 0.75861960482905, 0.35072193833921],
  [0.74285673015868, -0.3593941678278, 0.5648005936517, -0.28030414798916, 0.59918003969486, 0.74994190751773],
  [0.8112534709141, 0.34489532376394, 0.47213877364139, -0.36983664399786, -0.32274687375842, 0.87123780464094],
  [-0.10554981496139, 0.97944572964114, 0.17188746100094, -0.44790444934379, 0.10749984883348, -0.88759528319996],
  [-0.80754075799701, 0.15335524858988, 0.56952619948827, -0.5819727895663, -0.05026939415592, -0.8116530417707],
  [-0.28461480697879, -0.86440809726542, 0.41447925524735, -0.4821028197215, -0.24464489696238, -0.8412643731948],
  [0.74056214738545, -0.66732995645655, -0.07898376463267, -0.28631144367948, -0.20700632128771, -0.93550742389631],
  [0.85123039864743, 0.47223437885827, -0.22891373886878, -0.2651756884262, 0.01063110057383, -0.9641415010092],
  [-0.74056214738545, 0.66732995645655, 0.07898376463267, 0.28631144367948, 0.20700632128771, 0.93550742389631],
  [-0.85123039864743, -0.47223437885827, 0.22891373886878, 0.2651756884262, -0.01063110057383, 0.9641415010092],
  [0.10554981496139, -0.97944572964114, -0.17188746100094, 0.44790444934379, -0.10749984883349, 0.88759528319996],
  [0.80754075799701, -0.15335524858988, -0.56952619948827, 0.5819727895663, 0.05026939415593, 0.8116530417707],
  [0.28461480697879, 0.86440809726542, -0.41447925524735, 0.4821028197215, 0.24464489696239, 0.8412643731948],
  [-0.74285673015868, 0.3593941678278, -0.5648005936517, 0.28030414798916, -0.59918003969486, -0.74994190751773],
  [-0.8112534709141, -0.34489532376394, -0.47213877364139, 0.36983664399786, 0.32274687375842, -0.87123780464094],
  [-0.21993077914046, -0.6583691780275, -0.71984753789262, -0.40421480869337, 0.73308947628164, -0.54698282258047],
  [0.21392348345014, -0.14781718295507, -0.96560179352142, -0.97213741150648, 0.06476823821979, -0.2252863255224],
  [-0.10926252787848, 0.48119515728732, -0.86977751212873, -0.54908143033306, -0.75861960482905, -0.35072193833921],
].map(([a, b, c, d, e, f]) => {
  const normal: Vec = [a, b, c], x: Vec = [d, e, f];
  return { normal, x, y: cross(normal, x) };
});
// The three neighboring face normals have dot product sqrt(5)/3.
const adjacent = faces.map(({ normal }) => faces.filter(f => f.normal !== normal && dot(normal, f.normal) > 0.7));
const bases: Base[] = [
  [1,2,0,0], [1,1,-1,1], [1,0,0,0], [2,2,0,0], [2,4,0,3], [0,1,-1,1], [1,-1,-1,0], [2,0,0,0],
  [0,2,0,0], [2,-1,1,0], [1,-1,1,0], [1,-2,0,0], [3,2,0,0], [2,1,-1,1], [2,-2,2,5], [4,2,0,0],
  [0,0,0,0], [6,-1,1,0], [0,-1,-1,0], [2,-2,0,0], [7,-1,-1,0], [2,-1,-1,0], [4,1,-1,1], [6,-1,-1,0],
  [1,-2,2,5], [6,0,0,0], [3,0,0,0], [11,2,0,0], [3,1,-1,1], [3,-1,1,0], [0,-2,0,0], [4,0,0,0],
  [5,-1,1,0], [0,-1,1,0], [7,-1,1,0], [6,1,1,3], [7,0,0,0], [10,2,0,0], [3,-2,2,5], [6,1,-1,0],
  [7,1,-1,0], [4,-1,-1,0], [3,-1,-1,0], [3,-2,0,0], [4,-1,1,0], [6,2,0,0], [11,0,0,0], [8,-1,-1,0],
  [5,-1,-1,0], [0,-2,2,5], [5,0,0,0], [12,2,0,0], [5,1,1,3], [4,-2,0,0], [7,1,1,3], [7,2,0,0],
  [11,-1,1,0], [10,0,0,0], [4,-2,2,5], [10,-1,-1,0], [11,-1,-1,0], [9,-1,1,0], [8,-1,1,0], [15,-2,2,5],
  [8,0,0,0], [9,-1,-1,0], [14,2,0,0], [5,1,-1,0], [16,-2,0,0], [8,1,-1,0], [5,2,0,0], [12,0,0,0],
  [16,-2,2,5], [12,-1,1,0], [10,-1,1,0], [9,0,0,0], [13,2,0,0], [16,-1,-1,0], [15,-2,0,0], [15,-1,1,0],
  [16,-1,1,0], [9,1,1,3], [8,1,1,3], [19,-2,2,5], [8,2,0,0], [14,0,0,0], [9,1,-1,0], [14,-1,-1,0],
  [17,-1,-1,0], [12,-1,-1,0], [16,0,0,0], [17,-2,0,0], [15,-1,-1,0], [16,1,-1,0], [9,2,0,0], [15,0,0,0],
  [13,0,0,0], [17,-2,2,5], [13,-1,1,0], [17,1,-1,0], [19,-1,1,0], [14,-1,1,0], [19,-2,0,0], [17,-1,1,0],
  [13,-1,-1,0], [17,0,0,0], [16,2,0,0], [18,-2,2,5], [15,1,-1,0], [15,2,0,0], [18,-2,0,0], [18,-1,-1,0],
  [19,-1,-1,0], [17,2,0,0], [19,0,0,0], [18,-1,1,0], [18,1,-1,0], [17,4,0,3], [19,2,0,0], [18,0,0,0],
  [19,1,-1,0], [18,2,0,0],
];
// Each of the five directions around a pentagon starts on a different face.
const pentagons: Record<number, Base[]> = {
  4: [[2,4,0,3],[3,4,0,2],[4,4,0,1],[0,4,0,0],[1,4,0,4]],
  14: [[2,-2,2,5],[1,-2,-2,0],[6,-2,2,3],[11,4,0,0],[7,-2,-2,2]],
  24: [[1,-2,2,5],[0,-2,-2,0],[5,-2,2,3],[10,4,0,0],[6,-2,-2,2]],
  38: [[3,-2,2,5],[2,-2,-2,0],[7,-2,2,3],[12,4,0,0],[8,-2,-2,2]],
  49: [[0,-2,2,5],[4,-2,-2,0],[9,-2,2,3],[14,4,0,0],[5,-2,-2,2]],
  58: [[4,-2,2,5],[3,-2,-2,0],[8,-2,2,3],[13,4,0,0],[9,-2,-2,2]],
  63: [[15,-2,2,5],[16,-2,-2,0],[11,-2,2,3],[6,4,0,0],[10,-2,-2,2]],
  72: [[16,-2,2,5],[17,-2,-2,0],[12,-2,2,3],[7,4,0,0],[11,-2,-2,2]],
  83: [[19,-2,2,5],[15,-2,-2,0],[10,-2,2,3],[5,4,0,0],[14,-2,-2,2]],
  97: [[17,-2,2,5],[18,-2,-2,0],[13,-2,2,3],[8,4,0,0],[12,-2,-2,2]],
  107: [[18,-2,2,5],[19,-2,-2,0],[14,-2,2,3],[9,4,0,0],[13,-2,-2,2]],
  117: [[17,4,0,3],[16,4,0,2],[15,4,0,1],[19,4,0,0],[18,4,0,4]],
};

// In a tangent plane the center-to-edge distance of a face is tan(half
// the angle between normals). It spans one level-zero grid step.
const scale = (3 - Math.sqrt(5)) / 2;
const step = Math.PI / 3, twist = Math.atan(Math.sqrt(3) / 5);
const sectors = [4, 6, 2, 3, 5];
const direction = [0, -2, 2, 3, 0, -1, 1];

function lonLat([x, y, z]: Vec): Point {
  return [Math.atan2(y, x) * 180 / Math.PI, Math.atan2(z, Math.hypot(x, y)) * 180 / Math.PI];
}

// An edge crossing a fold has an extra corner there. Rotating a point into
// the next tangent plane moves it along the bisector of the two normals.
function edge(out: Point[], face: number, p: Vec, q: Vec) {
  const f = faces[face].normal;
  for (const next of adjacent[face]) {
    const g = next.normal;
    const a = dot(p, g) - 1, b = dot(q, g) - 1;
    if (Math.max(a, b) <= 1e-12) continue;
    const axis = add(f, g), k = -1 / (1 + dot(f, g)), j = faces.indexOf(next);
    if (Math.min(a, b) >= -1e-12) {
      edge(out, j, add(p, axis, k*a), add(q, axis, k*b));
    } else {
      const mid = add(p, add(q, p, -1), a / (a - b));
      if (a > 0) {
        edge(out, j, add(p, axis, k*a), mid);
        edge(out, face, mid, q);
      } else {
        edge(out, face, p, mid);
        edge(out, j, mid, add(q, axis, k*b));
      }
    }
    return;
  }
  out.push(lonLat(p));
}

function plane([j, u, v, r]: Base, dx: number, dy: number): Vec {
  const { normal, x, y } = faces[j], c = Math.cos(r*step), s = Math.sin(r*step);
  return add(add(normal, x, scale*(u/2 + c*dx - s*dy)), y, scale*(v*Math.sqrt(3)/2 + s*dx + c*dy));
}

/** A pentagon has no child with digit 1. */
export const isPentagon = (base: number, digits: number) => digits === 0 && base in pentagons;

export function h3Outline(id: bigint): Point[] {
  const base = Number(id >> 45n & 127n), res = Number(id >> 52n & 15n);
  const pent = pentagons[base];
  let x = 0, y = 0, width = 1, leading = 0;
  // Each digit divides area by seven. Odd levels turn the grid.
  for (let n = 1; n <= res; n++) {
    const d = Number(id >> BigInt(45 - 3 * n) & 7n);
    width /= Math.sqrt(7);
    if (!d) continue;
    leading ||= d;
    const angle = direction[d]*step + (n % 2 ? twist : 0);
    x += width*Math.cos(angle);
    y += width*Math.sin(angle);
  }
  const radius = width/Math.sqrt(3), rotation = res % 2 ? twist : 0;
  const out: Point[] = [];
  if (pent && !leading) {
    for (let i = 0; i < 5; i++) {
      const axis = direction[sectors[i]]*step;
      const a = axis - step/2 + rotation;
      out.push(lonLat(plane(pent[i], radius*Math.cos(a), radius*Math.sin(a))));
      if (rotation) {
        const d = width/2 / Math.cos(step/2 - rotation);
        out.push(lonLat(plane(pent[i], d*Math.cos(axis + step/2), d*Math.sin(axis + step/2))));
      }
    }
  } else {
    const home = pent ? pent[sectors.indexOf(leading)] : bases[base];
    const vertex = (i: number) => {
      const a = (i + 0.5)*step + rotation;
      return plane(home, x + radius*Math.cos(a), y + radius*Math.sin(a));
    };
    let p = vertex(0);
    for (let i = 1; i <= 6; i++) {
      const q = vertex(i);
      edge(out, home[0], p, q);
      p = q;
    }
  }
  return out;
}
