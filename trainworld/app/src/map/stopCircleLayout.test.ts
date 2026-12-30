import { platsFit, stationCircles, trackNumber, type CirclePlat } from "./stopCircleLayout";

const pairs: CirclePlat[] = [0, 1].flatMap(across => [0, 1].map(side => ({ across, side, place: across, heading: side * Math.PI, on: false })));
const circles = stationCircles("east", 0, pairs, 200, 300, 0.8, 120, 1, 24);
if (circles.length !== pairs.length) throw new Error("each platform needs a circle each way");
if (pairs.some((p) => trackNumber(p, pairs) !== p.across + 1)) throw new Error("tracks count from 1 across the station");
if (platsFit(pairs, true, 12.4) || !platsFit(pairs, true, 12.5)) throw new Error("exact stops should show platform circles from zoom 12.5");
if (platsFit(pairs, false, 14.4) || !platsFit(pairs, false, 14.5)) throw new Error("a normal line should show platform circles from zoom 14.5");
const pair = pairs.slice(0, 2);
if (platsFit(pair, false, 14.4) || !platsFit(pair.map((p) => ({ ...p, turn: 1 })), false, 9)) throw new Error("of a normal line's pairs, only turn back signs should show further out");
