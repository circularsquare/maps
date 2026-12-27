// Run from maps: node trainworld/checks/preview-strokes.mjs
import assert from 'node:assert/strict';
import {loadApp} from './lib.mjs';
const {strokesFromPreview,F_BLUEPRINT,F_BAD,F_PLACEMENT}=await loadApp("export { strokesFromPreview } from '@app/src/map/trackStrokes.ts'; export { F_BLUEPRINT, F_BAD, F_PLACEMENT } from '@app/src/map/networkTypes.ts';");
const points=new Float32Array([0,0,0,50,0,8,100,50,16]);
const speeds=new Float32Array([160,75]);
const original=points.slice(),ghost=strokesFromPreview(points,false,speeds,true);
assert.equal(ghost.count,2);
assert.deepEqual(ghost.speed,speeds,'speed values remain in the authoritative segment order');
// T-3157: a segment's level packs its heights at start and end (map/levelCode.ts, T-3691, T-4711)
const {levelCode,levelOfCode}=await loadApp('src/map/levelCode.ts');
assert.deepEqual([...ghost.level].map(c=>levelOfCode(c,0)),[0,1],'height changes remain aligned with segment starts');
assert.deepEqual([...ghost.level].map(c=>levelOfCode(c,1)),[1,2],'and with segment ends');
assert.deepEqual([0,1].map(e=>levelOfCode(levelCode(-240,240),e)),[-30,30],'levels -30 to +30 fit');
assert.ok(ghost.flags.every(f=>(f&F_BLUEPRINT)!==0&&(f&F_PLACEMENT)!==0&&(f&F_BAD)===0));
const bad=strokesFromPreview(points,true,speeds,true);
assert.ok(bad.flags.every(f=>(f&F_BAD)!==0),'invalid colour override survives solid placement mode');
const ordinary=strokesFromPreview(points,false);
assert.ok(ordinary.flags.every(f=>f===F_BLUEPRINT),'ordinary blueprint preview semantics remain unchanged');
assert.throws(()=>strokesFromPreview(points,false,new Float32Array([160]),true),/length mismatch/);
assert.deepEqual(points,original,'previews do not mutate source geometry');
// T-418: a tangent route's circle, `arc` = centre x, y (local), ground radius m, 0
const {circleOnScreen,arcOnScreen}=await loadApp('src/map/curveCircle.ts');
// a plain frame: 1 local unit = 1 screen px, lng/lat in metres scaled about lat 0
const perDeg=6371008.8*Math.PI/180;
const scr=(x,y)=>[x,y],toLL=(x,y)=>[x/perDeg,y/perDeg],toLoc=(lng,lat)=>[lng*perDeg,lat*perDeg];
const c=circleOnScreen(new Float64Array([100,50,300,0]),scr,toLL,toLoc);
assert.ok(c&&c.x===100&&c.y===50&&Math.abs(c.r-300)<0.01,'the circle is centred on the arc centre with its ground radius: '+JSON.stringify(c));
assert.equal(circleOnScreen(undefined,scr,toLL,toLoc),null,'no arc, no circle');
assert.equal(circleOnScreen(new Float64Array([1,2,0,0]),scr,toLL,toLoc),null,'a straight has no circle');
// T-8009: a 70 km radius at 60 degrees north is 140 km of local units; the circle goes through the arc's start,
// however far north its centre lies, and one too wide to bend on screen is not drawn
const wide=arcOnScreen(new Float64Array([0,140000,70000,0]),new Float64Array([0,0,0,0]),scr);
assert.ok(wide&&wide.r===140000&&Math.hypot(0-wide.x,0-wide.y)===wide.r,'the start lies on the circle: '+JSON.stringify(wide));
assert.equal(arcOnScreen(new Float64Array([0,2e8,7e10,0]),new Float64Array([0,0,0,0]),scr),null,'a circle that looks straight');
console.log('T-145 preview contract checks passed: exact speed/level alignment, solid-only placement flag, invalid override, blueprint preservation, malformed-array refusal and the T-418 curve circle.');
