// Run from maps: node trainworld/checks/station-complexes.mjs
// Station complexes (T-146): group membership and segment gaps.
import assert from 'node:assert/strict';
import {loadApp} from './lib.mjs';
const {GroupIndex,membersOf,segmentGap,DEMAND_MERGE_M}=await loadApp(`
 export * from '@app/src/game/complexes.ts';`);
const near=(a,b,m='')=>assert.ok(Math.abs(a-b)<1e-6,`${m} ${a} != ${b}`);
assert.equal(DEMAND_MERGE_M,100);

// segment distances
near(segmentGap(0,0,10,0, 0,5,10,5),5,'parallel overlapping');
near(segmentGap(0,0,10,0, 13,4,20,4),5,'parallel, end to end diagonal');
near(segmentGap(0,0,10,0, 5,-5,5,5),0,'crossing');
near(segmentGap(0,0,10,0, 15,0,25,0),5,'collinear gap');
near(segmentGap(0,0,0,0, 3,4,3,4),5,'two points');
near(segmentGap(0,0,10,0, 5,3,5,3),3,'point over a segment');

const groups=c=>[...c.members.values()].map(m=>m.join(',')).sort();

const chain=new GroupIndex("complex").update(["1","2","3","4"].map(id=>({id,complex:id==="4"?4:1})));
assert.deepEqual(groups(chain),['1,2,3','4']);
assert.deepEqual(membersOf(chain,'3'),['1','2','3']);
assert.deepEqual(membersOf(chain,'4'),['4']);
assert.deepEqual(membersOf(chain,'missing'),['missing']);
console.log('station-complexes ok');
