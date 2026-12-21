// Run from maps: node trainworld/checks/station-complexes.mjs
// Station complexes (T-146): group membership, segment gaps and buildings.
import assert from 'node:assert/strict';
import {loadApp} from './lib.mjs';
const {GroupIndex,membersOf,segmentGap,PLATFORM_GAP_M,DEMAND_MERGE_M,buildingMembers}=await loadApp(`
 export * from '@app/src/game/complexes.ts'; export * from '@app/src/game/buildings.ts';`);
const near=(a,b,m='')=>assert.ok(Math.abs(a-b)<1e-6,`${m} ${a} != ${b}`);
assert.equal(PLATFORM_GAP_M,50);assert.equal(DEMAND_MERGE_M,100);

// segment distances
near(segmentGap(0,0,10,0, 0,5,10,5),5,'parallel overlapping');
near(segmentGap(0,0,10,0, 13,4,20,4),5,'parallel, end to end diagonal');
near(segmentGap(0,0,10,0, 5,-5,5,5),0,'crossing');
near(segmentGap(0,0,10,0, 15,0,25,0),5,'collinear gap');
near(segmentGap(0,0,0,0, 3,4,3,4),5,'two points');
near(segmentGap(0,0,10,0, 5,3,5,3),3,'point over a segment');

const S=(id,x,y,heading=0,length=200)=>({id,x,y,heading,length});
const groups=c=>[...c.members.values()].map(m=>m.join(',')).sort();

const chain=new GroupIndex("complex").update(["1","2","3","4"].map(id=>({id,complex:id==="4"?4:1})));
assert.deepEqual(groups(chain),['1,2,3','4']);
assert.deepEqual(membersOf(chain,'3'),['1','2','3']);
assert.deepEqual(membersOf(chain,'4'),['4']);
assert.deepEqual(membersOf(chain,'missing'),['missing']);
const far=[S('1',0,0),S('2',0,40),S('3',400,0,Math.PI/2),S('4',3000,0)];
// T-2217: a station building joins every station whose platform touches it (inside, or within 8 m of
// its outline): 1,2 and 3 (5 m inside the right edge, half of it past the top) become one complex; 5,
// 7 m past the top, joins; 6, 9 m past the bottom, does not
const hall=(...c)=>[{id:0,name:'Hall',corners:c}];
const site=[...far,S('5',200,92,0,100),S('6',200,-129,0,100)];
const box=hall(-120,-120, 405,-120, 405,85, -120,85);
assert.deepEqual(buildingMembers(box,site),[['1','2','3','5']]);
assert.deepEqual(buildingMembers(hall(1000,-50, 1100,-50, 1100,50, 1000,50),site),[[]],'an empty building');

console.log('station-complexes ok');
