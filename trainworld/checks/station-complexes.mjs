// Run from maps: node trainworld/checks/station-complexes.mjs
// Station complexes (T-146): grouping by platform gap and the demand-merge rule.
import assert from 'node:assert/strict';
import {loadApp} from './lib.mjs';
const {buildComplexes,membersOf,segmentGap,PLATFORM_GAP_M,DEMAND_MERGE_M,buildingLinks,buildingMembers}=await loadApp(`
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

// side by side 40 m apart: one complex; 60 m apart: two (centres over 100 m apart along the track)
assert.deepEqual(groups(buildComplexes([S('1',0,0),S('2',0,40)])),['1,2']);
assert.deepEqual(groups(buildComplexes([S('1',0,0),S('2',150,60)])),['1','2'],'60 m sideways, 150 m along: apart');
// side by side 60-100 m: the demand model already merges them (centres within 100 m)
assert.deepEqual(groups(buildComplexes([S('1',0,0),S('2',0,90)])),['1,2'],'demand merge rule');
// end to end along one track: gap 30 m between 200 m platforms (centres 230 m apart)
assert.deepEqual(groups(buildComplexes([S('1',0,0),S('2',230,0)])),['1,2']);
assert.deepEqual(groups(buildComplexes([S('1',0,0),S('2',260,0)])),['1','2'],'60 m end gap');
// crossing at right angles (a line over or under another), 120 m from centre to centre
assert.deepEqual(groups(buildComplexes([S('1',0,0),S('2',120,0,Math.PI/2)])),['1,2'],'T crossing: the long platform reaches it');
assert.deepEqual(groups(buildComplexes([S('1',0,0,0,60),S('2',200,0,Math.PI/2,60)])),['1','2'],'short platforms far apart');
// chains: 1-2 and 2-3 linked, 1-3 not
const chain=buildComplexes([S('1',0,0),S('2',0,45),S('3',0,90+45),S('4',5000,0)]);
assert.deepEqual(groups(chain),['1,2,3','4']);
assert.deepEqual(membersOf(chain,'3'),['1','2','3']);
assert.deepEqual(membersOf(chain,'4'),['4']);
assert.deepEqual(membersOf(chain,'missing'),['missing']);
// across grid cell boundaries and negative coordinates
assert.deepEqual(groups(buildComplexes([S('1',-1,-1),S('2',1,30)])),['1,2']);
// many stations: each pair of a parallel row is linked, rows are far apart
const many=[];for(let k=0;k<300;k++){many.push(S(`${2*k+1}`,k*1000,0),S(`${2*k+2}`,k*1000,35));}
const mc=buildComplexes(many);assert.equal(mc.members.size,300);assert.ok([...mc.members.values()].every(m=>m.length===2));
// T-4300: a complex is numbered by its first station's node number, whatever the list's order
assert.deepEqual([...buildComplexes([S('7',0,0),S('3',0,40),S('5',5000,0)]).of],[['3',3],['5',5],['7',3]]);
// T-1859: a drawn platform line counts, not the straight segment centred on the node: a dead end's
// platform runs back from its node (130-330 m: 30 m from 1's end), a curved one bends towards 1
const dead=[...Array(7)].map((_,i)=>[-200*i/6,0]).flat();
assert.deepEqual(groups(buildComplexes([{...S('1',0,0),line:dead},S('2',230,0)])),['1','2'],'no platform beyond the buffers');
assert.deepEqual(groups(buildComplexes([S('1',0,0),{...S('2',330,0),line:dead}])),['1,2'],'dead end from its node');
assert.deepEqual(groups(buildComplexes([S('1',0,0),S('2',330,0)])),['1','2'],'the same, straight and centred');
const bent=[...Array(7)].map((_,i)=>{const t=-100+200*i/6;return [t,t<0?0.8*t:0];}).flat();
assert.deepEqual(groups(buildComplexes([S('1',0,0),{...S('2',150,90),line:bent}])),['1,2'],'bends towards 1');
assert.deepEqual(groups(buildComplexes([S('1',0,0),S('2',150,90)])),['1','2'],'the same, straight');
// T-197: the player's links join complexes whatever the distance; a link naming a station not in
// the list is ignored; a link inside a complex changes nothing
const far=[S('1',0,0),S('2',0,40),S('3',400,0,Math.PI/2),S('4',3000,0)];
assert.deepEqual(groups(buildComplexes(far,[['2','3']])),['1,2,3','4'],'a link joins two complexes');
assert.deepEqual(groups(buildComplexes(far,[['3','9']])),['1,2','3','4'],'a link to a missing station');
assert.deepEqual(groups(buildComplexes(far,[['1','2']])),['1,2','3','4'],'a link inside a complex');
assert.deepEqual(groups(buildComplexes(far,[['4','3'],['2','3']])),['1,2,3,4'],'chained links');
// T-2217: a station building joins every station whose platform touches it (inside, or within 8 m of
// its outline): 1,2 and 3 (5 m inside the right edge, half of it past the top) become one complex; 5,
// 7 m past the top, joins; 6, 9 m past the bottom, does not
const hall=(...c)=>[{id:0,name:'Hall',corners:c}];
const site=[...far,S('5',200,92,0,100),S('6',200,-129,0,100)];
const box=hall(-120,-120, 405,-120, 405,85, -120,85);
assert.deepEqual(buildingMembers(box,site),[['1','2','3','5']]);
assert.deepEqual(groups(buildComplexes(site)),['1,2','3','4','5','6'],'apart before');
assert.deepEqual(groups(buildComplexes(site,buildingLinks(box,site))),['1,2,3,5','4','6'],'a building joins complexes');
assert.deepEqual(groups(buildComplexes(site,[['4','6'],...buildingLinks(box,site)])),['1,2,3,5','4,6'],'with the player\'s links');
assert.deepEqual(buildingMembers(hall(1000,-50, 1100,-50, 1100,50, 1000,50),site),[[]],'an empty building');

console.log('station-complexes ok');
