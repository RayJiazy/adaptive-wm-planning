import test from 'node:test';
import assert from 'node:assert/strict';
import {Random} from '../src/random.js';
import {AnalyticWorldModel,makeScenario,transition,distance,GOAL_TOLERANCE} from '../src/world.js';
import {CEMPlanner,PRESETS} from '../src/planner.js';

test('seeded sampling is reproducible and finite',()=>{
 const a=new Random(12),b=new Random(12);
 for(let i=0;i<200;i++){const v=a.normal();assert.equal(v,b.normal());assert.ok(Number.isFinite(v));}
});
test('swept collisions prevent crossing through a small obstacle',()=>{
 const r=transition([0.4,0.5],[1,0],[{x:0.44,y:0.5,r:0.003}]);
 assert.equal(r.collision,true);assert.deepEqual(r.state,[0.4,0.5]);
});
test('fixed planner obeys budget; adaptive keeps the same prefix of search',async()=>{
 const model=new AnalyticWorldModel(),scene=makeScenario('gate'),opts={seed:17,population:48,maxIterations:7};
 const fixed=await new CEMPlanner(model,{...PRESETS['fixed-large'],...opts}).plan(scene.start,scene);
 const adaptive=await new CEMPlanner(model,{...PRESETS.adaptive,...opts}).plan(scene.start,scene);
 assert.equal(fixed.rollouts,48*7);assert.ok(adaptive.iterations>=3&&adaptive.iterations<=7);
 for(let i=0;i<adaptive.history.length;i++)assert.equal(adaptive.history[i].bestCost,fixed.history[i].bestCost);
 for(let i=1;i<fixed.history.length;i++)assert.ok(fixed.history[i].bestCost<=fixed.history[i-1].bestCost);
});
test('both stopping signals are required by default',async()=>{
 const model=new AnalyticWorldModel(),scene=makeScenario('open');
 const result=await new CEMPlanner(model,{...PRESETS.adaptive,population:24,maxIterations:6,actionThreshold:0,seed:1}).plan(scene.start,scene);
 assert.equal(result.iterations,6); // Strict < 0 makes action condition impossible.
});
test('closed-loop planner reaches an unobstructed goal',async()=>{
 const scene=makeScenario('open'),planner=new CEMPlanner(new AnalyticWorldModel(),{...PRESETS.adaptive,seed:596});
 let state=[...scene.start];
 for(let i=0;i<35&&distance(state,scene.goal)>=GOAL_TOLERANCE;i++){
  const p=await planner.plan(state,scene);state=transition(state,p.action,scene.obstacles).state;
 }
 assert.ok(distance(state,scene.goal)<GOAL_TOLERANCE);
});
test('invalid costs and unsupported scenarios fail explicitly',async()=>{
 assert.throws(()=>makeScenario('missing'));
 const bad={score:async(_s,_a,n)=>new Float32Array(n).fill(NaN)};
 await assert.rejects(new CEMPlanner(bad).plan([0,0],makeScenario('open')),/Invalid model/);
});
