import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {AnalyticWorldModel,makeScenario,transition,distance,GOAL_TOLERANCE} from '../src/world.js';
import {CEMPlanner,PRESETS,DEFAULTS} from '../src/planner.js';
import {NativeWorldModel} from '../src/native.js';
import {execFileSync} from 'node:child_process';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const args=process.argv.slice(2),get=(name,fallback)=>{const i=args.indexOf(name);return i<0?fallback:args[i+1];};
const config=JSON.parse(fs.readFileSync(path.join(root,'configs/benchmark.json'),'utf8'));
config.episodesPerScenario=Number(get('--episodes',config.episodesPerScenario));
config.seed=Number(get('--seed',config.seed));
const backend=get('--backend','js');
if(!['js','cpu','cuda'].includes(backend))throw new Error('Expected --backend js|cpu|cuda');
config.backend=backend;
if(!Number.isInteger(config.episodesPerScenario)||config.episodesPerScenario<1)throw new Error('Invalid episode count');
const out=path.resolve(root,get('--out',backend==='js'?'results':`results/${backend}`));
fs.mkdirSync(out,{recursive:true});
const rows=[],steps=[],trajectories=[];
const model=backend==='js'?new AnalyticWorldModel():new NativeWorldModel(backend);
try {
// Unrecorded JIT warm-up: wall-clock timings still depend on host load and hardware.
await new CEMPlanner(model,{...PRESETS['fixed-large'],seed:1}).plan([0.1,0.1],makeScenario('open'));
const start=performance.now();
for(const scenarioId of config.scenarios) {
  for(let episode=0;episode<config.episodesPerScenario;episode++) {
    const episodeSeed=config.seed+episode*101,scene=makeScenario(scenarioId,episode);
    // Deterministic rotating order reduces systematic timing bias by method.
    const ordered=config.methods.map((_,i)=>config.methods[(i+episode)%config.methods.length]);
    for(const method of ordered) {
      const planner=new CEMPlanner(model,{...PRESETS[method],seed:episodeSeed});
      let state=[...scene.start],collisions=0,totalRollouts=0,totalMs=0,totalIterations=0;
      const positions=[[...state]],calls=[];
      for(let step=0;step<config.maxSteps;step++) {
        const plan=await planner.plan(state,scene,{capture:episode===0&&method==='adaptive'});
        const next=transition(state,plan.action,scene.obstacles);
        state=next.state;positions.push(state);collisions+=Number(next.collision);
        totalRollouts+=plan.rollouts;totalMs+=plan.latencyMs;totalIterations+=plan.iterations;
        steps.push({scenario:scenarioId,episode,seed:episodeSeed,method,step,iterations:plan.iterations,
          rollouts:plan.rollouts,model_steps:plan.modelSteps,latency_ms:plan.latencyMs,
          best_cost:plan.bestCost,stop_reason:plan.stopReason});
        if(episode===0&&method==='adaptive')calls.push({state:positions.at(-2),...plan});
        if(distance(state,scene.goal)<GOAL_TOLERANCE)break;
      }
      rows.push({scenario:scenarioId,episode,seed:episodeSeed,method,success:Number(distance(state,scene.goal)<GOAL_TOLERANCE),
        steps:positions.length-1,final_distance:distance(state,scene.goal),collisions,
        total_rollouts:totalRollouts,total_model_steps:totalRollouts*DEFAULTS.horizon,
        planning_ms:totalMs,mean_iterations:totalIterations/(positions.length-1)});
      if(episode===0)trajectories.push({scenario:scenarioId,method,scene,positions,calls});
    }
  }
  console.log(`Completed ${scenarioId}: ${config.episodesPerScenario} episodes × ${config.methods.length} methods`);
}
function writeCsv(name,records){const keys=Object.keys(records[0]);fs.writeFileSync(path.join(out,name),keys.join(',')+'\n'+records.map(r=>keys.map(k=>r[k]).join(',')).join('\n')+'\n');}
writeCsv('episodes.csv',rows);writeCsv('planning_steps.csv',steps);
fs.writeFileSync(path.join(out,'trajectories.json'),JSON.stringify(trajectories));
const sourceFiles=['src/random.js','src/world.js','src/planner.js','src/native.js','native/rollout.cu','tools/build_cuda.sh','tools/run_benchmark.mjs','configs/benchmark.json'];
const hashes=Object.fromEntries(sourceFiles.map(f=>[f,crypto.createHash('sha256').update(fs.readFileSync(path.join(root,f))).digest('hex')]));
const manifest={schemaVersion:1,dataOrigin:'measured_analytic_simulation',description:'Actual executions of the included LatentNav-2D analytic simulator. No pretrained visual world model, real robot, or external benchmark was evaluated.',
  timestampUTC:new Date().toISOString(),config,plannerDefaults:DEFAULTS,presets:PRESETS,
  platform:{os:os.platform(),architecture:os.arch(),cpu:os.cpus()[0]?.model,node:process.version,
    cudaVisibleDevices:process.env.CUDA_VISIBLE_DEVICES??null,
    gpu:backend==='cuda'?execFileSync('nvidia-smi',['--query-gpu=index,name,uuid,driver_version,utilization.gpu,memory.used','--format=csv'],{encoding:'utf8'}):null},
  elapsedSeconds:(performance.now()-start)/1000,episodeRows:rows.length,planningRows:steps.length,sourceSHA256:hashes};
fs.writeFileSync(path.join(out,'manifest.json'),JSON.stringify(manifest,null,2)+'\n');
const summary=config.methods.map(method=>{
 const rr=rows.filter(r=>r.method===method),ss=steps.filter(r=>r.method===method);
 const mean=(arr,key)=>arr.reduce((s,r)=>s+r[key],0)/arr.length;
 return {method,episodes:rr.length,success_rate:mean(rr,'success'),mean_rollouts:mean(ss,'rollouts'),mean_latency_ms:mean(ss,'latency_ms'),mean_iterations:mean(ss,'iterations')};
});
fs.writeFileSync(path.join(out,'summary.json'),JSON.stringify(summary,null,2)+'\n');
console.table(summary);
} finally {await model.destroy?.();}
