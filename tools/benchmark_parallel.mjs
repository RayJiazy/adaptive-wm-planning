import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {NativeWorldModel} from '../src/native.js';
import {AnalyticWorldModel,makeScenario} from '../src/world.js';
import {Random} from '../src/random.js';

const root=fileURLToPath(new URL('../',import.meta.url));
const args=process.argv.slice(2);
const get=(key,fallback)=>args.includes(key)?args[args.indexOf(key)+1]:fallback;
const out=path.resolve(root,get('--out','results/parallel'));
const config=JSON.parse(fs.readFileSync(path.join(root,'configs/parallel.json')));
const models={cpu:new NativeWorldModel('cpu'),cuda:new NativeWorldModel('cuda')};
const samples=[],summary=[];
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const median=a=>{const b=[...a].sort((x,y)=>x-y);return b[Math.floor(b.length/2)];};
const gpuSnapshot=()=>execFileSync('nvidia-smi',['--query-gpu=index,name,uuid,driver_version,utilization.gpu,memory.used','--format=csv'],{encoding:'utf8'});
const before=gpuSnapshot();
try {
  for(const horizon of config.horizons) for(const population of config.populations) {
    let maxAbsError=0,maxRelativeError=0;
    for(const seed of config.seeds) {
      const rng=new Random(seed),scene=makeScenario('clutter',seed);
      const actions=Float32Array.from({length:population*horizon*2},()=>rng.uniform()*2-1);
      let cpuCosts,gpuCosts;
      // Warm both workers at each shape; exclude startup, allocations and warm-up.
      for(let w=0;w<config.warmup;w++) for(const [backend,model] of Object.entries(models)) {
        const costs=await model.score(scene.start,actions,population,horizon,scene);
        if(backend==='cpu')cpuCosts=costs;else gpuCosts=costs;
      }
      for(let i=0;i<population;i++) {
        const delta=Math.abs(cpuCosts[i]-gpuCosts[i]);
        maxAbsError=Math.max(maxAbsError,delta);
        maxRelativeError=Math.max(maxRelativeError,delta/Math.max(1,Math.abs(cpuCosts[i])));
        if(!Number.isFinite(gpuCosts[i])||delta>config.atol+config.rtol*Math.abs(cpuCosts[i]))
          throw new Error(`CPU/CUDA mismatch at N=${population}, H=${horizon}, seed=${seed}, candidate=${i}`);
      }
      for(let repeat=0;repeat<config.repeats;repeat++) {
        const order=repeat%2?['cuda','cpu']:['cpu','cuda'];
        for(const backend of order) {
          const start=performance.now();
          await models[backend].score(scene.start,actions,population,horizon,scene);
          samples.push({population,horizon,seed,repeat,backend,
            wallMs:performance.now()-start,...models[backend].lastTiming});
        }
      }
    }
    const row={population,horizon,maxAbsError,maxRelativeError};
    for(const backend of Object.keys(models)) {
      const rows=samples.filter(r=>r.population===population&&r.horizon===horizon&&r.backend===backend);
      for(const metric of ['computeMs','serviceMs','wallMs'])row[`${backend}_${metric}`]=median(rows.map(r=>r[metric]));
      row[`${backend}_meanWallMs`]=mean(rows.map(r=>r.wallMs));
    }
    row.computeSpeedup=row.cpu_computeMs/row.cuda_computeMs;
    row.serviceSpeedup=row.cpu_serviceMs/row.cuda_serviceMs;
    row.wallSpeedup=row.cpu_wallMs/row.cuda_wallMs;
    row.gpuTransitionsPerSecond=population*horizon/(row.cuda_computeMs/1000);
    summary.push(row);console.log(JSON.stringify(row));
  }
  fs.mkdirSync(out,{recursive:true});
  fs.writeFileSync(path.join(out,'samples.json'),JSON.stringify(samples,null,2)+'\n');
  fs.writeFileSync(path.join(out,'summary.json'),JSON.stringify(summary,null,2)+'\n');
  const sources=['native/rollout.cu','src/native.js','src/world.js','src/random.js','tools/build_cuda.sh','tools/benchmark_parallel.mjs','configs/parallel.json'];
  const sourceSHA256=Object.fromEntries(sources.map(f=>[f,crypto.createHash('sha256').update(fs.readFileSync(path.join(root,f))).digest('hex')]));
  fs.writeFileSync(path.join(out,'manifest.json'),JSON.stringify({timestampUTC:new Date().toISOString(),
    config,sourceSHA256,platform:{cpu:os.cpus()[0]?.model,os:os.platform(),node:process.version,
      cudaVisibleDevices:process.env.CUDA_VISIBLE_DEVICES??null,nvcc:execFileSync(process.env.NVCC??'nvcc',['--version'],{encoding:'utf8'}),
      gpuBefore:before,gpuAfter:gpuSnapshot()},
    timing:'Medians of per-call samples; CUDA event compute, synchronized native service including H2D/D2H, and JS wall including validation/packing/IPC. Single-thread native CPU baseline, same float32 objective. Reused inputs, warmed allocations, no fast-math; shared GPU, no exclusive-device claim.',
    samples:samples.length},null,2)+'\n');
} finally {await Promise.all(Object.values(models).map(model=>model.destroy()));}
