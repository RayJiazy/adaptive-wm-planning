import test from 'node:test';
import assert from 'node:assert/strict';
import {NativeWorldModel} from '../src/native.js';
import {AnalyticWorldModel,makeScenario} from '../src/world.js';
import {Random} from '../src/random.js';

const enabled=process.env.CUDA_TEST==='1';
test('native CPU and CUDA match JS costs across scenes, horizons and partial blocks', {skip:!enabled},async()=>{
  const cpu=new NativeWorldModel('cpu'),gpu=new NativeWorldModel('cuda'),js=new AnalyticWorldModel();
  try {
    for(const sceneId of ['open','gate','clutter']) for(const [n,h] of [[1,1],[127,12],[129,48],[192,12]]) {
      const rng=new Random(596),scene=makeScenario(sceneId);
      const actions=Float32Array.from({length:n*h*2},()=>rng.uniform()*2-1);
      const reference=await js.score(scene.start,actions,n,h,scene);
      const native=await cpu.score(scene.start,actions,n,h,scene);
      const cuda=await gpu.score(scene.start,actions,n,h,scene);
      for(let i=0;i<n;i++) {
        assert.ok(Math.abs(reference[i]-native[i])<=2e-5+2e-6*Math.abs(reference[i]),`${sceneId} JS/native ${i}`);
        assert.ok(Math.abs(native[i]-cuda[i])<=2e-5+2e-6*Math.abs(native[i]),`${sceneId} CPU/CUDA ${i}`);
      }
    }
    // A swept collision must stop a step that crosses a tiny obstacle.
    const scene={goal:[0.9,0.5],obstacles:[{x:0.44,y:0.5,r:0.003}]};
    const actions=new Float32Array([1,0]);
    const expected=await js.score([0.4,0.5],actions,1,1,scene);
    const actual=await gpu.score([0.4,0.5],actions,1,1,scene);
    assert.ok(Math.abs(expected[0]-actual[0])<2e-5);
    await assert.rejects(gpu.score([0,0],actions,2,1,scene),/dimensions/);
  } finally {await cpu.destroy();await gpu.destroy();}
});
test('missing native executable rejects rather than hanging',async()=>{
  const model=new NativeWorldModel('cpu',{executable:'/missing/rollout-worker'});
  try {
    await assert.rejects(model.score([0,0],new Float32Array(2),1,1,makeScenario('open')),/ENOENT|EPIPE|closed/);
  } finally {await model.destroy();}
});
