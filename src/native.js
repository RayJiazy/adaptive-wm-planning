import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import os from 'node:os';

/** Persistent native CPU/CUDA scorer, with the same interface as AnalyticWorldModel.
 * One outstanding score per worker. IPC, packing and readback are included in
 * planner latency; lastTiming separates native compute and transfer-inclusive service.
 */
export class NativeWorldModel {
  constructor(backend='cuda', {executable=fileURLToPath(new URL('../build/rollout-worker',import.meta.url))}={}) {
    if (!['cpu','cuda'].includes(backend)) throw new Error('Expected cpu or cuda');
    if (os.endianness()!=='LE') throw new Error('Native protocol requires a little-endian host');
    this.name=`Native ${backend}`;
    this.child=spawn(executable,[backend],{stdio:['pipe','pipe','pipe']});
    this.stderr=''; this.pending=null; this.failure=null; this.closed=false;
    this.child.stderr.on('data',chunk=>{this.stderr=(this.stderr+chunk).slice(-4096);});
    this.child.on('error',error=>this.fail(error));
    this.child.stdin.on('error',error=>this.fail(error));
    this.exited=new Promise(resolve=>this.child.on('close',(code,signal)=>{
      this.fail(new Error(`Native worker closed (${code??signal}): ${this.stderr}`)); resolve();
    }));
    this.child.stdout.on('data',chunk=>{
      const p=this.pending;
      if (!p) return this.fail(new Error('Unexpected native response'));
      p.chunks.push(chunk); p.length+=chunk.length;
      if (p.length>p.expected) return this.fail(new Error('Oversized native response'));
      if (p.length===p.expected) {
        clearTimeout(p.timer); this.pending=null;
        const data=Buffer.concat(p.chunks);
        this.lastTiming={computeMs:data.readDoubleLE(0),serviceMs:data.readDoubleLE(8)};
        const costs=new Float32Array(p.population);
        for(let i=0;i<costs.length;i++) costs[i]=data.readFloatLE(16+i*4);
        p.resolve(costs);
      }
    });
  }
  fail(error) {
    this.failure??=error;
    if(this.pending) {clearTimeout(this.pending.timer); this.pending.reject(this.failure); this.pending=null;}
  }
  async score(state,actions,population,horizon,scene) {
    if(this.failure) throw this.failure;
    if(this.closed) throw new Error('Native worker is closed');
    if(this.pending) throw new Error('Concurrent score calls require separate workers');
    const k=scene.obstacles.length;
    if(!Number.isInteger(population)||population<1||!Number.isInteger(horizon)||horizon<1||
       k>16||population*horizon*2>64*1024*1024||
       !(actions instanceof Float32Array)||actions.length!==population*horizon*2)
      throw new Error('Invalid native scoring dimensions');
    const metadata=[...state,...scene.goal,...scene.obstacles.flatMap(o=>[o.x,o.y,o.r])];
    if(state.length!==2||scene.goal.length!==2||metadata.some(x=>!Number.isFinite(x))||
       actions.some(x=>!Number.isFinite(x)||Math.abs(x)>1)) throw new Error('Invalid state or actions');
    const header=Buffer.alloc(12+metadata.length*4);
    [population,horizon,k].forEach((v,i)=>header.writeUInt32LE(v,i*4));
    metadata.forEach((v,i)=>header.writeFloatLE(v,12+i*4));
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{this.fail(new Error('Native score timed out'));this.child.kill();},60000);
      this.pending={resolve,reject,timer,population,expected:16+population*4,length:0,chunks:[]};
      this.child.stdin.write(header);
      this.child.stdin.write(Buffer.from(actions.buffer,actions.byteOffset,actions.byteLength));
    });
  }
  async destroy() {
    this.closed=true;
    if(this.pending) {this.fail(new Error('Native worker destroyed'));this.child.kill();}
    else this.child.stdin.end();
    await this.exited;
  }
}
