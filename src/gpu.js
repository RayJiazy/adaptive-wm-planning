/** One WebGPU invocation per candidate sequence. No pretrained network is used. */
export class GPUWorldModel {
  name='WebGPU · parallel proxy';
  static async create() {
    if(!globalThis.navigator?.gpu)throw new Error('WebGPU is unavailable in this browser');
    const adapter=await navigator.gpu.requestAdapter();
    if(!adapter)throw new Error('No WebGPU adapter available');
    const device=await adapter.requestDevice();
    const source=await fetch(new URL('./rollout.wgsl',import.meta.url)).then(r=>{if(!r.ok)throw new Error('Shader fetch failed');return r.text();});
    const module=device.createShaderModule({code:source});
    const info=await module.getCompilationInfo();
    if(info.messages.some(m=>m.type==='error'))throw new Error(info.messages.map(m=>m.message).join('\n'));
    const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
    return new GPUWorldModel(device,pipeline);
  }
  constructor(device,pipeline){this.device=device;this.pipeline=pipeline;this.buffers=null;this.capacity=0;}
  async score(state,actions,N,H,scene) {
    if(scene.obstacles.length>16)throw new Error('WebGPU proxy supports at most 16 obstacles');
    const d=this.device,actionBytes=actions.byteLength;
    if(!this.buffers||this.capacity!==actionBytes||this.population!==N) {
      if(this.buffers)for(const b of Object.values(this.buffers))b.destroy();
      this.capacity=actionBytes;this.population=N;
      this.buffers={
        actions:d.createBuffer({size:actionBytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),
        params:d.createBuffer({size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),
        obstacles:d.createBuffer({size:16*16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),
        costs:d.createBuffer({size:N*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),
        read:d.createBuffer({size:N*4,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})
      };
      this.group=d.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:
        ['actions','params','obstacles','costs'].map((name,binding)=>({binding,resource:{buffer:this.buffers[name]}}))});
    }
    const p=new ArrayBuffer(32),floats=new Float32Array(p),ints=new Uint32Array(p);
    floats.set([...state,...scene.goal]);ints.set([N,H,scene.obstacles.length,0],4);
    const obstacles=new Float32Array(64);
    scene.obstacles.forEach((o,i)=>obstacles.set([o.x,o.y,o.r,0],i*4));
    d.queue.writeBuffer(this.buffers.actions,0,actions);
    d.queue.writeBuffer(this.buffers.params,0,p);d.queue.writeBuffer(this.buffers.obstacles,0,obstacles);
    const encoder=d.createCommandEncoder(),pass=encoder.beginComputePass();
    pass.setPipeline(this.pipeline);pass.setBindGroup(0,this.group);pass.dispatchWorkgroups(Math.ceil(N/64));pass.end();
    encoder.copyBufferToBuffer(this.buffers.costs,0,this.buffers.read,0,N*4);d.queue.submit([encoder.finish()]);
    await this.buffers.read.mapAsync(GPUMapMode.READ);
    const result=new Float32Array(this.buffers.read.getMappedRange()).slice();this.buffers.read.unmap();
    return result;
  }
  destroy(){if(this.buffers)for(const b of Object.values(this.buffers))b.destroy();this.device.destroy();}
}
