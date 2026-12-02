struct Params { state:vec2f, goal:vec2f, count:u32, horizon:u32, obstacleCount:u32, pad:u32 }
@group(0) @binding(0) var<storage,read> actions:array<vec2f>;
@group(0) @binding(1) var<uniform> p:Params;
@group(0) @binding(2) var<storage,read> obstacles:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> costs:array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let n=id.x;if(n>=p.count){return;}
  var state=p.state;var cost=0.0;
  for(var t=0u;t<p.horizon;t++) {
    let a=actions[n*p.horizon+t];var next=clamp(state+0.075*a,vec2f(0.022),vec2f(0.978));
    let segment=next-state;var collision=false;
    for(var j=0u;j<p.obstacleCount;j++) {
      let o=obstacles[j];let u=clamp(dot(o.xy-state,segment)/(dot(segment,segment)+1e-12),0.0,1.0);
      let e=state+u*segment-o.xy;
      if(dot(e,e)<(o.z+0.022)*(o.z+0.022)){collision=true;break;}
    }
    if(collision){cost+=3.0;next=state;}
    state=next;let delta=state-p.goal;cost+=0.3*dot(delta,delta)+0.003*dot(a,a);
  }
  let delta=state-p.goal;costs[n]=cost+12.0*dot(delta,delta);
}
