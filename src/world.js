export const STEP = 0.075;
export const ROBOT_RADIUS = 0.022;
export const GOAL_TOLERANCE = 0.075;
export const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** Scenarios belong to our analytic LatentNav-2D proxy, not a robotics benchmark. */
export function makeScenario(name = 'gate', seed = 0) {
  const shift = ((seed % 7) - 3) * 0.012;
  const scenarios = {
    open: {name:'Open field', start:[0.12,0.18+shift], goal:[0.86,0.82-shift], obstacles:[]},
    gate: {name:'Narrow passage', start:[0.13,0.24+shift], goal:[0.87,0.76-shift],
      obstacles:[{x:0.5,y:0.22,r:0.19},{x:0.5,y:0.78,r:0.19}]},
    clutter: {name:'Cluttered field', start:[0.12,0.14+shift], goal:[0.87,0.85-shift],
      obstacles:[{x:0.34,y:0.39,r:0.12},{x:0.59,y:0.58,r:0.13},{x:0.73,y:0.29,r:0.10}]}
  };
  if (!scenarios[name]) throw new Error(`Unknown scenario: ${name}`);
  return {id:name, seed, ...structuredClone(scenarios[name])};
}

/** Swept segment-circle collision test prevents tunnelling through obstacles. */
export function intersects(ax, ay, bx, by, obstacle) {
  const dx=bx-ax, dy=by-ay;
  const u=clip(((obstacle.x-ax)*dx+(obstacle.y-ay)*dy)/(dx*dx+dy*dy+1e-12),0,1);
  const ex=ax+u*dx-obstacle.x, ey=ay+u*dy-obstacle.y;
  return ex*ex+ey*ey < (obstacle.r+ROBOT_RADIUS)**2;
}

export function transition(state, action, obstacles) {
  const x=clip(state[0]+STEP*clip(action[0],-1,1),ROBOT_RADIUS,1-ROBOT_RADIUS);
  const y=clip(state[1]+STEP*clip(action[1],-1,1),ROBOT_RADIUS,1-ROBOT_RADIUS);
  const collision=obstacles.some(o=>intersects(state[0],state[1],x,y,o));
  return {state:collision ? [...state] : [x,y], collision};
}

/** WorldModel interface: async score(state, flatActions, population, horizon, scene).
 * A visual encoder/predictor adapter can implement the same contract; this model
 * uses analytic positions and is intentionally not a pretrained visual model.
 */
export class AnalyticWorldModel {
  name = 'CPU · analytic proxy';
  async score(state, actions, population, horizon, scene) {
    const costs=new Float32Array(population);
    for(let n=0;n<population;n++) {
      let x=state[0],y=state[1],cost=0;
      for(let t=0;t<horizon;t++) {
        const idx=(n*horizon+t)*2, ax=actions[idx],ay=actions[idx+1];
        let nx=clip(x+STEP*ax,ROBOT_RADIUS,1-ROBOT_RADIUS);
        let ny=clip(y+STEP*ay,ROBOT_RADIUS,1-ROBOT_RADIUS);
        let hit=false;
        for(const o of scene.obstacles) if(intersects(x,y,nx,ny,o)){hit=true;break;}
        if(hit){cost+=3;nx=x;ny=y;}
        x=nx;y=ny;
        cost+=0.3*((x-scene.goal[0])**2+(y-scene.goal[1])**2)+0.003*(ax*ax+ay*ay);
      }
      costs[n]=cost+12*((x-scene.goal[0])**2+(y-scene.goal[1])**2);
    }
    return costs;
  }
}

export function rolloutPath(state, actions, horizon, scene) {
  const path=[[...state]];
  for(let t=0;t<horizon;t++) {
    const next=transition(path.at(-1),[actions[t*2],actions[t*2+1]],scene.obstacles);
    path.push(next.state);
  }
  return path;
}
