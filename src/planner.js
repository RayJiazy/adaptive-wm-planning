import {Random} from './random.js';
import {clip, distance, rolloutPath, STEP} from './world.js';

export const PRESETS = {
  'fixed-small': {label:'Fixed · small', population:96, maxIterations:3, adaptive:false},
  'fixed-large': {label:'Fixed · large', population:192, maxIterations:8, adaptive:false},
  'adaptive': {label:'Adaptive', population:192, maxIterations:8, adaptive:true},
  'action-only': {label:'Action-only stop', population:192, maxIterations:8, adaptive:true, useGain:false},
  'gain-only': {label:'Gain-only stop', population:192, maxIterations:8, adaptive:true, useAction:false}
};
export const DEFAULTS = {
  horizon:12, eliteFraction:0.12, smoothing:0.2, minStd:0.08,
  minIterations:3, patience:2, actionThreshold:0.14, gainThreshold:0.025,
  useAction:true, useGain:true
};

export class CEMPlanner {
  constructor(model, options={}) {
    this.model=model;
    this.config={...DEFAULTS,...PRESETS.adaptive,...options};
    const c=this.config;
    if(!Number.isInteger(c.population)||c.population<2||!Number.isInteger(c.horizon)||c.horizon<1)
      throw new Error('population >= 2 and horizon >= 1 must be integers');
    if(!Number.isInteger(c.maxIterations)||c.maxIterations<1||c.minIterations<1||c.patience<1)
      throw new Error('Iteration and patience limits must be positive');
    if(c.eliteFraction<=0||c.eliteFraction>1||c.minStd<=0) throw new Error('Invalid CEM distribution settings');
    this.rng=new Random(options.seed??596); this.warm=null;
  }
  reset(){this.warm=null;}
  async plan(state, scene, {capture=false}={}) {
    const start=performance.now(),c=this.config,H=c.horizon,N=c.population,D=H*2;
    const mean=new Float32Array(D),std=new Float32Array(D).fill(0.65);
    // Receding-horizon warm start; all policies use this same initialization.
    if(this.warm) {
      mean.set(this.warm.subarray(2),0);
      mean[D-2]=this.warm[D-2];mean[D-1]=this.warm[D-1];
    } else {
      const dx=scene.goal[0]-state[0],dy=scene.goal[1]-state[1];
      const scale=Math.max(Math.hypot(dx,dy),STEP);
      for(let t=0;t<H;t++){mean[2*t]=dx/scale;mean[2*t+1]=dy/scale;}
    }
    let bestCost=Infinity,best=null,previousAction=null,stable=0,stopReason='budget limit';
    let firstCandidates=[];
    const history=[], eliteN=Math.max(2,Math.floor(N*c.eliteFraction));
    for(let iteration=0;iteration<c.maxIterations;iteration++) {
      const candidates=new Float32Array(N*D);
      candidates.set(mean,0);
      // Preserve the incumbent so best-so-far cost cannot worsen.
      if(best)candidates.set(best,D);
      for(let n=best?2:1;n<N;n++) {
        let zx=0,zy=0;
        for(let t=0;t<H;t++) {
          zx=0.55*zx+Math.sqrt(1-0.55**2)*this.rng.normal();
          zy=0.55*zy+Math.sqrt(1-0.55**2)*this.rng.normal();
          candidates[n*D+2*t]=clip(mean[2*t]+std[2*t]*zx,-1,1);
          candidates[n*D+2*t+1]=clip(mean[2*t+1]+std[2*t+1]*zy,-1,1);
        }
      }
      const costs=await this.model.score(state,candidates,N,H,scene);
      if(costs.length!==N||costs.some(v=>!Number.isFinite(v)))throw new Error('Invalid model cost batch');
      const order=Array.from({length:N},(_,i)=>i).sort((a,b)=>costs[a]-costs[b]);
      const oldBest=bestCost;
      if(costs[order[0]]<bestCost){bestCost=costs[order[0]];best=candidates.slice(order[0]*D,(order[0]+1)*D);}
      for(let d=0;d<D;d++) {
        let m=0,v=0;
        for(let e=0;e<eliteN;e++)m+=candidates[order[e]*D+d]/eliteN;
        for(let e=0;e<eliteN;e++)v+=(candidates[order[e]*D+d]-m)**2/eliteN;
        mean[d]=c.smoothing*mean[d]+(1-c.smoothing)*m;
        std[d]=Math.max(c.minStd,c.smoothing*std[d]+(1-c.smoothing)*Math.sqrt(v));
      }
      const action=Array.from(best.subarray(0,2));
      const actionChange=previousAction?distance(action,previousAction):null;
      const relativeGain=Number.isFinite(oldBest)?Math.max(0,(oldBest-bestCost)/Math.max(Math.abs(oldBest),1e-6)):null;
      const actionOK=!c.useAction||(actionChange!==null&&actionChange<c.actionThreshold);
      const gainOK=!c.useGain||(relativeGain!==null&&relativeGain<c.gainThreshold);
      stable=(actionOK&&gainOK)?stable+1:0;
      history.push({iteration:iteration+1,bestCost,actionChange,relativeGain,stable,rollouts:(iteration+1)*N});
      previousAction=action;
      if(capture&&iteration===0)firstCandidates=order.slice(0,32).map(n=>rolloutPath(state,candidates.subarray(n*D,(n+1)*D),H,scene));
      if(c.adaptive&&iteration+1>=c.minIterations&&stable>=c.patience){stopReason='decision stabilized';break;}
    }
    this.warm=best.slice();
    return {action:Array.from(best.subarray(0,2)),sequence:Array.from(best),bestCost,
      iterations:history.length,rollouts:history.length*N,modelSteps:history.length*N*H,
      latencyMs:performance.now()-start,stopReason,history,
      candidates:firstCandidates,path:capture?rolloutPath(state,best,H,scene):[]};
  }
}
