# Independent report-inspired research extension; see upstream LICENSE and attribution.

# ---- audit.py ----
"""OCBench offline dataset diagnostics, independently implemented from the public API.
This is not the original M3 training or expert-generation implementation.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def episode_bounds(terminals, n_actions):
    """Return half-open action ranges. Reject incomplete or ambiguous shards."""
    terminal = np.asarray(terminals).reshape(-1)
    if len(terminal) != n_actions or not np.isin(terminal, [0, 1]).all():
        raise ValueError("terminals must be binary and aligned with actions")
    stops = np.flatnonzero(terminal) + 1
    if not len(stops) or stops[-1] != n_actions:
        raise ValueError("expected completed episodes ending in a terminal flag")
    return list(zip(np.r_[0, stops[:-1]], stops))


def audit(path, gripper_index, threshold, success_reward, success_only=False):
    with np.load(path, allow_pickle=False) as f:
        actions = np.asarray(f["actions"])
        observations = np.asarray(f["observations"])
        rewards = np.asarray(f["rewards"]).reshape(-1)
        bounds = episode_bounds(f["terminals"], len(actions))
        if actions.ndim != 2 or observations.ndim != 2:
            raise ValueError("expected 2D state observations and actions")
        if len(rewards) != len(actions):
            raise ValueError("rewards must align with actions")
        if len(observations) not in (len(actions), len(actions) + len(bounds)):
            raise ValueError("unsupported observation interval or observation layout")
        if not all(np.isfinite(x).all() for x in (observations, actions, rewards)):
            raise ValueError("nonfinite data")
        if not -actions.shape[1] <= gripper_index < actions.shape[1]:
            raise ValueError("invalid gripper index")
        successes = [bool(np.any(rewards[a:b] >= success_reward)) for a,b in bounds]
        lengths, changes, first_switch = [], [], []
        for (a,b), success in zip(bounds, successes):
            if success_only and not success:
                continue
            lengths.append(b-a)
            state = actions[a:b, gripper_index] >= threshold
            indices = np.flatnonzero(state[1:] != state[:-1]) + 1
            changes.append(len(indices))
            if len(indices):
                first_switch.append(float(indices[0] / (b-a)))
        return {
            "file": str(path), "episodes_total": len(bounds),
            "reward_threshold_successes": sum(successes),
            "reward_threshold_success_rate": sum(successes)/len(bounds),
            "episodes_analyzed": len(lengths), "transitions_analyzed": sum(lengths),
            "mean_episode_length": float(np.mean(lengths)) if lengths else None,
            "mean_gripper_threshold_switches": float(np.mean(changes)) if changes else None,
            "median_first_switch_fraction": float(np.median(first_switch)) if first_switch else None,
            "gripper_index": gripper_index, "gripper_threshold": threshold,
            "success_reward": success_reward, "success_only": success_only,
            "note": "Reward threshold is a proxy for success; gripper switch is not a physical grasp event."
        }


def gaps(path):
    """Read dataset,width,updates,success_rate CSV; compare matched checkpoints."""
    groups = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], int(row["updates"]))
            width, rate = int(row["width"]), float(row["success_rate"])
            if width not in (1024,4096) or not 0 <= rate <= 1:
                raise ValueError("expected widths 1024/4096 and fractional rates")
            if width in groups.setdefault(key, {}):
                raise ValueError(f"duplicate result: {key}, {width}")
            groups[key][width] = rate
    result = []
    for (name, updates), values in sorted(groups.items()):
        if set(values) != {1024,4096}:
            raise ValueError(f"missing matched model result: {name}, {updates}")
        result.append({"dataset": name, "updates":updates,
                       "small":values[1024], "large":values[4096],
                       "width_gap_pp":round(100*(values[4096]-values[1024]), 6)})
    return result


def audit_main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("audit")
    d.add_argument("npz", type=Path)
    d.add_argument("--gripper-index", type=int, required=True)
    d.add_argument("--threshold", type=float, required=True)
    d.add_argument("--success-reward", type=float, required=True)
    d.add_argument("--success-only", action="store_true")
    g = sub.add_parser("gaps")
    g.add_argument("csv", type=Path)
    a = p.parse_args()
    result = (audit(a.npz, a.gripper_index, a.threshold, a.success_reward, a.success_only)
              if a.command == "audit" else gaps(a.csv))
    print(json.dumps(result, indent=2, allow_nan=False))



# ---- train_bc.py ----
"""Independent NumPy action-chunk BC baseline for OCBench NPZ shards.
Not the report's HT policy or Clean expert. Uses MSE and offline validation.
"""
import argparse
from pathlib import Path
import numpy as np


class Shard:
    def __init__(self, path, horizon, success_reward, gripper_index, threshold, max_switches):
        with np.load(path, allow_pickle=False) as f:
            self.obs = np.asarray(f["observations"], dtype=np.float32)
            self.act = np.asarray(f["actions"], dtype=np.float32)
            rewards = np.asarray(f["rewards"]).reshape(-1)
            episodes = episode_bounds(f["terminals"], len(self.act))
        if self.obs.ndim != 2 or self.act.ndim != 2 or len(rewards) != len(self.act):
            raise ValueError("expected aligned state/action/reward arrays")
        extra = len(self.obs) - len(self.act)
        if extra not in (0, len(episodes)):
            raise ValueError("unsupported observation layout")
        offset = int(extra != 0)
        self.horizon = horizon
        self.action_starts, self.obs_starts, self.counts = [], [], []
        for i, (a,b) in enumerate(episodes):
            if not np.any(rewards[a:b] >= success_reward):
                continue
            if max_switches is not None:
                grip = self.act[a:b, gripper_index] >= threshold
                if np.count_nonzero(grip[1:] != grip[:-1]) > max_switches:
                    continue
            count = b-a-horizon+1
            if count > 0:
                self.action_starts.append(a)
                self.obs_starts.append(a+i*offset)
                self.counts.append(count)
        if not self.counts:
            raise ValueError("no eligible full action chunks")
        self.action_starts = np.asarray(self.action_starts)
        self.obs_starts = np.asarray(self.obs_starts)
        self.ends = np.cumsum(self.counts)

    def sample(self, rng, batch):
        selected = rng.integers(self.ends[-1], size=batch)
        ep = np.searchsorted(self.ends, selected, side="right")
        previous = np.r_[0, self.ends[:-1]][ep]
        delta = selected-previous
        x = self.obs[self.obs_starts[ep]+delta]
        a = self.action_starts[ep]+delta
        y = self.act[a[:,None]+np.arange(self.horizon)[None,:]]
        return x, y.reshape(batch, -1)


class MLP:
    def __init__(self, dimensions, rng):
        self.w = [rng.standard_normal((a,b)).astype(np.float32)*np.sqrt(2/a)
                  for a,b in zip(dimensions[:-1],dimensions[1:])]
        self.b = [np.zeros(w.shape[1], dtype=np.float32) for w in self.w]
        self.params = self.w+self.b
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        h = [x]
        for i,(w,b) in enumerate(zip(self.w,self.b)):
            z = h[-1]@w+b
            h.append(np.maximum(z,0) if i<len(self.w)-1 else z)
        return h

    def update(self, x, y, lr):
        h=self.forward(x)
        error=h[-1]-y
        grad=2*error/error.size
        gw,gb=[],[]
        for i in range(len(self.w)-1,-1,-1):
            gw.append(h[i].T@grad)
            gb.append(grad.sum(axis=0))
            if i:
                grad=(grad@self.w[i].T)*(h[i]>0)
        self.t+=1
        for p,m,v,g in zip(self.params,self.m,self.v,gw[::-1]+gb[::-1]):
            m*=.9; m+=.1*g
            v*=.999; v+=.001*g*g
            p-=lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)
        return float(np.mean(error**2))


def numpy_bc_main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path); p.add_argument("val",type=Path)
    p.add_argument("--width",type=int,default=128); p.add_argument("--depth",type=int,default=2)
    p.add_argument("--horizon",type=int,default=25); p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--batch",type=int,default=64); p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--success-reward",type=float,required=True)
    p.add_argument("--gripper-index",type=int,required=True)
    p.add_argument("--threshold",type=float,required=True)
    p.add_argument("--max-switches",type=int)
    a=p.parse_args()
    if min(a.width,a.depth,a.horizon,a.steps,a.batch)<=0: p.error("positive training dimensions required")
    if a.train.resolve()==a.val.resolve(): p.error("use distinct training and validation shards")
    args=(a.horizon,a.success_reward,a.gripper_index,a.threshold)
    train=Shard(a.train,*args,a.max_switches)
    val=Shard(a.val,*args,None)
    rng=np.random.default_rng(a.seed)
    x,y=train.sample(rng,4096)
    xm,xs=x.mean(0),np.maximum(x.std(0),1e-5)
    ym,ys=y.mean(0),np.maximum(y.std(0),1e-5)
    vx,vy=val.sample(np.random.default_rng(12345),1024)
    model=MLP([x.shape[1]]+[a.width]*a.depth+[y.shape[1]],rng)
    print("step,train_normalized_mse,validation_action_mse")
    for step in range(1,a.steps+1):
        x,y=train.sample(rng,a.batch)
        loss=model.update((x-xm)/xs,(y-ym)/ys,a.lr)
        if step==1 or step%100==0 or step==a.steps:
            pred=model.forward((vx-xm)/xs)[-1]*ys+ym
            print(f"{step},{loss:.8f},{np.mean((pred-vy)**2):.8f}",flush=True)



# ---- m3_expert.py ----
"""Independent, report-inspired OCBench block expert ablations.

This uses the public OCBench CPU planner API, not the research group's code.
Parameters are illustrative; no equivalence with the report is asserted.
"""
from dataclasses import dataclass
import numpy as np

STAGES = (
    "deterministic waypoints", "Hermite interpolation", "expanded keyframes",
    "global path variation", "local XY curves", "grasp yaw variation",
    "tilt and contact perturbation", "pause and closure variation",
    "random retreat", "longer fixed durations", "random phase durations",
    "random object order", "random clearing pose", "mistakes and recovery",
)

@dataclass(frozen=True)
class Ablation:
    stage: int = 0
    disabled: tuple = ()
    grasp_mode: str = "both"
    def active(self, stage):
        return self.stage >= stage and stage not in self.disabled

def grasp_event(config, rng):
    """Choose discrete grasp event; early closure is not presumed successful."""
    if not config.active(7):
        return True, "pick_hold"
    mode = config.grasp_mode
    pause = True if mode == "closure-only" else bool(rng.random() < .5)
    if mode == "pause-only":
        return pause, "pick_end"
    if pause:
        return pause, str(rng.choice(["pick_end", "pick_hold"]))
    return pause, "pick_end" if mode == "no-early" else str(rng.choice(["pick_start", "pick_end"]))

def make_expert(env, config, rng):
    from ocbench import lie
    from ocbench.oracles.controllers.block import BlockController
    from ocbench.oracles.primitives.cube import CubePrimitive

    class Primitive(CubePrimitive):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._max_pick_retries = 2 if config.active(13) else 0

        def sample_effector_goal(self):
            if config.active(8):
                p = rng.uniform(*env.unwrapped._arm_sampling_bounds)
                return self.to_pose(p, rng.uniform(-np.pi, np.pi))
            lo, hi = env.unwrapped._arm_sampling_bounds
            return self.to_pose((lo + hi) / 2, 0.)

        def compute_keyframes(self, inp):
            start, obj, goal, final = (inp[k] for k in (
                "effector_initial", "block_initial", "block_goal", "effector_goal"))
            obj_xyz, goal_xyz = obj.translation(), goal.translation()
            yaw = self.get_yaw(self.shortest_yaw(self.get_yaw(start), self.get_yaw(obj), obj_xyz))
            if config.active(5):
                yaw += rng.choice([-1, 0, 1]) * np.pi/2 + rng.uniform(-.04,.04)
            tilt = rng.uniform(-.12,.12,2) if config.active(6) else np.zeros(2)
            contact = rng.uniform(-.004,.004,3) if config.active(6) else np.zeros(3)
            height = rng.uniform(.09,.15) if config.active(3) else .13
            pick = self.to_pose(obj_xyz + contact, yaw, *tilt)
            place = self.to_pose(goal_xyz, self.get_yaw(goal), *(.2*tilt))
            pause, closure = grasp_event(config, rng)
            poses = {"initial": start, "pick": self.above(pick,height), "pick_start": pick,
                     "pick_end": pick}
            if pause:
                poses["pick_hold"] = pick
            poses["postpick"] = self.above(pick,height)
            if config.active(3):
                center = (obj_xyz+goal_xyz)/2 + [0,0,height+.03]
                center[:2] += rng.uniform(-.05,.05,2)
                lo,hi=env.unwrapped._arm_sampling_bounds
                poses["carry"] = self.to_pose(np.clip(center,lo,hi),yaw)
            poses.update(place=self.above(place,height), place_start=place, place_end=place,
                         postplace=self.above(place,height), final=final)
            if not config.active(2):
                # Baseline has no separate contact approach waypoint.
                poses.pop("pick_start")
                if closure == "pick_start":
                    closure = "pick_end"
            if not pause and closure == "pick_hold":
                closure = "pick_end"
            times, grasps = {}, {}
            t, grip = 0., 0.
            for i, name in enumerate(poses):
                if i:
                    duration = .2 if name == "pick_hold" else .55
                    duration *= 1.5 if config.active(9) else 1.
                    if config.active(10):
                        duration *= rng.uniform(.75,1.25)
                    t += duration
                times[name] = t
                if name == closure:
                    grip = 1.
                if name == "place_end":
                    grip = 0.
                grasps[name] = grip
            times = self._smooth_keyframe_times(times,poses)
            self._gates = [self.gate(times[n],poses[n]) for n in ("pick","place")]
            self._vertical_phases = []
            if config.active(4):
                spans = [("pick","pick_start" if "pick_start" in poses else "pick_end"),
                         ("pick_hold" if pause else "pick_end","postpick"),
                         ("place","place_start"),("place_end","postplace")]
                self._vertical_phases = [
                    dict(start=times[a],end=times[b],xy_curve=rng.uniform(-.018,.018,(2,2)))
                    for a,b in spans]
            return times,poses,grasps

        def compute_plan(self, times, poses, grasps):
            if config.active(1):
                return super().compute_plan(times, poses, grasps)
            # Quintic interpolation between waypoints; no random path offsets.
            plan, rotations = [], []
            for t in np.arange(0,times[-1],self._env_dt):
                i = min(max(np.searchsorted(times,t,side="right")-1,0),len(times)-2)
                u = (t-times[i])/(times[i+1]-times[i])
                u = u**3*(10-15*u+6*u*u)
                r=lie.interpolate(poses[i].rotation(),poses[i+1].rotation(),u)
                xyz=(1-u)*poses[i].translation()+u*poses[i+1].translation()
                plan.append([*xyz,r.compute_yaw_radians(),(1-u)*grasps[i]+u*grasps[i+1]])
                rotations.append(r)
            self._plan_rotations=rotations
            self._plan_time=0.
            self._last_time=None
            return np.asarray(plan)

    class Expert(BlockController):
        def _sample_segment_dt(self):
            return 1.
        def reset(self, ob, info, transition_idx=0):
            self._reset_episode_state(transition_idx)
            self._stack_anywhere_goal_xyzs = None
            self._goal_order = (rng.permutation(env.unwrapped._num_cubes) if config.active(11)
                                else np.arange(env.unwrapped._num_cubes))
            self._agent = Primitive(env=env,segment_dt=self._segment_dt)
            self._reset_active(ob,info,transition_idx)
        def _sample_clear_pos(self, info):
            if config.active(12):
                return super()._sample_clear_pos(info)
            e=env.unwrapped
            lo,hi=e._target_sampling_bounds
            avoid=[self._block_pos(info,i)[:2] for i in range(e._num_cubes)]
            avoid += [self._target_pos(i)[:2] for i in range(e._num_cubes)]
            candidates=np.array([[x,y] for x in np.linspace(lo[0],hi[0],5)
                                 for y in np.linspace(lo[1],hi[1],5)])
            scores=np.min(np.linalg.norm(candidates[:,None,:]-np.array(avoid)[None,:,:],axis=-1),axis=1)
            return np.r_[candidates[np.argmax(scores)],e._cube_size]
        def _choose_subgoal(self, info):
            if config.active(13):
                return super()._choose_subgoal(info)
            return self._goal_subgoal(info)
    return Expert(env=env,p_mistake=.1 if config.active(13) else 0.)

def generate(args):
    import json
    from pathlib import Path
    import ocbench
    config=Ablation(args.stage,tuple(args.disable),args.grasp_mode)
    rng=np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    env=ocbench.make("block-cpu-double-task1-v0")
    obs, act, rewards, terminals, successes = [], [], [], [], []
    attempts=0
    try:
        while len(successes)<args.episodes and attempts<args.episodes*args.max_attempt_multiplier:
            attempts+=1
            ob,info=env.reset(seed=int(rng.integers(0,2**31)))
            expert=make_expert(env,config,rng)
            expert.reset(ob,info)
            eo,ea,er,et=[],[],[],[]
            success=False
            healthy=True
            done=False
            while not done:
                a=np.clip(expert.select_action(ob,info),-1,1)
                nxt,r,terminated,truncated,info=env.step(a)
                done=bool(terminated or truncated)
                eo.append(np.asarray(ob).copy()); ea.append(a.copy())
                er.append(r); et.append(done)
                success |= bool(info["success"])
                healthy &= bool(info["healthy"])
                ob=nxt
            if healthy and (success or not args.success_only):
                obs.extend(eo); act.extend(ea); rewards.extend(er); terminals.extend(et)
                successes.append(success)
    finally:
        env.close()
    if not successes:
        raise RuntimeError("No eligible episodes; inspect the controller and success filter.")
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,observations=np.asarray(obs,np.float32),actions=np.asarray(act,np.float32),
                        rewards=np.asarray(rewards,np.float32),terminals=np.asarray(terminals,bool),
                        episode_success=np.asarray(successes,bool))
    print(json.dumps(dict(attempted=attempts,retained=len(successes),retained_success=float(np.mean(successes)),
                          stage=args.stage,disabled=args.disable,grasp_mode=args.grasp_mode)))
    if len(successes)<args.episodes:
        raise RuntimeError("Requested episode count not reached; partial dataset saved.")


# ---- m3_policy.py ----
"""Independent heteroscedastic Student-t regression and rollout tools."""
import json
from pathlib import Path
import numpy as np

def ht_loss_numpy(mean, log_var, target, nu=3.):
    d=target.shape[-1]
    return .5*d*log_var+.5*(nu+d)*np.log1p(
        np.sum((mean-target)**2,axis=-1)/(nu*np.exp(log_var)))

def build_model(in_dim,out_dim,width,depth):
    import torch
    from torch import nn
    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.input=nn.Linear(in_dim,width)
            self.blocks=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU())
                                      for _ in range(depth-1))
            self.mean=nn.Linear(width,out_dim)
            self.logvar=nn.Linear(width,1)
        def forward(self,x):
            h=self.input(x)
            for block in self.blocks:
                h=h+block(h)
            return self.mean(h),self.logvar(h).squeeze(-1).clamp(-10,6)
    return Policy()

def train(a):
    import torch
    if Path(a.train).resolve()==Path(a.val).resolve():
        raise ValueError("Training and validation must be independent")
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    # -inf keeps all episodes in a generated success-only dataset; set an explicit threshold for mixed data.
    tr=Shard(a.train,a.horizon,a.success_reward,-1,0,None)
    va=Shard(a.val,a.horizon,a.success_reward,-1,0,None)
    device=torch.device(a.device)
    x,y=tr.sample(rng,4096)
    xm,xs=x.mean(0),np.maximum(x.std(0),1e-5)
    ym,ys=y.mean(0),np.maximum(y.std(0),1e-5)
    model=build_model(x.shape[-1],y.shape[-1],a.width,a.depth).to(device)
    optim=torch.optim.Adam(model.parameters(),lr=a.lr)
    tensor=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
    vx,vy=va.sample(np.random.default_rng(12345),a.validation_size)
    vx=tensor((vx-xm)/xs); vy=tensor((vy-ym)/ys)
    d=y.shape[-1]
    def loss(mu,lv,target):
        residual=(mu-target).square().sum(-1)
        return (.5*d*lv+.5*(a.nu+d)*torch.log1p(residual/(a.nu*lv.exp()))).mean()/d
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    for step in range(1,a.steps+1):
        x,y=tr.sample(rng,a.batch)
        target=tensor((y-ym)/ys)
        mu,lv=model(tensor((x-xm)/xs))
        objective=loss(mu,lv,target) if a.objective=="ht" else (mu-target).square().mean()
        optim.zero_grad(set_to_none=True); objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        optim.step()
        if step==1 or step%a.log_every==0 or step==a.steps:
            with torch.no_grad():
                m,v=model(vx)
                print(json.dumps(dict(step=step,train_loss=objective.item(),val_ht=loss(m,v,vy).item(),
                    val_mse=((m-vy)*tensor(ys)).square().mean().item(),val_log_variance=v.mean().item())),flush=True)
        if step%a.save_every==0 or step==a.steps:
            checkpoint=dict(model=model.state_dict(),in_dim=len(xm),out_dim=len(ym),width=a.width,
                            depth=a.depth,horizon=a.horizon,xm=xm.tolist(),xs=xs.tolist(),
                            ym=ym.tolist(),ys=ys.tolist(),step=step,objective=a.objective)
            torch.save(checkpoint,out)

def evaluate(a):
    import torch
    import ocbench
    from ocbench.mjwarp import make_env
    device=torch.device(a.device)
    c=torch.load(a.checkpoint,map_location=device,weights_only=True)
    model=build_model(c["in_dim"],c["out_dim"],c["width"],c["depth"]).to(device)
    model.load_state_dict(c["model"]);model.eval()
    family,backend,kwargs,limit=ocbench.parse_env_spec(a.env)
    if backend!="mjwarp":
        raise ValueError("MJWarp evaluator requires an environment without -cpu-")
    env=make_env(family,kwargs,a.episodes)
    rng=np.random.default_rng(a.seed)
    done=np.zeros(a.episodes,bool); success=done.copy()
    steps=np.zeros(a.episodes,int); returns=np.zeros(a.episodes)
    xm,xs,ym,ys=[np.asarray(c[k],np.float32) for k in ("xm","xs","ym","ys")]
    try:
        ob,_=env.reset(seeds=rng.integers(0,2**31,size=a.episodes,dtype=np.int32))
        while not done.all():
            with torch.no_grad():
                mu,_=model(torch.as_tensor((ob-xm)/xs,dtype=torch.float32,device=device))
            chunks=(mu.cpu().numpy()*ys+ym).reshape(a.episodes,c["horizon"],-1)
            for action in chunks.transpose(1,0,2):
                active=~done
                if not active.any(): break
                action=np.clip(action,env.single_action_space.low,env.single_action_space.high)
                action[done]=0.
                ob,reward,terminated,truncated,info=env.step(action)
                steps[active]+=1;returns[active]+=reward[active]
                end=active&(terminated|truncated|(steps>=limit))
                success[end]=np.asarray(info["success"])[end]
                done|=end
    finally:
        env.close()
    metrics=dict(episodes=a.episodes,success_rate=float(success.mean()),mean_return=float(returns.mean()),
                 mean_length=float(steps.mean()),seed=a.seed)
    print(json.dumps(metrics,indent=2))
    if a.output:
        Path(a.output).write_text(json.dumps(metrics,indent=2)+"\n")


# ---- m3.py ----
"""Command-line entry point for the independent demonstration analysis suite."""
import argparse

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    g=sub.add_parser("generate")
    g.add_argument("--stage",type=int,choices=range(len(STAGES)),default=0)
    g.add_argument("--disable",type=int,nargs="*",default=[],choices=range(1,14))
    g.add_argument("--grasp-mode",choices=["both","pause-only","closure-only","no-early"],default="both")
    g.add_argument("--episodes",type=int,default=100)
    g.add_argument("--seed",type=int,default=41)
    g.add_argument("--output",required=True)
    g.add_argument("--success-only",action=argparse.BooleanOptionalAction,default=True)
    g.add_argument("--max-attempt-multiplier",type=int,default=10)
    g.set_defaults(func=generate)
    t=sub.add_parser("train")
    for name in ("train","val","output"): t.add_argument("--"+name,required=True)
    for name,default in [("width",1024),("depth",8),("horizon",25),("steps",1000000),
                         ("batch",1024),("seed",41),("validation-size",6144),
                         ("save-every",50000),("log-every",1000)]:
        t.add_argument("--"+name,type=int,default=default)
    t.add_argument("--lr",type=float,default=1e-4);t.add_argument("--nu",type=float,default=3.)
    t.add_argument("--success-reward",type=float,default=float("-inf"))
    t.add_argument("--objective",choices=["ht","mse"],default="ht")
    t.add_argument("--device",default="cuda");t.set_defaults(func=train)
    e=sub.add_parser("evaluate")
    e.add_argument("--checkpoint",required=True);e.add_argument("--env",default="block-double-task1-v0")
    e.add_argument("--episodes",type=int,default=500);e.add_argument("--seed",type=int,default=42)
    e.add_argument("--device",default="cuda");e.add_argument("--output");e.set_defaults(func=evaluate)
    a=p.parse_args()
    if hasattr(a,"episodes") and a.episodes<=0: p.error("episodes must be positive")
    a.func(a)
if __name__=="__main__": main()

