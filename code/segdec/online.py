import numpy as np
from .core import gen, paths, TYPES, P, flows_ok, risk
class OnlineEnv:
    def __init__(self,seed,n=24,B=8,M=40):
        self.I=gen(n,seed); self.prm=P(); self.ps=paths(self.I,TYPES,M,seed+1000)
        self.rng=np.random.default_rng(seed+7); self.B=B
        self.S=np.zeros(self.I.m(),bool); self.D=np.zeros(self.I.n,int)
        cov=np.asarray(self.ps["NI"].sum(axis=0)).ravel(); ok=self.I.da
        # only nodes whose isolation is affordable within the online budget
        aff=np.array([0.5*len(self.I.ie[v])+0.2<=B for v in range(self.I.n)])
        idx=np.where((cov>0)&ok&aff)[0]; self.cand=idx[np.argsort(-cov[idx])][:4].tolist()
    def _sample(self):
        r=risk(self.D,self.prm); rk=np.asarray(self.ps["NI"]@r).ravel()
        alive=np.asarray(self.ps["EI"]@self.S.astype(float)).ravel()==0
        w=np.zeros(self.ps["M"])
        for ti,th in enumerate(TYPES):
            idx=self.ps["tidx"][ti]; idx=idx[alive[idx]]
            if len(idx)==0: continue
            u=self.ps["W"][idx]-th.rho*rk[idx]; z=self.prm.lam*(u-u.max()); e=np.exp(z);e/=e.sum()
            w[idx]=self.ps["pt"][ti]*e
        if w.sum()==0: return None
        k=self.rng.choice(self.ps["M"],p=w/w.sum())
        return dict(ti=int(self.ps["ti"][k]),path=self.ps["nodes"][k][0],pos=0,W=self.ps["W"][k])
    def reset(self):
        self.S[:]=False;self.D[:]=0;self.spent=0.;self.att=self._sample();self.done=self.att is None
        particles=[]
        for _ in range(64):
            p=self._sample()
            if p is not None:
                particles.append(p)
        return particles
    def actions(self):
        a=[("wait",-1)]
        for v in self.cand: a+=[("iso",v),("tier",v)]
        return a
    def act_cost(self,act):
        k,v=act
        if k=="wait": return 0.
        if k=="iso": return 0.5*len(self.I.ie[v])+0.2
        if k=="tier":
            kk=self.D[v]
            return np.inf if kk>=len(self.prm.q)-1 else self.prm.tc[kk+1]-self.prm.tc[kk]+0.5
    def apply(self,act):
        k,v=act;c=self.act_cost(act)
        if c==np.inf or self.spent+c>self.B: return -0.01
        self.spent+=c
        if k=="iso":
            ie=self.I.ie[v];old=self.S.copy();self.S[ie]=True
            if not flows_ok(self.I,self.S): self.S[:]=old;self.spent-=c;return -0.01
        elif k=="tier": self.D[v]+=1
        return -c
    def step_att(self,att):
        if att is None: return None,0.,True
        v=att["path"][att["pos"]];th=TYPES[att["ti"]]
        if self.D[v]>0 and self.rng.random()<self.prm.q[self.D[v]]*(1-th.stealth):
            return att,self.prm.gamma*self.prm.g,True
        if v in set(self.I.jew.tolist()): return att,-att["W"],True
        att["pos"]+=1
        return (att,0.,True) if att["pos"]>=len(att["path"]) else (att,0.,False)
    def obs(self,att,det):
        if att is None: return ("end",-1)
        v=att["path"][att["pos"]]
        if det: return ("alert",v)
        a=self.prm.a[self.D[v]] if self.D[v]>0 else self.prm.f
        if self.rng.random()<a: return ("susp",v)
        return ("none",-1)
def _update(env,bel,o):
    if not bel: return bel
    w=[]
    for b in bel:
        v=b["path"][min(b["pos"],len(b["path"])-1)]
        if o[0]=="alert": w.append(1. if o[1]==v and env.D[v]>0 else 1e-3)
        elif o[0]=="susp":
            a=env.prm.a[env.D[v]] if env.D[v]>0 else env.prm.f
            w.append(a if o[1]==v else 1e-3)
        else: w.append(.5)
    w=np.array(w);w/=w.sum();idx=env.rng.choice(len(bel),size=len(bel),p=w);nb=[]
    for i in idx:
        b=dict(bel[i])
        if b["pos"]<len(b["path"])-1: b["pos"]+=1
        nb.append(b)
    return nb
def pomcp(env,bel,nsims=64,horizon=6):
    acts=env.actions();Q=np.zeros(len(acts));N=np.zeros(len(acts))
    state=env.rng.bit_generator.state  # planning must not advance the episode stream
    for it in range(nsims):
        ai=env.rng.integers(len(acts)) if it<len(acts) else int(np.argmax(Q+2*np.sqrt(np.log(it+1)/(N+1))))
        b=bel[env.rng.integers(len(bel))] if bel else None
        saved=(env.S.copy(),env.D.copy(),env.spent,env.att)
        env.att=dict(b) if b else None; tot=env.apply(acts[ai])
        for d in range(horizon):
            if env.att is None: break
            att,r2,done=env.step_att(env.att);tot+=r2*0.95**d;env.att=att
            if done: break
        env.S[:],env.D[:],env.spent,env.att=saved
        N[ai]+=1;Q[ai]+=(tot-Q[ai])/N[ai]
    env.rng.bit_generator.state=state
    return acts[int(np.argmax(Q))]
def _feat(env,bel):
    mass=np.zeros(len(env.cand))
    for b in bel:
        v=b["path"][min(b["pos"],len(b["path"])-1)]
        if v in env.cand: mass[env.cand.index(v)]+=1
    return np.concatenate([mass/max(len(bel),1),[env.spent/env.B]])
def train_rl(env,episodes=120,horizon=8):
    na=len(env.actions());nf=len(env.cand)+1;theta=np.zeros((na,nf));base=0.
    for ep in range(episodes):
        bel=env.reset();traj=[];tot=0.
        for t in range(horizon):
            if env.done: break
            f=_feat(env,bel);z=theta@f;z-=z.max();pr=np.exp(z);pr/=pr.sum()
            ai=env.rng.choice(len(pr),p=pr);tot+=env.apply(env.actions()[ai])
            att,r2,done=env.step_att(env.att);tot+=r2;env.att=att;env.done=done
            bel=_update(env,bel,env.obs(att,r2>0 and done));traj.append((f,ai))
            if done: break
        base=.9*base+.1*tot;adv=tot-base
        for f,ai in traj:
            z=theta@f;z-=z.max();pr=np.exp(z);pr/=pr.sum();g=-pr;g[ai]+=1
            theta+=.05*adv*np.outer(g,f)
    return theta
def run_policy(env,pol,theta=None,horizon=8):
    bel=env.reset();tot=0.;last=("none",-1);n_acts=0
    for t in range(horizon):
        if env.done: break
        if pol=="wait": act=("wait",-1)
        elif pol=="alert_greedy":
            act=("iso",last[1]) if last[0] in ("alert","susp") and last[1] in env.cand else ("wait",-1)
        elif pol=="pomcp": act=pomcp(env,bel)
        elif pol=="rl":
            f=_feat(env,bel);z=theta@f;z-=z.max();pr=np.exp(z);pr/=pr.sum()
            act=env.actions()[env.rng.choice(len(pr),p=pr)]
        if act[0]!="wait": n_acts+=1
        tot+=env.apply(act);att,r2,done=env.step_att(env.att);tot+=r2;env.att=att;env.done=done
        last=env.obs(att,r2>0 and done);bel=_update(env,bel,last)
        if done: break
    return tot,n_acts
def online_episode(seed,n,B,pol,episodes=6):
    env=OnlineEnv(seed,n,B);theta=train_rl(env) if pol=="rl" else None
    rs=[run_policy(env,pol,theta) for _ in range(episodes)]
    return float(np.mean([r[0] for r in rs])), float(np.mean([r[1] for r in rs]))
