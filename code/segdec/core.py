import numpy as np
from dataclasses import dataclass, field
from scipy.sparse import csr_matrix, lil_matrix, vstack
from scipy.sparse.csgraph import breadth_first_order, maximum_flow, dijkstra
from scipy.optimize import linprog
FRAC=np.array([.03,.45,.20,.06,.03,.18,.05]); PRIV=np.array([0,1,2,3,3,2,2]); VAL=np.array([1.,1.,4.,10.,8.,3.,9.])
EK=[(0,2,0,1),(1,2,1,1),(1,1,1,1),(2,3,3,2),(2,4,3,2),(4,2,3,2),(4,5,3,2),(1,5,1,1),(5,2,2,2),(2,6,4,3),(2,2,2,2)]
@dataclass
class AT: skill:int; patience:int; stealth:float; rho:float; prob:float
TYPES=[AT(1,6,.1,1.,.5),AT(2,10,.4,1.5,.35),AT(3,14,.7,2.,.15)]
@dataclass
class P:
    q:tuple=(0.,.25,.5,.75); tc:tuple=(0,1,2,4); lam:float=1.; gamma:float=.5; g:float=1.
    kappa:float=.2; alpha:float=.9; fpr:float=.01; fpp:float=.2
    pi:float=.10; a:tuple=(.5,.5,.30,.15); f:float=.10; ab:float=.35
    fallback:bool=True
@dataclass
class Inst:
    n:int; tier:np.ndarray; w:np.ndarray; priv:np.ndarray
    src:np.ndarray; dst:np.ndarray; req:np.ndarray; ec:np.ndarray
    ent:np.ndarray; jew:np.ndarray; flows:list; adj:list=field(default_factory=list); da:np.ndarray=None; ie:list=field(default_factory=list)
    def m(self): return len(self.src)
def gen(n,seed,erdos=False,cap=None):
    rng=np.random.default_rng(seed)
    cnt=np.maximum((FRAC*n).astype(int),1); cnt[1]=n-cnt.sum()+cnt[1]
    tier=np.repeat(np.arange(7),cnt); rng.shuffle(tier); nbt=[np.where(tier==t)[0] for t in range(7)]
    S=[];D=[];R=[];C=[]
    if erdos:
        for u in range(n):
            for v in rng.choice(n,size=rng.poisson(3.),replace=False):
                if u!=v: S.append(u);D.append(v);R.append(int(rng.integers(0,4)));C.append(int(rng.integers(1,4)))
    else:
        for (a,b,req,c) in EK:
            A,Bn=nbt[a],nbt[b]
            if len(A)==0 or len(Bn)==0: continue
            k=max(1,int(1.6*len(A)))
            if cap is not None: k=min(k,cap)
            for u in A:
                for v in rng.choice(Bn,size=min(k,len(Bn)),replace=False):
                    if u!=v: S.append(int(u));D.append(int(v));R.append(req);C.append(c)
    wp=rng.choice(nbt[1],size=min(3,len(nbt[1])),replace=False)
    ent=np.concatenate([nbt[0],wp]).astype(int)
    I=Inst(n,tier,VAL[tier],PRIV[tier],np.array(S),np.array(D),np.array(R),np.array(C,float),ent,np.where(np.isin(tier,[3,4,6]))[0],[])
    I.adj=[[] for _ in range(n)]
    for i,(u,v) in enumerate(zip(I.src,I.dst)): I.adj[u].append((v,i))
    da=~np.isin(tier,[3,4,6]); da[ent]=False; I.da=da
    od=np.argsort(I.dst,kind="stable"); ds=I.dst[od]; bd=np.searchsorted(ds,np.arange(n+1))
    I.ie=[od[bd[v]:bd[v+1]] for v in range(n)]
    for _ in range(min(5,len(nbt[1]))): I.flows.append((int(rng.choice(nbt[1])),int(rng.choice(nbt[3]))))
    return I
def reach(I,s,t,cut):
    rows=[];cols=[]
    for i,(u,v) in enumerate(zip(I.src,I.dst)):
        if not cut[i]: rows.append(u);cols.append(v)
    if not rows: return s==t
    A=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(I.n,I.n))
    _,pre=breadth_first_order(A,s,directed=True,return_predecessors=True)
    return pre[t]>=0 or t==s
def flows_ok(I,cut): return all(reach(I,s,t,cut) for s,t in I.flows)
def paths(I,types,M,seed,pt=None):
    rng=np.random.default_rng(seed)
    pt=np.array([t.prob for t in types]) if pt is None else np.asarray(pt); pt=pt/pt.sum()
    PL=[];tof=[];tg=[];ln=[]; js=set(I.jew.tolist())
    for ti,th in enumerate(types):
        got=0;tries=0
        while got<M and tries<60*M:
            tries+=1; s=int(rng.choice(I.ent)); pa=[s];ed=[];vis={s};cur=s;pv=I.priv[s]+th.skill;ok=False
            for _ in range(th.patience):
                op=[(v,i) for v,i in I.adj[cur] if v not in vis and I.req[i]<=pv]
                if not op: break
                vv=np.array([I.w[v]+.1 for v,_ in op]); v,i=op[rng.choice(len(op),p=vv/vv.sum())]
                pa.append(v);ed.append(i);vis.add(v);pv=max(pv,I.priv[v]+th.skill);cur=v
                if v in js: ok=True;break
            if ok: PL.append((tuple(pa),tuple(ed)));tof.append(ti);tg.append(cur);ln.append(len(pa));got+=1
    seen=set();keep=[]
    for k,(pe,ti) in enumerate(zip(PL,tof)):
        if (ti,pe) not in seen: seen.add((ti,pe));keep.append(k)
    PL=[PL[k] for k in keep];ti=np.array([tof[k] for k in keep]);tg=np.array([tg[k] for k in keep]);ln=np.array([ln[k] for k in keep]);Mn=len(PL)
    nr=[];nc=[];er=[];ec=[]
    for k,(no,ed) in enumerate(PL):
        for v in no: nr.append(k);nc.append(v)
        for e in ed: er.append(k);ec.append(e)
    NI=csr_matrix((np.ones(len(nr)),(nr,nc)),shape=(Mn,I.n)); EI=csr_matrix((np.ones(len(er)),(er,ec)),shape=(Mn,I.m()))
    tidx=[np.where(ti==t)[0] for t in range(len(types))]
    pn=np.unique(np.array(nc)) if nc else np.array([],int); NIs=NI[:,pn]
    return dict(nodes=PL,NI=NI,EI=EI,ti=ti,tg=tg,W=I.w[tg],ln=ln,pt=pt,M=Mn,tidx=tidx,pn=pn,NIs=NIs)
def risk(D,prm):
    pi=prm.pi;ab=prm.ab;f=prm.f
    ps=pi*ab/(pi*ab+(1-pi)*f); pc=pi*(1-ab)/(pi*(1-ab)+(1-pi)*(1-f))
    a=np.array(prm.a)[D]; return np.where(D>0,a*ps+(1-a)*pc,f*ps+(1-f)*pc)
def cvar(v,m,alpha):
    tail=1-alpha
    if tail<=0: return float(np.max(v)) if len(v) else 0.
    o=np.argsort(-v);v=v[o];m=m[o];cum=np.cumsum(m);k=np.searchsorted(cum,tail)
    if k>=len(v): return float(np.dot(v,m)/tail)  # tail fills with zero-loss detected mass
    rem=tail-(cum[k-1] if k>0 else 0.)
    return float((np.dot(v[:k],m[:k])+v[k]*rem)/tail)
def _build_csr(I, S):
    keep = ~np.asarray(S, bool)
    return csr_matrix((np.ones(int(keep.sum())), (I.src[keep], I.dst[keep])),
                      shape=(I.n, I.n))


def reachable_value(I, A, patience=None):
    """Max crown-jewel value reachable from any entry in the surviving graph `A`
    (CSR built once per ev call), with hop limit `patience` (None = unlimited).
    Exploit prerequisites and privilege are relaxed (a conservative
    over-approximation). Returns None if nothing is reachable."""
    maxj = float(I.w[I.jew].max())
    best = None
    for s in I.ent:
        kw = dict(directed=True, indices=int(s), unweighted=True)
        if patience is not None:
            kw["limit"] = patience
        d = dijkstra(A, **kw)
        jewels = I.jew[np.isfinite(d[I.jew])]
        if jewels.size:
            v = float(I.w[jewels].max())
            best = v if best is None else max(best, v)
            if best is not None and best >= maxj:
                return best  # no higher value exists
    return best


def ev(I,ps,S,D,prm,types,pt=None,detail=False):
    if hasattr(prm, "ev_calls"):
        prm.ev_calls += 1
    pt=ps["pt"] if pt is None else pt
    alive=np.asarray(ps["EI"]@S.astype(float)).ravel()==0
    pn=ps.get("pn"); NIs=ps.get("NIs")
    if pn is not None and len(pn)>0:
        q=np.array(prm.q)[D[pn]]; r=risk(D[pn],prm); rk=np.asarray(NIs@r).ravel(); MM=NIs
    else:
        q=np.array(prm.q)[D]; r=risk(D,prm); rk=np.asarray(ps["NI"]@r).ravel(); MM=ps["NI"]
    El=0.;Ei=0.;vs=[];ms=[];A=None
    for ti,th in enumerate(types):
        idx=ps["tidx"][ti]; idx=idx[alive[idx]]
        if len(idx)==0:
            if getattr(prm, "fallback", True):
                if A is None:
                    A = _build_csr(I, S)
                if hasattr(prm, "fallback_sweeps"):
                    prm.fallback_sweeps += 1
                v = reachable_value(I, A, patience=int(th.patience))
                if v is not None:
                    El += pt[ti] * v  # conservative: a real route to a jewel remains
                    vs.append(np.array([v])); ms.append(np.array([pt[ti]]))  # visible to CVaR
            continue
        u=ps["W"][idx]-th.rho*rk[idx]; z=prm.lam*(u-u.max()); w=np.exp(z);w/=w.sum()
        qv=np.clip(q*(1-th.stealth),0,1-1e-12)
        det=1-np.exp(np.asarray(MM[idx]@np.log1p(-qv)).ravel())
        p=pt[ti]; El+=p*np.dot(w,(1-det)*ps["W"][idx]); Ei+=p*np.dot(w,det*prm.g)
        vs.append(ps["W"][idx]); ms.append(p*w*(1-det))
    cv=cvar(np.concatenate(vs),np.concatenate(ms),prm.alpha) if vs else 0.
    fp=prm.fpr*prm.fpp*float(D.sum()); J=-El+prm.gamma*Ei-prm.kappa*cv-fp
    if detail: return dict(J=float(J),El=float(El),Ei=float(Ei),cv=float(cv))
    return float(J)
def cost(S,D,I,prm): return float(I.ec[S].sum()+np.array(prm.tc)[D].sum())
def macros(I,ps,S,D,prm,B,mode,sl=100):
    sp=cost(S,D,I,prm)
    cn=np.asarray(ps["NI"].sum(axis=0)).ravel(); ce=np.asarray(ps["EI"].sum(axis=0)).ravel()
    on=np.where(cn>0)[0]; oe=np.where(ce>0)[0]
    if len(on)>sl: on=on[np.argsort(-cn[on])[:sl]]
    if len(oe)>sl: oe=oe[np.argsort(-ce[oe])[:sl]]
    C=[]
    if mode in ("joint","seg"):
        for e in oe:
            if not S[e] and sp+I.ec[e]<=B+1e-9: C.append(("s",(int(e),),float(I.ec[e])))
        for v in on:
            ie=I.ie[v]; ie=ie[~S[ie]]; c=float(I.ec[ie].sum())
            if len(ie)>1 and c>0 and sp+c<=B+1e-9: C.append(("s",tuple(int(e) for e in ie),c))
    if mode in ("joint","dec"):
        for v in on:
            if I.da is not None and not I.da[v]: continue
            k=D[v]
            for kk in range(k+1,len(prm.q)):
                dc=prm.tc[kk]-prm.tc[k]
                if sp+dc<=B+1e-9: C.append(("d",(int(v),kk),float(dc)))
    return C
def _step(I,ps,S,D,prm,types,B,mode,sl,pt,Jc):
    C=macros(I,ps,S,D,prm,B,mode,sl)
    if not C: return Jc,False
    g=[]
    for k,idx,dc in C:
        if k=="s":
            old=S[list(idx)].copy();S[list(idx)]=True;Jn=ev(I,ps,S,D,prm,types,pt);S[list(idx)]=old
        else:
            v,kk=idx;old=D[v];D[v]=kk;Jn=ev(I,ps,S,D,prm,types,pt);D[v]=old
        g.append((Jn-Jc)/dc)
    order=np.argsort(-np.array(g))
    for j in order:
        if g[j]<=1e-9: break
        k,idx,dc=C[j]
        if k=="s":
            old=S[list(idx)].copy();S[list(idx)]=True
            if not flows_ok(I,S): S[list(idx)]=old;continue
            return ev(I,ps,S,D,prm,types,pt),True
        else:
            v,kk=idx;D[v]=kk;return ev(I,ps,S,D,prm,types,pt),True
    return Jc,False
def greedy(I,ps,prm,types,B,mode="joint",sl=100,pt=None,ms=200):
    S=np.zeros(I.m(),bool);D=np.zeros(I.n,int);Jc=ev(I,ps,S,D,prm,types,pt)
    for _ in range(ms):
        Jc,pick=_step(I,ps,S,D,prm,types,B,mode,sl,pt,Jc)
        if not pick: break
    return S,D,Jc
def corridor(I,ps,prm,types,B,keep,sl=100):
    S=np.zeros(I.m(),bool);D=np.zeros(I.n,int)
    for j in I.jew:
        if j==keep: continue
        ie=I.ie[j]; ie=ie[~S[ie]]
        if cost(S,D,I,prm)+I.ec[ie].sum()>B: return None
        S[ie]=True
    if not flows_ok(I,S): return None
    Jc=ev(I,ps,S,D,prm,types)
    for _ in range(100):
        Jc,pick=_step(I,ps,S,D,prm,types,B,"joint",sl,None,Jc)
        if not pick: break
    return S,D,Jc
def random_alloc(I,ps,prm,types,B,seed):
    rng=np.random.default_rng(seed);S=np.zeros(I.m(),bool);D=np.zeros(I.n,int)
    for _ in range(4*B):
        sp=cost(S,D,I,prm)
        if rng.random()<.5:
            e=int(rng.integers(I.m()))
            if not S[e] and sp+I.ec[e]<=B:
                S[e]=True
                if not flows_ok(I,S): S[e]=False
        else:
            v=int(rng.integers(I.n));k=D[v]
            if I.da is not None and not I.da[v]: continue
            if k<len(prm.q)-1 and sp+prm.tc[k+1]-prm.tc[k]<=B: D[v]+=1
    return S,D
def centrality(I,ps,prm,types,B):
    deg=np.zeros(I.n)
    for u,v in zip(I.src,I.dst): deg[u]+=1;deg[v]+=1
    sc=deg[I.src]+deg[I.dst];S=np.zeros(I.m(),bool);D=np.zeros(I.n,int)
    for e in np.argsort(-sc):
        if cost(S,D,I,prm)+I.ec[e]>B: continue
        S[e]=True
        if not flows_ok(I,S): S[e]=False
    return S,D
def prot_edges(I):
    pr=set();A=csr_matrix((np.ones(I.m()),(I.src,I.dst)),shape=(I.n,I.n))
    for s,t in I.flows:
        _,pre=breadth_first_order(A,s,directed=True,return_predecessors=True)
        if pre[t]<0: continue
        v=t
        while v!=s:
            u=pre[v];pr.update(np.where((I.src==u)&(I.dst==v))[0].tolist());v=u
    return pr
def mincut(I,ps,prm,types,B):
    n=I.n;m=I.m();pr=prot_edges(I);prot=np.zeros(m,bool);prot[list(pr)]=True
    S=np.zeros(m,bool);D=np.zeros(I.n,int);cap=np.where(prot,10**6,1)
    A=csr_matrix((cap,(I.src,I.dst)),shape=(n,n));Ac=A.tocoo()
    for j in I.jew:
        ss=n
        A2=csr_matrix((np.concatenate([Ac.data,np.ones(len(I.ent))]),(np.concatenate([Ac.row,np.full(len(I.ent),ss)]),np.concatenate([Ac.col,I.ent]))),shape=(n+1,n+1))
        try: res=maximum_flow(A2,ss,int(j))
        except Exception: continue
        order,_=breadth_first_order(res.residual,ss,directed=True)
        side=np.zeros(n+1,bool);side[order]=True
        cut=np.where(side[I.src]&~side[I.dst]&(~prot))[0]
        for e in cut:
            if cost(S,D,I,prm)+I.ec[e]<=B:
                S[e]=True
                if not flows_ok(I,S): S[e]=False
    return S,D
def lagr(I,ps,prm,types,B,global_=True):
    q=np.array(prm.q);c=np.array(prm.tc,float);rs=np.max(q[1:]/c[1:]);qm=q[-1];cm=float(I.ec.min())
    grid=np.concatenate([np.linspace(0,3,61),np.linspace(3,30,55)]);best=np.inf;Wm=float(I.w.max())
    for mu in grid:
        tot=0.
        for ti,th in enumerate(types):
            qe=qm*(1-th.stealth);bf=Wm+prm.gamma*prm.g
            if global_:
                x=min(1.,th.patience*qe);gn=x*(bf-mu/rs)-Wm if bf>mu/rs else -Wm;phi=max(-Wm,-mu*cm,gn)
            else:
                idx=ps["tidx"][ti]
                if len(idx)==0: continue
                x=np.minimum(1.,ps["ln"][idx]*qe);Wt=ps["W"][idx];b2=Wt+prm.gamma*prm.g
                gn=np.where(b2>mu/rs,x*(b2-mu/rs)-Wt,-Wt);phi=np.max(np.maximum(gn,-mu*cm))
            tot+=ps["pt"][ti]*phi
        U=mu*B+tot
        if U<best: best=U
    return float(best)
def lp_bound(I,ps,prm,types,B):
    Mn=ps["M"];n=I.n
    if Mn==0: return 0.
    q=np.array(prm.q);cc=np.array(prm.tc,float);rs=float(np.max(q[1:]/cc[1:]));qm=float(q[-1])
    W=ps["W"];bf=W+prm.gamma*prm.g
    eon=sorted(set(int(e) for _,ed in ps["nodes"] for e in ed));ei={e:i for i,e in enumerate(eon)};ne=len(eon)
    iz=0;iu=Mn;idd=2*Mn;ix=idd+Mn;iy=ix+n;iw=iy+n;it=iw+ne;N=it+1
    cv=np.zeros(N);cv[idd:idd+Mn]=-bf;cv[iz:iz+Mn]=W
    rows=[];lb=[];ub=[]
    def add(co,lo,hi): rows.append(co);lb.append(lo);ub.append(hi)
    add({iz+k:1 for k in range(Mn)},1,1)
    for k,(no,ed) in enumerate(ps["nodes"]):
        add({iz+k:1,iu+k:1,it:-1},0,0)
        add({iu+k:1,**{iw+ei[int(e)]:-1 for e in ed}},-np.inf,0)
        add({iz+k:1,it:-1},-np.inf,0);add({idd+k:1,iz+k:-1},-np.inf,0)
        co={idd+k:1}
        for v in no: co[iy+int(v)]=-1
        add(co,-np.inf,0)
    for v in range(n):
        add({iy+v:1,ix+v:-rs},-np.inf,0);add({iy+v:1,it:-qm},-np.inf,0)
    for e in eon: add({iw+ei[e]:1,it:-1},-np.inf,0)
    co={**{ix+v:1 for v in range(n)},it:-B}
    for e in eon: co[iw+ei[e]]=float(I.ec[e])
    add(co,-np.inf,0)
    A=lil_matrix((len(rows),N))
    for r,co in enumerate(rows):
        for j,v in co.items(): A[r,j]=v
    A=A.tocsr();lb=np.array(lb);ub=np.array(ub)
    eq=np.where(lb==ub)[0];ubi=np.where(lb<ub)[0]
    res=linprog(cv,A_ub=A[ubi],b_ub=ub[ubi],A_eq=A[eq],b_eq=lb[eq],bounds=[(0,None)]*N,method="highs")
    return float(-res.fun) if res.x is not None else np.inf
def pay_paths(I,ps,S,D,prm,types,idxs):
    q=np.array(prm.q)[D];out=[]
    for k in idxs:
        no,ed=ps["nodes"][k]
        if S[list(ed)].any(): out.append(0.);continue
        th=types[ps["ti"][k]];det=1-np.prod([1-q[v]*(1-th.stealth) for v in no])
        out.append(-(1-det)*ps["W"][k]+prm.gamma*det*prm.g)
    return np.array(out)
def honeypot(I,ps,prm,types,B,seed=0,rounds=5):
    rng=np.random.default_rng(seed);km=int(B//prm.tc[1])
    on=np.where(np.asarray(ps["NI"].sum(axis=0)).ravel()>0)[0]
    if I.da is not None: on=on[I.da[on]]
    cov=np.asarray(ps["NI"].sum(axis=0)).ravel();defs=[]
    D=np.zeros(I.n,int);D[on[np.argsort(-cov[on])][:km]]=1;defs.append(D.copy())
    for r in range(rounds):
        D=np.zeros(I.n,int);D[rng.choice(on,size=min(km,len(on)),replace=False)]=1;defs.append(D.copy())
    S=np.zeros(I.m(),bool)
    pay=np.array([pay_paths(I,ps,S,D,prm,types,range(ps["M"])) for D in defs])
    na,nb=pay.shape;c=np.zeros(na+1);c[-1]=-1
    linprog(c,A_ub=np.hstack([-pay.T,np.ones((nb,1))]),b_ub=np.zeros(nb),A_eq=np.hstack([np.ones((1,na)),[[0]]]),b_eq=[1],bounds=[(0,1)]*na+[(None,None)])
    js=[ev(I,ps,S,D,prm,types) for D in defs];return S,defs[int(np.argmax(js))]
def append_path(I,ps,no,ed,ti=0):
    nr=csr_matrix((np.ones(len(no)),(np.zeros(len(no),int),list(no))),shape=(1,I.n))
    er=csr_matrix((np.ones(len(ed)),(np.zeros(len(ed),int),list(ed))),shape=(1,I.m()))
    ps["NI"]=vstack([ps["NI"],nr],format="csr");ps["EI"]=vstack([ps["EI"],er],format="csr")
    ps["nodes"].append((tuple(no),tuple(ed)));ps["ti"]=np.append(ps["ti"],ti);ps["tg"]=np.append(ps["tg"],no[-1])
    ps["W"]=np.append(ps["W"],I.w[no[-1]]);ps["ln"]=np.append(ps["ln"],len(no));ps["M"]+=1
    ps["tidx"]=[np.where(ps["ti"]==t)[0] for t in range(len(TYPES))];ps["pn"]=None;ps["NIs"]=None
def att_oracle(I,ps,prm,types,S,D,ks=4):
    import networkx as nx
    q=np.array(prm.q)[D];G=nx.DiGraph()
    for i,(u,v) in enumerate(zip(I.src,I.dst)):
        if S[i]: continue
        G.add_edge(int(u),int(v),weight=-np.log(max(1-q[v],1e-6))+.01,ei=i)
    best=None;bp=np.inf
    for s in I.ent[:1]:
        for t in I.jew[:3]:
            try:
                genx=nx.shortest_simple_paths(G,int(s),int(t),weight="weight")
                for _,pa in zip(range(ks),genx):
                    th=types[0];det=1-np.prod([1-q[v]*(1-th.stealth) for v in pa])
                    pay=-(1-det)*I.w[t]+prm.gamma*det*prm.g
                    if pay<bp:
                        ed=[G[u][v]["ei"] for u,v in zip(pa[:-1],pa[1:])];best=(tuple(pa),tuple(ed));bp=pay
            except Exception: continue
    return best
def do2(I,ps,prm,types,B,rounds=2,seed=0):
    """Zero-sum surrogate via greedy defender/attacker oracles. NOT a true double
    oracle: the defender 'best response' is the greedy heuristic, and attacker
    best-response paths are appended to `ps`, so the final value is scored on an
    augmented path set (a different objective from the QR game)."""
    S0,D0,_=greedy(I,ps,prm,types,B,"joint");defs=[(S0,D0)]
    pay=np.array([pay_paths(I,ps,S,D,prm,types,range(ps["M"])) for S,D in defs]);res=None
    for r in range(rounds):
        na,nb=pay.shape;c=np.zeros(na+1);c[-1]=-1
        res=linprog(c,A_ub=np.hstack([-pay.T,np.ones((nb,1))]),b_ub=np.zeros(nb),A_eq=np.hstack([np.ones((1,na)),[[0]]]),b_eq=[1],bounds=[(0,1)]*na+[(None,None)])
        x=res.x[:na];S,D,_=greedy(I,ps,prm,types,B,"joint",sl=100);defs.append((S,D))
        bp=att_oracle(I,ps,prm,types,defs[int(np.argmax(x))][0],defs[int(np.argmax(x))][1])
        if bp is not None: append_path(I,ps,bp[0],bp[1])
        pay=np.array([pay_paths(I,ps,S,D,prm,types,range(ps["M"])) for S,D in defs])
    js=[ev(I,ps,S,D,prm,types) for S,D in defs];ib=int(np.argmax(js))
    return defs[ib][0],defs[ib][1],float(js[ib]),float(-res.fun)
def main_seed(seed,n=60,B=12,gamma=.5,lam=1.,M=30,erdos=False,pt=None,kappa=.2,fallback=True):
    import time
    I=gen(n,seed,erdos);ps=paths(I,TYPES,M,seed+1000);prm=P(gamma=gamma,lam=lam,kappa=kappa,fallback=fallback)
    S0=np.zeros(I.m(),bool);D0=np.zeros(I.n,int);R={}
    def rec(nm,S,D,t0): R[nm]=dict(J=ev(I,ps,S,D,prm,TYPES,pt),Bs=float(I.ec[S].sum()),Bd=float(np.array(prm.tc)[D].sum()),t=time.time()-t0)
    t0=time.time();rec("none",S0,D0,t0)
    t0=time.time();S,D=random_alloc(I,ps,prm,TYPES,B,seed);rec("random",S,D,t0)
    t0=time.time();S,D=centrality(I,ps,prm,TYPES,B);rec("centrality",S,D,t0)
    t0=time.time();S,D=mincut(I,ps,prm,TYPES,B);rec("mincut",S,D,t0)
    t0=time.time();S,D,_=greedy(I,ps,prm,TYPES,B,"dec");rec("dec",S,D,t0)
    t0=time.time();S,D,_=greedy(I,ps,prm,TYPES,B,"seg");rec("seg",S,D,t0)
    t0=time.time();S,D=honeypot(I,ps,prm,TYPES,B,seed);rec("honeypot",S,D,t0)
    t0=time.time();S,D,_=greedy(I,ps,prm,TYPES,B,"joint");rec("greedy",S,D,t0)
    # certificates on the ORIGINAL sampled paths (before do2 appends attacker routes)
    bg=lagr(I,ps,prm,TYPES,B,True);bl=lp_bound(I,ps,P(gamma=gamma,lam=0.),TYPES,B)
    t0=time.time();S,D,Jd,sur=do2(I,ps,prm,TYPES,B,2,seed);rec("DO",S,D,t0)
    return dict(seed=seed,methods=R,bg=bg,bl=bl,sur=sur)
def canon(np_,m=2.):
    n=np_+2;s=0;t=n-1
    tier=np.array([0]+[2]*np_+[3]);w=np.array([1.]+[4.]*np_+[10.]);priv=np.array([0]+[2]*np_+[3])
    src=[];dst=[];req=[];ec=[]
    for a in range(1,n-1): src+=[s,a];dst+=[a,t];req+=[0,0];ec+=[m,m]
    I=Inst(n,tier,w,priv,np.array(src),np.array(dst),np.array(req),np.array(ec),np.array([s]),np.array([t]),[],da=np.array([False]+[True]*np_+[False]))
    I.adj=[[] for _ in range(n)]
    for i,(u,v) in enumerate(zip(src,dst)): I.adj[u].append((v,i))
    od=np.argsort(I.dst);ds=I.dst[od];bd=np.searchsorted(ds,np.arange(n+1));I.ie=[od[bd[v]:bd[v+1]] for v in range(n)]
    return I
def canon_exact(n,m,B,W,gg,q1,tc,K):
    from itertools import product
    q=[1-(1-q1)**k for k in range(K+1)];best=-np.inf;bj=0
    for j in range(n+1):
        if j*m>B+1e-9: break
        if j==n:
            if 0.>best: best=0.;bj=n
            continue
        r=int(round(B-j*m));sv=n-j
        for al in product(range(K+1),repeat=sv):
            if sum(tc[k] for k in al)>r: continue
            J=np.mean([q[k] for k in al])*(W+gg)-W
            if J>best: best=J;bj=j
    return best,bj
def holm(pvals):
    p=np.asarray(pvals);order=np.argsort(p);m=len(p);adj=np.empty(m);prev=0.
    for rank,i in enumerate(order):
        val=(m-rank)*p[i];prev=max(prev,val);adj[i]=min(prev,1.)
    return adj
def stats_from_rows(rows,ref="greedy"):
    from scipy import stats
    methods=list(rows[0]["methods"].keys())
    J={m:np.array([r["methods"][m]["J"] for r in rows]) for m in methods}
    out={};ps=[];names=[]
    for m in methods:
        if m==ref or m=="DO": continue
        d=J[ref]-J[m];dz=d.mean()/(d.std(ddof=1)+1e-12);t,p=stats.ttest_rel(J[ref],J[m])
        ps.append(p);names.append(m);out[m]=dict(mean_diff=float(d.mean()),dz=float(dz),p=float(p))
    adj=holm(ps)
    for m,a in zip(names,adj): out[m]["p_holm"]=float(a)
    summ={m:dict(mean=float(J[m].mean()),ci95=float(1.96*J[m].std(ddof=1)/np.sqrt(len(J[m])))) for m in methods}
    return dict(n_seeds=len(rows),summary=summ,paired=out)
