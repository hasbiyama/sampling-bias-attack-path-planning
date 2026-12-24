import json,sys,time,numpy as np
from segdec import core as C
def main(seeds=range(1,31)):
    rows=[]
    for s in seeds:
        rows.append(C.main_seed(s)); print("seed",s,"greedy",round(rows[-1]["methods"]["greedy"]["J"],3))
    json.dump(rows,open("results/main.json","w"))
    print(json.dumps(C.stats_from_rows(rows),indent=1))
def frontier():
    th=C.AT(3,3,0.,1.,1.);q1=.25;beta=-np.log(1-q1);K=3;tc=tuple(range(K+1));out=[]
    for B in range(15):
        for gg in [.5,2.,5.,10.,20.]:
            I=C.canon(4);ps=C.paths(I,[th],30,7)
            prm=C.P(lam=0.,gamma=gg,kappa=0.,fpr=0.,q=tuple(1-(1-q1)**k for k in range(K+1)),tc=tc)
            S,D,Jg=C.greedy(I,ps,prm,[th],B,"joint");Je,j=C.canon_exact(4,2.,B,10.,gg,q1,tc,K)
            if B<8: Jt=(1-np.exp(-beta*B/4))*(10+gg)-10;reg="dec"
            else:
                x=B-6;Jd=(1-np.exp(-beta*min(x,K)))*(10+gg)-10
                Jt,reg=(Jd,"int") if Jd>0 else (0.,"prev")
            out.append([B,gg,round(Jg,3),round(Je,3),round(Jt,3),reg,j])
    json.dump(out,open("results/frontier.json","w"));print("frontier rows",len(out))
def scaling():
    out=[]
    for n in [100,300,1000,3000,10000]:
        I=C.gen(n,42,cap=12);ps=C.paths(I,C.TYPES,120,1042);prm=C.P()
        ts=[];evc=fs=0
        for _ in range(5):
            prm.ev_calls=0;prm.fallback_sweeps=0
            t0=time.time();S,D,J=C.greedy(I,ps,prm,C.TYPES,40,"joint",sl=150);ts.append(time.time()-t0)
            evc,fs=prm.ev_calls,prm.fallback_sweeps
        _,_,Jd=C.greedy(I,ps,prm,C.TYPES,40,"dec",sl=150)
        Ub=C.lagr(I,ps,prm,C.TYPES,40,True)
        out.append([n,I.m(),ps["M"],round(float(np.median(ts)),2),round(J,3),round(Jd,3),round(Ub,3),
                    round(float(I.ec[S].sum()),1),round(float(np.array(prm.tc)[D].sum()),1),
                    round(float(min(ts)),2),round(float(max(ts)),2),evc,fs])
    json.dump(out,open("results/scaling.json","w"));print(out)
def online():
    from segdec.online import online_episode
    out={};cnt={}
    for p in ["wait","alert_greedy","pomcp","rl"]:
        r=[online_episode(s,24,8,p) for s in range(1,11)]
        out[p]=[round(x[0],4) for x in r];cnt[p]=[round(x[1],2) for x in r]
    json.dump(out,open("results/online.json","w"));print(out);print("mean non-wait actions per episode:",cnt)
if __name__=="__main__":
    cmd=sys.argv[1] if len(sys.argv)>1 else "main"
    {"main":main,"frontier":frontier,"scaling":scaling,"online":online}[cmd]()
