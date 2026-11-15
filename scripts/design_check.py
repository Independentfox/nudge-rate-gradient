import numpy as np
rng=np.random.default_rng(0)
p=0.6; T=100; n=1000; R=300; tau=np.sqrt(0.5); sig=1.0; delta=0.3
def gen(pvec,n):
    mu=rng.normal(0,tau,n); A=(rng.random((n,T))<pvec[:,None])*1.0
    Y=mu[:,None]+sig*rng.normal(size=(n,T)); return A,Y   # null effect: variance only
res={m:[] for m in (0,4,19,99)}; arm=[]
for r in range(R):
    A,Y=gen(np.full(n,p),n); W=(A-p)/(p*(1-p))
    cs=np.cumsum(Y,1); base=np.zeros_like(Y); base[:,1:]=cs[:,:-1]/np.arange(1,T); base[:,0]=0
    for m in res:
        win=np.zeros_like(Y)
        for t in range(T):
            u=min(T-1,t+m); win[:,t]=cs[:,u]-(cs[:,t-1] if t>0 else 0)-base[:,t]*(u-t+1)
        res[m].append((W*win).sum(1).mean()/T)        # per-decision derivative
    pv=np.where(np.arange(n)<n//2,p+delta,p-delta); A,Y=gen(pv,n)
    arm.append((Y[:n//2].mean()-Y[n//2:].mean())/(2*delta))
print("arm design: emp var %.2e  formula %.2e"%(np.var(arm),(sig**2/T+tau**2)/(n*delta**2)))
for m in res: print("within m=%2d: emp var %.2e  formula sig^2(m+1)/(nTp(1-p)) %.2e"%(m,np.var(res[m]),sig**2*(m+1)/(n*T*p*(1-p))))
print("crossover m* (formula):", p*(1-p)*(1+T*tau**2/sig**2)/delta**2-1)
