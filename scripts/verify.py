import numpy as np
def sim(p, n, T, seed, lam=0.9, b0=1.0, b1=0.25, kappa=0.12, gate=True):
    rng = np.random.default_rng(seed)
    U_a = rng.random((n,T)); U_i = rng.random((n,T)); E = rng.normal(size=(n,T))
    mu = rng.normal(0,1.0,size=n)                 # person heterogeneity
    b = np.zeros(n); yprev = np.zeros(n)
    A = np.zeros((n,T)); I = np.zeros((n,T)); Y = np.zeros((n,T))
    for t in range(T):
        if gate: pi = 1/(1+np.exp(-(1.5 - 0.5*b + 0.4*yprev)))   # availability responds to dose and past outcome
        else: pi = np.ones(n)
        I[:,t] = U_i[:,t] < pi
        A[:,t] = I[:,t]*(U_a[:,t] < p)
        Y[:,t] = mu + 0.02*t + A[:,t]*(b0 - b1*b) - kappa*b + E[:,t]   # time trend + habituating proximal effect + burden
        yprev = Y[:,t] - mu
        b = lam*b + A[:,t]
    return A,I,Y
p=0.6; n=400000; T=40; h=0.02
Vp = sim(p+h,n,T,1)[2].sum(1).mean(); Vm = sim(p-h,n,T,1)[2].sum(1).mean()
fd = (Vp-Vm)/(2*h)
A,I,Y = sim(p,n,T,2)
W = I*(A-p)/(p*(1-p))
# predictable baseline: running person mean of past outcomes
cs = np.cumsum(Y,1); base = np.zeros_like(Y); base[:,1:] = cs[:,:-1]/np.arange(1,T)
Yc = Y - base
future = np.cumsum(Yc[:,::-1],1)[:,::-1]          # sum_{u>=t} Y_u - b_u  (b_u is H_u-measurable; H_t subset H_u, still unbiased? see note)
# strictly valid control variate: subtract quantity measurable wrt H_t only -> use base at t times remaining horizon
fut_raw = np.cumsum(Y[:,::-1],1)[:,::-1]
rem = (T-np.arange(T))[None,:]
tot_i = (W*(fut_raw - base*rem)).sum(1)
myo_i = (W*(Y-base)).sum(1)
print("finite-diff dV/dp      : %.3f"%fd)
print("score total gradient   : %.3f  (se %.3f)"%(tot_i.mean(), tot_i.std()/np.sqrt(n)))
print("myopic sum of prox CEE : %.3f  (se %.3f)"%(myo_i.mean(), myo_i.std()/np.sqrt(n)))
# lag-truncated cumulative curve
for m in [0,1,2,5,10,20,39]:
    c = np.cumsum(Y,1); 
    win = np.zeros_like(Y)
    for t in range(T):
        u=min(T-1,t+m); win[:,t]=c[:,u]-(c[:,t-1] if t>0 else 0) - base[:,t]*(u-t+1)
    g=(W*win).sum(1); print("m=%2d  Gamma=%.3f se=%.3f"%(m,g.mean(),g.std()/np.sqrt(n)))
