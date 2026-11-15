"""Closed-form checks of Prop. 3 / eq. (3) claims in the submitted paper (sigma^2 = 1)."""
import numpy as np
def S(T, m, tau2, base, T0=0):
    t = np.arange(1, T+1); k = np.minimum(T, t+m) - t + 1
    if base == "known": return (k).sum()
    if base == "B0":    return (k + k**2*tau2).sum()
    out = 0.0
    for tt, kk in zip(t, k):
        past = T0 + tt - 1
        out += kk + kk**2*tau2 if past == 0 else kk*(1 + kk/past)
    return out
naive = lambda T, m: (m+1)*T          # eq. (2) on the same scale
for tau2 in (0.5, 0.16):
    print(f"\n tau2/sigma2 = {tau2}")
    for T in (30, 100, 210):
        full = T-1
        r_b1_known = S(T, full, tau2, "B1")/S(T, full, tau2, "known")
        r_naive_known = naive(T, full)/S(T, full, tau2, "known")
        r_b1_naive_full = S(T, full, tau2, "B1")/naive(T, full)
        r_b1_naive_m19 = max(S(T, m, tau2, "B1")/naive(T, m) for m in range(0, min(20, T)))
        runin = S(T, full, tau2, "B1")/S(T, full, tau2, "B1", T0=T//4)
        b0_b1 = S(T, full, tau2, "B0")/S(T, full, tau2, "B1")
        print(f" T={T:3d}: B1/known(full)={r_b1_known:5.2f}  eq2/known(full)={r_naive_known:4.2f}  "
              f"B1/eq2 full={r_b1_naive_full:4.2f}  max B1/eq2 over m<=19={r_b1_naive_m19:4.2f}  "
              f"run-in T/4 gain={runin:4.2f}  B0/B1(full)={b0_b1:4.2f}")
# heterogeneity sentence: does B0 variance depend on tau2? (paper: 'heterogeneity hurts arm trials, not MRTs')
print("\nB0 full-horizon variance, T=30: tau2=0 ->", S(30,29,0,"B0"), " tau2=0.5 ->", S(30,29,0.5,"B0"))
print("B1 full-horizon variance, T=30: tau2=0 ->", round(S(30,29,0,'B1'),1), " tau2=0.5 ->", round(S(30,29,0.5,'B1'),1))
