"""Is the interval method calibrated? Null simulation on the REAL dev structure (same patients, months, classes): scores are pure noise, so a 95 % interval
should exclude 0.5 in about 5 % of simulations. Compares three bootstrap schemes for the within-month AUC."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
import evalkit as ev
import splits

d = splits.dev(); y = d.y.values; st = d.month.values; n = len(d)
pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
cells = [np.flatnonzero((st == s) & (y == c)) for s in np.unique(st) for c in (0, 1)]; cells = [c for c in cells if len(c)]


def boot(kind, rng):
    if kind == "A within (month,class) cells":
        return np.concatenate([rng.choice(c, len(c)) for c in cells])
    if kind == "B patients, class-stratified":
        return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
    return rng.integers(0, n, n)                                   # C plain patient bootstrap


def ci(p, kind, B, rng):
    b = np.array([ev.strat_auc(y[i], p[i], st[i]) for i in (boot(kind, rng) for _ in range(B))])
    return np.nanquantile(b, .025), np.nanquantile(b, .975)


SIMS, B = int(sys.argv[1]) if len(sys.argv) > 1 else 150, 300
rng = np.random.default_rng(7); kinds = ["A within (month,class) cells", "B patients, class-stratified", "C plain patient bootstrap"]
hit = {k: 0 for k in kinds}; width = {k: [] for k in kinds}; est = []
t0 = time.time()
for s in range(SIMS):
    p = rng.normal(size=n); est.append(ev.strat_auc(y, p, st))
    for k in kinds:
        lo, hi = ci(p, k, B, rng); hit[k] += (lo > .5) or (hi < .5); width[k].append(hi - lo)
print(f"{SIMS} null simulations on {n} dev patients ({int(y.sum())} NTM), B={B}, {time.time()-t0:.0f}s")
print(f"spread of the null estimate itself (true SE): sd = {np.std(est):.3f}  -> a correct 95 % interval has width about {3.92*np.std(est):.3f}")
for k in kinds:
    print(f"  {k:32s} false-positive rate {hit[k]/SIMS:.3f} (nominal 0.05)   mean interval width {np.mean(width[k]):.3f}")
