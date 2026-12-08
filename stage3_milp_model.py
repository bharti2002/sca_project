"""Stage 3 | Facility location + mode allocation MILP (solved with SciPy/HiGHS).

Inputs : Stage2_Optimization_Inputs.xlsx  (Demand, Facilities, Unit_Cost sheets)
Model  : y[i] in {0,1}  open facility i
         x[i,m,k] >= 0  units shipped from facility i to market m by mode k
  min   sum_i Fixed[i]*y[i] + sum_{i,m,k} UnitCost[i,m,k]*x[i,m,k]
  s.t.  sum_{i,k} x[i,m,k] = Demand[m]                      (meet demand)
        sum_{m,k} x[i,m,k] <= Cap[i]*y[i]                   (capacity / linking)
        sum Late[m,k]*x[i,m,k] <= alpha * sum_m Demand[m]   (expected late shipments)
"""
import numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

SRC = 'Stage2_Optimization_Inputs.xlsx'  # keep this file in the same folder as the script
dem = pd.read_excel(SRC, 'Demand', header=3, nrows=5).set_index('Market')['Demand (units)']
fac = pd.read_excel(SRC, 'Facilities', header=3, nrows=5).set_index('Facility')
uc = pd.read_excel(SRC, 'Unit_Cost', header=3).dropna(subset=['Facility']).iloc[:100]
F, M = list(fac.index), list(dem.index)
K = ['First Class', 'Same Day', 'Second Class', 'Standard Class']
cost = {(r.Facility, r.Market, r.Mode): r['Unit cost ($/unit)'] for _, r in uc.iterrows()}
late = {(r.Market, r.Mode): r['Late fraction'] for _, r in uc.iterrows()}
cap0, fix = fac['Capacity (units)'].to_dict(), fac['Fixed cost ($/period)'].to_dict()
D = dem.to_dict(); TOT = sum(D.values())

idx = {}
for i in F: idx[('y', i)] = len(idx)
for i in F:
    for m in M:
        for k in K: idx[('x', i, m, k)] = len(idx)
n = len(idx)

def solve(alpha, cap_override=None, minimize_late=False, fixed_open=None):
    cap = dict(cap0); cap.update(cap_override or {})
    c = np.zeros(n); lb = np.zeros(n); ub = np.full(n, np.inf); integ = np.zeros(n)
    for i in F:
        j = idx[('y', i)]; c[j] = 0 if minimize_late else fix[i]; ub[j] = 1; integ[j] = 1
        if fixed_open is not None: lb[j] = ub[j] = 1 if i in fixed_open else 0
    for i in F:
        for m in M:
            for k in K:
                c[idx[('x', i, m, k)]] = late[(m, k)] if minimize_late else cost[(i, m, k)]
    rows = len(M) + len(F) + (0 if minimize_late else 1)
    A = lil_matrix((rows, n)); lo = np.zeros(rows); hi = np.zeros(rows); r = 0
    for m in M:
        for i in F:
            for k in K: A[r, idx[('x', i, m, k)]] = 1
        lo[r] = hi[r] = D[m]; r += 1
    for i in F:
        for m in M:
            for k in K: A[r, idx[('x', i, m, k)]] = 1
        A[r, idx[('y', i)]] = -cap[i]; lo[r] = -np.inf; hi[r] = 0; r += 1
    if not minimize_late:
        for i in F:
            for m in M:
                for k in K: A[r, idx[('x', i, m, k)]] = late[(m, k)]
        lo[r] = -np.inf; hi[r] = alpha * TOT
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ, bounds=Bounds(lb, ub))
    return res, cap

def summarize(res):
    x = res.x; out = {'open': [i for i in F if x[idx[('y', i)]] > .5]}
    rows = []
    for i in F:
        for m in M:
            for k in K:
                q = x[idx[('x', i, m, k)]]
                if q > 0.5: rows.append((i, m, k, q, cost[(i, m, k)], late[(m, k)]))
    a = pd.DataFrame(rows, columns=['Facility', 'Market', 'Mode', 'Units', 'UnitCost', 'LateFrac'])
    out['alloc'] = a
    out['fixed'] = sum(fix[i] for i in out['open'])
    out['var'] = float((a.Units * a.UnitCost).sum())
    out['total'] = out['fixed'] + out['var']
    out['late_frac'] = float((a.Units * a.LateFrac).sum() / TOT)
    return out

def naive_baseline(home={'Africa': 'South Africa', 'Europe': 'Germany', 'LATAM': 'Brazil', 'Pacific Asia': 'Singapore', 'USCA': 'USA'}):
    """Benchmark: every market served from its home-region facility, cheapest mode (Standard), all facilities open."""
    rows = [(home[m], m, 'Standard Class', D[m], cost[(home[m], m, 'Standard Class')], late[(m, 'Standard Class')]) for m in M]
    a = pd.DataFrame(rows, columns=['Facility', 'Market', 'Mode', 'Units', 'UnitCost', 'LateFrac'])
    fixed = sum(fix.values()); var = float((a.Units * a.UnitCost).sum())
    used = a.groupby('Facility').Units.sum()
    assert all(used[f] <= cap0[f] for f in used.index), 'baseline violates capacity'
    return {'alloc': a, 'open': F, 'fixed': fixed, 'var': var, 'total': fixed + var, 'late_frac': float((a.Units * a.LateFrac).sum() / TOT)}

if __name__ == '__main__':
    BASE_ALPHA = 0.45
    res, _ = solve(BASE_ALPHA); s = summarize(res)
    print('status', res.status, res.message)
    print('open', s['open'], 'fixed', s['fixed'], 'var', round(s['var']), 'total', round(s['total']), 'late', round(s['late_frac'], 4))
    print(s['alloc'].to_string())
    b = naive_baseline(); print('baseline total', round(b['total']), 'late', round(b['late_frac'], 4))
    ml, _ = solve(None, minimize_late=True); print('min late (LP over modes)', ml.fun / TOT)
