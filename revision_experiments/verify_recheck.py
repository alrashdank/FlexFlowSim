import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from multiprocessing import Pool
import measure as M, verify_queueing as V
from env import load_config
import sys as _s
LOAD = float(_s.argv[1]) if len(_s.argv) > 1 else 0.70
SEED0 = 90_000_000 if LOAD == 0.70 else 95_000_000
if __name__ == '__main__':
    base = load_config(V.BASE)
    cfg = M.with_window(M.exponential_services(M.with_load(base, LOAD)), 20000, 50000, 5000, dt=60)
    th = V.jackson(cfg)
    with Pool(2) as p: ws = p.map(V._rep, [(cfg, SEED0 + r) for r in range(400)], chunksize=10)
    for k in ['throughput_rate', 'time_avg_wip', 'lead_time', 'cost_rate']:
        m, h = M.mean_ci([w[k] for w in ws]); print(f"{k:16s} theory {th[k]:9.4f}  estimate {m:9.4f}  rel.err {100*(m-th[k])/th[k]:+.3f}%  z {(m-th[k])/(h/1.966):+.2f}")
    u = np.array([w['utilisation'] for w in ws]).mean(0); print('utilisation rel.err %:', np.round(100*(u/np.array(th['utilisation'])-1), 3))
