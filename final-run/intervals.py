"""95% bootstrap intervals for the BERTScore F1 differences, from scores.json."""
import json, numpy as np
S = json.load(open('scores.json')); r = np.random.default_rng(0); F = {k: np.array(v['F']) for k, v in S.items() if 'F' in v}
for a, b in (('phi3', 'phi2'), ('phi2', 'phi2_base'), ('phi3', 'phi3_base')):
    d = F[a] - F[b]; m = d[r.integers(0, 20, (20000, 20))].mean(1)
    print(a, '-', b, d.mean().round(4), np.percentile(m, [2.5, 97.5]).round(4))
