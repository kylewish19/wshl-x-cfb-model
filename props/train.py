"""Walk-forward test of the prop models, then the final fit. Writes metrics + a model bundle."""
import argparse, json, sys
import joblib, numpy as np, pandas as pd
from joblib import Parallel, delayed
from model import PROPS, Dist, eligible, features, fit

YEARS = [2022, 2023, 2024, 2025, 2026]


def half(x):
    return np.floor(x) + 0.5


def run(stat, d, F):
    rule, label, yards = PROPS[stat]
    e = d[eligible(d, rule) & ~d.future].reset_index(drop=True)
    y = e[stat].to_numpy(float)
    mu = np.full(len(e), np.nan)
    for yr in YEARS:
        tr, te = (e.season < yr) & (e.season >= 2015), e.season == yr
        mu[te] = fit(e.loc[tr, F], y[tr]).predict(e.loc[te, F])
    base = e[stat + "_szn"].fillna(e[stat + "_p6"]).to_numpy(float)
    l5 = e[stat + "_p6"].to_numpy(float)
    out = {"label": label}
    for yr in (2025, 2026):
        te = (e.season == yr).to_numpy(); ca = np.isin(e.season, [t for t in YEARS if t < yr])
        # model and baseline get the same treatment; the test line is the player's own season average
        D, B = Dist(mu[ca], y[ca], yards), Dist(np.clip(base[ca], .05, None), y[ca], yards)
        line = half(base[te]) if stat != "tds" else np.full(te.sum(), 0.5)
        yt, over = y[te], (y[te] > line).astype(float)
        p = np.array([D.over(m, l) for m, l in zip(mu[te], line)])
        q = np.array([B.over(max(m, .05), l) for m, l in zip(base[te], line)])
        side = np.where(p >= .5, over, 1 - over); conf = np.maximum(p, 1 - p)
        r = {"n": int(te.sum()), "mae_model": float(np.abs(mu[te] - yt).mean()), "mae_season_avg": float(np.abs(base[te] - yt).mean()),
             "mae_recent_avg": float(np.abs(l5[te] - yt).mean()), "bias": float((mu[te] - yt).mean()),
             "brier_model": float(((p - over) ** 2).mean()), "brier_baseline": float(((q - over) ** 2).mean()),
             "over_rate": float(over.mean()), "side_hit": float(side.mean())}
        for lo, hi in ((.55, .6), (.6, .65), (.65, .7), (.7, .8), (.8, 1.01)):
            k = (conf >= lo) & (conf < hi)
            r[f"conf_{int(lo*100)}"] = {"n": int(k.sum()), "said": float(conf[k].mean()) if k.any() else None, "hit": float(side[k].mean()) if k.any() else None}
        # calibration over the whole ladder of alternate lines, and for the biggest projections only
        from predict import LADDER
        P = np.array([[D.over(m, l) for l in LADDER[stat]] for m in mu[te]]); O = yt[:, None] > np.array(LADDER[stat])[None]
        b = np.clip((P * 10).astype(int), 0, 9)
        r["ladder"] = {f"{i*10}-{i*10+10}%": {"n": int((b == i).sum()), "said": round(float(P[b == i].mean()), 3), "hit": round(float(O[b == i].mean()), 3)} for i in range(10) if (b == i).sum() > 50}
        hi = mu[te] >= np.quantile(mu[te], .97); med = np.array([D.median(m) for m in mu[te][hi]])
        r["top3pct"] = {"n": int(hi.sum()), "mean_proj": float(mu[te][hi].mean()), "mean_actual": float(yt[hi].mean()), "over_median": float((yt[hi] > med).mean()), "under_median": float((yt[hi] < med).mean())}
        for v in ("vac_pass", "vac_rush", "vac_rec"):
            w = e[v].to_numpy()[te] >= (.4 if v == "vac_pass" else .2)
            r[v] = {"n": int(w.sum()), "bias": float((mu[te] - yt)[w].mean()), "mae": float(np.abs(mu[te] - yt)[w].mean()), "avg": float(yt[w].mean())}
        po = e.season_type[te].to_numpy() == 3
        r["bowl"] = {"n": int(po.sum()), "side_hit": float(side[po].mean()) if po.any() else None, "bias": float((mu[te] - yt)[po].mean()) if po.any() else None,
                     "over_rate": float(over[po].mean()) if po.any() else None}
        out[str(yr)] = r
    k = ~np.isnan(mu)
    final = fit(e.loc[e.season >= 2015, F], y[e.season >= 2015])
    return stat, out, {"model": final, "dist": Dist(mu[k], y[k], yards), "yards": yards, "rule": rule, "label": label}


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data"); a.add_argument("--out"); a.add_argument("--report"); a = a.parse_args()
    d = pd.read_parquet(a.data); F = features(d)
    res = Parallel(n_jobs=2)(delayed(run)(s, d, F) for s in PROPS)
    rep = {s: o for s, o, _ in res}
    joblib.dump({"version": "cfb-props-v2 (refit " + str(d.date.max())[:10] + ")", "features": F, "props": {s: b for s, _, b in res}, "trained_through": str(d.date.max())}, a.out, compress=3)
    json.dump(rep, open(a.report, "w"), indent=1)
    for s, r in rep.items():
        for yr in ("2025", "2026"):
            q = r[yr]; print(f"{s:13}{yr} n={q['n']:5} MAE {q['mae_model']:.2f} vs szn {q['mae_season_avg']:.2f} recent {q['mae_recent_avg']:.2f} bias {q['bias']:+.2f} | brier {q['brier_model']:.4f} vs {q['brier_baseline']:.4f} side {q['side_hit']:.3f} | " + " ".join(f"{c[5:]}:{q[c]['n']}/{(q[c]['hit'] or 0):.2f}" for c in q if c.startswith('conf_')) + f" | bowl {q['bowl']['n']} {q['bowl']['side_hit'] or 0:.3f} bias {q['bowl']['bias'] or 0:+.2f}")
