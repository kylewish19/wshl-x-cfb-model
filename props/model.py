"""Prop models: projected mean + empirical distribution around it.

mean      : gradient-boosted trees (Poisson loss), odds-blind, shifted features only
P(over x) : the 1,500 past out-of-sample projections closest to this one, and how those games
            really finished, rescaled to this projection (counts are rounded back to whole numbers)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

PROPS = {  # stat: (eligibility rule, label, is_yards)
    "pass_yds": ("QB", "Passing yards", True), "pass_cmp": ("QB", "Completions", False),
    "pass_att": ("QB", "Pass attempts", False), "pass_td": ("QB", "Passing TDs", False),
    "pass_int": ("QB", "Interceptions", False),
    "rush_yds": ("RUSH", "Rushing yards", True), "rush_att": ("RUSH", "Rush attempts", False),
    "rec": ("REC", "Receptions", False), "rec_yds": ("REC", "Receiving yards", True),
    "rush_rec_yds": ("RB", "Rush + rec yards", True), "tds": ("ANY", "Anytime TD", False)}
K = 1500


def eligible(d, rule):
    qb = (d.pass_att_p6 >= 12) & (d.pass_att_p2 >= 10)
    ru = (d.rush_att_p6 >= 5) & (d.rush_att_p2 >= 3.5)
    rc = (d.rec_p6 >= 1.75) & (d.rec_p2 >= 1.25)
    m = {"QB": qb, "RUSH": ru, "REC": rc, "RB": ru & (d.pg == "RB"), "ANY": ru | rc}[rule]
    return m & (d.career_g >= 3)


def features(d):
    bad = ("sh_pass", "sh_rush", "sh_rec")
    return [c for c in d.columns if c not in bad and (
        c.endswith(("_p2", "_p6", "_last", "_l3", "_szn", "_t")) or c.startswith(("opp_a_", "opp_dvp_", "yds_per_"))
        or c in ("rest", "career_g", "season_g", "new_team", "missed", "is_home_i", "neutral_i", "post_i", "fpi_margin",
                 "is_QB", "is_RB", "is_WR", "is_TE", "vac_pass", "vac_rush", "vac_rec"))]


def fit(X, y, seed=1908):
    m = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.04, max_iter=220, max_leaf_nodes=15,
                                      min_samples_leaf=80, l2_regularization=5.0, max_features=0.5,
                                      early_stopping=False, random_state=seed)
    return m.fit(X, np.clip(y, 0, None))


class Dist:
    def __init__(self, mu, y, yards):
        o = np.argsort(mu)
        self.mu, self.y, self.yards = np.asarray(mu)[o], np.asarray(y)[o], yards

    def draws(self, m):
        k = min(K, len(self.mu))
        i = np.searchsorted(self.mu, m)
        lo = int(np.clip(i - k // 2, 0, len(self.mu) - k))
        y = self.y[lo:lo + k] * (m / np.maximum(self.mu[lo:lo + k], 1e-6))
        # counts: rescale, then round up or down at random (fixed seed) so the mean is preserved
        return y if self.yards else np.floor(y + np.random.default_rng(1908).random(k))

    def over(self, m, line):
        return float((self.draws(m) > line).mean())

    def median(self, m):
        return float(np.median(self.draws(m)))
