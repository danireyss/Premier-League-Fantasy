"""The fitted rating model on synthetic rows: priors with no data, the
empirical-Bayes shrinkage, the mixture's moments and its distribution."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from flive import league
from flive import rating_model as rm


def _rows(n_players=60, n_gw=10, effect_sd=0.0, noise=0.5, seed=0, position="MID"):
    rng = np.random.default_rng(seed)
    effects = rng.normal(0.0, effect_sd, n_players)
    out = []
    for pid in range(n_players):
        for gw in range(1, n_gw + 1):
            start = rng.random() < 0.7
            base = 7.0 if start else 6.6
            out.append({"gw": gw, "fpl_id": pid, "position": position, "start": start,
                        "minutes": 90.0 if start else 20.0,
                        "rating": base + effects[pid] + rng.normal(0.0, noise)})
    return pl.DataFrame(out).cast({"gw": pl.Int32, "fpl_id": pl.Int32})


def _frame(ids, position="MID", p60=0.7, p_play=1.0):
    return pl.DataFrame({"fpl_id": ids, "position": [position] * len(ids),
                         "p60": [p60] * len(ids), "p_play": [p_play] * len(ids)}
                        ).cast({"fpl_id": pl.Int32})


def test_no_data_returns_cold_priors():
    f = rm.fit(pl.DataFrame(), 1)
    out = rm.predict(f, _frame([1, 2]))
    assert f.base["MID"] == rm.COLD_BASE and f.sigma["DEF"] == rm.COLD_SIGMA
    assert (out["obs_weight"] == 0).all() and (out["effect"] == 0).all()
    assert out["mu_start"][0] == pytest.approx(rm.COLD_BASE["start"])


def test_base_levels_by_role():
    f = rm.fit(_rows(), 11)
    assert f.base["MID"]["start"] == pytest.approx(7.0, abs=0.05)
    assert f.base["MID"]["cameo"] == pytest.approx(6.6, abs=0.08)


def test_eb_shrinkage_tracks_real_player_effects():
    weak = rm.fit(_rows(effect_sd=0.0), 11).k["MID"]
    strong = rm.fit(_rows(effect_sd=0.6), 11).k["MID"]
    # No persistent effect: shrink hard. A large one: trust the player.
    assert weak > 20 and strong < 3


def test_player_effect_recovers_a_good_player():
    rows = _rows(effect_sd=0.4, seed=3)
    f = rm.fit(rows, 11)
    resid = rows.with_columns(
        (pl.col("rating") - pl.when(pl.col("start")).then(7.0).otherwise(6.6)).alias("r")
    ).group_by("fpl_id").agg(pl.col("r").mean())
    top = resid.sort("r", descending=True)["fpl_id"][0]
    out = rm.predict(f, _frame([top]))
    assert out["effect"][0] > 0.2
    assert 0 < out["obs_weight"][0] < 1


def test_mixture_moments():
    f = rm.fit(_rows(), 11)
    out = rm.predict(f, _frame([0, 1, 999]))
    p = out["p_start"].to_numpy()
    mu = p * out["mu_start"].to_numpy() + (1 - p) * out["mu_cameo"].to_numpy()
    assert np.allclose(out["rating_mu"].to_numpy(), mu)
    var = (p * (out["sigma_start"] ** 2 + out["mu_start"] ** 2).to_numpy()
           + (1 - p) * (out["sigma_cameo"] ** 2 + out["mu_cameo"] ** 2).to_numpy() - mu ** 2)
    assert np.allclose(out["rating_sigma"].to_numpy(), np.sqrt(var))
    # A player with no earlier rating is less certain than one with ten.
    by_id = dict(zip(out["fpl_id"].to_list(), out["sigma_start"].to_list()))
    assert by_id[999] > by_id[0]


def test_start_probability_follows_history_and_prior():
    rows = _rows().with_columns(
        pl.when(pl.col("fpl_id") == 0).then(True).when(pl.col("fpl_id") == 1).then(False)
        .otherwise(pl.col("start")).alias("start"))
    out = rm.predict(rm.fit(rows, 11), _frame([0, 1, 999], p60=0.5))
    p = dict(zip(out["fpl_id"].to_list(), out["p_start"].to_list()))
    assert p[0] > 0.85 and p[1] < 0.15 and p[999] == pytest.approx(0.5)


def test_distribution_normal_fallback_and_shape():
    f = rm.fit(_rows(n_players=80), 11)
    out = rm.predict(f, _frame([0, 1]))
    edges = np.array([5.95, 6.95, 7.95])
    emp = rm.distribution(f, out, edges)
    assert np.all(np.diff(emp, axis=1) > 0) and np.all((emp > 0) & (emp < 1))
    # With the shape switched off the mixture of normals comes back.
    f.shape = {}
    norm = rm.distribution(f, out, edges)
    p = out["p_start"].to_numpy()[:, None]
    want = (p * league._norm_cdf((edges[None] - out["mu_start"].to_numpy()[:, None])
                                 / out["sigma_start"].to_numpy()[:, None])
            + (1 - p) * league._norm_cdf((edges[None] - out["mu_cameo"].to_numpy()[:, None])
                                         / out["sigma_cameo"].to_numpy()[:, None]))
    assert np.allclose(norm, want)


def test_quantile_shape_is_standardised():
    z = rm._quantile_shape(np.random.default_rng(1).gamma(2.0, 0.3, 2000))
    assert abs(z.mean()) < 1e-9 and math.isclose(float(np.sqrt((z ** 2).mean())), 1.0)
    assert np.median(z) < 0  # right-skewed: the median sits below the mean


def test_context_is_fitted_and_applied():
    rng = np.random.default_rng(4)
    rows = _rows(n_players=80).with_columns(
        pl.Series("xg_for", rng.uniform(0.8, 2.2, 800)),
        pl.Series("xg_against", rng.uniform(0.8, 2.2, 800)),
        pl.Series("home", rng.integers(0, 2, 800).astype(float)),
    ).with_columns((pl.col("rating") + 0.5 * (pl.col("xg_for") - 1.5)).alias("rating"))
    f = rm.fit(rows, 11)
    assert f.context["MID"][1][0] > 0.2  # xg_for coefficient recovered (shrunk)
    hi = rm.predict(f, _frame([0]).with_columns(xg_for=2.2, xg_against=1.5, home=1.0))
    lo = rm.predict(f, _frame([0]).with_columns(xg_for=0.8, xg_against=1.5, home=1.0))
    assert hi["rating_mu"][0] > lo["rating_mu"][0]


def test_touch_slope_is_fitted_and_moves_the_effect(monkeypatch):
    # Ratings rise with touch_z; fit() recovers a positive slope and predict()
    # adds it to the effect even for a player whose residual is zero.
    rng = np.random.default_rng(5)
    rows = _rows(n_players=80)
    tz = {pid: rng.normal(0.0, 0.3) for pid in range(80)}
    rows = rows.with_columns(
        pl.col("fpl_id").replace_strict(tz, return_dtype=pl.Float64).alias("touch_z"),
    ).with_columns((pl.col("rating") + 0.8 * pl.col("touch_z")).alias("rating"))
    monkeypatch.setattr(rm, "_touches_before", lambda g, p: (
        pl.DataFrame(schema={"gw": pl.Int32, "fpl_id": pl.Int32, "touch_z": pl.Float64}),
        pl.DataFrame({"fpl_id": [0, 1], "touch_z": [0.5, -0.5]}).cast({"fpl_id": pl.Int32})))
    f = rm.fit(rows, 11)
    assert f.touch["MID"] > 0.3
    out = rm.predict(f, _frame([0, 1]))
    assert out["effect"][0] > out["effect"][1]
    assert "touch_z" not in out.columns


def test_touches_before_excludes_the_rows_own_match(tmp_path, monkeypatch):
    from flive import store
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    mm = pl.DataFrame({
        "captured_at": ["t"] * 4, "gw": [1, 2, 1, 2], "fpl_id": [1, 1, 2, 2],
        "ss_touches": [100.0, 10.0, 50.0, 50.0], "ss_minutesPlayed": [90.0] * 4,
    })
    monkeypatch.setattr(store, "scan", lambda name: mm.lazy())
    pos = pl.DataFrame({"fpl_id": [1, 2], "position": ["MID", "MID"]}).cast({"fpl_id": pl.Int32})
    per_row, final = rm._touches_before(3, pos)
    r = {(g, i): z for g, i, z in per_row.iter_rows()}
    assert r[(1, 1)] == 0.0 and r[(1, 2)] == 0.0      # no earlier matches
    assert r[(2, 1)] > 0 > r[(2, 2)]                    # GW1 only: 100 vs 50 touches
    f = dict(final.iter_rows())
    assert f[1] < r[(2, 1)]                              # GW2's 10 touches pull it down
