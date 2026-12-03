"""헤도닉 공간모형·진단·시각화 테스트.

검증 전략:
    - 참값이 알려진 모의 헤도닉 자료(KNN 이웃, SLM·SEM 자료생성과정)에서 계수·공간계수 복원
    - OLS 계수를 정규방정식(numpy lstsq)과 대조
    - 공간승수 항등식: 행표준화 W 에서 총효과 = β/(1−ρ), SDM 은 (β+θ)/(1−ρ)
"""
import matplotlib

matplotlib.use("Agg")

import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import hedonic  # noqa: E402
from hedonic import visualization as viz  # noqa: E402
from hedonic.diagnostics import (  # noqa: E402
    LMTestResult,
    gearys_c,
    lm_diagnostics,
    local_moran,
    morans_i,
)
from hedonic.models import (  # noqa: E402
    HedonicResults,
    SpatialHedonicModel,
    compare_models,
    impacts_decomposition,
)
from hedonic.weights import build_weights, plot_connectivity  # noqa: E402

X = ["log_area", "building_age"]
BETA = {"CONSTANT": 8.0, "log_area": 0.9, "building_age": -0.01}


def simulate(n=400, rho=0.0, lam=0.0, seed=0, k=6):
    """KNN 이웃 위 헤도닉 자료: log_price = ρW·log_price + Xβ + (I−λW)⁻¹ε."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 5000, (n, 2))
    gdf = gpd.GeoDataFrame({
        "log_area": np.log(rng.uniform(40, 135, n)),
        "building_age": rng.integers(0, 40, n).astype(float),
    }, geometry=gpd.points_from_xy(xy[:, 0], xy[:, 1]), crs="EPSG:5186")
    w = build_weights(gdf, method="knn", k=k)
    W = w.sparse.toarray()
    xb = BETA["CONSTANT"] + BETA["log_area"] * gdf["log_area"] + \
        BETA["building_age"] * gdf["building_age"]
    u = np.linalg.solve(np.eye(n) - lam * W, rng.normal(0, 0.05, n))
    gdf["log_price"] = np.linalg.solve(np.eye(n) - rho * W, xb.to_numpy() + u)
    return gdf, w


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def lag_data():
    return simulate(rho=0.4, seed=1)


@pytest.fixture(scope="module")
def fits(lag_data):
    gdf, w = lag_data
    return {m: SpatialHedonicModel(gdf, "log_price", X, w=w, method=m).fit()
            for m in ["OLS", "SLM", "SEM", "SDM"]}


def test_public_api_lazy():
    assert hedonic.__version__ == "0.2.0"
    assert hedonic.SpatialHedonicModel is SpatialHedonicModel
    assert callable(hedonic.full_pipeline) and callable(hedonic.lm_diagnostics)
    with pytest.raises(AttributeError):
        hedonic.does_not_exist  # noqa: B018


class TestModels:
    def test_ols_matches_normal_equations(self, lag_data):
        gdf, _ = lag_data
        r = SpatialHedonicModel(gdf, "log_price", X).fit()
        A = np.column_stack([np.ones(len(gdf)), gdf[X].to_numpy()])
        beta = np.linalg.lstsq(A, gdf["log_price"].to_numpy(), rcond=None)[0]
        np.testing.assert_allclose(r.coefficients.to_numpy(), beta, rtol=1e-8)
        assert r.adj_r2 < r.r2 <= 1 and r.n == len(gdf) and r.k == 3

    def test_slm_recovers_truth(self, fits):
        r = fits["SLM"]
        assert r.rho == pytest.approx(0.4, abs=0.05)
        assert r.coefficients["log_area"] == pytest.approx(0.9, abs=0.05)
        assert r.coefficients["building_age"] == pytest.approx(-0.01, abs=0.002)
        assert "W_log_price" not in r.coefficients.index

    def test_ols_biased_when_lag_ignored(self, fits):
        # 공간시차를 무시하면 상수항이 ρ 몫을 흡수해 크게 틀어진다
        assert abs(fits["OLS"].coefficients["CONSTANT"] - 8.0) > 2
        assert abs(fits["SLM"].coefficients["CONSTANT"] - 8.0) < 1

    def test_sem_recovers_lambda(self):
        gdf, w = simulate(lam=0.6, seed=2)
        r = SpatialHedonicModel(gdf, "log_price", X, w=w, method="SEM").fit()
        assert r.lambda_ == pytest.approx(0.6, abs=0.1)
        assert r.coefficients["log_area"] == pytest.approx(0.9, abs=0.03)
        assert r.rho is None
        # 잔차는 공간필터 후 혁신항 → 자기상관이 사라져야 한다
        ols = SpatialHedonicModel(gdf, "log_price", X, w=w).fit()
        assert morans_i(ols.residuals, w, permutations=0).p_value < 0.001
        assert abs(morans_i(r.residuals, w, permutations=0).statistic) < 0.05

    def test_sdm_nests_slm(self, fits):
        sdm = fits["SDM"]
        assert list(sdm.theta.index) == ["W_log_area", "W_building_age"]
        assert sdm.log_likelihood >= fits["SLM"].log_likelihood - 1e-6
        assert abs(sdm.theta).max() < 0.2                 # 참 θ = 0

    def test_lag_models_beat_ols_by_aic(self, fits):
        aic = compare_models(list(fits.values())).set_index("method")["aic"]
        assert aic["SLM"] < aic["OLS"]

    def test_outputs(self, fits):
        table = fits["SEM"].to_dataframe()
        assert list(table.columns) == ["coef", "std_err", "z", "p"]
        s = fits["SLM"].summary()
        assert "rho" in s and "pseudo R²" in s and "impacts_decomposition" in s
        assert "lambda" in fits["SEM"].summary() and "adj." in fits["OLS"].summary()
        df = compare_models(list(fits.values()))
        assert list(df.columns) == ["method", "n", "k", "r2", "log_L", "aic", "bic", "rho",
                                    "lambda"]
        assert len(fits["OLS"].residuals) == fits["OLS"].n

    def test_validation(self, lag_data):
        gdf, w = lag_data
        with pytest.raises(ValueError):
            SpatialHedonicModel(gdf, "nope", X)
        with pytest.raises(ValueError):
            SpatialHedonicModel(gdf, "log_price", ["nope"])
        with pytest.raises(ValueError):
            SpatialHedonicModel(gdf, "log_price", X, method="SEM")
        bad = gdf.copy()
        bad.loc[0, "building_age"] = np.nan
        with pytest.raises(ValueError, match="결측"):
            SpatialHedonicModel(bad, "log_price", X)
        with pytest.raises(ValueError, match="행 수"):
            SpatialHedonicModel(gdf.iloc[:-1], "log_price", X, w=w, method="SLM")
        with pytest.raises(ValueError, match="id_order"):
            SpatialHedonicModel(gdf.sort_values("log_price"), "log_price", X, w=w,
                                method="SLM")
        m = SpatialHedonicModel(gdf, "log_price", X)
        m.method = "GWR"
        with pytest.raises(ValueError):
            m.fit()


class TestImpacts:
    def test_slm_total_equals_multiplier(self, fits):
        r = fits["SLM"]
        t = impacts_decomposition(r).set_index("variable")
        for v in X:
            assert t.loc[v, "total"] == pytest.approx(r.coefficients[v] / (1 - r.rho))
            assert t.loc[v, "direct"] + t.loc[v, "indirect"] == pytest.approx(t.loc[v, "total"])

    def test_sdm_total(self, fits):
        r = fits["SDM"]
        t = impacts_decomposition(r).set_index("variable")
        for v in X:
            exp = (r.coefficients[v] + r.coefficients[f"W_{v}"]) / (1 - r.rho)
            assert t.loc[v, "total"] == pytest.approx(exp)

    def test_power_series_matches_exact(self):
        gdf, w = simulate(n=1200, seed=3, k=5)
        coef = pd.Series({"CONSTANT": 1.0, "log_area": 0.8, "W_log_area": 0.3})
        res = HedonicResults("SDM", coef, coef * 0, coef * 0, 0.5, None, None, None, None,
                             rho=0.45, w=w)
        exact = impacts_decomposition(res).set_index("variable").loc["log_area"]
        series = impacts_decomposition(res, exact_max_n=100).set_index("variable").loc["log_area"]
        assert series["total"] == pytest.approx(exact["total"], rel=1e-8)    # 총효과는 정확
        assert series["direct"] == pytest.approx(exact["direct"], rel=0.01)  # 대각합은 추정
        assert exact["total"] == pytest.approx((0.8 + 0.3) / 0.55)

    def test_power_series_binary_weights(self):
        # 이진 KNN(행합 = k) 에서는 수렴을 |ρ|·k 로 판정해야 한다
        gdf, _ = simulate(n=1200, seed=3, k=5)
        wb = build_weights(gdf, method="knn", k=5, row_standardize=False)
        coef = pd.Series({"CONSTANT": 1.0, "log_area": 0.8})
        res = HedonicResults("SLM", coef, coef * 0, coef * 0, 0.5, None, None, None, None,
                             rho=0.15, w=wb)
        total = impacts_decomposition(res, exact_max_n=100).set_index("variable").loc[
            "log_area", "total"]
        assert total == pytest.approx(0.8 / (1 - 0.15 * 5), rel=1e-8)   # 행합 5 → 승수 1/(1−5ρ)

    def test_requires_lag_model(self, fits):
        with pytest.raises(ValueError):
            impacts_decomposition(fits["SEM"])


class TestDiagnostics:
    def test_moran_and_geary(self, lag_data, fits):
        gdf, w = lag_data
        m = morans_i(gdf["log_price"].to_numpy(), w, permutations=199)
        assert m.statistic > m.expected and m.is_significant() and m.permutations == 199
        c = gearys_c(gdf["log_price"].to_numpy(), w)
        assert c < 1                                        # 양의 자기상관 → C < 1
        noise = np.random.default_rng(0).normal(size=len(gdf))
        m0 = morans_i(noise, w, permutations=0)
        assert not m0.is_significant() and m0.p_value == m0.p_norm
        with pytest.raises(ValueError):
            morans_i(noise[:5], w)
        with pytest.raises(ValueError):
            morans_i(np.r_[noise[:-1], np.nan], w)

    def test_local_moran(self, lag_data):
        gdf, w = lag_data
        lisa = local_moran(gdf["log_price"].to_numpy(), w, permutations=199)
        assert list(lisa.columns) == ["Ii", "z_Ii", "p_Ii", "quadrant", "significant"]
        assert set(lisa["quadrant"]) <= {"HH", "LL", "HL", "LH", "NS"}
        assert (lisa.loc[~lisa["significant"], "quadrant"] == "NS").all()
        again = local_moran(gdf["log_price"].to_numpy(), w, permutations=199)
        pd.testing.assert_frame_equal(lisa, again)
        with pytest.raises(ValueError, match="permutations"):
            local_moran(gdf["log_price"].to_numpy(), w, permutations=0)

    @pytest.mark.parametrize("rho,lam,expected", [(0.5, 0.0, "SLM"), (0.2, 0.0, "SLM"),
                                                  (0.0, 0.7, "SEM"), (0.0, 0.3, "SEM")])
    def test_lm_rule_identifies_process(self, rho, lam, expected):
        for seed in range(5):
            gdf, w = simulate(n=400, rho=rho, lam=lam, seed=seed)
            ols = SpatialHedonicModel(gdf, "log_price", X, w=w).fit()
            assert lm_diagnostics(ols, w).recommend() == expected
        assert lm_diagnostics(ols.raw_result, w).recommend() == expected

    def test_lm_rule_false_alarm_rate_under_null(self):
        # 공간효과가 없을 때 두 검정(각 5%)으로 인한 오추천은 대략 10% 안팎이어야 한다
        wrong = 0
        for seed in range(30):
            gdf, w = simulate(n=300, seed=100 + seed)
            ols = SpatialHedonicModel(gdf, "log_price", X, w=w).fit()
            wrong += lm_diagnostics(ols, w).recommend() != "OLS"
        assert wrong / 30 <= 0.2

    def test_recommend_rule_table(self):
        def r(lag_p, err_p, rlag_p, rerr_p, rlag=1.0, rerr=1.0):
            return LMTestResult(1, lag_p, 1, err_p, rlag, rlag_p, rerr, rerr_p).recommend()
        assert r(0.5, 0.5, 0.5, 0.5) == "OLS"
        assert r(0.01, 0.5, 0.5, 0.5) == "SLM"
        assert r(0.5, 0.01, 0.5, 0.5) == "SEM"
        assert r(0.01, 0.01, 0.01, 0.3) == "SLM"
        assert r(0.01, 0.01, 0.3, 0.01) == "SEM"
        assert r(0.01, 0.01, 0.01, 0.01, rlag=9.0, rerr=4.0) == "SLM"
        assert r(0.01, 0.01, 0.01, 0.01, rlag=4.0, rerr=9.0) == "SEM"
        assert r(0.01, 0.01, 0.2, 0.3, rlag=2.0, rerr=1.0) == "SLM"
        assert r(0.01, 0.01, 0.2, 0.3, rlag=1.0, rerr=2.0) == "SEM"

    def test_lm_requires_ols(self, fits, lag_data):
        with pytest.raises(ValueError):
            lm_diagnostics(fits["SLM"], lag_data[1])


class TestVisualization:
    def test_maps(self, lag_data, fits):
        gdf, w = lag_data
        gdf = gdf.assign(price_per_sqm=np.exp(gdf["log_price"]),
                         dong_code=np.where(gdf.geometry.x < 2500, "A", "B"))
        ax = viz.plot_price_choropleth(gdf)
        assert ax.get_title() == "㎡당 거래가격"
        from shapely.geometry import box
        dongs = gpd.GeoDataFrame({"dong_code": ["A", "B", "C"]},
                                 geometry=[box(0, 0, 2500, 5000), box(2500, 0, 5000, 5000),
                                           box(5000, 0, 6000, 5000)], crs="EPSG:5186")
        viz.plot_price_choropleth(gdf, boundary=dongs)
        with pytest.raises(ValueError):
            viz.plot_price_choropleth(gdf, boundary=dongs.drop(columns="dong_code"))
        with pytest.raises(ValueError):
            viz.plot_price_choropleth(gdf, value_col="nope")
        lisa = local_moran(gdf["log_price"].to_numpy(), w, permutations=99)
        ax = viz.plot_lisa_cluster(gdf, lisa)
        assert ax.get_legend() is not None
        with pytest.raises(ValueError):
            viz.plot_lisa_cluster(gdf.head(3), lisa)
        viz.plot_residual_map(gdf, fits["OLS"].residuals)
        with pytest.raises(ValueError):
            viz.plot_residual_map(gdf, fits["OLS"].residuals[:3])
        ax = plot_connectivity(w, gdf)
        assert "고립점 0개" in ax.get_title()
        with pytest.raises(ValueError):
            plot_connectivity(w, gdf.head(3))

    def test_charts(self, fits):
        fig = viz.plot_coefficient_comparison(list(fits.values()), "log_area")
        assert len(fig.axes[0].get_yticklabels()) == 4
        with pytest.raises(ValueError):
            viz.plot_coefficient_comparison(list(fits.values()), "nope")
        fig = viz.plot_model_fit_comparison(compare_models(list(fits.values())))
        assert len(fig.axes) == 3
        with pytest.raises(ValueError):
            viz.plot_model_fit_comparison(pd.DataFrame({"method": ["OLS"]}))
