"""
헤도닉 가격모형 추정

4가지 모형을 통합 인터페이스로 비교 가능:
    1. OLS           - 공간자기상관 무시 (베이스라인)
    2. SLM (Lag)     - 종속변수의 공간 spillover
    3. SEM (Error)   - 공간적 교란항
    4. SDM (Durbin)  - Lag + 설명변수의 공간시차(WX)

이론:
    - Rosen (1974): 헤도닉 가격은 재화의 속성들의 암묵가격 벡터
    - Anselin (1988): 공간계량경제학 입문
    - LeSage & Pace (2009): Introduction to Spatial Econometrics
"""
from __future__ import annotations

import contextlib
import io
import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import W

logger = logging.getLogger(__name__)

ModelMethod = Literal["OLS", "SLM", "SEM", "SDM"]


# ======================================================================
# 결과 컨테이너
# ======================================================================
@dataclass
class HedonicResults:
    """헤도닉 모형 추정 결과."""

    method: ModelMethod
    coefficients: pd.Series       # 회귀계수 (공간계수 제외)
    std_errors: pd.Series         # 표준오차
    p_values: pd.Series           # p-value
    r2: float                     # 결정계수 (공간모형은 pseudo R²)
    adj_r2: Optional[float]       # 수정 결정계수
    log_likelihood: Optional[float]
    aic: Optional[float]
    bic: Optional[float]
    rho: Optional[float] = None   # SLM/SDM의 공간 lag 계수
    lambda_: Optional[float] = None  # SEM의 공간 error 계수
    n: int = 0                    # 표본 수
    k: int = 0                    # 추정 모수 수 (상수 포함)
    theta: Optional[pd.Series] = None          # SDM 의 WX 계수
    residuals: Optional[np.ndarray] = field(default=None, repr=False)
    fitted_values: Optional[np.ndarray] = field(default=None, repr=False)
    raw_result: Any = field(default=None, repr=False)
    w: Optional[W] = field(default=None, repr=False)

    def to_dataframe(self) -> pd.DataFrame:
        """계수 테이블 DataFrame (coef, std_err, z, p). 인덱스=변수명."""
        table = pd.DataFrame({"coef": self.coefficients, "std_err": self.std_errors,
                              "p": self.p_values})
        with np.errstate(divide="ignore", invalid="ignore"):
            table.insert(2, "z", table["coef"] / table["std_err"])
        table.index.name = "variable"
        return table

    def summary(self) -> str:
        """가독성 있는 요약 문자열 반환."""
        r2_name = "R²" if self.method == "OLS" else "pseudo R²"
        head = f"{r2_name} = {self.r2:.4f}"
        if self.adj_r2 is not None:
            head += f" (adj. {self.adj_r2:.4f})"
        lines = [f"=== {self.method} 헤도닉 모형 ===", f"N = {self.n}, k = {self.k}", head]
        fit = [f"{name} = {v:.3f}" for name, v in
               (("logL", self.log_likelihood), ("AIC", self.aic), ("BIC", self.bic))
               if v is not None]
        if fit:
            lines.append("  ".join(fit))
        if self.rho is not None:
            lines.append(f"rho (공간시차) = {self.rho:.4f}")
        if self.lambda_ is not None:
            lines.append(f"lambda (공간오차) = {self.lambda_:.4f}")
        lines += ["", f"{'variable':<18}{'coef':>11}{'std_err':>11}{'z':>9}{'p':>9}"]
        for name, row in self.to_dataframe().iterrows():
            lines.append(f"{str(name):<18}{row['coef']:>11.4f}{row['std_err']:>11.4f}"
                         f"{row['z']:>9.3f}{row['p']:>9.4f}")
        if self.method in ("SLM", "SDM"):
            lines.append("※ 공간시차 모형의 β 는 한계효과가 아닙니다. "
                         "impacts_decomposition() 의 총효과로 해석하세요.")
        return "\n".join(lines)


# ======================================================================
# 메인 클래스
# ======================================================================
class SpatialHedonicModel:
    """
    공간 헤도닉 가격모형 통합 인터페이스 (PySAL spreg 래퍼).

    Example:
        >>> from hedonic import SpatialHedonicModel
        >>> model = SpatialHedonicModel(
        ...     gdf=ads,
        ...     y="log_price",
        ...     X=["log_area", "building_age", "floor"],
        ...     w=w_knn,
        ...     method="SEM",
        ... )
        >>> results = model.fit()
        >>> print(results.summary())
    """

    def __init__(
        self,
        gdf: gpd.GeoDataFrame,
        y: str,
        X: list[str],
        w: Optional[W] = None,
        method: ModelMethod = "OLS",
    ):
        """
        Args:
            gdf: 분석 데이터셋 GeoDataFrame
            y: 종속변수 컬럼명 (예: 'log_price')
            X: 설명변수 컬럼명 리스트
            w: 공간가중행렬 (OLS에서는 None 허용; 주면 OLS 에 공간 진단 포함)
            method: 'OLS' | 'SLM' | 'SEM' | 'SDM'
        """
        self.gdf = gdf
        self.y_col = y
        self.X_cols = list(X)
        self.w = w
        self.method = method

        self._validate()

    # ------------------------------------------------------------------
    def fit(self) -> HedonicResults:
        """모형 추정 실행. method에 따라 해당 estimator 호출."""
        fitters = {"OLS": self._fit_ols, "SLM": self._fit_slm,
                   "SEM": self._fit_sem, "SDM": self._fit_sdm}
        if self.method not in fitters:
            raise ValueError(f"알 수 없는 method: {self.method!r} (OLS|SLM|SEM|SDM)")
        # spreg 은 모형 이름을 표준출력에 찍고 수치 경고를 낸다 → 조용히 흡수
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"spreg\..*")
            warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"scipy\..*")
            return fitters[self.method]()

    # ------------------------------------------------------------------
    # Private fitters
    # ------------------------------------------------------------------
    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        y = self.gdf[[self.y_col]].to_numpy(dtype=float)
        X = self.gdf[self.X_cols].to_numpy(dtype=float)
        return y, X

    def _ml_method(self) -> str:
        # 표본이 크면 밀집 고유값 분해 대신 희소 LU 로그행렬식을 쓴다
        return "full" if len(self.gdf) <= 1000 else "lu"

    @staticmethod
    def _series(values, names) -> pd.Series:
        return pd.Series(np.asarray(values, dtype=float).ravel(), index=names)

    def _fit_ols(self) -> HedonicResults:
        """spreg.OLS (w 가 있으면 LM 진단·잔차 Moran's I 포함)."""
        import spreg

        y, X = self._arrays()
        kw = dict(name_y=self.y_col, name_x=self.X_cols)
        if self.w is not None:
            kw.update(w=self.w, spat_diag=True, moran=True)
        res = spreg.OLS(y, X, **kw)
        names = list(res.name_x)
        return HedonicResults(
            method="OLS",
            coefficients=self._series(res.betas, names),
            std_errors=self._series(res.std_err, names),
            p_values=self._series([t[1] for t in res.t_stat], names),
            r2=float(res.r2), adj_r2=float(res.ar2),
            log_likelihood=float(res.logll), aic=float(res.aic), bic=float(res.schwarz),
            n=int(res.n), k=int(res.k),
            residuals=res.u.ravel(), fitted_values=res.predy.ravel(),
            raw_result=res, w=self.w,
        )

    def _from_ml(self, res, method: ModelMethod, spatial_name: str) -> HedonicResults:
        names = list(res.name_x)
        coef = self._series(res.betas, names)
        se = self._series(res.std_err, names)
        p = self._series([z[1] for z in res.z_stat], names)
        keep = [nm for nm in names if nm != spatial_name]
        out = HedonicResults(
            method=method,
            coefficients=coef[keep], std_errors=se[keep], p_values=p[keep],
            r2=float(res.pr2), adj_r2=None,
            log_likelihood=float(res.logll), aic=float(res.aic), bic=float(res.schwarz),
            n=int(res.n), k=int(res.k),
            # SEM 은 공간필터를 거친 혁신항 ε = (I−λW)(y−Xβ) 를 잔차로 둔다.
            # (y−Xβ) 는 공간상관을 그대로 지니므로 진단에 쓰면 Moran's I 가 줄지 않는다.
            residuals=(res.e_filtered if method == "SEM" else res.u).ravel(),
            fitted_values=res.predy.ravel(),
            raw_result=res, w=self.w,
        )
        if method == "SEM":
            out.lambda_ = float(coef[spatial_name])
        else:
            out.rho = float(coef[spatial_name])
        return out

    def _fit_slm(self) -> HedonicResults:
        """Spatial Lag Model (ML 방식)."""
        import spreg

        y, X = self._arrays()
        res = spreg.ML_Lag(y, X, w=self.w, method=self._ml_method(),
                           name_y=self.y_col, name_x=self.X_cols)
        return self._from_ml(res, "SLM", "W_" + self.y_col)

    def _fit_sem(self) -> HedonicResults:
        """Spatial Error Model (ML 방식)."""
        import spreg

        y, X = self._arrays()
        res = spreg.ML_Error(y, X, w=self.w, method=self._ml_method(),
                             name_y=self.y_col, name_x=self.X_cols)
        return self._from_ml(res, "SEM", "lambda")

    def _fit_sdm(self) -> HedonicResults:
        """
        Spatial Durbin Model.

        SDM = y = ρWy + Xβ + WXθ + ε
        설명변수의 공간 lag(WX)까지 추가한 확장 모형 (spreg.ML_Lag, slx_lags=1).
        """
        import spreg

        y, X = self._arrays()
        res = spreg.ML_Lag(y, X, w=self.w, slx_lags=1, method=self._ml_method(),
                           name_y=self.y_col, name_x=self.X_cols)
        out = self._from_ml(res, "SDM", "W_" + self.y_col)
        out.theta = out.coefficients[[f"W_{c}" for c in self.X_cols]]
        return out

    def _validate(self) -> None:
        """입력 검증: y/X 존재·결측 없음, 공간모형은 w 필수, w 와 행 순서 일치."""
        if self.y_col not in self.gdf.columns:
            raise ValueError(f"y='{self.y_col}'가 gdf에 없습니다.")
        missing = [c for c in self.X_cols if c not in self.gdf.columns]
        if missing:
            raise ValueError(f"X 컬럼 누락: {missing}")
        if self.method != "OLS" and self.w is None:
            raise ValueError(f"method='{self.method}'는 공간가중행렬 w가 필요합니다.")
        data = self.gdf[[self.y_col, *self.X_cols]].apply(pd.to_numeric, errors="coerce")
        if data.isna().to_numpy().any():
            bad = data.columns[data.isna().any()].tolist()
            raise ValueError(f"y·X 에 결측 또는 숫자가 아닌 값이 있습니다: {bad}")
        if self.w is not None:
            if self.w.n != len(self.gdf):
                raise ValueError(
                    f"w 의 관측 수({self.w.n})와 데이터 행 수({len(self.gdf)})가 다릅니다.")
            _check_alignment(self.w, self.gdf)


def _check_alignment(w: W, df: pd.DataFrame) -> None:
    """w.id_order 와 데이터 행 순서가 다르면 거부 (정렬 후 이웃 관계가 어긋나는 것 방지)."""
    ids, index = list(w.id_order), list(df.index)
    if ids == index:
        return
    try:
        same_set = set(ids) == set(index)
    except TypeError:
        return
    if same_set:
        raise ValueError(
            "w 의 관측 순서(id_order)와 데이터 행 순서가 다릅니다. w 를 만든 뒤 데이터를 "
            "정렬·필터했다면 w 를 다시 만들거나 gdf.loc[w.id_order] 로 맞추세요.")


# ======================================================================
# 비교·해석 헬퍼
# ======================================================================
def compare_models(results_list: list[HedonicResults]) -> pd.DataFrame:
    """
    여러 모형의 R²/AIC/BIC를 한 테이블로 비교.

    Args:
        results_list: [ols_result, slm_result, sem_result, sdm_result]

    Returns:
        columns=['method', 'n', 'k', 'r2', 'log_L', 'aic', 'bic', 'rho', 'lambda']
    """
    rows = [{"method": r.method, "n": r.n, "k": r.k, "r2": r.r2, "log_L": r.log_likelihood,
             "aic": r.aic, "bic": r.bic, "rho": r.rho, "lambda": r.lambda_}
            for r in results_list]
    return pd.DataFrame(rows, columns=["method", "n", "k", "r2", "log_L", "aic", "bic",
                                       "rho", "lambda"])


def impacts_decomposition(
    result: HedonicResults,
    exact_max_n: int = 3000,
    n_trace_draws: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """
    SLM/SDM 의 직접·간접·총효과 (LeSage & Pace 2009).

        SLM: S_k = (I − ρW)⁻¹ β_k,  SDM: S_k = (I − ρW)⁻¹ (β_k I + θ_k W)
        Direct = tr(S_k)/n, Total = 1'S_k 1/n, Indirect = Total − Direct

    헤도닉 해석: y 가 log_price 이면 효과는 x 1단위 변화에 따른 가격 변화율(로그점)이다.

    n ≤ exact_max_n 이면 역행렬로 정확히 계산한다. 그보다 크면 A = Σ ρ^p W^p 를 쓰되
        - 총효과: 1'W^p 1 을 벡터 반복으로 정확히 계산
        - 직접효과: tr(W^p) 를 p ≤ 2 는 정확히, p ≥ 3 은 Rademacher 확률 대각합 추정
          (LeSage & Pace 2009, 4.2절; n_trace_draws 개 벡터)
    수렴은 q = |ρ|·‖W‖∞ 로 판정한다 (행표준화 W 면 |ρ|). q ≥ 0.99 이면 정확해로 계산한다.
    """
    if result.method not in ("SLM", "SDM"):
        raise ValueError("impacts_decomposition 은 SLM/SDM 결과에만 적용됩니다.")
    if result.w is None or result.rho is None:
        raise ValueError("결과에 w 와 rho 가 필요합니다.")
    W_ = result.w.sparse.tocsr()
    n, rho = W_.shape[0], result.rho
    variables = [v for v in result.coefficients.index
                 if v != "CONSTANT" and not str(v).startswith("W_")]
    coef = result.coefficients

    q = abs(rho) * float(abs(W_).sum(axis=1).max())
    if n <= exact_max_n or q >= 0.99:
        if q >= 0.99 and n > exact_max_n:
            logger.warning("|ρ|·‖W‖∞ = %.3f ≥ 0.99 라 멱급수가 수렴하지 않아 정확해를 계산합니다 "
                           "(행표준화 W 를 권장). n=%d", q, n)
        Wd = W_.toarray()
        A = np.linalg.inv(np.eye(n) - rho * Wd)
        AW = A @ Wd
        trA, totA = np.trace(A) / n, A.sum() / n
        trAW, totAW = np.trace(AW) / n, AW.sum() / n
    else:
        n_terms = int(np.ceil(np.log(1e-10 * (1 - q)) / np.log(q))) + 1 if q > 0 else 1
        # 1'W^p 1 (정확)
        v = np.ones(n)
        tot = [float(v.sum())]
        for _ in range(n_terms + 1):
            v = W_ @ v
            tot.append(float(v.sum()))
        # tr(W^p): p=0,1,2 정확, p≥3 확률 추정
        rng = np.random.default_rng(seed)
        Z = rng.choice([-1.0, 1.0], size=(n, n_trace_draws))
        Y = Z
        tr = [float(n), float(W_.diagonal().sum()), float(W_.multiply(W_.T).sum())]
        for p in range(1, n_terms + 2):
            Y = W_ @ Y
            if p >= 3:
                tr.append(float(np.mean(np.sum(Z * Y, axis=0))))
        powers = rho ** np.arange(n_terms + 1)
        totA = float(powers @ np.array(tot[:n_terms + 1])) / n
        totAW = float(powers @ np.array(tot[1:n_terms + 2])) / n
        trA = float(powers @ np.array(tr[:n_terms + 1])) / n
        trAW = float(powers @ np.array(tr[1:n_terms + 2])) / n

    rows = []
    for v in variables:
        b = float(coef[v])
        t = float(coef[f"W_{v}"]) if f"W_{v}" in coef.index else 0.0
        direct = b * trA + t * trAW
        total = b * totA + t * totAW
        rows.append((v, direct, total - direct, total))
    return pd.DataFrame(rows, columns=["variable", "direct", "indirect", "total"])
