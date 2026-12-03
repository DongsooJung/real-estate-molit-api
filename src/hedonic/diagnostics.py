"""
공간자기상관 진단 및 모형 선택 테스트

핵심 지표:
    - Moran's I    : 전역 공간자기상관
    - Geary's C    : Moran's I 보완
    - LISA         : 국지적 클러스터 (HH/LL/HL/LH)
    - LM tests     : SLM vs SEM 모형 선택 (Anselin 1996)
"""
from __future__ import annotations

import contextlib
import io
import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from esda.geary import Geary
from esda.moran import Moran, Moran_Local
from libpysal.weights import W

logger = logging.getLogger(__name__)


# ======================================================================
# 전역 공간자기상관
# ======================================================================
@dataclass
class MoranResult:
    statistic: float           # Moran's I
    expected: float            # E[I] under null
    variance: float            # Var[I]
    z_score: float             # 표준화 통계량
    p_value: float             # 순열검정 p (permutations=0 이면 정규근사 양측 p)
    permutations: int          # 순열검정 반복 수
    p_norm: float = float("nan")  # 정규근사 양측 p

    def is_significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha


def morans_i(
    values: np.ndarray,
    w: W,
    permutations: int = 999,
) -> MoranResult:
    """
    전역 Moran's I.

    I > 0: 양의 공간자기상관 (유사한 값이 공간적으로 인접)
    I < 0: 음의 공간자기상관 (상반된 값이 인접)
    I ≈ 0: 공간 랜덤

    Args:
        values: 관심 변수 array (예: 실거래가 잔차)
        w: 공간가중행렬 (row-standardized 권장)
        permutations: Monte Carlo 순열 수

    Returns:
        MoranResult 데이터클래스
    """
    values = _check_values(values, w)
    m = Moran(values, w, permutations=permutations)
    p = float(m.p_sim) if permutations else float(m.p_norm)
    return MoranResult(statistic=float(m.I), expected=float(m.EI), variance=float(m.VI_norm),
                       z_score=float(m.z_norm), p_value=p, permutations=int(permutations),
                       p_norm=float(m.p_norm))


def _check_values(values, w: W) -> np.ndarray:
    values = np.asarray(values, dtype=float).ravel()
    if len(values) != w.n:
        raise ValueError(f"values 길이({len(values)})와 w 관측 수({w.n})가 다릅니다.")
    if np.isnan(values).any():
        raise ValueError("values 에 결측이 있습니다.")
    return values


def gearys_c(values: np.ndarray, w: W) -> float:
    """Geary's C 계수 (Moran's I 보완 지표). 1 미만이면 양의 자기상관, 1 초과면 음."""
    values = _check_values(values, w)
    return float(Geary(values, w, permutations=0).C)


# ======================================================================
# 국지적 LISA
# ======================================================================
def local_moran(
    values: np.ndarray,
    w: W,
    significance_level: float = 0.05,
    permutations: int = 999,
    seed: int = 12345,
) -> pd.DataFrame:
    """
    Local Indicators of Spatial Association (LISA).

    각 관측치마다 4가지 분류:
        - HH (High-High): 핫스팟
        - LL (Low-Low):   콜드스팟
        - HL (High-Low):  고가 아웃라이어 (주변보다 비쌈)
        - LH (Low-High):  저가 아웃라이어 (주변보다 쌈)
        - NS: 유의하지 않음

    p 는 조건부 순열검정 값이며 다중비교 보정을 하지 않는다. seed 로 재현 가능.

    Returns:
        columns=['Ii', 'z_Ii', 'p_Ii', 'quadrant', 'significant'], quadrant 는
        유의하면 HH/LH/LL/HL, 아니면 NS. 인덱스는 w.id_order.
    """
    values = _check_values(values, w)
    if permutations < 1:
        raise ValueError(
            "LISA 유의성은 조건부 순열검정으로 판정하므로 permutations ≥ 1 이 필요합니다.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lm = Moran_Local(values, w, permutations=permutations, seed=seed)
    significant = lm.p_sim < significance_level
    names = np.array(["", "HH", "LH", "LL", "HL"])
    return pd.DataFrame({
        "Ii": lm.Is,
        "z_Ii": lm.z_sim,
        "p_Ii": lm.p_sim,
        "quadrant": np.where(significant, names[lm.q], "NS"),
        "significant": significant,
    }, index=pd.Index(w.id_order, name="id"))


# ======================================================================
# 모형 선택 검정 (Anselin-Florax-Rey)
# ======================================================================
@dataclass
class LMTestResult:
    """LM 검정 결과. SLM과 SEM 중 어느 모형이 적합한지 결정."""

    lm_lag: float              # LM-Lag statistic
    lm_lag_p: float
    lm_error: float            # LM-Error statistic
    lm_error_p: float
    robust_lm_lag: float       # Robust LM-Lag (Anselin 1996)
    robust_lm_lag_p: float
    robust_lm_error: float     # Robust LM-Error
    robust_lm_error_p: float
    alpha: float = 0.05

    def recommend(self) -> str:
        """
        의사결정 룰 (Anselin & Florax 1995):

        1. LM_lag, LM_error 모두 유의하지 않음 → OLS 사용
        2. 하나만 유의 → 해당 모형 선택
        3. 둘 다 유의 → Robust LM 중 하나만 유의하면 그 모형,
           둘 다 유의하거나 둘 다 아니면 Robust 통계량이 큰 쪽 (Anselin & Rey 2014)
        """
        a = self.alpha
        lag, err = self.lm_lag_p < a, self.lm_error_p < a
        if not lag and not err:
            return "OLS"
        if lag != err:
            return "SLM" if lag else "SEM"
        rlag, rerr = self.robust_lm_lag_p < a, self.robust_lm_error_p < a
        if rlag != rerr:
            return "SLM" if rlag else "SEM"
        return "SLM" if self.robust_lm_lag >= self.robust_lm_error else "SEM"


def lm_diagnostics(ols_result, w: W, alpha: float = 0.05) -> LMTestResult:
    """
    OLS 잔차 기반 LM 진단.

    Args:
        ols_result: spreg.OLS 결과 객체, 또는 method='OLS' 인 HedonicResults
        w: 공간가중행렬

    Returns:
        LMTestResult
    """
    from spreg.diagnostics_sp import LMtests

    raw = getattr(ols_result, "raw_result", ols_result)
    if getattr(ols_result, "method", "OLS") != "OLS" or not hasattr(raw, "u"):
        raise ValueError("lm_diagnostics 에는 OLS 결과가 필요합니다.")
    with contextlib.redirect_stdout(io.StringIO()):
        lm = LMtests(raw, w, tests=["lme", "lml", "rlme", "rlml"])
    (lag, lag_p), (err, err_p) = lm.lml, lm.lme
    (rlag, rlag_p), (rerr, rerr_p) = lm.rlml, lm.rlme
    return LMTestResult(
        lm_lag=float(lag), lm_lag_p=float(lag_p), lm_error=float(err),
        lm_error_p=float(err_p), robust_lm_lag=float(rlag), robust_lm_lag_p=float(rlag_p),
        robust_lm_error=float(rerr), robust_lm_error_p=float(rerr_p), alpha=alpha,
    )
