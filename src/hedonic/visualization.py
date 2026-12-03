"""
시각화 모듈

부동산 공간분석을 위한 시각화 패턴:
    1. 가격 히트맵 (choropleth)
    2. LISA 클러스터 맵
    3. 잔차 공간 패턴
    4. 계수 비교 차트 (4모형)
"""
from __future__ import annotations

import logging
from typing import Optional

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# 브랜드 컬러 (Stargate Navy/Gold)
COLORS = {
    "navy": "#1B3A5C",
    "gold": "#D4AF37",
    "mint": "#4ecca3",
    "red": "#e74c3c",
    "gray": "#7f8c8d",
}


LISA_COLORS = {"HH": "#d7191c", "LL": "#2c7bb6", "HL": "#fdae61", "LH": "#abd9e9",
               "NS": "#cccccc"}


def _axes(ax, figsize=(9, 8)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def plot_price_choropleth(
    gdf: gpd.GeoDataFrame,
    value_col: str = "price_per_sqm",
    cmap: str = "YlOrRd",
    title: str = "㎡당 거래가격",
    ax=None,
    boundary: Optional[gpd.GeoDataFrame] = None,
    group_col: str = "dong_code",
) -> plt.Axes:
    """행정동별 평균가격 choropleth.

    거래는 점이므로 행정동 경계(boundary)에 그룹 평균을 붙여 칠한다. boundary 가 없으면
    거래 점 자체를 값으로 색칠한다.
    """
    if value_col not in gdf.columns:
        raise ValueError(f"컬럼 없음: {value_col}")
    ax = _axes(ax)
    if boundary is not None:
        if group_col not in gdf.columns or group_col not in boundary.columns:
            raise ValueError(f"gdf·boundary 모두에 '{group_col}' 열이 필요합니다.")
        stats = gdf.groupby(group_col)[value_col].agg(["mean", "size"])
        area = boundary.merge(stats, left_on=group_col, right_index=True, how="left")
        if gdf.crs is not None and area.crs is not None and area.crs != gdf.crs:
            area = area.to_crs(gdf.crs)
        area.plot(column="mean", cmap=cmap, legend=True, ax=ax, edgecolor="white",
                  linewidth=0.4, missing_kwds={"color": "#eeeeee", "label": "거래 없음"})
    else:
        gdf.plot(column=value_col, cmap=cmap, legend=True, ax=ax, markersize=10)
    ax.set_title(title)
    ax.set_axis_off()
    return ax


def plot_lisa_cluster(
    gdf: gpd.GeoDataFrame,
    lisa_df: pd.DataFrame,
    ax=None,
) -> plt.Axes:
    """
    LISA 클러스터 맵 (diagnostics.local_moran 결과).

    색상:
        HH → 빨간색 (핫스팟)
        LL → 파란색 (콜드스팟)
        HL → 주황색
        LH → 하늘색
        NS → 회색 (비유의)
    """
    if len(lisa_df) != len(gdf) or "quadrant" not in lisa_df.columns:
        raise ValueError("gdf 와 같은 길이의 local_moran() 결과가 필요합니다.")
    from matplotlib.patches import Patch

    labels = lisa_df["quadrant"].to_numpy()
    ax = _axes(ax)
    colors = [LISA_COLORS[q] for q in labels]
    if set(gdf.geometry.geom_type.unique()) <= {"Point"}:
        gdf.plot(color=colors, ax=ax, markersize=14)
    else:
        gdf.plot(color=colors, ax=ax, edgecolor="white", linewidth=0.4)
    counts = pd.Series(labels).value_counts()
    ax.legend(handles=[Patch(color=LISA_COLORS[q], label=f"{q} ({counts[q]})")
                       for q in ["HH", "LL", "HL", "LH", "NS"] if q in counts.index],
              loc="upper right", fontsize=8)
    ax.set_title("LISA 클러스터")
    ax.set_axis_off()
    return ax


def plot_residual_map(
    gdf: gpd.GeoDataFrame,
    residuals: np.ndarray,
    title: str = "모형 잔차 공간 분포",
    ax=None,
) -> plt.Axes:
    """OLS 잔차의 공간 패턴 시각화 (0 중심 대칭 색). 뭉쳐 보이면 공간모형이 필요하다는 신호."""
    residuals = np.asarray(residuals, dtype=float).ravel()
    if len(residuals) != len(gdf):
        raise ValueError("residuals 길이와 gdf 행 수가 다릅니다.")
    lim = float(np.nanmax(np.abs(residuals))) or 1.0
    ax = _axes(ax)
    kw = {"markersize": 12} if set(gdf.geometry.geom_type.unique()) <= {"Point"} else \
        {"edgecolor": "white", "linewidth": 0.4}
    gdf.assign(_resid=residuals).plot(column="_resid", cmap="RdBu_r", vmin=-lim, vmax=lim,
                                      legend=True, ax=ax, **kw)
    ax.set_title(title)
    ax.set_axis_off()
    return ax


def plot_coefficient_comparison(
    results_list: list,
    coef_name: str,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    여러 모형(OLS/SLM/SEM/SDM)의 동일 계수 비교 forest plot (점추정 ± 1.96·SE).

    Args:
        results_list: HedonicResults 리스트
        coef_name: 비교할 계수명 (예: 'log_area')
    """
    rows = [(r.method, float(r.coefficients[coef_name]), float(r.std_errors[coef_name]))
            for r in results_list if coef_name in r.coefficients.index]
    if not rows:
        raise ValueError(f"어느 결과에도 '{coef_name}' 계수가 없습니다.")
    fig, ax = plt.subplots(figsize=(7, 0.7 * len(rows) + 1.5))
    ys = np.arange(len(rows))[::-1]
    palette = [COLORS["navy"], COLORS["gold"], COLORS["mint"], COLORS["red"], COLORS["gray"]]
    for y, (_, coef, se), color in zip(ys, rows, palette * 3):
        ax.errorbar(coef, y, xerr=1.96 * se, fmt="o", color=color, capsize=4, ms=7)
        ax.text(coef, y + 0.18, f"{coef:.4f}", ha="center", fontsize=8)
    ax.axvline(0, color=COLORS["gray"], ls=":", lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel(f"{coef_name} 계수 (95% CI)")
    ax.set_title(title or f"모형별 {coef_name} 계수 비교")
    fig.tight_layout()
    return fig


def plot_model_fit_comparison(comparison_df: pd.DataFrame) -> plt.Figure:
    """여러 모형의 R²/AIC/BIC 비교 막대그래프 3-panel (가장 좋은 모형을 빨간 테두리로)."""
    needed = {"method", "r2", "aic", "bic"}
    if not needed <= set(comparison_df.columns):
        raise ValueError(f"comparison_df 에 {sorted(needed)} 열이 필요합니다.")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    palette = [COLORS["navy"], COLORS["gold"], COLORS["mint"], COLORS["gray"]]
    for ax, metric, higher_better in zip(axes, ["r2", "aic", "bic"], [True, False, False]):
        vals = comparison_df[metric].astype(float).to_numpy()
        bars = ax.bar(comparison_df["method"], vals,
                      color=[palette[i % len(palette)] for i in range(len(vals))])
        if np.isfinite(vals).any():
            best = int(np.nanargmax(vals) if higher_better else np.nanargmin(vals))
            bars[best].set_edgecolor(COLORS["red"])
            bars[best].set_linewidth(2.5)
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            pad = (hi - lo) * 0.3 or abs(hi) * 0.05 or 1.0
            ax.set_ylim(0 if metric == "r2" else lo - pad, hi + pad * 0.5)
        ax.set_title({"r2": "R² (높을수록 좋음)", "aic": "AIC (낮을수록 좋음)",
                      "bic": "BIC (낮을수록 좋음)"}[metric])
    fig.tight_layout()
    return fig
