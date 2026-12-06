"""
실거래 데이터 전처리 파이프라인

MOLIT raw 데이터 → 헤도닉 모형 입력용 분석 데이터셋(ADS) 변환.

주요 단계:
    1. 거래 취소/해제 행 제거
    2. 결측·이상치 처리 (IQR 기반 outlier)
    3. 파생변수 생성 (㎡당 가격, 아파트 연령, 층수 범주)
    4. 공간조인 (GeoDataFrame → 행정동 경계)
    5. 로그변환 (가격·면적)
"""
from __future__ import annotations

import logging
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ======================================================================
# 1. 클리닝
# ======================================================================
def drop_cancelled(df: pd.DataFrame) -> pd.DataFrame:
    """해제(취소)된 거래 제거. cancel_flag == 'O'인 행 drop (열이 없으면 그대로)."""
    if "cancel_flag" not in df.columns:
        return df.copy()
    flag = df["cancel_flag"].astype("string").str.strip().str.upper()
    keep = flag.ne("O").fillna(True)
    n_drop = int((~keep).sum())
    if n_drop:
        logger.info("해제 거래 %d건 제거", n_drop)
    return df.loc[keep].copy()


def drop_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    multiplier: float = 1.5,
    group_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    IQR 기반 이상치 제거 (Tukey fence). 결측 행도 함께 제거한다.

    Args:
        df: 입력 DataFrame
        column: 이상치 검사 대상 컬럼명 (예: 'price_per_sqm')
        multiplier: IQR 배수 (기본 1.5 → 표준 Tukey fence)
        group_col: 지정하면 그룹(예: 'region_code')별로 경계를 따로 계산한다.
            강남·노원처럼 가격 수준이 다른 지역을 한 번에 자르면 고가 지역이 통째로 잘린다.

    Returns:
        이상치가 제거된 DataFrame
    """
    if column not in df.columns:
        raise ValueError(f"컬럼 없음: {column}")
    if multiplier < 0:
        raise ValueError("multiplier 는 0 이상이어야 합니다.")
    values = pd.to_numeric(df[column], errors="coerce").astype(float)

    def fence(v: pd.Series) -> pd.Series:
        q1, q3 = v.quantile([0.25, 0.75])
        iqr = q3 - q1
        return v.between(q1 - multiplier * iqr, q3 + multiplier * iqr)

    if group_col is None:
        keep = fence(values)
    else:
        keep = values.groupby(df[group_col], group_keys=False).apply(fence)
        keep = keep.reindex(df.index).fillna(False).astype(bool)
    logger.info("IQR 이상치 %d건 제거 (%s)", int((~keep).sum()), column)
    return df.loc[keep].copy()


# ======================================================================
# 2. 파생변수
# ======================================================================
def add_price_per_sqm(df: pd.DataFrame) -> pd.DataFrame:
    """
    ㎡당 가격(원) 컬럼 추가.

    price_per_sqm = deal_amount(만원) * 10000 / area(㎡). 면적이 0 이하이면 NaN.
    """
    out = df.copy()
    amount = pd.to_numeric(out["deal_amount"], errors="coerce").astype(float)
    area = pd.to_numeric(out["area"], errors="coerce").astype(float)
    out["price_per_sqm"] = (amount * 10_000 / area.where(area > 0)).astype(float)
    return out


def add_building_age(
    df: pd.DataFrame,
    reference_year_col: str = "deal_year",
) -> pd.DataFrame:
    """건물 연령 = 거래년도 - 건축년도 (음수는 분양권·입력오류로 보고 NaN)."""
    out = df.copy()
    ref = pd.to_numeric(out[reference_year_col], errors="coerce").astype(float)
    built = pd.to_numeric(out["build_year"], errors="coerce").astype(float)
    age = ref - built
    out["building_age"] = age.where(age >= 0)
    return out


def add_floor_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    층수 범주화.

    - 'low': 1-5층
    - 'mid': 6-15층
    - 'high': 16층 이상
    지하층(0 이하)·결측은 NaN.
    """
    out = df.copy()
    floor = pd.to_numeric(out["floor"], errors="coerce").astype(float)
    out["floor_category"] = pd.cut(floor, bins=[0, 5, 15, np.inf],
                                   labels=["low", "mid", "high"], right=True)
    return out


def add_log_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """로그 변환 컬럼 추가: log_price(만원), log_area, (있으면) log_price_per_sqm."""
    out = df.copy()

    def safe_log(col: str) -> pd.Series:
        v = pd.to_numeric(out[col], errors="coerce").astype(float)
        return np.log(v.where(v > 0))

    out["log_price"] = safe_log("deal_amount")
    out["log_area"] = safe_log("area")
    if "price_per_sqm" in out.columns:
        out["log_price_per_sqm"] = safe_log("price_per_sqm")
    return out


# ======================================================================
# 3. 공간 변환
# ======================================================================
def to_geodataframe(
    df: pd.DataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
    crs: str = "EPSG:4326",
    drop_missing: bool = True,
) -> gpd.GeoDataFrame:
    """DataFrame → GeoDataFrame (Point geometry). 좌표 결측 행은 기본적으로 제외."""
    for col in (lon_col, lat_col):
        if col not in df.columns:
            raise ValueError(f"좌표 컬럼 없음: {col}")
    data = df.dropna(subset=[lon_col, lat_col]) if drop_missing else df
    if drop_missing and len(data) < len(df):
        logger.info("좌표 결측 %d건 제외", len(df) - len(data))
    return gpd.GeoDataFrame(
        data.copy(),
        geometry=gpd.points_from_xy(data[lon_col].astype(float), data[lat_col].astype(float)),
        crs=crs,
    )


def spatial_join_dong(
    gdf: gpd.GeoDataFrame,
    dong_boundary: gpd.GeoDataFrame,
    how: str = "left",
    keep_cols: Optional[list[str]] = None,
) -> gpd.GeoDataFrame:
    """
    행정동 경계 polygon과 spatial join (점이 폴리곤 안에 있는지).

    좌표계가 다르면 경계를 실거래 좌표계로 맞춘다. 경계가 겹쳐 한 점이
    여러 폴리곤에 걸리면 첫 번째만 남겨 행 수를 보존한다.

    Args:
        gdf: 실거래 Point GeoDataFrame
        dong_boundary: 행정동 polygon GeoDataFrame (V-World 또는 NSDI)
        keep_cols: 붙일 경계 속성 (기본: dong_code, dong_name 중 있는 것)

    Returns:
        dong_code, dong_name이 조인된 GeoDataFrame
    """
    if keep_cols is None:
        keep_cols = [c for c in ("dong_code", "dong_name") if c in dong_boundary.columns]
        if not keep_cols:
            raise ValueError(
                "dong_boundary 에 dong_code/dong_name 열이 없습니다. keep_cols 를 지정하세요.")
    boundary = dong_boundary[[*keep_cols, "geometry"]]
    if gdf.crs is not None and boundary.crs is not None and boundary.crs != gdf.crs:
        boundary = boundary.to_crs(gdf.crs)
    clash = [c for c in keep_cols if c in gdf.columns]
    left = gdf.drop(columns=clash)
    joined = gpd.sjoin(left, boundary, how=how, predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")].drop(columns="index_right")
    return joined


def project_to_meter_crs(
    gdf: gpd.GeoDataFrame,
    target_crs: str = "EPSG:5186",
) -> gpd.GeoDataFrame:
    """
    거리 계산용 미터 좌표계 투영 (기본: 중부원점 TM - 한국 표준).

    EPSG:5186 = Korea 2000 / Central Belt 2010
    """
    if gdf.crs is None:
        raise ValueError("좌표계(crs)가 없는 GeoDataFrame 은 투영할 수 없습니다.")
    return gdf.to_crs(target_crs)


# ======================================================================
# 4. 통합 파이프라인
# ======================================================================
def full_pipeline(
    raw_df: pd.DataFrame,
    dong_boundary: Optional[gpd.GeoDataFrame] = None,
    outlier_col: str = "price_per_sqm",
    outlier_group_col: Optional[str] = "region_code",
    target_crs: str = "EPSG:5186",
) -> gpd.GeoDataFrame:
    """
    전체 전처리 파이프라인을 한 번에 실행.

    Steps:
        1. drop_cancelled
        2. add_price_per_sqm
        3. add_building_age, add_floor_category
        4. drop_outliers_iqr (region_code 별)
        5. add_log_transforms
        6. to_geodataframe
        7. spatial_join_dong (dong_boundary 제공 시)
        8. project_to_meter_crs

    Returns:
        분석 데이터셋(ADS) GeoDataFrame. 인덱스는 0부터 다시 매긴다
        (공간가중행렬 id 와 행 순서를 맞추기 위함).
    """
    df = drop_cancelled(raw_df)
    df = add_price_per_sqm(df)
    df = add_building_age(df)
    df = add_floor_category(df)
    group = outlier_group_col if outlier_group_col in df.columns else None
    df = drop_outliers_iqr(df, outlier_col, group_col=group)
    df = add_log_transforms(df)
    gdf = to_geodataframe(df)
    if dong_boundary is not None:
        gdf = spatial_join_dong(gdf, dong_boundary)
    gdf = project_to_meter_crs(gdf, target_crs)
    logger.info("ADS: %d건 (원본 %d건)", len(gdf), len(raw_df))
    return gdf.reset_index(drop=True)
