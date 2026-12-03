"""
Real Estate Hedonic Price Model (Korea)

공간자기상관을 보정한 한국 아파트 헤도닉 가격모형 파이썬 패키지.

주요 모듈:
    molit_api      : 국토교통부 실거래가 OpenAPI 클라이언트
    geocoding      : Kakao Local API 기반 주소→좌표 변환
    preprocessing  : 결측·이상치 처리, 파생변수 생성, 공간조인
    weights        : 공간가중행렬 생성 (Queen/Rook/KNN/Distance)
    models         : OLS/SLM/SEM/SDM 추정 및 비교
    diagnostics    : Moran's I, LM test, AIC/BIC 비교
    visualization  : 가격 히트맵, LISA 클러스터, 잔차 공간패턴

사용 예:
    >>> from hedonic import MolitClient, SpatialHedonicModel
    >>> client = MolitClient()
    >>> df = client.fetch_transactions(region_code="11680", year_month="202601")
    >>> ads = full_pipeline(KakaoGeocoder().geocode_dataframe(df))
    >>> w = build_weights(ads, method="knn", k=8)
    >>> print(SpatialHedonicModel(ads, "log_price", ["log_area", "building_age"], w=w,
    ...                           method="SEM").fit().summary())
"""

__version__ = "0.2.0"
__author__ = "Dongsoo Jung"
__email__ = "jds068888@gmail.com"

# Public API
from hedonic.molit_api import MolitClient  # noqa: E402

__all__ = [
    "MolitClient",
    "SpatialHedonicModel",
    "HedonicResults",
    "compare_models",
    "impacts_decomposition",
    "KakaoGeocoder",
    "build_full_address",
    "full_pipeline",
    "build_weights",
    "morans_i",
    "local_moran",
    "lm_diagnostics",
]

_LAZY = {
    "SpatialHedonicModel": "hedonic.models",
    "HedonicResults": "hedonic.models",
    "compare_models": "hedonic.models",
    "impacts_decomposition": "hedonic.models",
    "KakaoGeocoder": "hedonic.geocoding",
    "build_full_address": "hedonic.geocoding",
    "full_pipeline": "hedonic.preprocessing",
    "build_weights": "hedonic.weights",
    "morans_i": "hedonic.diagnostics",
    "local_moran": "hedonic.diagnostics",
    "lm_diagnostics": "hedonic.diagnostics",
}


def __getattr__(name: str):
    """공간계량 스택(geopandas·PySAL)은 처음 쓸 때 불러온다.

    MolitClient 만 쓰는 수집 스크립트·대시보드가 무거운 의존성 없이 import 되도록 한다.
    """
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'hedonic' has no attribute {name!r}")
