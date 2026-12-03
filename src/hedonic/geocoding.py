"""
주소 → 위경도 지오코딩

Kakao Local API를 사용하여 MOLIT 실거래 주소(법정동 + 지번)를
WGS84 좌표(EPSG:4326)로 변환한다.

Kakao API: https://developers.kakao.com/docs/latest/ko/local/dev-guide
Rate limit: 300,000 requests/day (개인 무료 계정 기준)
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)


class KakaoGeocoder:
    """
    Kakao Local API 지오코딩 래퍼.

    Features:
        - 인스턴스 캐시 (동일 주소 중복 호출 방지, 실패도 캐시)
        - 호출 간격 제한 (기본 10 req/sec)
        - 429·5xx 응답 재시도 (지수 백오프)
        - 실패 주소 별도 기록

    Example:
        >>> geo = KakaoGeocoder()
        >>> lon, lat = geo.geocode("서울특별시 강남구 대치동 890")
    """

    ENDPOINT = "https://dapi.kakao.com/v2/local/search/address.json"
    RATE_LIMIT_SLEEP = 0.1  # 10 req/sec

    def __init__(
        self,
        api_key: Optional[str] = None,
        session: Optional[requests.Session] = None,
        max_retries: int = 3,
        timeout: float = 10.0,
    ):
        self.api_key = api_key or os.getenv("KAKAO_REST_API_KEY")
        if not self.api_key:
            raise ValueError("KAKAO_REST_API_KEY가 설정되지 않았습니다.")
        self.headers = {"Authorization": f"KakaoAK {self.api_key}"}
        self.session = session or requests.Session()
        self.max_retries = max_retries
        self.timeout = timeout
        self.failed_addresses: list[str] = []
        self._cache: dict[str, Optional[tuple[float, float]]] = {}
        self._last_call = 0.0
        self.n_requests = 0

    # ------------------------------------------------------------------
    def _throttle(self) -> None:
        wait = self.RATE_LIMIT_SLEEP - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _request(self, address: str) -> Optional[dict]:
        for attempt in range(self.max_retries + 1):
            self._throttle()
            self.n_requests += 1
            try:
                resp = self.session.get(self.ENDPOINT, headers=self.headers,
                                        params={"query": address}, timeout=self.timeout)
            except requests.RequestException as err:
                logger.warning("지오코딩 요청 실패 (%s): %s", address, err)
                resp = None
            if resp is not None and resp.status_code == 200:
                return resp.json()
            if resp is not None and resp.status_code in (401, 403):
                raise PermissionError(f"Kakao API 인증 실패 (HTTP {resp.status_code})")
            retryable = resp is None or resp.status_code == 429 or resp.status_code >= 500
            if not retryable or attempt == self.max_retries:
                return None
            time.sleep(self.RATE_LIMIT_SLEEP * 2 ** attempt)
        return None

    def geocode(self, address: str) -> Optional[tuple[float, float]]:
        """
        단일 주소 → (경도, 위도) 변환.

        Returns:
            (longitude, latitude) or None (실패 시)

        Note:
            - 실패한 주소는 self.failed_addresses에 한 번 기록
            - 같은 주소 재호출 시 캐시에서 즉시 반환 (실패 결과 포함)
        """
        key = " ".join(str(address).split())
        if not key or key.lower() == "nan":
            return None
        if key in self._cache:
            return self._cache[key]
        payload = self._request(key)
        docs = (payload or {}).get("documents") or []
        result: Optional[tuple[float, float]] = None
        if docs:
            try:
                result = (float(docs[0]["x"]), float(docs[0]["y"]))
            except (KeyError, TypeError, ValueError):
                result = None
        if result is None:
            self.failed_addresses.append(key)
        self._cache[key] = result
        return result

    def geocode_dataframe(
        self,
        df: pd.DataFrame,
        address_col: str = "full_address",
        lon_col: str = "longitude",
        lat_col: str = "latitude",
        progress: bool = False,
    ) -> pd.DataFrame:
        """
        DataFrame의 주소 컬럼을 일괄 지오코딩.

        고유 주소만 호출하므로 같은 단지 거래가 많아도 요청 수가 늘지 않는다.
        address_col 이 없으면 :func:`build_full_address` 로 만든다.

        Returns:
            lon_col, lat_col이 추가된 DataFrame (원본 복사). 실패 행은 NaN.
        """
        out = df.copy()
        if address_col not in out.columns:
            out[address_col] = out.apply(build_full_address, axis=1)
        unique = pd.unique(out[address_col].astype(str))
        iterator = unique
        if progress:
            from tqdm import tqdm
            iterator = tqdm(unique, desc="geocode")
        coords = {a: self.geocode(a) for a in iterator}
        out[lon_col] = out[address_col].astype(str).map(
            lambda a: coords[a][0] if coords[a] else float("nan"))
        out[lat_col] = out[address_col].astype(str).map(
            lambda a: coords[a][1] if coords[a] else float("nan"))
        logger.info("지오코딩: 고유 주소 %d개 중 실패 %d개", len(unique),
                    sum(v is None for v in coords.values()))
        return out

    # ------------------------------------------------------------------
    def save_failed_log(self, path: str = "data/interim/geocode_failed.txt") -> Path:
        """지오코딩 실패한 주소 목록을 파일로 저장 (UTF-8, 한 줄에 하나)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(self.failed_addresses) + ("\n" if self.failed_addresses
                                                               else ""), encoding="utf-8")
        return target


# ----------------------------------------------------------------------
# 주소 정규화 헬퍼
# ----------------------------------------------------------------------
SIDO_BY_PREFIX = {
    "11": "서울특별시", "26": "부산광역시", "27": "대구광역시", "28": "인천광역시",
    "29": "광주광역시", "30": "대전광역시", "31": "울산광역시", "36": "세종특별자치시",
    "41": "경기도", "43": "충청북도", "44": "충청남도", "46": "전라남도",
    "47": "경상북도", "48": "경상남도", "50": "제주특별자치도",
    "42": "강원특별자치도", "51": "강원특별자치도", "45": "전북특별자치도", "52": "전북특별자치도",
}

SEOUL_SGG = {
    "11110": "종로구", "11140": "중구", "11170": "용산구", "11200": "성동구",
    "11215": "광진구", "11230": "동대문구", "11260": "중랑구", "11290": "성북구",
    "11305": "강북구", "11320": "도봉구", "11350": "노원구", "11380": "은평구",
    "11410": "서대문구", "11440": "마포구", "11470": "양천구", "11500": "강서구",
    "11530": "구로구", "11545": "금천구", "11560": "영등포구", "11590": "동작구",
    "11620": "관악구", "11650": "서초구", "11680": "강남구", "11710": "송파구",
    "11740": "강동구",
}


def build_full_address(row: pd.Series, sgg_names: Optional[dict] = None) -> str:
    """
    MOLIT 실거래 행에서 지오코딩용 전체 주소 생성.

    Format: '{시도} {시군구} {legal_dong} {jibun}'

    시도는 region_code 앞 2자리로, 시군구는 'sgg_name' 열 → sgg_names 인자 →
    서울 25개 구 내장표 순서로 찾는다. 모르면 시군구를 생략한다
    (Kakao 는 시도+법정동+지번만으로도 대부분 찾는다).

    Args:
        row: {'region_code', 'legal_dong', 'jibun'} 등을 포함한 Series
        sgg_names: {시군구코드: 시군구명} 추가 매핑

    Returns:
        정규화된 전체 주소 문자열 (공백 하나로 연결)
    """
    def clean(v) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NA:
            return ""
        return " ".join(str(v).split())

    code = clean(row.get("region_code")).zfill(5) if clean(row.get("region_code")) else ""
    sido = SIDO_BY_PREFIX.get(code[:2], "") if code else ""
    sgg = clean(row.get("sgg_name")) or (sgg_names or {}).get(code, "") or SEOUL_SGG.get(code, "")
    parts = [sido, sgg, clean(row.get("legal_dong")), clean(row.get("jibun"))]
    address = " ".join(p for p in parts if p)
    if not clean(row.get("legal_dong")):
        raise ValueError(f"legal_dong 이 없어 주소를 만들 수 없습니다: {dict(row)}")
    return address
