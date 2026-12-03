"""지오코딩·전처리 테스트 (Kakao API 는 가짜 세션으로 대체)."""
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from hedonic.geocoding import KakaoGeocoder, build_full_address
from hedonic.preprocessing import (
    add_building_age,
    add_floor_category,
    add_log_transforms,
    add_price_per_sqm,
    drop_cancelled,
    drop_outliers_iqr,
    full_pipeline,
    project_to_meter_crs,
    spatial_join_dong,
    to_geodataframe,
)


# ----------------------------------------------------------------------
# 가짜 Kakao 응답
# ----------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload or {}

    def json(self):
        return self._payload


class FakeSession:
    """주소 → 응답 목록. 같은 주소를 다시 부르면 다음 응답을 돌려준다."""

    def __init__(self, table):
        self.table = {k: list(v) for k, v in table.items()}
        self.calls = []

    def get(self, url, headers=None, params=None, timeout=None):
        q = params["query"]
        self.calls.append(q)
        seq = self.table.get(q, [FakeResponse(200, {"documents": []})])
        return seq.pop(0) if len(seq) > 1 else seq[0]


def ok(x, y):
    return FakeResponse(200, {"documents": [{"x": str(x), "y": str(y)}]})


@pytest.fixture
def geocoder(monkeypatch):
    monkeypatch.setattr("hedonic.geocoding.time.sleep", lambda s: None)
    session = FakeSession({
        "서울특별시 강남구 대치동 890": [ok(127.0623, 37.4996)],
        "서울특별시 강남구 개포동 12": [FakeResponse(429), FakeResponse(503), ok(127.06, 37.48)],
    })
    return KakaoGeocoder(api_key="test", session=session), session


class TestGeocoder:
    def test_requires_key(self, monkeypatch):
        monkeypatch.delenv("KAKAO_REST_API_KEY", raising=False)
        with pytest.raises(ValueError):
            KakaoGeocoder()

    def test_success_and_cache(self, geocoder):
        geo, session = geocoder
        assert geo.geocode("서울특별시  강남구 대치동 890") == (127.0623, 37.4996)
        assert geo.geocode("서울특별시 강남구 대치동 890") == (127.0623, 37.4996)
        assert session.calls.count("서울특별시 강남구 대치동 890") == 1   # 공백 정규화 + 캐시

    def test_retries_rate_limit_and_server_errors(self, geocoder):
        geo, session = geocoder
        assert geo.geocode("서울특별시 강남구 개포동 12") == (127.06, 37.48)
        assert session.calls.count("서울특별시 강남구 개포동 12") == 3

    def test_failure_logged_once(self, geocoder, tmp_path):
        geo, session = geocoder
        assert geo.geocode("없는 주소 1") is None
        assert geo.geocode("없는 주소 1") is None
        assert geo.failed_addresses == ["없는 주소 1"]
        assert geo.geocode("") is None and geo.geocode(float("nan")) is None
        path = geo.save_failed_log(str(tmp_path / "sub" / "failed.txt"))
        assert path.read_text(encoding="utf-8") == "없는 주소 1\n"

    def test_auth_error_raises(self, monkeypatch):
        monkeypatch.setattr("hedonic.geocoding.time.sleep", lambda s: None)
        geo = KakaoGeocoder(api_key="bad", session=FakeSession({"a": [FakeResponse(401)]}))
        with pytest.raises(PermissionError):
            geo.geocode("a")

    def test_network_error_gives_none(self, monkeypatch):
        import requests

        monkeypatch.setattr("hedonic.geocoding.time.sleep", lambda s: None)

        class Boom:
            def get(self, *a, **k):
                raise requests.ConnectionError("down")

        geo = KakaoGeocoder(api_key="k", session=Boom(), max_retries=1)
        assert geo.geocode("x") is None and geo.n_requests == 2

    def test_dataframe_calls_each_unique_address_once(self, geocoder):
        geo, session = geocoder
        df = pd.DataFrame({
            "region_code": ["11680"] * 3,
            "legal_dong": ["대치동", "대치동", "역삼동"],
            "jibun": ["890", "890", "1"],
        })
        out = geo.geocode_dataframe(df)
        assert "full_address" in out and "full_address" not in df
        assert out.loc[0, "longitude"] == pytest.approx(127.0623)
        assert np.isnan(out.loc[2, "latitude"])
        assert session.calls.count("서울특별시 강남구 대치동 890") == 1


class TestBuildFullAddress:
    def test_seoul_builtin(self):
        row = pd.Series({"region_code": "11680", "legal_dong": " 대치동 ", "jibun": "890"})
        assert build_full_address(row) == "서울특별시 강남구 대치동 890"

    def test_other_region_and_overrides(self):
        row = pd.Series({"region_code": "41135", "legal_dong": "정자동", "jibun": "178-1"})
        assert build_full_address(row) == "경기도 정자동 178-1"
        assert build_full_address(row, {"41135": "성남시 분당구"}) == \
            "경기도 성남시 분당구 정자동 178-1"
        row2 = row.copy()
        row2["sgg_name"] = "성남시분당구"
        assert build_full_address(row2).startswith("경기도 성남시분당구")

    def test_missing_jibun_and_dong(self):
        row = pd.Series({"region_code": "11110", "legal_dong": "청운동", "jibun": np.nan})
        assert build_full_address(row) == "서울특별시 종로구 청운동"
        with pytest.raises(ValueError):
            build_full_address(pd.Series({"region_code": "11110", "jibun": "1"}))


# ----------------------------------------------------------------------
# 전처리
# ----------------------------------------------------------------------
def raw_transactions(n=300, seed=0):
    rng = np.random.default_rng(seed)
    region = rng.choice(["11680", "11350"], n)               # 강남 / 노원
    area = rng.uniform(40, 135, n).round(2)
    unit = np.where(region == "11680", 3000, 900) * rng.lognormal(0, 0.1, n)   # 만원/㎡
    df = pd.DataFrame({
        "region_code": region,
        "deal_amount": pd.array((unit * area).round().astype(int), dtype="Int64"),
        "area": area,
        "deal_year": pd.array(rng.integers(2024, 2027, n), dtype="Int64"),
        "build_year": pd.array(rng.integers(1985, 2024, n), dtype="Int64"),
        "floor": pd.array(rng.integers(1, 30, n), dtype="Int64"),
        "cancel_flag": rng.choice([None, "O"], n, p=[0.95, 0.05]),
        "longitude": np.where(region == "11680", 127.05, 127.07) + rng.normal(0, 0.01, n),
        "latitude": np.where(region == "11680", 37.50, 37.65) + rng.normal(0, 0.01, n),
    })
    return df


class TestPreprocessing:
    def test_drop_cancelled(self):
        df = pd.DataFrame({"cancel_flag": ["O", " o", None, "", np.nan], "v": range(5)})
        assert list(drop_cancelled(df)["v"]) == [2, 3, 4]
        assert len(drop_cancelled(df.drop(columns="cancel_flag"))) == 5

    def test_iqr_global_vs_grouped(self):
        df = raw_transactions()
        df = add_price_per_sqm(df)
        # 강남·노원 단가가 3배 차이 → 전체 기준으로 자르면 한 지역이 통째로 잘리지 않도록 그룹별
        grouped = drop_outliers_iqr(df, "price_per_sqm", group_col="region_code")
        assert set(grouped["region_code"]) == {"11680", "11350"}
        assert len(grouped) > 0.9 * len(df)
        spiked = df.copy()
        spiked.loc[0, "price_per_sqm"] = 1e12
        assert 0 not in drop_outliers_iqr(spiked, "price_per_sqm").index
        with pytest.raises(ValueError):
            drop_outliers_iqr(df, "nope")
        with pytest.raises(ValueError):
            drop_outliers_iqr(df, "area", multiplier=-1)

    def test_iqr_textbook(self):
        df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 100]})
        assert drop_outliers_iqr(df, "x")["x"].max() == 8

    def test_derived_variables(self):
        df = pd.DataFrame({
            "deal_amount": pd.array([100_000, 50_000, None], dtype="Int64"),
            "area": [84.0, 0.0, 59.0],
            "deal_year": pd.array([2026, 2026, 2026], dtype="Int64"),
            "build_year": pd.array([2006, 2030, None], dtype="Int64"),
            "floor": pd.array([5, 6, -1], dtype="Int64"),
        })
        out = add_log_transforms(add_floor_category(add_building_age(add_price_per_sqm(df))))
        assert out.loc[0, "price_per_sqm"] == pytest.approx(100_000 * 10_000 / 84)
        assert np.isnan(out.loc[1, "price_per_sqm"])              # 면적 0
        assert out.loc[0, "building_age"] == 20
        assert np.isnan(out.loc[1, "building_age"])               # 미래 준공
        cat = out["floor_category"]
        assert list(cat.iloc[:2]) == ["low", "mid"] and pd.isna(cat.iloc[2])
        assert out.loc[0, "log_price"] == pytest.approx(np.log(100_000))
        assert np.isnan(out.loc[2, "log_price"])
        assert "log_price_per_sqm" in out

    def test_geodataframe_and_projection(self):
        df = pd.DataFrame({"longitude": [127.05, np.nan], "latitude": [37.5, 37.5]})
        gdf = to_geodataframe(df)
        assert len(gdf) == 1 and gdf.crs.to_epsg() == 4326
        projected = project_to_meter_crs(gdf)
        assert projected.crs.to_epsg() == 5186
        assert 150_000 < projected.geometry.x.iloc[0] < 250_000      # 중부원점 TM 범위
        with pytest.raises(ValueError):
            to_geodataframe(df.drop(columns="latitude"))
        with pytest.raises(ValueError):
            project_to_meter_crs(gpd.GeoDataFrame(geometry=gpd.points_from_xy([1.0], [2.0])))

    def test_spatial_join(self):
        pts = to_geodataframe(pd.DataFrame({"longitude": [0.5, 1.5, 5.0],
                                            "latitude": [0.5, 0.5, 5.0]}))
        dongs = gpd.GeoDataFrame({"dong_code": ["A", "B"], "dong_name": ["가동", "나동"]},
                                 geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:4326")
        out = spatial_join_dong(pts, dongs)
        assert list(out["dong_code"].fillna("-")) == ["A", "B", "-"]
        assert len(out) == 3 and "index_right" not in out
        overlapping = pd.concat([dongs, dongs.assign(dong_code="C")], ignore_index=True)
        assert len(spatial_join_dong(pts, overlapping)) == 3       # 겹쳐도 행 수 보존
        with pytest.raises(ValueError):
            spatial_join_dong(pts, dongs.drop(columns=["dong_code", "dong_name"]))

    def test_full_pipeline(self):
        raw = raw_transactions()
        dongs = gpd.GeoDataFrame({"dong_code": ["GN", "NW"]},
                                 geometry=[box(126.9, 37.4, 127.2, 37.58),
                                           box(126.9, 37.58, 127.2, 37.8)], crs="EPSG:4326")
        ads = full_pipeline(raw, dong_boundary=dongs)
        assert ads.crs.to_epsg() == 5186
        assert list(ads.index) == list(range(len(ads)))
        assert not (ads["cancel_flag"] == "O").any()
        assert {"price_per_sqm", "building_age", "floor_category", "log_price", "log_area",
                "dong_code"} <= set(ads.columns)
        assert (ads.loc[ads.region_code == "11680", "dong_code"] == "GN").mean() > 0.95
        assert 0.8 * len(raw) < len(ads) < len(raw)
