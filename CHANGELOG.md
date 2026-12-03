# Changelog

[Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식과 [유의적 버전](https://semver.org/lang/ko/)을 따릅니다.

## [0.2.0] - 2026-12-04

### Added
- `KakaoGeocoder`: 인스턴스 캐시(실패 포함), 호출 간격 제한, 429·5xx 지수 백오프 재시도,
  인증 오류는 즉시 예외, 고유 주소만 호출하는 `geocode_dataframe`, `save_failed_log`.
- `build_full_address`: 시도(코드 앞 2자리)·서울 25개 구 내장표·사용자 매핑으로 주소 조립.
- 전처리 10개 함수와 `full_pipeline` (해제 제거, ㎡당 가격, 연식, 층 범주, 구별 IQR 이상치,
  로그 변환, GeoDataFrame, 행정동 공간조인, EPSG:5186 투영).
- `SpatialHedonicModel`: OLS(공간 진단)·SLM·SEM·SDM(spreg ML, 대표본은 희소 LU), `summary()`,
  `to_dataframe()`, `compare_models`, `impacts_decomposition`(대표본은 멱급수·확률 대각합,
  수렴은 |ρ|·‖W‖∞ 로 판정).
- 진단: `morans_i`, `gearys_c`, `local_moran`(seed 고정), `lm_diagnostics` + `recommend()`.
- 시각화 5종과 `plot_connectivity`.
- 오프라인 시연 노트북 `02_offline_simulation_demo.ipynb` (실행 결과 포함).
- `pyproject.toml` 의존성 정리(코어/`[spatial]`/`[dashboard]`/`[dev]`), ruff, 커버리지 90% 게이트,
  wheel 빌드·`twine check`·스모크 테스트 CI.
- `publish.yml`: GitHub 릴리스 발행 시 테스트 → 태그·버전 일치 검사 → PyPI Trusted Publishing 배포.

### Changed
- `hedonic` 패키지는 공간계량 모듈을 처음 쓸 때 불러온다 (수집 스크립트·대시보드가 PySAL 없이 동작).
- 공간가중행렬과 데이터 행 순서가 다르면 모형 추정을 거부 (정렬 후 이웃 관계가 어긋나는 오류 방지).
- SEM 결과의 `residuals` 는 공간필터를 거친 혁신항 ε (진단용).

## [0.1.0] - 2026-11-25

- 최초 공개: MOLIT 실거래가 클라이언트, CSV 분할 내보내기, 대시보드, 공간가중행렬.
