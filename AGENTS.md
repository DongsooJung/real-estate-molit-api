# AGENTS.md — real-estate-molit-api

이 저장소에서 작업하는 모든 AI 에이전트(Claude Code, Codex, Gemini CLI, Cursor, OpenCode 등)와 외부 위임(Manus)은 이 파일의 규칙을 따른다.
상위 공용 원칙(역할 분담·안전 규칙)은 공용 멀티 에이전트 규칙서(Orca + Manus v2)를 압축해 아래 "멀티 에이전트 작업 규칙"에 실었고, **저장소 고유 규칙이 우선한다.**

## 저장소 한 줄 요약
- MOLIT 아파트 실거래가 수집 → 정제·지오코딩(Kakao) → 공간가중행렬 → 헤도닉 모형(OLS·SLM·SEM·SDM) → 잠재가격·직접/간접/총효과 분해.
- Python 3.11+ · 패키지 `hedonic` (`src/hedonic/` 레이아웃, pyproject `real-estate-hedonic`) · 공개 저장소 · 기본 브랜치 `main`.

## 디렉터리 지도
| 경로 | 역할 | 수정 |
|---|---|---|
| `src/hedonic/` | 핵심 패키지 — `molit_api`, `geocoding`, `preprocessing`, `weights`, `models`, `diagnostics`, `visualization` | 허용 |
| `tests/` | pytest 단위·모의자료 테스트 (HTTP는 모킹) | 허용 (동작 변경 시 필수) |
| `scripts/` | CLI — `fetch_molit.py`, `fetch_bulk.py`, `build_seoul_geo.py`, `make_sample.py` | 허용 |
| `dashboard/` | Streamlit 대시보드 (`app.py`, `loader.py`, 정적 `assets/seoul_sig.geojson`) | 허용 |
| `docs/ARCHITECTURE.md`, `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `CITATION.cff` | 설계·사용 문서, 인용 메타데이터 | 허용 (동작 변경 시 함께 갱신) |
| `notebooks/01_end_to_end_pipeline.ipynb` | 실데이터 파이프라인 (API 키 필요) | 수정·재실행 결과 커밋 금지 |
| `notebooks/02_offline_simulation_demo.ipynb` | 오프라인 시연 (실행 결과 포함) | 재실행 시 출력 보존 |
| `data/raw`, `data/interim`, `data/processed`, `data/sample`, `results/`, `dist/` | gitignored — 원자료·산출물 | 생성만, 커밋 금지 |
| `.env` / `.env.example` | 비밀값 / 템플릿 | `.env` 커밋 금지, `.env.example`만 갱신 |

## 실행 · 검증 명령
```bash
pip install -e ".[dev]"                       # dev = [spatial] + pytest, pytest-cov, ruff, build, twine
ruff check src tests                          # CI 1단계 — 반드시 통과
MPLBACKEND=Agg pytest --cov --cov-report=term-missing --cov-fail-under=90
python -m build && twine check --strict dist/*   # 패키징·의존성 변경 시
```
- CI(`.github/workflows/ci.yml`): Python 3.11·3.12 매트릭스에서 ruff → pytest **커버리지 ≥90% 게이트** → sdist/wheel 빌드·`twine check --strict` → wheel 스모크 테스트.
- 발행(`publish.yml`): GitHub Release 발행 시 `src/hedonic/__init__.py`의 `__version__`과 태그(`v` 제거)가 **일치해야** PyPI에 올라간다(Trusted Publishing). **버전 올리기·릴리스·배포는 사용자 승인 후에만.**
- 테스트는 네트워크를 타지 않는다. HTTP는 가짜 세션으로 모킹하고, API 키 없이 전체 테스트가 통과해야 한다.
- 실행하지 않은 검증은 "미실행"으로 표기한다.

## 코드 규칙
- Python ≥ 3.11. `ruff` 설정은 `pyproject.toml` 기준: line-length 100, target py311, select `E,F,I,W,UP,B` (ignore `UP007,UP045,B905`). `black`도 100자.
- 계층 분리는 `docs/ARCHITECTURE.md`를 따른다: Collection(`molit_api`, `geocoding`) → Transformation(`preprocessing`) → Modeling(`models`) → Diagnostics(`diagnostics`) → Presentation(`visualization`). 상위 계층이 하위를 교차 참조하지 않는다.
- 좌표계: 지오코딩·저장 EPSG:4326(WGS84), 거리 계산·공간가중행렬 EPSG:5186(Korea 2000 Central TM). 새 코드는 CRS를 명시하고 추론하지 않는다.
- 의존성: 코어(`pandas, numpy, requests, python-dotenv, tqdm`)는 가볍게 유지. 무거운 라이브러리는 extras(`spatial`, `dashboard`)로만 추가한다. 의존성 추가·버전 변경은 사용자 확인.
- 공개 API(`src/hedonic/__init__.py` export)의 시그니처·반환형 변경은 제안하고 사용자 확인을 받는다.

## 데이터 · 시크릿
- `.env`는 gitignored다. 커밋 가능한 것은 플레이스홀더만 든 `.env.example`뿐.
- 환경변수 이름: `MOLIT_API_KEY`(data.go.kr 15057511, **디코딩(Decoding)** serviceKey), `KAKAO_REST_API_KEY`, `VWORLD_API_KEY`. 레거시 `openapi.molit.go.kr`는 폐기됐다.
- 키·토큰·실거래 원자료·지오코딩 실패 로그(주소 포함)를 코드·노트북 출력·로그·보고에 남기지 않는다. 키 존재 여부는 `[ -n "$VAR" ]`로만 확인.
- `data/sample/` CSV는 `scripts/make_sample.py`로 재생성한다(직접 커밋하지 않는다). 산출물은 날짜를 붙여 새로 만들고 기존 파일을 덮어쓰지 않는다.

## 방법론 · 수치 규율
- 기본 전처리 정책: 거래 해제(`cancel_flag='O'`) 행 제거, `price_per_sqm` 구별 IQR×1.5 fence, 전용면적 20~300㎡ 플래그, 건물 연령 0~60 검토. 정책을 바꾸면 CHANGELOG·테스트에 근거를 남긴다.
- 모형 선택은 진단 근거를 함께 남긴다(OLS → LM/Robust LM → SLM/SEM, `lm_diagnostics(...).recommend()`). 계수·p값·Moran's I·효과 분해 수치는 실행 로그에서만 인용한다.
- 표·본문·초록 수치가 어긋나면 **고치지 말고** "표 N vs 본문 M"으로 보고해 사용자 확인을 받는다.
- 출처가 확인되지 않은 문헌·수치·수집일은 지어내지 않는다. 발표 수치는 원자료와 수집일로 추적 가능해야 하며, 가정(CRS, 분석 창, 자료 수집 시점)을 코드와 문서에 명시한다.
- 스텁·근사가 남아 있으면 숨기지 말고 "스텁/근사"로 표기한다.
- 논문용 표·그림을 내보낼 때 파일 속성·경로에 불필요한 개인 정보를 남기지 않는다.

## Git · PR
- 기본 브랜치 `main`. 브랜치 이름은 `docs/…`, `feat/…`, `fix/…` 형식. 커밋은 Conventional Commits(`feat:`, `fix:`, `docs:`, `test(scope):`, `chore:`), 본문에 실행한 검증 명령·결과를 적는다.
- 동작 변경 시 `CHANGELOG.md`(Keep a Changelog + SemVer)와 `README.md` 구현 현황 표를 갱신한다.
- **사용자 승인 없이 `git push`, PR 생성·머지, 릴리스·PyPI 배포 금지.**
- PR 본문에는 변경 요약 / 검증(실행 명령과 통과·실패, 미실행은 "미실행") / 남은 리스크를 적는다.

## 멀티 에이전트 작업 규칙 (Orca)
| 에이전트 (Orca ID) | 이 저장소에서 맡기는 일 |
|---|---|
| Claude Code (`claude`) — 조정자 | 작업 분해, 최종 리뷰, 머지 판단, 커밋·PR 준비(사용자 승인 후) |
| Codex (`codex`) — 분석 워커 | 헤도닉 모형·공간통계·전처리 구현, 테스트, 디버깅, 리팩터링 |
| Gemini CLI (`gemini`) — 문서 워커 | README·ARCHITECTURE·CHANGELOG 정합성 대조, 긴 문서 요약·교정 |
| Grok·Cursor·OpenCode | 트렌드 검토(Grok), 빠른 패치(Cursor/OpenCode). 민감 계정·결제·외부 발신 금지 |
| Manus (MCP `manus`, `target=sandbox`) | 외부 자료·학술 동향 조사만. 저장소 내 검색·수정·1~2쪽 확인에는 호출하지 않는다(크레딧 보호) |

- 동시 작업 시 워커마다 **별도 `git worktree`**를 쓰고, 같은 파일을 두 워커가 동시에 고치지 않는다. 포트·캐시·`.env` 사본도 공유하지 않는다.
- 위임 양식: `[목표]` 한 문장 / `[범위]` 허용 경로 / `[금지]` 금지 행위 / `[검증]` 실행 명령·통과 기준 / `[종료 조건]`.
- 보고 양식: `결론` / `수정 파일` / `실행한 검증: 명령 → 결과` / `남은 리스크·확인 필요`.
- 권한 프롬프트·결제·본인인증을 에이전트가 대신 승인하지 않는다. `MANUS.md`·`AGENTS.md`는 위임 시 첨부될 수 있으므로 여기에 비밀값을 적지 않는다.

## 참고 문서
- `README.md` — 개요, 구현 현황, 오프라인 시연
- `docs/ARCHITECTURE.md` — 계층·CRS·이상치 정책
- `CONTRIBUTING.md` — 재현성·자료 출처 기대치
- `SECURITY.md` — 취약점 신고 절차(공개 이슈 금지)
