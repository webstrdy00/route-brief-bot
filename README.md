# Route Brief Bot

출발 전에 카카오·네이버·티맵의 자동차 경로 후보를 비교하는 Python 도구다. 지도 예상 시간(ETA)은 어느 후보를 먼저 확인할지 정하는 참고값이다. **가장 빠른 후보를 그대로 추천하지 않는다.** 출발 전이나 안전하게 주차한 뒤 사용한다.

## 실행하기

저장소 루트에서 Python 3.10 이상으로 실행한다. 새로 복제한 직후에는 API 키나 데이터 없이 명령 옵션부터 확인할 수 있다.

```powershell
python -X utf8 -B brief_demo.py --help
```

### 로컬에 별도로 준비하는 파일

| 기능 | 필요한 파일 | 준비 방법 |
| --- | --- | --- |
| 오프라인 경로 예제와 관련 테스트 | `fixtures/*.json` 6개 | 기존 로컬 사본에서 두 경로(`suwon_pangyo`, `seoul_yeouido`)의 합성 응답을 복사한다. 각 경로에 접두어 없음(카카오), `naver_`, `tmap_` 세 파일이 필요하다. 예: `fixtures/naver_suwon_pangyo.json`. |
| CCTV 설치 방향 조회와 관련 테스트 | `data/ex_cctv_20260423.csv` | [한국도로공사 본선 도로관리용 CCTV 현황](https://www.data.go.kr/data/15102134/fileData.do)의 2026-04-23 자료를 UTF-8 CSV로 저장한다. 설치 방향은 화면에 보이는 차로의 진행 방향을 뜻하지 않는다. |
| 실시간 연동 | `secrets/` 아래의 기능별 설정 | 사용할 서비스의 승인된 키만 로컬에 설정한다. 검수 프로필·모델·녹화본 등은 `local_data/`에 별도로 둔다. |

이 파일들은 Git에 포함되지 않는다. **저장소만 복제해서는 오프라인 예제 결과를 재현하거나 전체 테스트를 통과할 수 없다.** 합성 응답을 실제 이용자의 경로 기록으로 대체하지 않는다.

### 오프라인 예제와 테스트

위의 합성 JSON을 준비한 뒤 실행한다. 기본 모드는 외부 API를 호출하지 않으며, 답변은 현재 교통 상황이 아닌 합성 예시다.

```powershell
python -X utf8 -B brief_demo.py '수원역에서 판교역까지 지금 막혀?'
python -X utf8 -B brief_demo.py '서울시청 → 여의도공원'
```

전체 회귀 테스트에는 위 CSV도 필요하다.

```powershell
python -X utf8 -B -m unittest discover -s tests -v
```

## 실시간 모드에서 확인할 수 있는 것

| 옵션 (`brief_demo.py`) | 결과 |
| --- | --- |
| `--live-route` | 같은 출발지·경유지·목적지로 공급자별 경로와 ETA를 비교한다. CCTV를 조회하거나 경로를 추천하지 않는다. |
| `--live-route --verify-cctv` | 후보의 형상·방향과 일치하는 승인 프로필이 있을 때만 한 차로를 검사한다. 프로필이 없으면 CCTV API를 호출하지 않는다. |
| `--live-route --inspect-screen` | 후보 주변 화면 한 곳에서 읽은 표시와 차량 후보가 검출된 프레임 수를 보고한다. 검수되지 않은 화면은 추천 근거가 아니다. |

첫 답변은 **확인 중** 또는 **추천 보류**다. 최종 답변에서 후보를 제안하려면 같은 후보에 대해 두 조건을 모두 충족해야 한다.

1. 차로·방향·촬영 시각을 검수한 최신 영상에서 정방향 차량 통과를 확인하고, 지속 정체 신호가 없다고 별도로 판정했다.
2. 일치하는 공식 방향 링크를 정상 조회했고 현재 일치하는 돌발 보고가 없다(`ok_empty`).

지도 통행 불가, 공식 통제·돌발, 근거 누락이나 만료가 있으면 제안하지 않는다. 차량이 검출되지 않았다는 사실만으로 도로가 비었다고 판단하지 않는다. 결과는 확인한 차로와 링크에 한정되며, 기본 배포에는 승인된 실도로 프로필이 없다.

### 지도와 공식 정보 설정

`secrets/routes.local.json`에 사용할 공급자의 설정만 넣는다. 카카오는 `KAKAO_REST_API_KEY`, 네이버는 `NAVER_MAPS_CLIENT_ID`와 `NAVER_MAPS_CLIENT_SECRET`, 티맵은 `TMAP_APP_KEY`를 쓴다. 콘솔은 이 파일에서만 지도 키를 읽는다. 키가 없는 공급자는 호출하지 않는다.

```powershell
python -X utf8 -B brief_demo.py --live-route '수원역 → 판교역'
python -X utf8 -B brief_demo.py --live-route --via '판교역' '수원역 → 서울시청'
```

기본 별칭 외의 국내 지명은 `local_gazetteer.py --install`로 [GeoNames](https://www.geonames.org/) 대한민국 지명 색인을 설치해 로컬에서 검색할 수 있다([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). `--place-source tmap` 또는 `--place-source kakao`를 선택하면 입력한 검색어가 해당 공급자에 전송된다. 실제 길찾기에는 확정한 지점의 좌표가 공급자에 전달된다.

- **CCTV:** `secrets/its.local.json`의 `ITS_API_KEY`와 영상 처리 도구가 필요하다. 목록 인증·권한·한도 오류를 반복 요청으로 우회하지 않는다.
- **공식 돌발정보:** `local_data/incident_links.json`에는 검수한 방향 링크를, `secrets/incidents.local.json`에는 별도로 승인된 `ITS_EVENT_API_KEY`와 확인된 사건 시각대(`confirmed_event_timezone`)를 둔다. 링크 미등록·조회 실패와 정상 조회 결과 없음은 구별한다.
- **비밀값:** `secrets/`의 JSON은 평문이다. 키, 정밀 위치, 인증 영상 URL, 원본 영상은 커밋하거나 로그·채팅에 남기지 않는다.

## 영상 판독과 녹화본 시험 (선택)

Windows의 차로 판독 환경은 일반 콘솔과 분리한다. 실시간 영상 처리에는 `curl.exe` 8.4 이상, `ffmpeg`, `ffprobe`도 필요하다.

```powershell
uv venv --python 3.12 local_data/lane_env
uv pip install --python local_data/lane_env/Scripts/python.exe opencv-python-headless==4.12.0.88 numpy==2.2.6 openvino==2025.4.0
python -X utf8 -B install_lane_model.py --install
```

모델 설치나 합성 시험 통과는 실도로 차로 검수를 대신하지 않는다. `lane_review.py`는 운영자의 차로·방향 검수용이고, `lane_calibration.py --check`는 로컬 프로필 점검용이다.

[ITS CCTV](https://www.data.go.kr/data/15040466/openapi.do)에 접속하지 않고 화면 판독만 시험하려면 **로컬 자동 판독이 허용된** 파일을 `local_data/permitted_recordings/`에 둔다. 지원 형식은 오디오 없는 단일 H.264 MPEG-TS(188바이트 패킷, I/P 프레임, 최대 16 MiB, 재생 시간축 20~30초)다.

```powershell
local_data/lane_env/Scripts/python.exe -X utf8 -B verify_screen_recording.py --authorized-recording --file clip.ts
```

이 명령은 녹화하지 않는다. `ARCHIVE · 시험영상` 결과는 현재 소통이나 촬영 시각의 증거가 아니며 실시간 추천이나 WhatsApp 답변으로 전달하지 않는다.

## WhatsApp 1:1 연결 (선택)

[WhatsApp Cloud API](https://www.postman.com/meta/whatsapp-business-platform/documentation/wlk6lh4/whatsapp-cloud-api)를 사용한다. `secrets/whatsapp.local.json`에 `access_token`, `phone_number_id`, `graph_version`, `allowed_recipient`, `app_secret`, `verify_token`을 설정한다. `phone_number_id`는 전화번호가 아닌 Meta 발신 번호 ID다.

`whatsapp_webhook.py`를 옵션 없이 실행하면 서버를 열거나 메시지를 보내지 않는다. `--serve`는 `127.0.0.1:8765/webhook`에서 수신하며, **허용한 사용자의 인증된 요청에는 실제 답장을 보낸다.** Meta 웹훅 등록에는 별도의 공개 HTTPS 연결이 필요하다. 첫 답변은 사용자의 요청을 인용하고, 추가 근거가 기한 안에 도착하면 첫 답변을 인용하는 별도 메시지로 보낸다.
