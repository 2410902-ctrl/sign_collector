# 수어 인식 시스템 공유 배포 안내

이 ZIP은 정적 웹 호스팅에 올릴 수 있는 공유용 패키지입니다.

## 바로 열 파일

- `index.html`: 시작 화면
- `realtime_inference.html`: 실시간 추론
- `data_collector.html`: 데이터 수집

## 중요한 조건

카메라 API는 보안 정책 때문에 일반 `http://` 공유 주소에서 막힐 수 있습니다. 다른 사람에게 공유하려면 반드시 HTTPS로 배포하세요.

추천 배포처:

- Netlify
- Vercel
- GitHub Pages
- Firebase Hosting

## 모델 파일 위치

실시간 추론 화면은 기본적으로 아래 파일을 찾습니다.

```text
trained_model/tfjs_model/model.json
trained_model/label_map.json
```

현재 패키지에는 모델 자리 폴더만 들어 있습니다. 학습 후 생성된 모델 파일을 위 위치에 넣은 뒤 다시 ZIP으로 묶거나 그대로 호스팅에 업로드하세요.

## 카메라 오류가 날 때

화면의 `카메라` 선택 목록에서 다른 장치를 선택하세요. 앱은 카메라를 열 때 `640x480`, `1280x720`, 기본 설정 순서로 자동 재시도합니다.

그래도 실패하면 다음을 확인하세요.

- Chrome 카메라 권한이 허용되어 있는지
- Zoom, Teams, 카메라 앱 등이 카메라를 점유하고 있지 않은지
- 배포 주소가 HTTPS인지
