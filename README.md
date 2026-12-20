Using Streamlit: https://26-2-t-sum-kuagent-plasma-ai.streamlit.app/

Using Gradio: https://two6-2-t-sum-kuagent-plasma-ai.onrender.com/ 

# KUAgent Plasma AI | 2026-2 T-SUM

AI 기반 플라즈마 상태 진단 및 공정환경 변화에 따른 예측 신뢰성 분석.
공개 OES 실험 데이터에서 회전온도와 진동온도를 추정한 선행 연구 재현 및 확장 비교 실험입니다.

## 기능

- 연구 소개: 플라즈마, OES, 연구 목적과 범위
- AI 성능 분석: Colab에서 기록한 MAE, RMSE, R², 농도별 MAE, 동일 명목 조건 비교, 예측 속도, 가상 P95 시간 요구에 따른 모델 선정
- 모니터링: 사용 권한이 확인된 원본 CSV로 Ridge, Random Forest, Lasso를 학습한 후 최대 30개 샘플 재생, 정지, 한 샘플씩 실행, 온도와 OES 및 오차/모델 호출 시간 표시

## 실행 방법

Python 3.11 또는 3.12 권장.

```bash
pip install -r requirements.txt
streamlit run app.py
```

### GitHub 및 Streamlit Community Cloud

1. 압축을 풀고 `app.py`, `model.py`, `requirements.txt`, `README.md`, `results/`를 저장소 루트에 업로드합니다.
2. https://share.streamlit.io/ 에 로그인하고 Create app / Deploy an app을 선택합니다.
3. Repository: JAY7946/26-2_T-SUM_-KUAgent-Plasma-AI, branch: main, main file path: app.py.
4. Deploy를 선택합니다. 필요하면 Advanced settings에서 지원되는 Python 3.11 또는 3.12를 선택합니다.
5. 앱 URL이 생성되면 연구 소개, 성능 분석, 모니터링을 각각 확인합니다.
6. 무료 호스팅은 사용량/휴면 제한이 있으므로 발표 직전에 앱을 깨우고 실제 동작을 확인합니다.

## 데이터 및 권한

원본: https://github.com/Mesbah-Lab-UCB/Machine-Learning-for-Plasma-Diagnostics
논문 DOI: https://doi.org/10.1109/TRPMS.2019.2910220

원본 저장소에서 명시적인 재배포 라이선스를 확인하지 못했으므로 이 패키지에는 원본 실험 CSV 및 원본 연구 노트북을 넣지 않았습니다.
연구 소개와 요약 결과는 데이터 로드 없이 표시됩니다. 모니터링 탭은 원본 데이터 사용 및 공개 시연 권한을 확인한 사용자만 데이터 로드/업로드를 진행하도록 설계했습니다.
서버에서 입력 CSV를 학습하며 세션 메모리에 보관합니다. 앱 화면에 표시되는 데이터도 공개 시연 권한을 확보한 후 이용하십시오.

요약 수치(results/)는 사용자의 Colab 실행 출력(2026-12-21 KST)에서 정리했습니다. 모델 설정과 결과 해석을 문서화했으며 Colab 실행 결과와 웹 서버의 재학습 결과 및 지연 시간은 버전/하드웨어에 따라 달라질 수 있습니다.
원본의 저온 대기압 플라즈마 자료를 활용했으며 실제 반도체 ICP-RIE 장비의 실시간 제어를 검증하지 않았습니다. 피팅된 온도값을 기준으로 평가합니다.
동일 조건 비교는 일부 명목 변수만 맞춘 탐색적 비교이며 산소 농도의 인과 효과를 입증하지 않습니다. 모델 선택용 10ms는 가상의 요구 조건입니다.

## 구조

- app.py: Streamlit 사용자 인터페이스
- model.py: CSV 검증, 전처리, 동일 설정의 모델 학습 및 추론
- requirements.txt: 의존성
- results/final.csv: 조건별 성능 요약
- results/oxygen.csv: 산소 농도별 MAE
- results/matched.csv: 동일 명목 조건 비교 요약
- results/speed.csv: Colab 예측 시간 요약

새로운 알고리즘의 발명보다는 선행 연구를 재현하고 모델 비교, 예측 속도 비교 및 모니터링 응용을 수행한 프로젝트입니다.
