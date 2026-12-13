# review-analyzer
AI 리뷰 분석 및 시각화 프로그램

## 프로젝트 개요
리뷰 CSV 파일을 올리면 리뷰의 긍정·부정을 분석하고, 자주 나오는 키워드를 뽑아서 통계와 그래프로 보여주는 프로그램이다. 분석 결과는 CSV 파일로 내려받을 수 있다.

AI 모델을 직접 학습시키지 않고 Hugging Face의 사전학습 모델과 기존 Python 라이브러리를 사용했다. 실행 화면은 아래 3번 항목에 있다.

프로그램은 다음 순서로 동작한다.
1. 리뷰 CSV 파일 업로드
2. 데이터 전처리 (data_loader.py)
3. AI 감정 분석 (sentiment.py)
4. 주요 키워드 분석 (keyword_analysis.py)
5. 통계 계산과 그래프 확인 (statistics.py, app.py)
6. 분석 결과 CSV 다운로드

## 폴더 구성
- app.py : 대시보드 화면
- requirements.txt : 사용한 패키지와 버전
- data/sample_reviews.csv : 테스트용 리뷰 데이터
- data/stopwords.txt : 키워드 분석에 쓰는 불용어 목록
- docs/dashboard-demo.png : 실행 화면 이미지
- src/data_loader.py : 데이터 전처리
- src/sentiment.py : 감정 분석
- src/keyword_analysis.py : 키워드 분석
- src/statistics.py : 통계 계산

## 팀 구성
- 1번 (팀장, yoonys213) : 데이터 전처리, GitHub와 문서 관리
- 2번 (Kkobukwang) : AI 감정 분석
- 3번 (rrrriinnn) : 주요 키워드 분석
- 4번 (nosens4) : 통계, 시각화, 대시보드

각자 본인 브랜치에서 작업한 뒤 Pull Request를 올렸고, 팀장이 확인하고 승인해서 main에 합쳤다.

## 전체 설치 및 실행 방법
Windows, Python 3.12 기준이다. 아래 명령어를 순서대로 실행한다.

```powershell
git clone https://github.com/yoonys213/review-analyzer.git
cd review-analyzer
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

브라우저가 열리면 CSV 파일을 올리거나 샘플 리뷰 사용을 선택하고 분석 실행 버튼을 누른다. 처음 실행할 때는 감정 분석 모델을 내려받기 때문에 시간이 걸린다.

## 0. 데이터 전처리

### 주요 기능
- CSV 파일 불러오기 (UTF-8, 엑셀에서 저장한 CP949 모두 지원)
- 빈 리뷰와 중복 리뷰 제거
- 불필요한 공백, 이모지, 특수문자 정리
- 정리된 리뷰를 id, review 열로 반환 (load_reviews 함수)
- 예외 처리 (파일 없음, CSV가 아닌 파일, 빈 파일, review 열 없음, 남은 리뷰 없음)

### 사용 라이브러리
- pandas 3.1.2

### 실행 방법
```powershell
python src/data_loader.py
```
샘플 리뷰 30개가 전처리 후 25개로 줄어드는 것을 확인할 수 있다.

### 참고 자료
- pandas 공식 문서: https://pandas.pydata.org/docs/
## 1. AI 감정 분석

### 사용 모델
- 모델명: sangrimlee/bert-base-multilingual-cased-nsmc
- 모델 출처: Hugging Face
- 모델 링크: https://huggingface.co/sangrimlee/bert-base-multilingual-cased-nsmc

### 모델 설명
다국어 BERT 모델을 기반으로 한국어 네이버 영화 리뷰 데이터셋(NSMC)을 사용해 감정 분류를 학습한 사전학습 모델이다.

리뷰 텍스트를 입력받아 긍정 또는 부정으로 분류하며, 각 감정에 대한 점수를 반환한다.

### 사용 라이브러리
- PyTorch
- Transformers

### 주요 기능
- 단일 리뷰 감정 분석
- 여러 리뷰 일괄 분석
- 긍정 및 부정 판별
- 감정별 예측 점수 반환

### 참고 자료
- Hugging Face 모델: https://huggingface.co/sangrimlee/bert-base-multilingual-cased-nsmc
- NSMC 데이터셋: https://github.com/e9t/nsmc

### 참고 사항
해당 모델은 영화 리뷰 데이터셋으로 학습되었으므로 일반 상품 리뷰에 적용할 때는 분석 결과의 차이가 발생할 수 있다.

## 2. 주요 키워드 분석

### 사용 라이브러리
- `kiwipiepy==0.25.1` (한국어 형태소 분석기 Kiwi Python 패키지)
- `pandas`

### 주요 기능
- 형태소 분석을 통한 리뷰 주요 명사 및 영문 키워드 추출 (`extract_keywords`)
- 조사·어미 자동 제거 및 불용어 사전(`data/stopwords.txt`) 기반 무의미한 단어 제거
- 리뷰 도메인 복합어 사용자 사전 등록 (`고객센터`, `재구매`, `불량품`, `배송지연`, `가성비` 등)
- 전체 리뷰 단어 등장 빈도 계산 및 순위 정리 (`analyze_keywords`)
- 긍정·부정 리뷰별 주요 키워드 및 전용 키워드 비교 (`compare_sentiment_keywords`)

### 실행 방법
```bash
pip install kiwipiepy==0.25.1 pandas
python src/keyword_analysis.py
```

### 참고 자료
- Kiwi (`kiwipiepy`) 공식 저장소: https://github.com/bab2min/kiwipiepy (Apache-2.0 License)
- 불용어 사전 (`data/stopwords.txt`): 한국어 일반 지시어 및 리뷰 도메인 범용어 자체 구축

## 3. 통계 및 결과 시각화

### 주요 기능
- 전처리된 전체 리뷰 수, 긍정·부정 리뷰 수 및 비율 계산
- 감정별 리뷰 분포 및 주요 키워드 순위 그래프 표시
- 긍정·부정 리뷰의 주요 키워드 비교
- 리뷰별 감정 및 예측 점수 확인, CSV 다운로드

### 실행 방법 (Windows, Python 3.12)
프로젝트 루트에서 다음 명령어를 실행한다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

브라우저에서 CSV 파일을 업로드하거나 샘플 리뷰 사용을 선택한 후 분석 실행 버튼을 누른다.
CSV의 기본 리뷰 열 이름은 `review`이며, 다른 열 이름은 분석 설정에서 지정할 수 있다.
감정 분석 모델은 처음 실행할 때 인터넷을 통해 내려받는다.

### 사용 라이브러리 및 검증 환경
- Python 3.12
- pandas 3.1.2
- PyTorch 2.15.0
- Transformers 5.27.1
- kiwipiepy 0.25.1
- Streamlit 1.68.0
- Plotly 6.5.0

### 실행 화면
![샘플 리뷰 분석 대시보드](docs/dashboard-demo.png)

샘플 CSV 30개 행 중 빈 값과 중복 등을 제외한 25개 리뷰를 분석한 결과이다.
비율은 전처리 후 전체 리뷰 수를 기준으로 계산한다. 분석불가 결과는 별도로 표시한다.
키워드 그래프의 빈도는 해당 단어의 등장 횟수이다. 모델의 예측 점수는 실제 정답률을 의미하지 않는다.

### 참고 자료
- Streamlit: https://docs.streamlit.io/
- Plotly: https://plotly.com/python/
