# review-analyzer
AI 리뷰 분석 및 시각화 프로그램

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
