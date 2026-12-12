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
