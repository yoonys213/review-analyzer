"""리뷰 데이터 주요 키워드 추출 및 긍정·부정 키워드 비교 모듈."""

from collections import Counter
from pathlib import Path
import sys

from kiwipiepy import Kiwi
import pandas as pd

DEFAULT_STOPWORDS_PATH = Path(__file__).resolve().parent.parent / "data" / "stopwords.txt"

# 외부 불용어 파일이 없을 때도 동작하도록 기본 불용어 내장
DEFAULT_STOPWORDS = {
    "것", "수", "때", "등", "곳", "점", "분", "개", "번", "쪽",
    "이번", "하나", "정도", "부분", "생각", "느낌", "기분", "상태",
    "경우", "이유", "때문", "이상", "이하", "대비", "비해", "자체",
    "설명", "제품", "상품", "물건", "구매", "구입", "주문", "사용",
    "이용", "의사", "마음", "기대", "사진", "처음", "다음", "정말",
    "진짜", "너무", "조금", "그냥", "아주", "요청", "처리", "안내",
    "연결", "반응",
}

# 리뷰 도메인에서 자주 쓰이는 복합어 사용자 사전 (단어, 품사, 가중치)
USER_WORDS = [
    ("고객센터", "NNG", 10.0),
    ("재구매", "NNG", 10.0),
    ("불량품", "NNG", 10.0),
    ("배송지연", "NNG", 10.0),
    ("가성비", "NNG", 10.0),
    ("무료배송", "NNG", 10.0),
    ("당일배송", "NNG", 10.0),
]

# 추출 대상 품사 태그 (Kiwi 품사 태그 기준)
# NNG: 일반 명사, NNP: 고유 명사, SL: 외국어(영어 등)
NOUN_TAGS = {"NNG", "NNP"}
ENGLISH_TAG = "SL"

# 2번 팀원(감정 분석)의 출력 형식과 유연하게 연동하기 위한 라벨 매핑
POSITIVE_LABELS = {"긍정", "positive", "pos", "1", "true", "label_1"}
NEGATIVE_LABELS = {"부정", "negative", "neg", "0", "false", "label_0"}

_KIWI_INSTANCE = None


class KeywordAnalysisError(Exception):
    """키워드 분석 과정에서 발생하는 예외."""


def _get_kiwi():
    """Kiwi 형태소 분석기 인스턴스를 한 번만 생성하여 재사용한다."""
    global _KIWI_INSTANCE
    if _KIWI_INSTANCE is None:
        kiwi = Kiwi()
        for word, tag, score in USER_WORDS:
            kiwi.add_user_word(word, tag, score)
        _KIWI_INSTANCE = kiwi
    return _KIWI_INSTANCE


def load_stopwords(filepath=None):
    """불용어 사전을 불러와 집합(set)으로 반환한다."""
    stopwords = set(DEFAULT_STOPWORDS)
    path = Path(filepath) if filepath is not None else DEFAULT_STOPWORDS_PATH

    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                word = line.strip()
                if word and not word.startswith("#"):
                    stopwords.add(word.lower())

    return stopwords


def extract_keywords(text, stopwords=None, min_length=2, include_english=True):
    """단일 리뷰 문장에서 조사·불용어를 제거하고 주요 키워드 리스트를 반환한다."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []

    text = str(text).strip()
    if not text:
        return []

    stopword_set = load_stopwords() if stopwords is None else set(stopwords)
    allowed_tags = set(NOUN_TAGS)
    if include_english:
        allowed_tags.add(ENGLISH_TAG)

    kiwi = _get_kiwi()
    tokens = kiwi.tokenize(text)

    keywords = []
    for token in tokens:
        if token.tag not in allowed_tags:
            continue

        word = token.form.strip()
        if token.tag == ENGLISH_TAG:
            word = word.lower()

        if len(word) < min_length:
            continue
        if word in stopword_set or word.lower() in stopword_set:
            continue

        keywords.append(word)

    return keywords


def extract_keywords_from_reviews(reviews, stopwords=None, min_length=2, include_english=True):
    """여러 리뷰 문장에서 키워드를 일괄 추출하여 하나의 리스트로 반환한다."""
    stopword_set = load_stopwords() if stopwords is None else set(stopwords)
    all_keywords = []
    for review in reviews:
        all_keywords.extend(
            extract_keywords(
                review,
                stopwords=stopword_set,
                min_length=min_length,
                include_english=include_english,
            )
        )
    return all_keywords


def count_keywords(reviews, top_n=20, stopwords=None, min_length=2, include_english=True):
    """리뷰 목록에서 단어별 등장 빈도를 계산하고 순위 DataFrame을 반환한다."""
    if top_n is not None and top_n <= 0:
        raise KeywordAnalysisError("top_n은 1 이상의 정수여야 합니다.")

    keywords = extract_keywords_from_reviews(
        reviews,
        stopwords=stopwords,
        min_length=min_length,
        include_english=include_english,
    )

    if not keywords:
        return pd.DataFrame(columns=["rank", "keyword", "count"])

    counter = Counter(keywords)
    # 빈도 내림차순, 동률일 경우 가나다순 정렬
    sorted_items = sorted(counter.items(), key=lambda x: (-x[1], x[0]))
    if top_n is not None:
        sorted_items = sorted_items[:top_n]

    return pd.DataFrame(
        [
            {"rank": idx, "keyword": word, "count": cnt}
            for idx, (word, cnt) in enumerate(sorted_items, start=1)
        ]
    )


def analyze_keywords(
    df,
    review_col="review",
    top_n=20,
    stopwords=None,
    min_length=2,
    include_english=True,
):
    """전처리된 리뷰 DataFrame에서 전체 주요 키워드 순위를 분석한다."""
    if not isinstance(df, pd.DataFrame):
        raise KeywordAnalysisError("입력 데이터는 pandas DataFrame이어야 합니다.")
    if df.empty:
        raise KeywordAnalysisError("분석할 리뷰 데이터가 비어 있습니다.")
    if review_col not in df.columns:
        raise KeywordAnalysisError(f"'{review_col}' 열이 데이터에 없습니다.")

    return count_keywords(
        df[review_col].tolist(),
        top_n=top_n,
        stopwords=stopwords,
        min_length=min_length,
        include_english=include_english,
    )


def _normalize_sentiment(value):
    """다양한 감정 라벨 표기(긍정/positive/1 등)를 '긍정' 또는 '부정'으로 통일한다."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None

    normalized = str(value).strip().lower()
    if normalized in POSITIVE_LABELS:
        return "긍정"
    if normalized in NEGATIVE_LABELS:
        return "부정"
    return None


def compare_sentiment_keywords(
    df,
    review_col="review",
    sentiment_col="sentiment",
    top_n=15,
    stopwords=None,
    min_length=2,
    include_english=True,
):
    """긍정 리뷰와 부정 리뷰의 주요 키워드를 추출하고 비교 결과를 반환한다.

    Returns:
        dict:
            - positive (DataFrame): 긍정 리뷰 상위 키워드 (rank, keyword, count)
            - negative (DataFrame): 부정 리뷰 상위 키워드 (rank, keyword, count)
            - comparison (DataFrame): 전체 키워드별 긍정/부정 빈도 비교표
            - positive_only (DataFrame): 긍정 리뷰에만 등장한 주요 키워드
            - negative_only (DataFrame): 부정 리뷰에만 등장한 주요 키워드
    """
    if not isinstance(df, pd.DataFrame):
        raise KeywordAnalysisError("입력 데이터는 pandas DataFrame이어야 합니다.")
    if df.empty:
        raise KeywordAnalysisError("분석할 리뷰 데이터가 비어 있습니다.")
    if review_col not in df.columns:
        raise KeywordAnalysisError(f"'{review_col}' 열이 데이터에 없습니다.")
    if sentiment_col not in df.columns:
        raise KeywordAnalysisError(f"'{sentiment_col}' 열이 데이터에 없습니다.")

    stopword_set = load_stopwords() if stopwords is None else set(stopwords)
    normalized_sentiments = df[sentiment_col].map(_normalize_sentiment)

    pos_reviews = df.loc[normalized_sentiments == "긍정", review_col].tolist()
    neg_reviews = df.loc[normalized_sentiments == "부정", review_col].tolist()

    pos_all = count_keywords(
        pos_reviews,
        top_n=None,
        stopwords=stopword_set,
        min_length=min_length,
        include_english=include_english,
    )
    neg_all = count_keywords(
        neg_reviews,
        top_n=None,
        stopwords=stopword_set,
        min_length=min_length,
        include_english=include_english,
    )

    pos_counts = dict(zip(pos_all["keyword"], pos_all["count"]))
    neg_counts = dict(zip(neg_all["keyword"], neg_all["count"]))
    all_words = set(pos_counts) | set(neg_counts)

    # 긍정·부정 통합 비교표 생성
    comparison_rows = []
    for word in all_words:
        pos_cnt = pos_counts.get(word, 0)
        neg_cnt = neg_counts.get(word, 0)
        comparison_rows.append(
            {
                "keyword": word,
                "positive_count": pos_cnt,
                "negative_count": neg_cnt,
                "total_count": pos_cnt + neg_cnt,
                "diff": pos_cnt - neg_cnt,
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    if not comparison_df.empty:
        comparison_df = (
            comparison_df.sort_values(
                by=["total_count", "keyword"], ascending=[False, True]
            )
            .head(top_n)
            .reset_index(drop=True)
        )
    else:
        comparison_df = pd.DataFrame(
            columns=["keyword", "positive_count", "negative_count", "total_count", "diff"]
        )

    # 긍정 전용 / 부정 전용 키워드 추출
    pos_only_df = (
        pos_all[~pos_all["keyword"].isin(neg_counts)]
        .head(top_n)
        .reset_index(drop=True)
    )
    if not pos_only_df.empty:
        pos_only_df["rank"] = range(1, len(pos_only_df) + 1)

    neg_only_df = (
        neg_all[~neg_all["keyword"].isin(pos_counts)]
        .head(top_n)
        .reset_index(drop=True)
    )
    if not neg_only_df.empty:
        neg_only_df["rank"] = range(1, len(neg_only_df) + 1)

    return {
        "positive": pos_all.head(top_n).reset_index(drop=True),
        "negative": neg_all.head(top_n).reset_index(drop=True),
        "comparison": comparison_df,
        "positive_only": pos_only_df,
        "negative_only": neg_only_df,
    }


if __name__ == "__main__":
    # 1번(data_loader) · 2번(sentiment) 연동 및 단독 실행 테스트
    root_dir = Path(__file__).resolve().parent.parent
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))

    from src.data_loader import load_reviews

    csv_path = sys.argv[1] if len(sys.argv) > 1 else root_dir / "data" / "sample_reviews.csv"
    df_reviews = load_reviews(csv_path)

    print("=== [1] 전체 주요 키워드 TOP 15 ===")
    top_df = analyze_keywords(df_reviews, top_n=15)
    print(top_df.to_string(index=False))

    # 2번(sentiment) 연동 시도; 모델 미설치/오프라인 환경에서는 단독 테스트용 임시 라벨 사용
    try:
        from src.sentiment import analyze_sentiments

        sentiment_results = analyze_sentiments(df_reviews["review"].tolist())
        df_reviews["sentiment"] = [item["sentiment"] for item in sentiment_results]
    except Exception:
        negative_hints = (
            "늦었", "파손", "불량", "교환", "별로", "허술", "실망",
            "냄새", "힘들", "안 돼", "고장", "엉망", "다릅니다", "환불",
        )
        df_reviews["sentiment"] = df_reviews["review"].apply(
            lambda text: "부정" if any(hint in text for hint in negative_hints) else "긍정"
        )

    result = compare_sentiment_keywords(df_reviews, top_n=10)

    print("\n=== [2] 긍정 리뷰 주요 키워드 TOP 10 ===")
    print(result["positive"].to_string(index=False))

    print("\n=== [3] 부정 리뷰 주요 키워드 TOP 10 ===")
    print(result["negative"].to_string(index=False))

    print("\n=== [4] 긍정·부정 키워드 빈도 비교 ===")
    print(result["comparison"].to_string(index=False))

    print("\n=== [5] 긍정 전용 키워드 ===")
    print(result["positive_only"].to_string(index=False))

    print("\n=== [6] 부정 전용 키워드 ===")
    print(result["negative_only"].to_string(index=False))
