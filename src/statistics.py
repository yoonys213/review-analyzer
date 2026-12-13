import pandas as pd

SENTIMENTS = ["긍정", "부정", "분석불가"]


def calculate_statistics(df, sentiment_col="sentiment"):
    if sentiment_col not in df.columns:
        raise ValueError(f"'{sentiment_col}' 열이 없습니다.")

    labels = df[sentiment_col].fillna("분석불가").astype(str).str.strip()
    labels = labels.where(labels.isin(["긍정", "부정"]), "분석불가")
    counts = labels.value_counts()
    total = len(df)

    rows = []
    for sentiment in SENTIMENTS:
        count = int(counts.get(sentiment, 0))
        ratio = count / total * 100 if total else 0.0
        rows.append({"sentiment": sentiment, "count": count, "ratio": ratio})

    return pd.DataFrame(rows, columns=["sentiment", "count", "ratio"])
