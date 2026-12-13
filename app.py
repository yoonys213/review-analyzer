from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import DataLoadError, load_reviews
from src.sentiment import analyze_sentiments
from src.keyword_analysis import analyze_keywords, compare_sentiment_keywords
from src.statistics import calculate_statistics

SAMPLE_PATH = Path(__file__).resolve().parent / "data" / "sample_reviews.csv"
COLORS = {"긍정": "#269b80", "부정": "#df6b63", "분석불가": "#9299a5"}

st.set_page_config(page_title="AI 리뷰 분석 및 시각화", layout="wide")

st.title("AI 리뷰 분석 및 시각화")
st.caption("한국어 리뷰의 감정과 주요 키워드를 분석합니다.")

with st.sidebar:
    st.header("분석 설정")
    uploaded = st.file_uploader("리뷰 CSV 파일", type=["csv"])
    use_sample = st.checkbox("샘플 리뷰 사용", value=uploaded is None, disabled=uploaded is not None)
    column = st.text_input("리뷰 열 이름", value="review").strip()
    top_n = st.slider("표시할 키워드 수", 5, 20, 10)
    st.caption("CSV의 기본 리뷰 열 이름은 review입니다.")
    run = st.button("분석 실행", type="primary", width="stretch")

if run:
    st.session_state.pop("result", None)
    source = uploaded if uploaded is not None else (SAMPLE_PATH if use_sample else None)
    if source is None:
        st.warning("CSV 파일을 선택하거나 샘플 리뷰를 사용해 주세요.")
    elif not column:
        st.warning("리뷰 열 이름을 입력해 주세요.")
    else:
        progress = st.progress(0, text="리뷰 데이터 전처리 중")
        try:
            reviews = load_reviews(source, column=column)
            progress.progress(20, text="AI 감정 분석 중 (첫 실행 시 모델 다운로드)")
            predictions = analyze_sentiments(reviews["review"].tolist())
            if len(predictions) != len(reviews):
                raise ValueError("리뷰 수와 감정 분석 결과 수가 일치하지 않습니다.")
            result = pd.concat(
                [reviews.reset_index(drop=True), pd.DataFrame(predictions)], axis=1
            )
            progress.progress(75, text="주요 키워드 및 통계 분석 중")
            keywords = analyze_keywords(result, top_n=20)
            comparison = compare_sentiment_keywords(result, top_n=20)
            st.session_state["result"] = {
                "reviews": result,
                "statistics": calculate_statistics(result),
                "keywords": keywords,
                "comparison": comparison,
                "filename": uploaded.name if uploaded is not None else SAMPLE_PATH.name,
            }
            progress.progress(100, text="분석 완료")
        except DataLoadError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"분석 중 오류가 발생했습니다: {exc}")
        finally:
            progress.empty()

if "result" not in st.session_state:
    st.info("왼쪽에서 CSV 파일을 업로드하거나 샘플 리뷰를 선택한 뒤 분석 실행을 눌러 주세요.")
    st.stop()

data = st.session_state["result"]
reviews = data["reviews"]
stats = data["statistics"]
keywords = data["keywords"].head(top_n)
comparison = data["comparison"]
counts = stats.set_index("sentiment")["count"]
ratios = stats.set_index("sentiment")["ratio"]

st.caption(f"분석 파일: {data['filename']} · 전처리 후 리뷰 기준")
st.subheader("전체 통계")
c1, c2, c3, c4 = st.columns(4)
c1.metric("전체 리뷰", f"{len(reviews):,}개")
c2.metric("긍정 리뷰", f"{counts['긍정']:,}개", f"{ratios['긍정']:.1f}%", delta_color="off")
c3.metric("부정 리뷰", f"{counts['부정']:,}개", f"{ratios['부정']:.1f}%", delta_color="off")
c4.metric("분석불가", f"{counts['분석불가']:,}개", f"{ratios['분석불가']:.1f}%", delta_color="off")

left, right = st.columns(2)
with left:
    st.subheader("감정별 리뷰 분포")
    fig = px.pie(stats[stats["count"] > 0], names="sentiment", values="count",
                 color="sentiment", color_discrete_map=COLORS, hole=0.45)
    fig.update_traces(textinfo="label+percent", hovertemplate="%{label}: %{value}개<extra></extra>")
    fig.update_layout(height=350, margin=dict(l=12, r=12, t=15, b=15), legend_title_text="")
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader(f"전체 주요 키워드 TOP {top_n}")
    if keywords.empty:
        st.info("추출된 키워드가 없습니다.")
    else:
        fig = px.bar(keywords.sort_values("count"), x="count", y="keyword",
                     orientation="h", text="count", labels={"count": "등장 횟수", "keyword": "키워드"})
        fig.update_traces(marker_color="#4786b8", textposition="outside", cliponaxis=False)
        fig.update_layout(height=350, margin=dict(l=12, r=35, t=15, b=15))
        st.plotly_chart(fig, width="stretch")

st.subheader("긍정·부정 리뷰 주요 키워드 비교")
a, b = st.columns(2)
for area, key, sentiment in [(a, "positive", "긍정"), (b, "negative", "부정")]:
    with area:
        st.markdown(f"**{sentiment} 리뷰 TOP {top_n}**")
        words = comparison[key].head(top_n)
        if words.empty:
            st.info(f"{sentiment} 리뷰에서 추출된 키워드가 없습니다.")
        else:
            fig = px.bar(words.sort_values("count"), x="count", y="keyword",
                         orientation="h", text="count", labels={"count": "등장 횟수", "keyword": "키워드"})
            fig.update_traces(marker_color=COLORS[sentiment], textposition="outside", cliponaxis=False)
            fig.update_layout(height=310, margin=dict(l=12, r=35, t=10, b=15))
            st.plotly_chart(fig, width="stretch")

st.caption("키워드 빈도는 리뷰 수가 아닌 단어의 등장 횟수입니다.")
st.subheader("리뷰별 분석 결과")
filter_label = st.selectbox("감정 필터", ["전체", "긍정", "부정", "분석불가"])
shown = reviews if filter_label == "전체" else reviews[reviews["sentiment"] == filter_label]
display_columns = {"id": "번호", "review": "리뷰", "sentiment": "감정", "score": "예측 점수",
                   "positive_score": "긍정 점수", "negative_score": "부정 점수"}
st.dataframe(shown[list(display_columns)].rename(columns=display_columns),
             hide_index=True, width="stretch")
st.download_button("전체 분석 결과 CSV 다운로드",
                   reviews.to_csv(index=False).encode("utf-8-sig"),
                   file_name="review_analysis_results.csv", mime="text/csv")
st.caption("AI 예측 점수는 모델의 분류 점수이며, 분석의 정확성을 보장하지 않습니다.")
