import re
import sys

import pandas as pd

LETTERS = r"[가-힣ㄱ-ㅎㅏ-ㅣa-zA-Z0-9]"


class DataLoadError(Exception):
    pass


def read_csv(file):
    name = str(getattr(file, "name", file))
    if not name.lower().endswith(".csv"):
        raise DataLoadError("CSV 파일만 불러올 수 있습니다.")

    # 엑셀에서 저장한 한글 파일은 cp949인 경우가 있음
    for encoding in ("utf-8-sig", "cp949"):
        try:
            if hasattr(file, "seek"):
                file.seek(0)
            return pd.read_csv(file, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except FileNotFoundError:
            raise DataLoadError("파일을 찾을 수 없습니다.")
        except pd.errors.EmptyDataError:
            raise DataLoadError("비어 있는 파일입니다.")
        except pd.errors.ParserError:
            raise DataLoadError("CSV 형식이 올바르지 않습니다.")

    raise DataLoadError("파일의 글자 인코딩을 읽을 수 없습니다.")


def clean_text(text):
    # 한글, 영어, 숫자, 기본 문장부호만 남김
    text = re.sub(r"[^가-힣ㄱ-ㅎㅏ-ㅣa-zA-Z0-9\s.,!?~%]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess(df, column="review"):
    df = df.rename(columns=lambda c: str(c).strip())
    if column not in df.columns:
        raise DataLoadError(f"'{column}' 열이 없습니다.")

    reviews = df[column].dropna().astype(str).map(clean_text)
    reviews = reviews[reviews.str.contains(LETTERS)]
    reviews = reviews.drop_duplicates()

    if reviews.empty:
        raise DataLoadError("분석할 리뷰가 없습니다.")

    return pd.DataFrame({"id": range(1, len(reviews) + 1), "review": reviews.tolist()})


def load_reviews(file, column="review"):
    return preprocess(read_csv(file), column)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_reviews.csv"
    try:
        raw = read_csv(path)
        result = preprocess(raw)
    except DataLoadError as e:
        print("오류:", e)
        sys.exit(1)

    print(f"전처리 전: {len(raw)}개")
    print(f"전처리 후: {len(result)}개")
    print("\n[전처리 전]")
    print(raw.head(10).to_string(index=False))
    print("\n[전처리 후]")
    print(result.head(10).to_string(index=False))
