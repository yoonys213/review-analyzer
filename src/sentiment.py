"""한국어 리뷰 긍정·부정 감정 분석 모듈.

기본 모델: sangrimlee/bert-base-multilingual-cased-nsmc
모델은 첫 실행 시 Hugging Face Hub에서 자동으로 내려받습니다.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "sangrimlee/bert-base-multilingual-cased-nsmc"


class SentimentAnalyzer:
    """Hugging Face 사전학습 모델을 이용한 리뷰 감정 분석기.

    모델은 객체가 처음 분석을 수행할 때 한 번만 로드하고 재사용합니다.
    따라서 여러 리뷰를 처리할 때 매번 모델을 새로 불러오지 않습니다.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: Optional[int | str] = None,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size는 1 이상의 정수여야 합니다.")
        if max_length <= 0:
            raise ValueError("max_length는 1 이상의 정수여야 합니다.")

        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self._pipeline: Any = None

    @staticmethod
    def _resolve_device(device: Optional[int | str]) -> int:
        """Hugging Face pipeline용 장치 번호를 정합니다. CPU는 -1입니다."""
        if isinstance(device, str):
            normalized = device.strip().lower()
            if normalized in {"cpu", "-1"}:
                return -1
            if normalized == "cuda":
                return 0
            if normalized.startswith("cuda:"):
                try:
                    return int(normalized.split(":", 1)[1])
                except ValueError as exc:
                    raise ValueError("device는 'cpu', 'cuda' 또는 'cuda:0' 형식이어야 합니다.") from exc
            raise ValueError("device는 정수, 'cpu', 'cuda' 또는 'cuda:0' 형식이어야 합니다.")

        if isinstance(device, int):
            if device < -1:
                raise ValueError("device 정수는 -1(CPU) 또는 0 이상의 GPU 번호여야 합니다.")
            return device

        # 별도 지정이 없으면 CUDA 사용 가능 여부를 확인하고, 아니면 CPU를 사용합니다.
        try:
            import torch

            return 0 if torch.cuda.is_available() else -1
        except ImportError:
            return -1

    def _load_model(self) -> None:
        """감정 분석 pipeline을 지연 로드합니다."""
        if self._pipeline is not None:
            return

        try:
            from transformers import pipeline

            logger.info("감정 분석 모델을 불러오는 중: %s", self.model_name)
            self._pipeline = pipeline(
                task="sentiment-analysis",
                model=self.model_name,
                tokenizer=self.model_name,
                device=self.device,
            )
        except Exception as exc:
            raise RuntimeError(
                "감정 분석 모델을 불러오지 못했습니다. "
                "requirements 설치 및 인터넷 연결을 확인해 주세요. "
                f"모델: {self.model_name}"
            ) from exc

    @staticmethod
    def _invalid_result() -> dict[str, Any]:
        """빈 리뷰에 대한 결과. 입력 순서를 유지하기 위해 결과를 생략하지 않습니다."""
        return {
            "sentiment": "분석불가",
            "label": "unavailable",
            "score": 0.0,
            "positive_score": 0.0,
            "negative_score": 0.0,
        }

    def _normalize_model_label(self, label: str) -> Optional[str]:
        """모델 출력 라벨을 positive 또는 negative로 통일합니다."""
        normalized = str(label).strip().lower()
        if "positive" in normalized or normalized in {"pos", "긍정"}:
            return "positive"
        if "negative" in normalized or normalized in {"neg", "부정"}:
            return "negative"

        # 모델 설정에 LABEL_0 같은 이름만 있는 경우 id2label을 확인합니다.
        match = re.fullmatch(r"label_(\d+)", normalized)
        if match and self._pipeline is not None:
            model = getattr(self._pipeline, "model", None)
            config = getattr(model, "config", None)
            id2label = getattr(config, "id2label", {}) or {}
            class_id = int(match.group(1))
            mapped = id2label.get(class_id, id2label.get(str(class_id), ""))
            mapped = str(mapped).strip().lower()
            if "positive" in mapped or mapped in {"pos", "긍정"}:
                return "positive"
            if "negative" in mapped or mapped in {"neg", "부정"}:
                return "negative"

        return None

    @staticmethod
    def _normalize_batch_output(raw_output: Any, expected_count: int) -> list[list[dict[str, Any]]]:
        """Transformers 버전별 출력 모양을 리뷰별 점수 목록으로 통일합니다."""
        if expected_count == 0:
            return []
        if not isinstance(raw_output, list):
            raise RuntimeError("모델의 감정 분석 결과 형식이 예상과 다릅니다.")

        # 입력이 1개이면 [ {label, score}, ... ] 형태가 반환될 수 있습니다.
        if expected_count == 1 and (not raw_output or isinstance(raw_output[0], dict)):
            return [raw_output]

        # 일부 pipeline 설정에서 리뷰별 최상위 결과만 반환되는 경우도 처리합니다.
        if raw_output and isinstance(raw_output[0], dict):
            return [[item] for item in raw_output]

        if len(raw_output) != expected_count:
            raise RuntimeError(
                f"모델 결과 개수({len(raw_output)})와 입력 리뷰 개수({expected_count})가 다릅니다."
            )

        return raw_output

    def _convert_prediction(self, predictions: list[dict[str, Any]]) -> dict[str, Any]:
        """한 리뷰의 클래스별 점수를 프로젝트 공통 반환 형식으로 바꿉니다."""
        scores = {"positive": 0.0, "negative": 0.0}

        for item in predictions:
            if not isinstance(item, dict) or "label" not in item or "score" not in item:
                continue
            normalized_label = self._normalize_model_label(str(item["label"]))
            if normalized_label is not None:
                scores[normalized_label] = float(item["score"])

        positive_score = scores["positive"]
        negative_score = scores["negative"]

        # 두 라벨 점수를 모두 받지 못한 경우에는 잘못된 결과를 조용히 반환하지 않습니다.
        if positive_score == 0.0 and negative_score == 0.0:
            raise RuntimeError(
                "모델 출력에서 긍정·부정 라벨을 확인하지 못했습니다. "
                "모델의 id2label 설정을 확인해 주세요."
            )

        is_positive = positive_score >= negative_score
        label = "positive" if is_positive else "negative"
        sentiment = "긍정" if is_positive else "부정"
        confidence = max(positive_score, negative_score)

        return {
            "sentiment": sentiment,
            "label": label,
            "score": round(confidence, 4),
            "positive_score": round(positive_score, 4),
            "negative_score": round(negative_score, 4),
        }

    def analyze(self, text: Optional[str]) -> dict[str, Any]:
        """리뷰 한 개를 분석합니다."""
        return self.analyze_many([text])[0]

    def analyze_many(
        self,
        texts: Iterable[Optional[str]],
        batch_size: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """여러 리뷰를 한 번에 분석하고 입력 순서대로 결과를 반환합니다.

        None 또는 공백 문자열은 '분석불가'로 반환하며, 나머지 리뷰는
        Hugging Face pipeline의 batch 처리를 이용해 분석합니다.
        """
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts에는 리뷰 문자열 하나가 아닌 리뷰 목록을 전달해 주세요.")

        try:
            review_list = list(texts)
        except TypeError as exc:
            raise TypeError("texts는 리뷰들을 담은 반복 가능한 자료형이어야 합니다.") from exc

        results: list[Optional[dict[str, Any]]] = [None] * len(review_list)
        valid_texts: list[str] = []
        valid_indices: list[int] = []

        for index, text in enumerate(review_list):
            if text is None:
                results[index] = self._invalid_result()
                continue
            if not isinstance(text, str):
                raise TypeError(f"{index}번째 리뷰는 문자열이어야 합니다.")
            cleaned_text = text.strip()
            if not cleaned_text:
                results[index] = self._invalid_result()
                continue
            valid_texts.append(cleaned_text)
            valid_indices.append(index)

        if valid_texts:
            self._load_model()
            current_batch_size = batch_size if batch_size is not None else self.batch_size
            if current_batch_size <= 0:
                raise ValueError("batch_size는 1 이상의 정수여야 합니다.")

            try:
                raw_output = self._pipeline(
                    valid_texts,
                    batch_size=current_batch_size,
                    truncation=True,
                    max_length=self.max_length,
                    top_k=None,  # 긍정·부정 두 클래스의 점수를 모두 받습니다.
                )
                normalized_output = self._normalize_batch_output(raw_output, len(valid_texts))
            except Exception as exc:
                raise RuntimeError("리뷰 감정 분석 중 오류가 발생했습니다.") from exc

            for original_index, prediction in zip(valid_indices, normalized_output):
                results[original_index] = self._convert_prediction(prediction)

        # 위에서 모든 입력 위치에 결과를 넣으므로 None은 남지 않습니다.
        return [result if result is not None else self._invalid_result() for result in results]


_default_analyzer: Optional[SentimentAnalyzer] = None


def get_default_analyzer() -> SentimentAnalyzer:
    """프로젝트 전체에서 재사용할 기본 분석기를 반환합니다."""
    global _default_analyzer
    if _default_analyzer is None:
        _default_analyzer = SentimentAnalyzer()
    return _default_analyzer


def analyze_sentiment(text: Optional[str]) -> dict[str, Any]:
    """기본 분석기로 리뷰 한 개를 분석하는 간편 함수."""
    return get_default_analyzer().analyze(text)


def analyze_sentiments(
    texts: Iterable[Optional[str]],
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """기본 분석기로 여러 리뷰를 분석하는 간편 함수."""
    return get_default_analyzer().analyze_many(texts, batch_size=batch_size)
