"""The boundary between the web app and the model.

To swap models, write a class that satisfies `Classifier` and return it from
`get_classifier`. Nothing else in the app needs to change.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Protocol


@dataclass(frozen=True)
class Prediction:
    ai_probability: float

    @property
    def label(self) -> Literal["human", "ai"]:
        return "ai" if self.ai_probability >= 0.5 else "human"


class Classifier(Protocol):
    name: str
    version: str

    def predict(self, text: str) -> Prediction: ...


@lru_cache(maxsize=1)
def get_classifier() -> Classifier:
    from app.classifier.neural_net import TfidfNeuralNetClassifier

    return TfidfNeuralNetClassifier()
