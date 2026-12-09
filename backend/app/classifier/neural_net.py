"""The team's TF-IDF neural network, run with NumPy.

The network was trained in Keras (see `scripts/train_neural_net.py`). It is only
three dense layers, so the app runs the exported weights itself instead of
depending on TensorFlow.
"""

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt

from app.classifier import Prediction

# ARTIFACT_DIR = Path(__file__).parent / "artifacts"
MOD_DIR = Path(__file__).parent / "mod"

# WEIGHTS_PATH = ARTIFACT_DIR / "nn_weights.npz"
# VECTORIZER_PATH: Path = ARTIFACT_DIR / "nn_vectorizer.joblib"
MODEL_PATH: Path = MOD_DIR / "model.keras"
WEIGHTS_PATH: Path = MOD_DIR / "weights.npz"
VECTORIZER_PATH: Path = MOD_DIR / "vectorizer.joblib"


# One (kernel, bias) pair per dense layer
Layers = list[tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]]


def normalize_text(text: str) -> str:
    """Match the cleaning applied to the training data."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def forward(features: Any, layers: Layers) -> npt.NDArray[np.float32]:
    """AI probability for each row: ReLU hidden layers, sigmoid output.

    `features` is a (rows, terms) dense or SciPy sparse matrix. Dropout only
    applies during training, so it does not appear here.
    """
    activations = features
    for index, (kernel, bias) in enumerate(layers):
        activations = activations @ kernel + bias
        if index < len(layers) - 1:
            activations = np.maximum(activations, 0)
    # Sigmoid written so large negative values cannot overflow
    probabilities = np.exp(-np.logaddexp(0, -activations))
    return np.asarray(probabilities, dtype=np.float32).ravel()


def load_layers(path: Path) -> Layers:
    with np.load(path) as data:
        count = len(data.files) // 2
        return [(data[f"kernel_{i}"], data[f"bias_{i}"]) for i in range(count)]


class TfidfNeuralNetClassifier:
    name = "tfidf-neural-net"

    def __init__(
        self,
        weights_path: Path = WEIGHTS_PATH,
        vectorizer_path: Path = VECTORIZER_PATH,
    ) -> None:
        digest = hashlib.sha256(weights_path.read_bytes())
        digest.update(vectorizer_path.read_bytes())
        self.version = digest.hexdigest()[:12]
        # A pickle can run code when loaded: only load files this repo produced.
        self._vectorizer = joblib.load(vectorizer_path)
        self._layers = load_layers(weights_path)

    def predict(self, text: str) -> Prediction:
        features = self._vectorizer.transform([normalize_text(text)])
        probability = forward(features.astype(np.float32), self._layers)[0]
        return Prediction(ai_probability=float(probability))
