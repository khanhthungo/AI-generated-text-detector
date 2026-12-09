import logging
import sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.classifier.neural_net import (
    VECTORIZER_PATH,
    WEIGHTS_PATH,
    forward,
    load_layers,
    MODEL_PATH
)

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main() -> None:
    model = keras.models.load_model(MODEL_PATH, compile=False)
    
    arrays = {}
    dense = [layer for layer in model.layers if isinstance(layer, layers.Dense)]
    
    for i, layer in enumerate(dense):
        arrays[f"kernel_{i}"], arrays[f"bias_{i}"] = layer.get_weights()

    np.savez_compressed(WEIGHTS_PATH, **arrays)
    


if __name__ == "__main__":
    main()
