import logging
import sys
from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.classifier.neural_net import MODEL_PATH, WEIGHTS_PATH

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
