"""Retrain the team's TF-IDF neural network and export it for the app.

Follows "Experiment 1" in the team's `05_neural_network_tfidf.ipynb`, which saves
no model. TensorFlow is only needed here, not by the app. From `backend/`:

    uv run --no-project --python 3.13 --with tensorflow==2.21.0 \
        --with scikit-learn==1.9.1 --with "pandas>=2.3.3,<3" \
        python scripts/train_neural_net.py \
        --team-repo ../../Chewy-1A-spot-the-bot-detecting-ai-generated-text

The team repo supplies the frozen split. Only the validation split is scored; the
test split stays untouched.
"""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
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
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("train_neural_net")


def to_sparse_tensor(matrix):
    matrix = matrix.tocoo()
    return tf.sparse.reorder(
        tf.SparseTensor(
            indices=np.column_stack((matrix.row, matrix.col)),
            values=matrix.data.astype(np.float32),
            dense_shape=matrix.shape,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-repo", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.team_repo.resolve() / "src"))
    from spotbot.prepared import load_prepared_splits

    train_df, val_df, _ = load_prepared_splits()
    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    
    x_train = vectorizer.fit_transform(train_df["text"])
    x_val = vectorizer.transform(val_df["text"])

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights, strict=True)}

    tf.random.set_seed(42)
    model = keras.Sequential(
        [
            layers.Input(shape=(20000,), sparse=True),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    x_val_tensor = to_sparse_tensor(x_val)
    model.fit(
        to_sparse_tensor(x_train),
        y_train,
        validation_data=(x_val_tensor, y_val),
        epochs=20,
        batch_size=256,
        class_weight=class_weight,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
        ],
        verbose=2,
    )

    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH, compress=("xz", 6))
    arrays = {}
    dense = [layer for layer in model.layers if isinstance(layer, layers.Dense)]
    for index, layer in enumerate(dense):
        arrays[f"kernel_{index}"], arrays[f"bias_{index}"] = layer.get_weights()
    np.savez_compressed(WEIGHTS_PATH, **arrays)

    # Check the files the app will load, run the way the app runs them
    keras_probabilities = model.predict(x_val_tensor, verbose=0).ravel()
    app_probabilities = forward(
        joblib.load(VECTORIZER_PATH).transform(val_df["text"]).astype(np.float32),
        load_layers(WEIGHTS_PATH),
    )
    difference = float(np.max(np.abs(keras_probabilities - app_probabilities)))
    flips = int(((keras_probabilities >= 0.5) != (app_probabilities >= 0.5)).sum())
    logger.info(
        "largest Keras/NumPy difference=%.2e, verdicts differing=%d", difference, flips
    )
    if difference > 1e-4 or flips:
        raise SystemExit("NumPy export does not match Keras")

    predictions = (app_probabilities >= 0.5).astype(int)
    logger.info(
        "train=%d validation=%d tensorflow=%s",
        len(train_df),
        len(val_df),
        tf.__version__,
    )
    logger.info(
        "validation macro-F1=%.4f accuracy=%.4f",
        f1_score(y_val, predictions, average="macro"),
        accuracy_score(y_val, predictions),
    )
    for path in (WEIGHTS_PATH, VECTORIZER_PATH):
        logger.info("saved %s (%d KB)", path.name, path.stat().st_size // 1024)


if __name__ == "__main__":
    main()
