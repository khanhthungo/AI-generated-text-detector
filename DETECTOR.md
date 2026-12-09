# Spot the Bot detector (MVP)

Paste text, get a human-vs-AI verdict with a confidence score. Page: `/detect`
(no login).

## Flow

1. **Analyze** sends `POST /api/v1/detections/`. The text is saved, a pending run
   is created, and the API answers `202` with a `run_id`.
2. The classifier runs in a FastAPI background task, after the response.
3. **Get result** sends `GET /api/v1/detections/{run_id}`.

| Piece | Where |
| --- | --- |
| Router | `backend/app/api/routes/detections.py` |
| Controllers | `backend/app/controllers/detections.py` |
| Tables `submission`, `modelrun`, `modelresult` | `backend/app/models.py` |
| Model boundary | `backend/app/classifier/` |
| Page | `frontend/src/routes/detect.tsx` |

## Run it locally

Follow "Local Development" in [development.md](development.md), then open
<http://localhost:5173/detect>. Run the migrations step
(`uv run bash scripts/prestart.sh`) to create the new tables.

## The model

The team's TF-IDF neural network: 20,000 TF-IDF terms, dense layers of 128 and
64, one output. It follows "Experiment 1" in the team repo's
`05_neural_network_tfidf.ipynb`. That notebook saved no model, so this is a
retrained copy: validation macro-F1 0.9817 (the notebook reports 0.9819). It has
not been scored on the test split.

The app does not need TensorFlow. `classifier/neural_net.py` runs the exported
weights with NumPy; on the validation set its probabilities matched Keras to
within 0.000001, with no verdict changed.

A high score on HC3 does not mean it works on any text. In a few spot checks,
using text written by an AI assistant (not ChatGPT), it flagged a formal
paragraph as AI, but called a casual reply human with over 99% confidence. It
also gave confident verdicts on a three-word input and on three emoji, which
contain no terms it knows. It has not been spot-checked on fresh human writing.
Try your own samples before a demo.

**Swap models:** write a class with `name`, `version` and `predict(text)`, and
return it from `get_classifier()` in `backend/app/classifier/__init__.py`.
`modelrun` records which model produced each result.

**Retrain:** see the top of `backend/scripts/train_neural_net.py`.
`scikit-learn` is pinned because the saved vectorizer must be loaded by the
version that wrote it.

**Large file:** `nn_weights.npz` is about 9 MB. The `check-added-large-files`
pre-commit hook limits files to 500 KB, so it will reject this one until the hook
excludes it or the weights are stored elsewhere.

## Known limits

- Background tasks live in the web process. If it restarts mid-run, that run stays
  `pending` or `running`. A job queue would fix this.
- The endpoints are public with no rate limit.
- Submitted text is stored with no expiry.
