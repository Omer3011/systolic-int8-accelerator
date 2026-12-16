"""Phase 8: train a float MLP on scikit-learn's bundled 8x8 digits and quantize it to INT8.

Runs on the Windows Python (scikit-learn is not in the WSL venv). No download: the digits
dataset ships with scikit-learn. Writes
    results/mlp/mlp_digits.npz   integer parameters, float weights, the test split
    results/mlp/train.json       float and INT8-reference accuracy, quantization parameters
The RTL run (tb/mlp_accel.py, via tb/run_rtl.py -k mlp) reads the .npz.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model.mlp import float_forward, int8_forward, quantize  # noqa: E402

HIDDEN = 32


def main():
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.int64)                           # pixels 0..16
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    clf = MLPClassifier(hidden_layer_sizes=(HIDDEN,), activation="relu", alpha=1e-3,
                        max_iter=2000, random_state=0).fit(Xtr / 16, ytr)
    W1, W2 = clf.coefs_
    b1, b2 = clf.intercepts_
    hidden_max = float(np.maximum(Xtr / 16 @ W1 + b1, 0).max())
    q = quantize(W1, b1, W2, b2, hidden_max)

    acc_f = float((float_forward(Xte, W1, b1, W2, b2) == yte).mean())
    _, _, pred_q = int8_forward(Xte, q)
    acc_q = float((pred_q == yte).mean())
    acc_f_tr = float((float_forward(Xtr, W1, b1, W2, b2) == ytr).mean())
    acc_q_tr = float((int8_forward(Xtr, q)[2] == ytr).mean())

    out = ROOT / "results" / "mlp"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "mlp_digits.npz", Xte=Xte, yte=yte, W1=W1, b1=b1, W2=W2, b2=b2,
             **{k: q[k] for k in ("W1q", "b1q", "W2q", "b2q", "pp1")})
    mult, pre, post = (int(v) for v in q["pp1"])
    info = {
        "dataset": "sklearn load_digits (8x8, 1797 images), stratified 80/20 split, random_state=0",
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "network": f"64 -> {HIDDEN} (ReLU) -> 10, sklearn MLPClassifier, alpha=1e-3",
        "float_accuracy_test": acc_f, "int8_reference_accuracy_test": acc_q,
        "float_accuracy_train": acc_f_tr, "int8_reference_accuracy_train": acc_q_tr,
        "int8_float_prediction_agreement_test":
            float((pred_q == float_forward(Xte, W1, b1, W2, b2)).mean()),
        "s_w1": q["s_w1"], "s_w2": q["s_w2"], "s_h": q["s_h"],
        "layer1_postproc": {"mult": mult, "pre": pre, "post": post, "relu": True,
                            "effective_scale": mult / 2 ** (pre + post),
                            "target_scale": (1 / 16) * q["s_w1"] / q["s_h"],
                            "acc_bound": q["acc_bound"]},
        "b1q_range": [int(q["b1q"].min()), int(q["b1q"].max())],
        "b2q_range": [int(q["b2q"].min()), int(q["b2q"].max())],
        "sklearn": __import__("sklearn").__version__, "numpy": np.__version__,
    }
    (out / "train.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
