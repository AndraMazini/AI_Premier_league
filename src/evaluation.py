"""Metrik evaluasi probabilitas untuk klasifikasi 1X2.

Dipakai oleh backtest dan eksperimen Phase 2 agar definisi metrik konsisten.
"""

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

LABELS = ["A", "D", "H"]


def evaluate_probabilities(target, probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = np.clip(probabilities, 1e-6, 1.0)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)

    target = np.asarray(target)
    predictions = np.array(LABELS)[np.argmax(probabilities, axis=1)]

    onehot = np.zeros_like(probabilities)
    for index, label in enumerate(target):
        onehot[index, LABELS.index(label)] = 1.0

    confidences = probabilities.max(axis=1)
    correct = (predictions == target).astype(float)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0

    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (confidences > lower) & (confidences <= upper)

        if mask.any():
            ece += mask.mean() * abs(
                correct[mask].mean() - confidences[mask].mean()
            )

    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision_macro": float(
            precision_score(
                target, predictions, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                target, predictions, average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(target, predictions, average="macro", zero_division=0)
        ),
        "log_loss": float(log_loss(target, probabilities, labels=LABELS)),
        "brier": float(
            np.mean(np.sum((probabilities - onehot) ** 2, axis=1))
        ),
        "ece": float(ece),
        "draw_f1": float(
            f1_score(
                target,
                predictions,
                labels=["D"],
                average="macro",
                zero_division=0,
            )
        ),
        "draw_recall": float(
            recall_score(
                target,
                predictions,
                labels=["D"],
                average="macro",
                zero_division=0,
            )
        ),
    }


def paired_bootstrap(
    target,
    probs_a,
    probs_b,
    metric,
    n_boot=500,
    random_state=42,
):
    """Uji beda metrik dengan resampling berpasangan pada laga yang sama."""
    rng = np.random.default_rng(random_state)
    target = np.asarray(target)
    count = len(target)
    differences = []

    for _ in range(n_boot):
        indices = rng.integers(0, count, count)
        sampled_target = target[indices]
        differences.append(
            evaluate_probabilities(
                sampled_target, probs_a[indices]
            )[metric]
            - evaluate_probabilities(
                sampled_target, probs_b[indices]
            )[metric]
        )

    differences = np.asarray(differences)
    lower, upper = np.percentile(differences, [2.5, 97.5])
    p_value = 2.0 * min(
        float(np.mean(differences <= 0.0)),
        float(np.mean(differences >= 0.0)),
    )

    return {
        "mean_diff": float(np.mean(differences)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "p_value": float(min(1.0, p_value)),
    }


def mcnemar_test(target, probs_a, probs_b):
    """McNemar exact test untuk akurasi dua model pada laga yang sama."""
    target = np.asarray(target)
    pred_a = np.array(LABELS)[np.argmax(probs_a, axis=1)]
    pred_b = np.array(LABELS)[np.argmax(probs_b, axis=1)]

    correct_a = pred_a == target
    correct_b = pred_b == target

    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    discordant = only_a + only_b

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = 2.0 * float(
            stats.binom.cdf(min(only_a, only_b), discordant, 0.5)
        )
        p_value = min(1.0, p_value)

    return {
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "p_value": p_value,
    }
