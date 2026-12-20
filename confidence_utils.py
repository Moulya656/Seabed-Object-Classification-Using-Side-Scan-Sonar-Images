"""
confidence_utils.py
--------------------
Confidence & Uncertainty Estimation (Feature #6)
Unknown Object Detection (Feature #7)

Both features reuse the same softmax probabilities your model already
produces - no retraining needed.

USAGE:

    from confidence_utils import analyze_prediction

    result = analyze_prediction(probs, class_names=train_ds.classes)
    print(result)

    # result looks like:
    # {
    #   "predicted_class": "Ship",
    #   "confidence_pct": 87.3,
    #   "entropy": 0.42,
    #   "reliability": "Reliable",
    #   "is_unknown": False
    # }
"""

import numpy as np


def entropy(probs):
    """
    Shannon entropy of the probability distribution.
    Low entropy  -> model is decisive (probability mass concentrated on one class)
    High entropy -> model is confused / torn between multiple classes
    """
    probs = np.clip(probs, 1e-12, 1.0)  # avoid log(0)
    return float(-np.sum(probs * np.log(probs)))


def max_entropy(num_classes):
    """Entropy if the model were completely unsure (uniform distribution)."""
    return float(np.log(num_classes))


def analyze_prediction(probs, class_names,
                        confidence_threshold=0.70,
                        unknown_confidence_threshold=0.55):
    """
    probs: 1D numpy array / list of softmax probabilities (sums to 1)
    class_names: list of class names matching probs order
    confidence_threshold: top-1 probability must be at least this to be "Reliable"
    unknown_confidence_threshold: top-1 probability below this means the
                                   model is close to guessing randomly
                                   between classes -> flagged "Unknown"

    NOTE: with few classes (e.g. 2), entropy naturally stays fairly high
    even at strong confidence levels, so entropy is reported as a
    supporting statistic here but the Reliable/Needs Review and
    Unknown decisions are driven directly by confidence, which is more
    intuitive and doesn't unfairly penalize binary/few-class models.

    Returns a dictionary summarizing the prediction's trustworthiness.
    """
    probs = np.asarray(probs, dtype=float)
    class_idx = int(np.argmax(probs))
    confidence = float(probs[class_idx])

    h = entropy(probs)
    h_max = max_entropy(len(probs))
    entropy_ratio = h / h_max if h_max > 0 else 0.0

    # Decide "unknown object" - confidence close to a random guess between
    # classes means the model isn't confidently picking any known class.
    is_unknown = confidence < unknown_confidence_threshold

    # Decide reliability - based directly on confidence.
    if confidence >= confidence_threshold:
        reliability = "Reliable"
    else:
        reliability = "Needs Review"

    return {
        "predicted_class": class_names[class_idx] if not is_unknown else "Unknown / Unclassified",
        "raw_predicted_class": class_names[class_idx],
        "confidence_pct": round(confidence * 100, 1),
        "entropy": round(h, 3),
        "entropy_ratio": round(entropy_ratio, 3),
        "reliability": reliability,
        "is_unknown": is_unknown,
        "all_class_probs": {name: round(float(p) * 100, 1)
                             for name, p in zip(class_names, probs)}
    }


def predict_with_analysis(model, image_tensor, class_names, device):
    """
    Convenience wrapper: runs the model forward pass and returns the
    full confidence/uncertainty analysis in one call.

    image_tensor: preprocessed image tensor, shape (1, 3, 224, 224)
    """
    import torch
    model.eval()
    with torch.no_grad():
        output = model(image_tensor.to(device))
        probs = torch.softmax(output, dim=1)[0].cpu().numpy()
    return analyze_prediction(probs, class_names)