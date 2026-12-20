from flask import Flask, request, jsonify, render_template_string
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageDraw
import numpy as np
import matplotlib.cm as cm
import io
import base64

from ultralytics import YOLO
from gradcam import GradCAM
from confidence_utils import analyze_prediction

app = Flask(__name__)

# ── Config ───────────────────────────────────────────────────────────────
CLASS_NAMES = ['aircraft', 'ship']          # classification model classes
DETECT_MODEL_PATH = "best_sonar_model.pt"   # YOLO weights
CLASSIFY_MODEL_PATH = "best_model.pth"      # ResNet18 weights
BOX_COLOR = (0, 255, 157)                   # matches --accent2
DEFAULT_DETECT_CONF = 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load classification model ───────────────────────────────────────────
def load_classify_model():
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, len(CLASS_NAMES))
    m.load_state_dict(torch.load(CLASSIFY_MODEL_PATH, map_location=device))
    m = m.to(device)
    m.eval()
    return m

classify_model = load_classify_model()
gradcam_engine = GradCAM(classify_model, target_layer=classify_model.layer4[-1])

classify_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ── Load second classifier (EfficientNet-B0) — optional, skips gracefully
# ── if the weights file hasn't been trained/placed yet ────────────────────
EFFICIENTNET_MODEL_PATH = "best_efficientnet_model.pth"
effnet_model = None
try:
    import os as _os
    if _os.path.isfile(EFFICIENTNET_MODEL_PATH):
        effnet_model = models.efficientnet_b0(weights=None)
        in_features = effnet_model.classifier[1].in_features
        effnet_model.classifier[1] = nn.Linear(in_features, len(CLASS_NAMES))
        effnet_model.load_state_dict(torch.load(EFFICIENTNET_MODEL_PATH, map_location=device))
        effnet_model = effnet_model.to(device)
        effnet_model.eval()
        print("[dual-model] EfficientNet-B0 loaded — running alongside ResNet18.")
    else:
        print(f"[dual-model] Skipped: '{EFFICIENTNET_MODEL_PATH}' not found. "
              f"Run the EfficientNet training cell first to enable dual-model comparison.")
except Exception as e:
    print(f"[dual-model] Skipped due to error: {e}")

# ── Load detection model ────────────────────────────────────────────────
detect_model = YOLO(DETECT_MODEL_PATH)

# ── Build similarity search index (optional - skips gracefully if
# ── faiss isn't installed or the training folder isn't present) ──────────
CLASSIFY_TRAIN_DIR = "classified_dataset/train"  # update if your folder differs
faiss_index, faiss_paths, similarity_embed_model = None, None, None
try:
    import os
    from torchvision import datasets as tv_datasets
    from similarity_search import build_index, find_similar_image

    if os.path.isdir(CLASSIFY_TRAIN_DIR):
        _train_ds_for_similarity = tv_datasets.ImageFolder(CLASSIFY_TRAIN_DIR, classify_transform)
        faiss_index, faiss_paths, similarity_embed_model = build_index(
            classify_model, _train_ds_for_similarity, device
        )
    else:
        print(f"[similarity search] Skipped: folder '{CLASSIFY_TRAIN_DIR}' not found.")
except ImportError:
    print("[similarity search] Skipped: install faiss-cpu to enable this feature.")
except Exception as e:
    print(f"[similarity search] Skipped due to error: {e}")


# ── Helpers ──────────────────────────────────────────────────────────────
def image_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_gradcam_overlay(original_img: Image.Image, heatmap: np.ndarray) -> Image.Image:
    """Blend a Grad-CAM heatmap onto the original image without needing matplotlib's GUI."""
    heatmap_resized = Image.fromarray((heatmap * 255).astype("uint8")).resize(
        original_img.size, resample=Image.BILINEAR
    )
    heatmap_arr = np.array(heatmap_resized) / 255.0
    colored = (cm.jet(heatmap_arr)[:, :, :3] * 255).astype("uint8")  # drop alpha channel
    colored_img = Image.fromarray(colored).convert("RGB")
    overlay = Image.blend(original_img.convert("RGB"), colored_img, alpha=0.45)
    return overlay


def draw_green_boxes(image: Image.Image, result):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    detections = []

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_name = result.names[int(box.cls)]
        conf_score = float(box.conf)
        label = f"{cls_name} {conf_score*100:.0f}%"

        draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=3)
        text_w = draw.textlength(label)
        draw.rectangle([x1, max(y1 - 20, 0), x1 + text_w + 8, y1], fill=BOX_COLOR)
        draw.text((x1 + 4, max(y1 - 19, 1)), label, fill=(2, 11, 18))

        detections.append({
            "class": cls_name,
            "confidence": round(conf_score, 4),
            "box": [round(x1), round(y1), round(x2), round(y2)],
        })

    return annotated, detections


def classify_crop(crop_img: Image.Image):
    """Runs the classifier + Grad-CAM on a single cropped detection region."""
    tensor = classify_transform(crop_img).unsqueeze(0).to(device)
    heatmap, class_idx, probs = gradcam_engine.generate(tensor)
    overlay = make_gradcam_overlay(crop_img, heatmap)
    analysis = analyze_prediction(probs, CLASS_NAMES)
    return analysis, overlay


def classify_with_efficientnet(crop_img: Image.Image):
    """Runs EfficientNet-B0 alone (no Grad-CAM) on a cropped region. Returns
    None if the second model wasn't loaded (weights file not found)."""
    if effnet_model is None:
        return None
    tensor = classify_transform(crop_img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = effnet_model(tensor)
        probs = torch.softmax(output, dim=1)[0].cpu().numpy()
    return analyze_prediction(probs, CLASS_NAMES)


def get_dual_model_comparison(resnet_analysis, efficientnet_analysis):
    """
    Compares the two independently trained classifiers' results and picks
    a 'winner' by confidence - the model that's more sure about its
    prediction. Returns None if the second model isn't available.
    """
    if efficientnet_analysis is None:
        return None

    resnet_conf = resnet_analysis['confidence_pct']
    effnet_conf = efficientnet_analysis['confidence_pct']
    winner = "resnet18" if resnet_conf >= effnet_conf else "efficientnet_b0"
    agree = resnet_analysis['raw_predicted_class'] == efficientnet_analysis['raw_predicted_class']

    return {
        "resnet18": {
            "predicted_class": resnet_analysis['raw_predicted_class'],
            "confidence_pct": resnet_conf,
            "reliability": resnet_analysis['reliability'],
        },
        "efficientnet_b0": {
            "predicted_class": efficientnet_analysis['raw_predicted_class'],
            "confidence_pct": effnet_conf,
            "reliability": efficientnet_analysis['reliability'],
        },
        "winner": winner,
        "agree": agree,
    }


def estimate_size_summary(width_px, height_px, image_width, image_height):
    """
    Pixel-based size & shape estimate (Feature: Object Size Estimation).

    NOTE: This gives relative/pixel measurements only, NOT real-world
    meters - that would require sonar-specific calibration data
    (altitude above seafloor, range resolution) which isn't available
    from the image alone.
    """
    long_side = max(width_px, height_px)
    short_side = max(min(width_px, height_px), 1)  # avoid div-by-zero
    aspect_ratio = round(long_side / short_side, 2)

    area_pct = round((width_px * height_px) / (image_width * image_height) * 100, 1)

    if aspect_ratio >= 2.5:
        shape_desc = "long and narrow — consistent with an elongated hull or fuselage shape"
    elif aspect_ratio >= 1.5:
        shape_desc = "moderately elongated"
    else:
        shape_desc = "compact / roughly symmetrical"

    if area_pct >= 15:
        size_desc = "occupies a large portion of the frame — likely a close/large object"
    elif area_pct >= 5:
        size_desc = "medium-sized relative to the frame"
    else:
        size_desc = "small relative to the frame — possibly distant or a smaller object"

    summary = (f"Bounding box: {width_px}×{height_px}px, aspect ratio {aspect_ratio}:1 "
               f"({shape_desc}). {size_desc.capitalize()}.")

    return {
        "width_px": width_px,
        "height_px": height_px,
        "aspect_ratio": aspect_ratio,
        "area_pct_of_frame": area_pct,
        "summary": summary,
    }


def generate_object_summary(object_num, cls_result, size_info, detect_conf):
    """
    Combines classification + confidence + reliability + shape/size into
    one readable 2-3 sentence summary for a single detected object.
    """
    predicted_class = cls_result['raw_predicted_class']
    conf_pct = cls_result['confidence_pct']
    reliability = cls_result['reliability']
    is_unknown = cls_result['is_unknown']

    if is_unknown:
        line1 = (f"Object {object_num}: The model could not confidently classify this "
                 f"object (closest guess: {predicted_class} at {conf_pct}%) — "
                 f"recommended for manual review.")
    else:
        certainty_word = "confidently" if reliability == "Reliable" else "tentatively"
        line1 = (f"Object {object_num}: {certainty_word.capitalize()} identified as "
                 f"{predicted_class.upper()} with {conf_pct}% classification confidence "
                 f"(detection confidence {round(detect_conf * 100, 1)}%).")

    long_side = max(size_info["width_px"], size_info["height_px"])
    short_side = max(min(size_info["width_px"], size_info["height_px"]), 1)
    ratio = size_info["aspect_ratio"]
    shape_word = "elongated" if ratio >= 2.5 else ("moderately elongated" if ratio >= 1.5 else "compact")

    line2 = (f"Its shape is {shape_word} (aspect ratio {ratio}:1, "
              f"{size_info['width_px']}×{size_info['height_px']}px) and it covers "
              f"{size_info['area_pct_of_frame']}% of the frame.")

    return f"{line1} {line2}"


def get_similar_images(crop_img: Image.Image, top_k=3):
    """
    Looks up the most visually similar training images for a cropped
    object, returning them as base64 thumbnails ready for the frontend.
    Returns an empty list gracefully if the similarity index wasn't built.
    """
    if faiss_index is None:
        return []

    from similarity_search import find_similar_image
    matched_paths, scores = find_similar_image(
        crop_img, faiss_index, faiss_paths, similarity_embed_model, device, top_k=top_k
    )

    results = []
    for path, score in zip(matched_paths, scores):
        try:
            thumb = Image.open(path).convert("RGB")
            thumb.thumbnail((200, 200))
            results.append({
                "similarity_pct": score,
                "image": image_to_base64(thumb),
            })
        except Exception:
            continue  # skip any file that can't be opened, don't break the whole request

    return results


# Maps YOLO's detection class vocabulary onto the classifier's 2-class
# vocabulary, so the two models' guesses can be compared. Classes with
# no equivalent (e.g. "Fish", "Other") simply have no comparison made.
DETECTION_TO_CLASSIFIER_MAP = {
    "aircraft": "aircraft",
    "ship": "ship",
    "shipwreck": "ship",
    "boat": "ship",
}


def check_model_agreement(detect_cls, classify_cls):
    """
    Compares YOLO's own class guess against the classifier's guess for
    the same object. Returns a dict describing whether the two
    independent models agree - a second, free "vote" of confidence
    since no new training is needed to get this.
    """
    normalized_detect_cls = DETECTION_TO_CLASSIFIER_MAP.get(detect_cls.strip().lower())

    if normalized_detect_cls is None:
        return {
            "comparable": False,
            "agree": None,
            "note": f"YOLO's '{detect_cls}' has no equivalent in the classifier's "
                    f"known classes, so cross-model agreement can't be checked here.",
        }

    agree = normalized_detect_cls == classify_cls.strip().lower()
    return {
        "comparable": True,
        "agree": agree,
        "note": ("Both models independently agree on this object." if agree
                  else f"Models disagree: detector suggests '{detect_cls}', "
                       f"classifier suggests '{classify_cls}'. Treat with extra caution."),
    }


def draw_combined_boxes(image: Image.Image, result):
    """
    Detect → crop each box → classify the crop → Grad-CAM the crop → estimate size.
    Draws boxes labeled with the CLASSIFIER's decision (not just YOLO's
    raw class name), so both models are judging the same isolated region.
    """
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    combined_results = []

    for obj_index, box in enumerate(result.boxes, start=1):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detect_conf = float(box.conf)
        detect_cls = result.names[int(box.cls)]

        width_px = round(x2 - x1)
        height_px = round(y2 - y1)
        size_info = estimate_size_summary(width_px, height_px, image.width, image.height)

        # Crop with a small margin so the classifier sees a little context
        pad = 10
        crop_box = (
            max(0, x1 - pad), max(0, y1 - pad),
            min(image.width, x2 + pad), min(image.height, y2 + pad)
        )
        crop = image.crop(crop_box)
        cls_result, gradcam_overlay = classify_crop(crop)
        efficientnet_analysis = classify_with_efficientnet(crop)
        dual_model = get_dual_model_comparison(cls_result, efficientnet_analysis)

        object_summary = generate_object_summary(obj_index, cls_result, size_info, detect_conf)
        similar_images = get_similar_images(crop, top_k=3)
        agreement = check_model_agreement(detect_cls, cls_result['raw_predicted_class'])

        # If both independent models agree, that's a meaningful trust signal -
        # upgrade "Needs Review" to "Reliable" only when genuinely corroborated,
        # never downgrade a model that was already confident.
        effective_reliability = cls_result['reliability']
        if agreement['comparable'] and agreement['agree'] and effective_reliability == 'Needs Review':
            effective_reliability = 'Reliable (cross-verified)'
        elif agreement['comparable'] and not agreement['agree']:
            effective_reliability = 'Needs Review'  # models disagree - always flag, even if one was confident

        label = f"{cls_result['raw_predicted_class']} {cls_result['confidence_pct']:.0f}%"

        draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=3)
        text_w = draw.textlength(label)
        draw.rectangle([x1, max(y1 - 20, 0), x1 + text_w + 8, y1], fill=BOX_COLOR)
        draw.text((x1 + 4, max(y1 - 19, 1)), label, fill=(2, 11, 18))

        combined_results.append({
            "box": [round(x1), round(y1), round(x2), round(y2)],
            "detection_class": detect_cls,
            "detection_confidence": round(detect_conf, 4),
            "classification_class": cls_result['raw_predicted_class'],
            "classification_confidence": round(cls_result['confidence_pct'] / 100, 4),
            "reliability": effective_reliability,
            "is_unknown": cls_result['is_unknown'],
            "gradcam_image": image_to_base64(gradcam_overlay),
            "size": size_info,
            "object_summary": object_summary,
            "similar_images": similar_images,
            "agreement": agreement,
            "dual_model": dual_model,
        })

    return annotated, combined_results




# ── HTML Frontend ────────────────────────────────────────────────────────
HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Side-Scan-Sonar — Seabed Analysis System</title>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=IBM+Plex+Mono:wght@300;400;600&display=swap" rel="stylesheet"/>
<style>
  :root {
    --bg: #020b12;
    --surface: #071724;
    --panel: #0c2235;
    --accent: #00d4ff;
    --accent2: #00ff9d;
    --warn: #ff6b35;
    --text: #c8e8f0;
    --muted: #4a7a8a;
    --border: #0e3a52;
  }

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'IBM Plex Mono', monospace;
    min-height: 100vh;
    overflow-x: hidden;
  }

  body::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
      linear-gradient(rgba(0,212,255,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,212,255,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
  }

  .sonar-pulse {
    position: fixed;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 600px;
    height: 600px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(0,212,255,0.04) 0%, transparent 70%);
    animation: pulse 4s ease-in-out infinite;
    pointer-events: none;
    z-index: 0;
  }

  @keyframes pulse {
    0%, 100% { transform: translate(-50%, -50%) scale(1); opacity: 0.5; }
    50% { transform: translate(-50%, -50%) scale(1.3); opacity: 1; }
  }

  .container {
    position: relative;
    z-index: 1;
    max-width: 900px;
    margin: 0 auto;
    padding: 40px 20px;
  }

  header { text-align: center; margin-bottom: 30px; }

  .logo-line {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 16px;
    margin-bottom: 12px;
  }

  .sonar-icon {
    width: 48px;
    height: 48px;
    border: 2px solid var(--accent);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    animation: rotate 8s linear infinite;
  }

  @keyframes rotate {
    from { box-shadow: 0 0 0 0 rgba(0,212,255,0.4), 0 0 20px rgba(0,212,255,0.1); }
    50% { box-shadow: 0 0 0 10px rgba(0,212,255,0), 0 0 30px rgba(0,212,255,0.2); }
    to { box-shadow: 0 0 0 0 rgba(0,212,255,0), 0 0 20px rgba(0,212,255,0.1); }
  }

  .sonar-icon::before {
    content: '';
    position: absolute;
    width: 2px;
    height: 50%;
    background: var(--accent);
    bottom: 50%;
    left: 50%;
    transform-origin: bottom center;
    animation: sweep 3s linear infinite;
  }

  @keyframes sweep { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }

  h1 {
    font-family: 'Orbitron', monospace;
    font-size: clamp(1.6rem, 4vw, 2.6rem);
    font-weight: 900;
    letter-spacing: 0.15em;
    color: var(--accent);
    text-shadow: 0 0 30px rgba(0,212,255,0.5);
  }

  .subtitle {
    font-size: 0.75rem;
    color: var(--muted);
    letter-spacing: 0.3em;
    text-transform: uppercase;
    margin-top: 8px;
  }

  .status-bar {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 24px;
    margin-top: 20px;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    color: var(--muted);
  }

  .status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent2);
    display: inline-block;
    margin-right: 6px;
    animation: blink 2s ease-in-out infinite;
  }

  @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0.2; } }

  .tab-bar { display: flex; gap: 10px; margin-bottom: 30px; }

  .tab-btn {
    flex: 1;
    padding: 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--muted);
    font-family: 'Orbitron', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    cursor: pointer;
    border-radius: 4px;
    transition: all 0.25s ease;
  }

  .tab-btn.active {
    color: var(--bg);
    background: var(--accent);
    border-color: var(--accent);
    box-shadow: 0 0 20px rgba(0,212,255,0.3);
  }

  .mode-section { display: none; }
  .mode-section.active { display: block; }

  .upload-zone {
    border: 1px solid var(--border);
    border-radius: 4px;
    background: var(--surface);
    padding: 50px 30px;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
    margin-bottom: 30px;
  }

  .upload-zone::before {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(135deg, rgba(0,212,255,0.03) 0%, transparent 50%);
    pointer-events: none;
  }

  .upload-zone:hover, .upload-zone.drag-over {
    border-color: var(--accent);
    background: var(--panel);
    box-shadow: 0 0 30px rgba(0,212,255,0.1), inset 0 0 30px rgba(0,212,255,0.03);
  }

  .upload-zone.drag-over { border-style: dashed; }

  .upload-title {
    font-family: 'Orbitron', monospace;
    font-size: 0.9rem;
    letter-spacing: 0.15em;
    color: var(--accent);
    margin-bottom: 8px;
  }

  .upload-sub { font-size: 0.7rem; color: var(--muted); letter-spacing: 0.1em; }

  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-bottom: 30px;
  }

  @media (max-width: 600px) { .grid { grid-template-columns: 1fr; } }

  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    overflow: hidden;
  }

  .panel-header {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 10px 16px;
    font-size: 0.65rem;
    letter-spacing: 0.25em;
    color: var(--muted);
    text-transform: uppercase;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .panel-header span { color: var(--accent); }

  .panel-body { padding: 20px; }

  img.preview-img {
    width: 100%;
    aspect-ratio: 1;
    object-fit: cover;
    display: none;
    border-radius: 2px;
    filter: brightness(0.9) contrast(1.1);
  }

  .preview-placeholder {
    aspect-ratio: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--muted);
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    border: 1px dashed var(--border);
    border-radius: 2px;
  }

  .result-class {
    font-family: 'Orbitron', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--accent2);
    text-shadow: 0 0 20px rgba(0,255,157,0.4);
    margin-bottom: 8px;
  }

  .badge {
    display: inline-block;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 3px;
    margin-bottom: 16px;
  }

  .badge.reliable { background: rgba(0,255,157,0.15); color: var(--accent2); border: 1px solid var(--accent2); }
  .badge.review { background: rgba(255,107,53,0.15); color: var(--warn); border: 1px solid var(--warn); }

  .bar-row { margin-bottom: 14px; }

  .bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    color: var(--muted);
    margin-bottom: 5px;
    text-transform: uppercase;
  }

  .bar-label .val { color: var(--text); }

  .bar-track {
    height: 4px;
    background: var(--panel);
    border-radius: 2px;
    overflow: hidden;
  }

  .bar-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 1s cubic-bezier(0.4, 0, 0.2, 1);
    width: 0%;
  }

  .bar-fill.primary { background: linear-gradient(90deg, var(--accent), var(--accent2)); }
  .bar-fill.secondary { background: var(--muted); }

  .gradcam-panel { margin-top: 20px; }
  .gradcam-panel img { width: 100%; border-radius: 2px; display: none; }

  .detection-summary {
    font-family: 'Orbitron', monospace;
    font-size: 1.1rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--accent2);
    text-shadow: 0 0 20px rgba(0,255,157,0.4);
    margin-bottom: 16px;
  }

  .detection-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
  }

  .detection-row:last-child { border-bottom: none; }
  .detection-row .cls { font-size: 0.8rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--text); }
  .detection-row .conf { font-family: 'Orbitron', monospace; font-size: 0.85rem; color: var(--accent); }

  .threshold-block { margin-bottom: 20px; }

  .btn-scan {
    width: 100%;
    padding: 16px;
    background: transparent;
    border: 1px solid var(--accent);
    color: var(--accent);
    font-family: 'Orbitron', monospace;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    cursor: pointer;
    border-radius: 4px;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
  }

  .btn-scan::before {
    content: '';
    position: absolute;
    inset: 0;
    background: var(--accent);
    transform: translateX(-100%);
    transition: transform 0.3s ease;
    z-index: -1;
  }

  .btn-scan:hover { color: var(--bg); }
  .btn-scan:hover::before { transform: translateX(0); }
  .btn-scan:disabled { opacity: 0.4; cursor: not-allowed; }
  .btn-scan:disabled::before { transform: translateX(-100%); }
  .btn-scan:disabled:hover { color: var(--accent); }

  .btn-download {
    width: 100%;
    padding: 14px;
    background: transparent;
    border: 1px solid var(--accent2);
    color: var(--accent2);
    font-family: 'Orbitron', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    cursor: pointer;
    border-radius: 4px;
    transition: all 0.3s ease;
    margin-top: 12px;
    display: none;
  }

  .btn-download:hover {
    background: var(--accent2);
    color: var(--bg);
    box-shadow: 0 0 20px rgba(0,255,157,0.3);
  }

  .scanning { text-align: center; padding: 30px; display: none; }

  .scan-ring {
    width: 60px;
    height: 60px;
    border: 2px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 1s linear infinite;
    margin: 0 auto 16px;
  }

  @keyframes spin { to { transform: rotate(360deg); } }

  .scan-text { font-size: 0.65rem; letter-spacing: 0.3em; color: var(--muted); text-transform: uppercase; }

  .result-empty { text-align: center; color: var(--muted); font-size: 0.7rem; letter-spacing: 0.15em; padding: 30px 0; }

  .error-msg {
    color: var(--warn);
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-align: center;
    padding: 10px;
    display: none;
  }
</style>
</head>
<body>
<div class="sonar-pulse"></div>
<div class="container">

  <header>
    <div class="logo-line">
      <div class="sonar-icon"></div>
      <h1>Side Scan Sonar Images</h1>
    </div>
    <p class="subtitle">Seabed Object Analysis System</p>
    <div class="status-bar">
      <span><span class="status-dot"></span>MODELS ONLINE</span>
    </div>
  </header>

  <div class="tab-bar">
    <button class="tab-btn active" id="tabClassifyBtn" onclick="switchTab('classify')">Classify</button>
    <button class="tab-btn" id="tabDetectBtn" onclick="switchTab('detect')">Detect</button>
    <button class="tab-btn" id="tabCombinedBtn" onclick="switchTab('combined')">Combined</button>
  </div>

  <!-- ══════════════════ CLASSIFY MODE ══════════════════ -->
  <div class="mode-section active" id="classifySection">

    <div class="upload-zone" id="dropZoneClassify" onclick="document.getElementById('fileInputClassify').click()">
      <div class="upload-title">Drop Sonar Image Here</div>
      <div class="upload-sub">or click to browse · JPG / PNG supported</div>
      <input type="file" id="fileInputClassify" accept="image/*" style="display:none;"/>
    </div>

    <div class="grid" id="classifyGrid" style="display:none;">
      <div class="panel">
        <div class="panel-header">📡 <span>SONAR INPUT</span></div>
        <div class="panel-body" style="padding:12px;">
          <img class="preview-img" id="previewImgClassify" alt="Sonar preview"/>
          <div class="preview-placeholder" id="previewPlaceholderClassify">AWAITING IMAGE</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">🎯 <span>CLASSIFICATION RESULT</span></div>
        <div class="panel-body">
          <div class="scanning" id="scanningClassify">
            <div class="scan-ring"></div>
            <div class="scan-text">Analyzing sonar signature...</div>
          </div>
          <div id="resultContentClassify">
            <div class="result-empty">Run classification to see results</div>
          </div>
          <div class="error-msg" id="errorMsgClassify">Classification failed. Check model file.</div>
        </div>
      </div>
    </div>

    <div class="panel gradcam-panel" id="gradcamPanel" style="display:none;">
      <div class="panel-header">🔍 <span>GRAD-CAM EXPLAINABILITY</span></div>
      <div class="panel-body">
        <img id="gradcamImg" alt="Grad-CAM heatmap"/>
        <div style="font-size:0.65rem; color:var(--muted); margin-top:10px; letter-spacing:0.05em;">
          Highlighted regions show what the model focused on to make its decision.
        </div>
      </div>
    </div>

    <div class="panel gradcam-panel" id="dualModelPanel" style="display:none;">
      <div class="panel-header">⚖️ <span>DUAL-MODEL COMPARISON</span></div>
      <div class="panel-body" id="dualModelContent"></div>
    </div>

    <button class="btn-scan" id="scanBtnClassify" onclick="classify()" disabled style="margin-top:20px;">
      ⬡ &nbsp; INITIATE SCAN
    </button>
    <button class="btn-download" id="downloadBtnClassify" onclick="downloadClassifyReport()">
      📄 &nbsp; DOWNLOAD REPORT
    </button>
  </div>

  <!-- ══════════════════ DETECT MODE ══════════════════ -->
  <div class="mode-section" id="detectSection">

    <div class="upload-zone" id="dropZoneDetect" onclick="document.getElementById('fileInputDetect').click()">
      <div class="upload-title">Drop Sonar Image Here</div>
      <div class="upload-sub">or click to browse · JPG / PNG supported</div>
      <input type="file" id="fileInputDetect" accept="image/*" style="display:none;"/>
    </div>

    <div class="panel threshold-block" id="thresholdPanel" style="display:none;">
      <div class="panel-header">⚙ <span>CONFIDENCE THRESHOLD</span></div>
      <div class="panel-body">
        <div class="bar-label">
          <span>Sensitivity</span>
          <span class="val" id="thresholdVal">50%</span>
        </div>
        <input type="range" id="thresholdSlider" min="10" max="90" value="50" step="5" style="width:100%; accent-color: var(--accent);"/>
        <div style="font-size:0.65rem; color:var(--muted); margin-top:10px; letter-spacing:0.05em;">
          Lower = detects more objects, but less certain. Higher = only very confident detections.
        </div>
      </div>
    </div>

    <div class="grid" id="detectGrid" style="display:none;">
      <div class="panel">
        <div class="panel-header">📡 <span>SONAR INPUT</span></div>
        <div class="panel-body" style="padding:12px;">
          <img class="preview-img" id="previewImgDetect" alt="Sonar preview"/>
          <img class="preview-img" id="resultImgDetect" alt="Detection result"/>
          <div class="preview-placeholder" id="previewPlaceholderDetect">AWAITING IMAGE</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">🎯 <span>DETECTION RESULT</span></div>
        <div class="panel-body">
          <div class="scanning" id="scanningDetect">
            <div class="scan-ring"></div>
            <div class="scan-text">Scanning for objects...</div>
          </div>
          <div id="resultContentDetect">
            <div class="result-empty">Run detection to see results</div>
          </div>
          <div class="error-msg" id="errorMsgDetect">Detection failed. Check model file.</div>
        </div>
      </div>
    </div>

    <button class="btn-scan" id="scanBtnDetect" onclick="detect()" disabled>
      ⬡ &nbsp; INITIATE SCAN
    </button>
  </div>

  <!-- ══════════════════ COMBINED MODE ══════════════════ -->
  <div class="mode-section" id="combinedSection">
    <div style="font-size:0.65rem; color:var(--muted); letter-spacing:0.05em; margin-bottom:20px; line-height:1.6;">
      Detects each object first, then classifies exactly that cropped region —
      so detection and classification are judging the same isolated object,
      and their confidence scores become directly comparable. Also estimates
      each object's pixel size and shape (elongated vs. compact).
    </div>

    <div class="upload-zone" id="dropZoneCombined" onclick="document.getElementById('fileInputCombined').click()">
      <div class="upload-title">Drop Sonar Image Here</div>
      <div class="upload-sub">or click to browse · JPG / PNG supported</div>
      <input type="file" id="fileInputCombined" accept="image/*" style="display:none;"/>
    </div>

    <div class="grid" id="combinedGrid" style="display:none;">
      <div class="panel">
        <div class="panel-header">📡 <span>SONAR INPUT</span></div>
        <div class="panel-body" style="padding:12px;">
          <img class="preview-img" id="previewImgCombined" alt="Sonar preview"/>
          <img class="preview-img" id="resultImgCombined" alt="Combined result"/>
          <div class="preview-placeholder" id="previewPlaceholderCombined">AWAITING IMAGE</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">🎯 <span>COMBINED RESULT</span></div>
        <div class="panel-body">
          <div class="scanning" id="scanningCombined">
            <div class="scan-ring"></div>
            <div class="scan-text">Detecting, then classifying...</div>
          </div>
          <div id="resultContentCombined">
            <div class="result-empty">Run combined analysis to see results</div>
          </div>
          <div class="error-msg" id="errorMsgCombined">Combined analysis failed. Check model files.</div>
        </div>
      </div>
    </div>

    <button class="btn-scan" id="scanBtnCombined" onclick="combinedScan()" disabled>
      ⬡ &nbsp; INITIATE SCAN
    </button>
    <button class="btn-download" id="downloadBtnCombined" onclick="downloadCombinedReport()">
      📄 &nbsp; DOWNLOAD REPORT
    </button>
  </div>

</div>

<script>
function switchTab(mode) {
  document.getElementById('tabClassifyBtn').classList.toggle('active', mode === 'classify');
  document.getElementById('tabDetectBtn').classList.toggle('active', mode === 'detect');
  document.getElementById('tabCombinedBtn').classList.toggle('active', mode === 'combined');
  document.getElementById('classifySection').classList.toggle('active', mode === 'classify');
  document.getElementById('detectSection').classList.toggle('active', mode === 'detect');
  document.getElementById('combinedSection').classList.toggle('active', mode === 'combined');
}

// ── CLASSIFY MODE ─────────────────────────────────────────────────────
const dropZoneClassify = document.getElementById('dropZoneClassify');
const fileInputClassify = document.getElementById('fileInputClassify');
const scanBtnClassify = document.getElementById('scanBtnClassify');
const previewImgClassify = document.getElementById('previewImgClassify');
const previewPlaceholderClassify = document.getElementById('previewPlaceholderClassify');
const classifyGrid = document.getElementById('classifyGrid');
const scanningClassify = document.getElementById('scanningClassify');
const resultContentClassify = document.getElementById('resultContentClassify');
const errorMsgClassify = document.getElementById('errorMsgClassify');
const gradcamPanel = document.getElementById('gradcamPanel');
const gradcamImg = document.getElementById('gradcamImg');

let selectedFileClassify = null;

dropZoneClassify.addEventListener('dragover', e => { e.preventDefault(); dropZoneClassify.classList.add('drag-over'); });
dropZoneClassify.addEventListener('dragleave', () => dropZoneClassify.classList.remove('drag-over'));
dropZoneClassify.addEventListener('drop', e => {
  e.preventDefault();
  dropZoneClassify.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) handleFileClassify(file);
});
fileInputClassify.addEventListener('change', () => {
  if (fileInputClassify.files[0]) handleFileClassify(fileInputClassify.files[0]);
});

function handleFileClassify(file) {
  selectedFileClassify = file;
  classifyGrid.style.display = 'grid';
  scanBtnClassify.disabled = false;
  gradcamPanel.style.display = 'none';

  const reader = new FileReader();
  reader.onload = e => {
    previewImgClassify.src = e.target.result;
    previewImgClassify.style.display = 'block';
    previewPlaceholderClassify.style.display = 'none';
  };
  reader.readAsDataURL(file);

  resultContentClassify.innerHTML = '<div class="result-empty">Press INITIATE SCAN to classify</div>';
  errorMsgClassify.style.display = 'none';
}

async function classify() {
  if (!selectedFileClassify) return;

  scanBtnClassify.disabled = true;
  scanningClassify.style.display = 'block';
  resultContentClassify.innerHTML = '';
  errorMsgClassify.style.display = 'none';
  gradcamPanel.style.display = 'none';

  const formData = new FormData();
  formData.append('file', selectedFileClassify);

  try {
    const res = await fetch('/predict_classify', { method: 'POST', body: formData });
    const data = await res.json();

    scanningClassify.style.display = 'none';
    scanBtnClassify.disabled = false;

    if (data.error) {
      errorMsgClassify.textContent = data.error;
      errorMsgClassify.style.display = 'block';
      return;
    }

    const topClass = data.predicted_class.toUpperCase();
    const probs = data.probabilities;
    const badgeClass = data.reliability === 'Reliable' ? 'reliable' : 'review';
    const badgeIcon = data.reliability === 'Reliable' ? '✅' : '⚠️';

    resultContentClassify.innerHTML = `
      <div class="result-class">${topClass}</div>
      <div class="badge ${badgeClass}">${badgeIcon} ${data.reliability}${data.is_unknown ? ' — possible unknown object' : ''}</div>
      ${Object.entries(probs).map(([cls, prob], i) => `
        <div class="bar-row">
          <div class="bar-label">
            <span>${cls.toUpperCase()}</span>
            <span class="val">${(prob * 100).toFixed(1)}%</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill ${i === 0 ? 'primary' : 'secondary'}" id="bar_${cls}"></div>
          </div>
        </div>
      `).join('')}
    `;

    setTimeout(() => {
      Object.entries(probs).forEach(([cls, prob]) => {
        const bar = document.getElementById('bar_' + cls);
        if (bar) bar.style.width = (prob * 100) + '%';
      });
    }, 50);

    gradcamImg.src = data.gradcam_image;
    gradcamImg.style.display = 'block';
    gradcamPanel.style.display = 'block';

    const dualModelPanel = document.getElementById('dualModelPanel');
    const dualModelContent = document.getElementById('dualModelContent');
    if (data.dual_model) {
      const dm = data.dual_model;
      const agreeColor = dm.agree ? 'var(--accent2)' : 'var(--warn)';
      dualModelContent.innerHTML = `
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:10px;">
          <div>
            <div class="bar-label"><span>ResNet18${dm.winner === 'resnet18' ? ' 🏆' : ''}</span></div>
            <div style="color:var(--accent2); font-size:1rem; font-weight:bold;">${dm.resnet18.predicted_class.toUpperCase()}</div>
            <div style="font-size:0.7rem; color:var(--muted);">${dm.resnet18.confidence_pct}% — ${dm.resnet18.reliability}</div>
          </div>
          <div>
            <div class="bar-label"><span>EfficientNet-B0${dm.winner === 'efficientnet_b0' ? ' 🏆' : ''}</span></div>
            <div style="color:var(--accent2); font-size:1rem; font-weight:bold;">${dm.efficientnet_b0.predicted_class.toUpperCase()}</div>
            <div style="font-size:0.7rem; color:var(--muted);">${dm.efficientnet_b0.confidence_pct}% — ${dm.efficientnet_b0.reliability}</div>
          </div>
        </div>
        <div style="font-size:0.65rem; color:${agreeColor}; letter-spacing:0.05em;">
          ${dm.agree ? '✅ Both models agree on this prediction.' : '⚠️ Models disagree — treat with extra caution.'}
        </div>
      `;
      dualModelPanel.style.display = 'block';
    } else {
      dualModelPanel.style.display = 'none';
    }

    lastClassifyReportData = {
      predictedClass: topClass,
      confidence: (data.confidence * 100).toFixed(1),
      reliability: data.reliability,
      isUnknown: data.is_unknown,
      probs: probs,
      gradcamImage: data.gradcam_image,
      originalImage: previewImgClassify.src,
      dualModel: data.dual_model,
      timestamp: new Date().toLocaleString(),
    };
    document.getElementById('downloadBtnClassify').style.display = 'block';

  } catch (err) {
    scanningClassify.style.display = 'none';
    scanBtnClassify.disabled = false;
    errorMsgClassify.textContent = 'Classification failed. Check model file.';
    errorMsgClassify.style.display = 'block';
  }
}

// ── DETECT MODE ─────────────────────────────────────────────────────
const dropZoneDetect = document.getElementById('dropZoneDetect');
const fileInputDetect = document.getElementById('fileInputDetect');
const scanBtnDetect = document.getElementById('scanBtnDetect');
const previewImgDetect = document.getElementById('previewImgDetect');
const resultImgDetect = document.getElementById('resultImgDetect');
const previewPlaceholderDetect = document.getElementById('previewPlaceholderDetect');
const detectGrid = document.getElementById('detectGrid');
const scanningDetect = document.getElementById('scanningDetect');
const resultContentDetect = document.getElementById('resultContentDetect');
const errorMsgDetect = document.getElementById('errorMsgDetect');
const thresholdPanel = document.getElementById('thresholdPanel');
const thresholdSlider = document.getElementById('thresholdSlider');
const thresholdVal = document.getElementById('thresholdVal');

thresholdSlider.addEventListener('input', () => {
  thresholdVal.textContent = thresholdSlider.value + '%';
});

let selectedFileDetect = null;

dropZoneDetect.addEventListener('dragover', e => { e.preventDefault(); dropZoneDetect.classList.add('drag-over'); });
dropZoneDetect.addEventListener('dragleave', () => dropZoneDetect.classList.remove('drag-over'));
dropZoneDetect.addEventListener('drop', e => {
  e.preventDefault();
  dropZoneDetect.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) handleFileDetect(file);
});
fileInputDetect.addEventListener('change', () => {
  if (fileInputDetect.files[0]) handleFileDetect(fileInputDetect.files[0]);
});

function handleFileDetect(file) {
  selectedFileDetect = file;
  detectGrid.style.display = 'grid';
  thresholdPanel.style.display = 'block';
  scanBtnDetect.disabled = false;

  resultImgDetect.style.display = 'none';
  const reader = new FileReader();
  reader.onload = e => {
    previewImgDetect.src = e.target.result;
    previewImgDetect.style.display = 'block';
    previewPlaceholderDetect.style.display = 'none';
  };
  reader.readAsDataURL(file);

  resultContentDetect.innerHTML = '<div class="result-empty">Press INITIATE SCAN to detect objects</div>';
  errorMsgDetect.style.display = 'none';
}

async function detect() {
  if (!selectedFileDetect) return;

  scanBtnDetect.disabled = true;
  scanningDetect.style.display = 'block';
  resultContentDetect.innerHTML = '';
  errorMsgDetect.style.display = 'none';

  const formData = new FormData();
  formData.append('file', selectedFileDetect);
  formData.append('confidence', thresholdSlider.value / 100);

  try {
    const res = await fetch('/predict_detect', { method: 'POST', body: formData });
    const data = await res.json();

    scanningDetect.style.display = 'none';
    scanBtnDetect.disabled = false;

    if (data.error) {
      errorMsgDetect.textContent = data.error;
      errorMsgDetect.style.display = 'block';
      return;
    }

    previewImgDetect.style.display = 'none';
    resultImgDetect.src = data.annotated_image;
    resultImgDetect.style.display = 'block';

    if (data.detections.length === 0) {
      resultContentDetect.innerHTML = '<div class="result-empty">No objects detected above confidence threshold — flagged for manual review</div>';
      return;
    }

    resultContentDetect.innerHTML = `
      <div class="detection-summary">${data.detections.length} object(s) found</div>
      ${data.detections.map(d => `
        <div class="detection-row">
          <span class="cls">${d.class}</span>
          <span class="conf">${(d.confidence * 100).toFixed(1)}%</span>
        </div>
      `).join('')}
    `;

  } catch (err) {
    scanningDetect.style.display = 'none';
    scanBtnDetect.disabled = false;
    errorMsgDetect.textContent = 'Detection failed. Check model file.';
    errorMsgDetect.style.display = 'block';
  }
}

// ── COMBINED MODE ─────────────────────────────────────────────────────
const dropZoneCombined = document.getElementById('dropZoneCombined');
const fileInputCombined = document.getElementById('fileInputCombined');
const scanBtnCombined = document.getElementById('scanBtnCombined');
const previewImgCombined = document.getElementById('previewImgCombined');
const resultImgCombined = document.getElementById('resultImgCombined');
const previewPlaceholderCombined = document.getElementById('previewPlaceholderCombined');
const combinedGrid = document.getElementById('combinedGrid');
const scanningCombined = document.getElementById('scanningCombined');
const resultContentCombined = document.getElementById('resultContentCombined');
const errorMsgCombined = document.getElementById('errorMsgCombined');

let selectedFileCombined = null;

dropZoneCombined.addEventListener('dragover', e => { e.preventDefault(); dropZoneCombined.classList.add('drag-over'); });
dropZoneCombined.addEventListener('dragleave', () => dropZoneCombined.classList.remove('drag-over'));
dropZoneCombined.addEventListener('drop', e => {
  e.preventDefault();
  dropZoneCombined.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) handleFileCombined(file);
});
fileInputCombined.addEventListener('change', () => {
  if (fileInputCombined.files[0]) handleFileCombined(fileInputCombined.files[0]);
});

function handleFileCombined(file) {
  selectedFileCombined = file;
  combinedGrid.style.display = 'grid';
  scanBtnCombined.disabled = false;

  resultImgCombined.style.display = 'none';
  const reader = new FileReader();
  reader.onload = e => {
    previewImgCombined.src = e.target.result;
    previewImgCombined.style.display = 'block';
    previewPlaceholderCombined.style.display = 'none';
  };
  reader.readAsDataURL(file);

  resultContentCombined.innerHTML = '<div class="result-empty">Press INITIATE SCAN to run combined analysis</div>';
  errorMsgCombined.style.display = 'none';
}

async function combinedScan() {
  if (!selectedFileCombined) return;

  scanBtnCombined.disabled = true;
  scanningCombined.style.display = 'block';
  resultContentCombined.innerHTML = '';
  errorMsgCombined.style.display = 'none';

  const formData = new FormData();
  formData.append('file', selectedFileCombined);

  try {
    const res = await fetch('/predict_combined', { method: 'POST', body: formData });
    const data = await res.json();

    scanningCombined.style.display = 'none';
    scanBtnCombined.disabled = false;

    if (data.error) {
      errorMsgCombined.textContent = data.error;
      errorMsgCombined.style.display = 'block';
      return;
    }

    previewImgCombined.style.display = 'none';
    resultImgCombined.src = data.annotated_image;
    resultImgCombined.style.display = 'block';

    if (data.objects.length === 0) {
      resultContentCombined.innerHTML = '<div class="result-empty">No objects detected — flagged for manual review</div>';
      return;
    }

    resultContentCombined.innerHTML = `
      <div class="detection-summary">${data.objects.length} object(s) analyzed</div>
      ${data.objects.map(o => {
        const badgeClass = o.reliability.startsWith('Reliable') ? 'reliable' : 'review';
        const badgeIcon = o.reliability.startsWith('Reliable') ? '✅' : '⚠️';
        return `
        <div class="detection-row" style="flex-direction:column; align-items:flex-start; gap:6px;">
          <div style="font-size:0.72rem; color:var(--text); line-height:1.6; letter-spacing:0.02em; margin-bottom:6px;">
            ${o.object_summary}
          </div>
          <div style="display:flex; justify-content:space-between; width:100%;">
            <span class="cls">${o.classification_class}</span>
            <span class="conf">${(o.classification_confidence * 100).toFixed(1)}%</span>
          </div>
          <div style="font-size:0.6rem; color:var(--muted); letter-spacing:0.05em;">
            Detection confidence: ${(o.detection_confidence * 100).toFixed(1)}%
          </div>
          <div style="font-size:0.6rem; color:${o.agreement.comparable ? (o.agreement.agree ? 'var(--accent2)' : 'var(--warn)') : 'var(--muted)'}; letter-spacing:0.05em; margin-top:2px;">
            🔗 ${o.agreement.note}
          </div>
          <div class="badge ${badgeClass}" style="margin-bottom:4px;">${badgeIcon} ${o.reliability}${o.is_unknown ? ' — possible unknown object' : ''}</div>
          <div style="font-size:0.6rem; color:var(--muted); letter-spacing:0.05em; line-height:1.5; margin-top:2px;">
            📐 ${o.size.summary}
          </div>
          <div style="font-size:0.6rem; color:var(--muted); letter-spacing:0.15em; text-transform:uppercase; margin-top:4px;">Grad-CAM (this object)</div>
          <img src="${o.gradcam_image}" style="width:100%; max-width:220px; border-radius:2px; margin-top:4px;" alt="Grad-CAM for this object"/>
          ${o.dual_model ? `
          <div style="font-size:0.6rem; color:var(--muted); letter-spacing:0.15em; text-transform:uppercase; margin-top:12px;">Dual-Model Comparison</div>
          <div style="font-size:0.65rem; margin-top:6px; line-height:1.6;">
            ResNet18${o.dual_model.winner === 'resnet18' ? ' 🏆' : ''}: ${o.dual_model.resnet18.predicted_class.toUpperCase()} (${o.dual_model.resnet18.confidence_pct}%)<br/>
            EfficientNet-B0${o.dual_model.winner === 'efficientnet_b0' ? ' 🏆' : ''}: ${o.dual_model.efficientnet_b0.predicted_class.toUpperCase()} (${o.dual_model.efficientnet_b0.confidence_pct}%)
          </div>
          ` : ''}
          ${o.similar_images && o.similar_images.length > 0 ? `
          <div style="font-size:0.6rem; color:var(--muted); letter-spacing:0.15em; text-transform:uppercase; margin-top:12px;">Similar Training Images</div>
          <div style="display:flex; gap:8px; margin-top:6px; flex-wrap:wrap;">
            ${o.similar_images.map(s => `
              <div style="text-align:center;">
                <img src="${s.image}" style="width:70px; height:70px; object-fit:cover; border-radius:2px; border:1px solid var(--border);" alt="Similar training image"/>
                <div style="font-size:0.55rem; color:var(--accent); margin-top:2px;">${s.similarity_pct}%</div>
              </div>
            `).join('')}
          </div>
          ` : ''}
        </div>
      `}).join('')}
    `;

    lastCombinedReportData = {
      annotatedImage: data.annotated_image,
      objects: data.objects,
      timestamp: new Date().toLocaleString(),
    };
    document.getElementById('downloadBtnCombined').style.display = 'block';

  } catch (err) {
    scanningCombined.style.display = 'none';
    scanBtnCombined.disabled = false;
    errorMsgCombined.textContent = 'Combined analysis failed. Check model files.';
    errorMsgCombined.style.display = 'block';
  }
}

// ── REPORT DOWNLOAD ─────────────────────────────────────────────────────
let lastClassifyReportData = null;
let lastCombinedReportData = null;

function reportPageWrapper(title, bodyHtml) {
  return `<!DOCTYPE html>
<html><head><meta charset="UTF-8"/>
<title>${title}</title>
<style>
  body { background:#020b12; color:#c8e8f0; font-family:'Courier New', monospace; padding:30px; max-width:800px; margin:0 auto; }
  h1 { color:#00d4ff; letter-spacing:0.1em; font-size:1.4rem; border-bottom:1px solid #0e3a52; padding-bottom:14px; }
  .meta { color:#4a7a8a; font-size:0.75rem; margin-bottom:24px; }
  .section { background:#071724; border:1px solid #0e3a52; border-radius:4px; padding:18px; margin-bottom:16px; }
  .label { color:#4a7a8a; font-size:0.65rem; letter-spacing:0.15em; text-transform:uppercase; margin-bottom:4px; }
  .value { color:#00ff9d; font-size:1.1rem; font-weight:bold; margin-bottom:10px; }
  img { max-width:100%; border-radius:2px; margin:8px 0; }
  .badge { display:inline-block; padding:3px 10px; border-radius:3px; font-size:0.7rem; letter-spacing:0.1em; margin-bottom:10px; }
  .reliable { background:rgba(0,255,157,0.15); color:#00ff9d; border:1px solid #00ff9d; }
  .review { background:rgba(255,107,53,0.15); color:#ff6b35; border:1px solid #ff6b35; }
  .summary { line-height:1.6; margin-bottom:10px; }
  .thumbs { display:flex; gap:8px; flex-wrap:wrap; }
  .thumbs img { width:80px; height:80px; object-fit:cover; margin:0; }
</style></head>
<body>
<h1>🌊 SONAR SCAN REPORT — ${title}</h1>
${bodyHtml}
</body></html>`;
}

function triggerDownload(filename, htmlContent) {
  const blob = new Blob([htmlContent], { type: 'text/html' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function downloadClassifyReport() {
  if (!lastClassifyReportData) return;
  const d = lastClassifyReportData;
  const badgeClass = d.reliability === 'Reliable' ? 'reliable' : 'review';

  const body = `
    <div class="meta">Generated: ${d.timestamp}</div>
    <div class="section">
      <div class="label">Sonar Input</div>
      <img src="${d.originalImage}"/>
    </div>
    <div class="section">
      <div class="label">Prediction</div>
      <div class="value">${d.predictedClass}</div>
      <span class="badge ${badgeClass}">${d.reliability}${d.isUnknown ? ' — possible unknown object' : ''}</span>
      <div class="label" style="margin-top:14px;">Class Probabilities</div>
      ${Object.entries(d.probs).map(([cls, prob]) => `<div>${cls.toUpperCase()}: ${(prob * 100).toFixed(1)}%</div>`).join('')}
    </div>
    <div class="section">
      <div class="label">Grad-CAM Explainability</div>
      <img src="${d.gradcamImage}"/>
    </div>
  `;
  triggerDownload(`sonar_classify_report_${Date.now()}.html`, reportPageWrapper('Classification', body));
}

function downloadCombinedReport() {
  if (!lastCombinedReportData) return;
  const d = lastCombinedReportData;

  const objectsHtml = d.objects.map((o, i) => {
    const badgeClass = o.reliability.startsWith('Reliable') ? 'reliable' : 'review';
    return `
    <div class="section">
      <div class="label">Object ${i + 1}</div>
      <div class="summary">${o.object_summary}</div>
      <div class="value">${o.classification_class} — ${(o.classification_confidence * 100).toFixed(1)}%</div>
      <div>Detection confidence: ${(o.detection_confidence * 100).toFixed(1)}%</div>
      <div>🔗 ${o.agreement.note}</div>
      <span class="badge ${badgeClass}">${o.reliability}${o.is_unknown ? ' — possible unknown object' : ''}</span>
      <div class="label" style="margin-top:12px;">Shape / Size</div>
      <div>📐 ${o.size.summary}</div>
      <div class="label" style="margin-top:12px;">Grad-CAM</div>
      <img src="${o.gradcam_image}" style="max-width:300px;"/>
      ${o.similar_images && o.similar_images.length > 0 ? `
        <div class="label" style="margin-top:12px;">Similar Training Images</div>
        <div class="thumbs">${o.similar_images.map(s => `<img src="${s.image}"/>`).join('')}</div>
      ` : ''}
    </div>`;
  }).join('');

  const body = `
    <div class="meta">Generated: ${d.timestamp}</div>
    <div class="section">
      <div class="label">Annotated Sonar Image</div>
      <img src="${d.annotatedImage}"/>
    </div>
    ${objectsHtml}
  `;
  triggerDownload(`sonar_combined_report_${Date.now()}.html`, reportPageWrapper('Combined Analysis', body));
}
</script>
</body>
</html>'''


# ── API Routes ──────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/predict_classify', methods=['POST'])
def predict_classify():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    try:
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
        tensor = classify_transform(img).unsqueeze(0).to(device)

        # Grad-CAM also runs a forward+backward pass and gives us the
        # probabilities for the predicted class in one shot.
        heatmap, class_idx, probs = gradcam_engine.generate(tensor)
        overlay = make_gradcam_overlay(img, heatmap)

        analysis = analyze_prediction(probs, CLASS_NAMES)
        probabilities = {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(CLASS_NAMES))}

        # Second model, if available - run on the same whole image
        efficientnet_analysis = classify_with_efficientnet(img)
        dual_model = get_dual_model_comparison(analysis, efficientnet_analysis)

        return jsonify({
            'predicted_class': analysis['raw_predicted_class'],
            'confidence': round(float(probs[class_idx]), 4),
            'probabilities': probabilities,
            'reliability': analysis['reliability'],
            'entropy': analysis['entropy'],
            'is_unknown': analysis['is_unknown'],
            'gradcam_image': image_to_base64(overlay),
            'dual_model': dual_model,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict_detect', methods=['POST'])
def predict_detect():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    try:
        conf = float(request.form.get('confidence', DEFAULT_DETECT_CONF))
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
        result = detect_model.predict(img, conf=conf, verbose=False)[0]
        annotated, detections = draw_green_boxes(img, result)

        return jsonify({
            'annotated_image': image_to_base64(annotated),
            'detections': detections,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict_combined', methods=['POST'])
def predict_combined():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    try:
        conf = float(request.form.get('confidence', DEFAULT_DETECT_CONF))
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
        result = detect_model.predict(img, conf=conf, verbose=False)[0]
        annotated, combined_results = draw_combined_boxes(img, result)

        return jsonify({
            'annotated_image': image_to_base64(annotated),
            'objects': combined_results,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  SonarScan AI — Combined server starting...")
    print("  Classify + Detect + Grad-CAM + Confidence")
    print("  Open this in your browser:")
    print("  http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
