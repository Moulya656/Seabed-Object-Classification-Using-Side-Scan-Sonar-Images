"""
similarity_search.py
---------------------
Similar Image Retrieval (Feature #12)

Given a test image, finds the most visually similar images from your
training set, using the CNN's own learned features (the layer right
before the final classification layer). No new labels needed.

USAGE (run once after training, to build the index):

    from similarity_search import build_index, find_similar

    index, paths, embed_model = build_index(model, train_ds, device)

    # Later, for any test image:
    similar_paths, distances = find_similar(
        "path/to/query_image.jpg", index, paths, embed_model, device
    )

Requires: pip install faiss-cpu
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms

try:
    import faiss
except ImportError:
    raise ImportError(
        "This feature needs FAISS. Install it with:\n"
        "    pip install faiss-cpu"
    )

_PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def _make_embedding_model(model):
    """
    Strips the final classification layer off the trained ResNet18 so
    it outputs a 512-dim feature vector (the embedding) instead of
    class scores.
    """
    embed_model = nn.Sequential(*list(model.children())[:-1])  # drop model.fc
    embed_model.eval()
    return embed_model


def _get_embedding(embed_model, image_tensor, device):
    with torch.no_grad():
        feat = embed_model(image_tensor.to(device))
        feat = feat.view(feat.size(0), -1)  # flatten (1, 512, 1, 1) -> (1, 512)
    return feat.cpu().numpy()


def build_index(model, train_dataset, device):
    """
    Builds a FAISS index over every image in train_dataset (an
    ImageFolder, e.g. your existing `train_ds`).

    Returns: (faiss_index, list_of_image_paths, embed_model)
    """
    embed_model = _make_embedding_model(model).to(device)

    embeddings = []
    paths = []

    for path, _ in train_dataset.samples:  # ImageFolder stores (path, label) pairs
        img = Image.open(path).convert("RGB")
        tensor = _PREPROCESS(img).unsqueeze(0)
        emb = _get_embedding(embed_model, tensor, device)
        embeddings.append(emb[0])
        paths.append(path)

    embeddings = np.array(embeddings).astype("float32")

    # Normalize so we can use inner-product search as cosine similarity
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    print(f"FAISS index built with {index.ntotal} training images.")
    return index, paths, embed_model


def find_similar(image_path, index, paths, embed_model, device, top_k=3):
    """
    Finds the top_k most visually similar training images to the
    given query image.

    Returns: (list_of_matching_paths, list_of_similarity_scores)
    """
    img = Image.open(image_path).convert("RGB")
    tensor = _PREPROCESS(img).unsqueeze(0)
    query_emb = _get_embedding(embed_model, tensor, device).astype("float32")

    import faiss as _faiss
    _faiss.normalize_L2(query_emb)

    scores, indices = index.search(query_emb, top_k)
    matched_paths = [paths[i] for i in indices[0]]
    similarity_scores = [round(float(s) * 100, 1) for s in scores[0]]  # as %

    return matched_paths, similarity_scores