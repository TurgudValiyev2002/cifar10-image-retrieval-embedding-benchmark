from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path.append(str(ROOT.parent))
from experiment_utils import SEED, load_cifar10

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def raw_pixels(x: np.ndarray) -> np.ndarray:
    return x.reshape(len(x), -1).astype(np.float32) / 255.0


def color_histograms(x: np.ndarray, bins: int = 16) -> np.ndarray:
    feats = []
    for image in x:
        channels = []
        for c in range(3):
            hist, _ = np.histogram(image[:, :, c], bins=bins, range=(0, 255), density=True)
            channels.append(hist)
        feats.append(np.concatenate(channels))
    return np.asarray(feats, dtype=np.float32)


def center_crop_pixels(x: np.ndarray) -> np.ndarray:
    crop = x[:, 8:24, 8:24, :]
    return crop.reshape(len(crop), -1).astype(np.float32) / 255.0


def evaluate_retrieval(query_features: np.ndarray, gallery_features: np.ndarray, query_labels: np.ndarray, gallery_labels: np.ndarray):
    q = normalize(query_features)
    g = normalize(gallery_features)
    sims = cosine_similarity(q, g)
    rows = []
    ranks = []
    for i in range(len(query_labels)):
        order = np.argsort(sims[i])[::-1]
        hits = gallery_labels[order] == query_labels[i]
        first = int(np.argmax(hits)) + 1 if hits.any() else len(order) + 1
        ranks.append(first)
        rows.append({
            "query_index": i,
            "label": CLASS_NAMES[int(query_labels[i])],
            "rank_first_correct": first,
            "hit_at_1": bool(hits[:1].any()),
            "hit_at_5": bool(hits[:5].any()),
            "hit_at_10": bool(hits[:10].any()),
        })
    details = pd.DataFrame(rows)
    summary = {
        "recall_at_1": details["hit_at_1"].mean(),
        "recall_at_5": details["hit_at_5"].mean(),
        "recall_at_10": details["hit_at_10"].mean(),
        "mrr": float(np.mean([1.0 / r for r in ranks])),
    }
    return summary, details, sims


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    x_gallery, y_gallery, x_query, y_query = load_cifar10(train_per_class=300, test_per_class=80)
    feature_sets = {
        "raw_pixels": (raw_pixels(x_query), raw_pixels(x_gallery)),
        "color_histogram": (color_histograms(x_query), color_histograms(x_gallery)),
        "center_crop_pixels": (center_crop_pixels(x_query), center_crop_pixels(x_gallery)),
    }
    pca = PCA(n_components=64, random_state=SEED)
    gallery_pca = pca.fit_transform(raw_pixels(x_gallery))
    query_pca = pca.transform(raw_pixels(x_query))
    feature_sets["pca_64"] = (query_pca, gallery_pca)

    summaries = []
    best_details = None
    best_name = None
    best_score = -1
    for name, (qf, gf) in feature_sets.items():
        summary, details, _ = evaluate_retrieval(qf, gf, y_query, y_gallery)
        summary["method"] = name
        summaries.append(summary)
        details.to_csv(RESULTS / f"{name}_query_results.csv", index=False)
        if summary["recall_at_5"] > best_score:
            best_score = summary["recall_at_5"]
            best_details = details
            best_name = name
    metrics = pd.DataFrame(summaries).sort_values("recall_at_5", ascending=False)
    metrics.to_csv(RESULTS / "retrieval_metrics.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.bar(metrics["method"], metrics["recall_at_5"], color="#f28e2b")
    plt.ylabel("Recall@5")
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.title("CIFAR-10 image retrieval feature comparison")
    plt.tight_layout()
    plt.savefig(RESULTS / "recall_at_5_comparison.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(4, 6, figsize=(9, 6))
    qf, gf = feature_sets[best_name]
    sims = cosine_similarity(normalize(qf), normalize(gf))
    for row in range(4):
        order = np.argsort(sims[row])[::-1][:5]
        axes[row, 0].imshow(x_query[row])
        axes[row, 0].set_title("query")
        axes[row, 0].axis("off")
        for col, idx in enumerate(order, start=1):
            axes[row, col].imshow(x_gallery[idx])
            axes[row, col].set_title(CLASS_NAMES[int(y_gallery[idx])], fontsize=8)
            axes[row, col].axis("off")
    fig.suptitle(f"Top-5 retrieval examples using {best_name}")
    fig.tight_layout()
    fig.savefig(RESULTS / "retrieval_examples.png", dpi=180)
    plt.close(fig)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
