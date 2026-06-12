# CIFAR-10 Image Retrieval Feature Benchmark

![Recall comparison](results/recall_at_5_comparison.png)

## Motivation

Image retrieval depends heavily on the feature representation. This project compares simple feature choices on the same retrieval task.

## Dataset and Method

We used real CIFAR-10 with 3,000 gallery images and 800 query images. A retrieval is counted as correct when at least one retrieved image has the same CIFAR-10 class as the query.

## Results

| recall_at_1 | recall_at_5 | recall_at_10 | mrr | method |
| --- | --- | --- | --- | --- |
| 0.3212 | 0.6538 | 0.8150 | 0.4721 | pca_64 |
| 0.2838 | 0.6138 | 0.7500 | 0.4327 | raw_pixels |
| 0.2350 | 0.5975 | 0.7762 | 0.4032 | color_histogram |
| 0.2213 | 0.5800 | 0.7500 | 0.3889 | center_crop_pixels |

![Retrieval examples](results/retrieval_examples.png)

## Interpretation

PCA over normalized raw pixels performed best with 0.6538 Recall@5 and 0.4721 MRR. Color histograms help but ignore object shape. Center crops lose context and perform weakest.

## Limitations

The project uses classical image features, not CLIP or deep pretrained embeddings. That makes the benchmark lightweight, but a stronger retrieval project should add pretrained vision embeddings.

## How To Run

```bash
pip install -r requirements.txt
python 1_cifar10_image_retrieval_embedding_benchmark.py
```
