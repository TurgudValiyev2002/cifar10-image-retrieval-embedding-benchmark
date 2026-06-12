# One-Page Report: CIFAR-10 Image Retrieval

## Motivation

We compared feature representations for image retrieval.

## Dataset and Method

The experiment used real CIFAR-10 with 3,000 gallery images and 800 queries. We compared raw pixels, color histograms, center-crop pixels, and PCA-64 features.

## Results

PCA-64 was strongest with 0.6538 Recall@5 and 0.4721 MRR. Raw pixels reached 0.6138 Recall@5.

## Interpretation

PCA removes some noise while preserving useful image structure. Color histograms are weaker because they ignore shape.

## Conclusion

Even simple feature engineering changes retrieval quality. Representation choice is central to image search.
