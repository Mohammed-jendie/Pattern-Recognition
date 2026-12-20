# Recognizing Patterns

Recognizing Patterns is a Python-based learning project focused on image processing and pattern classification. The repository contains a series of exercises that show how raw visual or tabular data can be transformed into useful features, measured, and classified using statistical and geometric methods. It is designed as a practical introduction to computer vision and pattern recognition techniques.

## Repository description

This repository brings together five lessons that progressively build understanding in pattern recognition:

1. Detecting and measuring objects in images
2. Segmenting and analyzing coins from a scene
3. Comparing distance-based classifiers on penguin and iris data
4. Evaluating and visualizing classifier performance on a real dataset
5. Classifying categorical text-like features with machine-learning models

The work combines image analysis with classical machine learning concepts such as feature extraction, scaling, distance metrics, and confusion-matrix evaluation.

## Lessons

### Lesson 1 — Image regions and shape recognition

**Goal:** Learn how to turn image pixels into connected regions, measure their properties, and use those properties to identify objects.

**What the code does:** `1/practical-1.py` labels toy objects, measures region properties such as area, perimeter, orientation, and centroid, and prints a property table. `1/homework1/homework-1.py` uses area, perimeter, extent, and solidity to classify objects in `shapes4.png` as circles, squares, hearts, or triangles.

**Result:** An annotated shape image and region measurements that show how image measurements can help distinguish object categories.

### Lesson 2 — Image segmentation and coin analysis

**Goal:** Practice separating objects from an image background, labeling the resulting regions, and measuring their intensity and boundaries.

**What the code does:** `2/practical-2.py` converts `coins.png` to a binary mask, fills holes, labels connected regions, and plots coin boundaries and labels. `2/homework-2.py` measures the regions, filters out small components, ranks the remaining coins by average brightness, and selects the three brightest.

**Result:** A labeled boundary visualization and an image highlighting the three brightest detected coins, with the brightest coin's average intensity marked.

### Lesson 3 — Distance-based classification

**Goal:** Explore how feature choice, scaling, and distance metrics affect classification.

**What the code does:** `3/practical-3.py` uses two Iris features (sepal length and width) and compares Euclidean and Mahalanobis distance classifiers. The homework scripts apply Euclidean, city-block, Chebyshev, and Mahalanobis distances to penguin measurements: `homework-3-1.py` uses beak measurements, while `homework-3-2.py` uses flipper measurements. `penguins_data.py` provides the small dataset used by both homework scripts.

**Result:** Printed error ratios and scatter plots that mark misclassified samples, making it possible to compare the metrics and feature pairs. The penguin dataset has 30 samples; its flipper-width feature is synthetic, as documented in `penguins_data.py`. These exercises evaluate on the same samples used to calculate the class statistics, so the error ratios are a learning demonstration rather than an estimate of performance on unseen data.

### Lesson 4 — Comparing classifiers on Iris

**Goal:** Compare classifying methods on a train/test split and visualize their performance.

**What the code does:** `4/practical-4.py` standardizes the Iris features, estimates per-class means and covariance matrices from the training set, and evaluates Euclidean, Mahalanobis, and Bayesian classifiers on the held-out test set. It also projects test data to two dimensions with PCA and classifies three new samples.

**Result:** Accuracy and predictions for each classifier, printed classifications for the new samples, and a comparison plot with PCA scatter plots and confusion matrices. The plot is saved as `4/iris_results.png` when the script is run from the repository root as described below.

### Lesson 5 — Text-style feature classification

**Goal:** Convert categorical tabular features into numerical feature vectors and compare supervised classifiers.

**What the code does:** `5/Practical-5.py` combines the columns from `5/data.csv` into text-style records, vectorizes them with `CountVectorizer`, and evaluates multinomial Naive Bayes, Bernoulli Naive Bayes, and linear SVM classifiers. `5/practical-5(flower).py` performs the same workflow on `5/flower.csv`, adding a general SVM classifier for the rose, shoeblack plant, and hibiscus classes.

**Result:** Printed test accuracies and predictions for custom samples, plus PCA scatter plots for the test set and confusion matrices for each classifier.

## Repository layout

```text
1/
  practical-1.py             Connected-region measurements for toy objects
  homework1/                 Shape classification exercise and input image
2/
  practical-2.py             Coin segmentation and boundary visualization
  homework-2.py              Coin brightness ranking exercise
  coins.png                  Input image used by Lesson 2
3/
  practical-3.py             Distance classifiers using Iris features
  homework-3/                Penguin distance-classification exercises and data
4/
  practical-4.py             Train/test classifier comparison on Iris
  iris_results.png           Output plot (created when Lesson 4 runs)
5/
  Practical-5.py             Categorical butterfly classification
  practical-5(flower).py     Categorical flower classification
  data.csv                   Butterfly feature and class data
  flower.csv                 Flower feature and class data
```

## Setup

Use Python 3 and install the libraries used by the exercises:

```bash
python -m pip install numpy matplotlib pandas pillow scikit-image scipy scikit-learn
```

Run each script from the directory containing its input image or local data module, so its relative file paths and imports resolve correctly:

```bash
# Lesson 1 practical
cd 1 && python practical-1.py

# Lesson 1 shape-classification homework
cd 1/homework1 && python homework-1.py

# Lesson 2
cd 2 && python practical-2.py
cd 2 && python homework-2.py

# Lesson 3
cd 3 && python practical-3.py
cd 3/homework-3 && python homework-3-1.py
cd 3/homework-3 && python homework-3-2.py

# Lesson 4
cd 4 && python practical-4.py

# Lesson 5 butterfly example
cd 5 && python Practical-5.py

# Lesson 5 flower example
cd 5 && python "practical-5(flower).py"
```

The scripts that plot results use Matplotlib; depending on your Python environment, figures may open in a graphical window. Lesson 4 also saves its plot to `iris_results.png` in the current directory.

## Topics covered

- Image thresholding, connected-component labeling, and region properties
- Shape measurements and rule-based shape classification
- Hole filling, contours, and object intensity ranking
- Feature standardization and distance-based classifiers
- Confusion matrices, error ratios, train/test evaluation, and PCA visualization
- Bag-of-words vectorization of categorical features
- Multinomial and Bernoulli Naive Bayes, linear SVM, and kernel SVM classification

## Summary

This project is a hands-on introduction to pattern recognition. It demonstrates how simple shapes, object properties, and feature vectors can be turned into meaningful classifications using techniques that are foundational in computer vision and machine learning.
