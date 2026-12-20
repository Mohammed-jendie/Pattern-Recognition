import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.svm import LinearSVC
from sklearn.svm import SVC

# 1. Load the dataset from CSV
df = pd.read_csv("flower.csv")

# 2. Combine all feature columns (excluding the target 'class') into a single text string per row
texts = df.drop(columns=['class']).apply(
    lambda row: ' '.join(row.astype(str)), axis=1
)

markers = ['D', '*','s']
labels = ["rose", "shoeblack plant","hibiscus"]

# 3. Convert text documents into numerical feature vectors using Bag of Words (CountVectorizer)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)
y = df['class'].values

# 4. Split the dataset into training (70%) and testing (30%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# 5. Convert sparse matrices to dense arrays required for PCA
X_train_dense = X_train.toarray()
X_test_dense = X_test.toarray()

# 6. Reduce data dimensionality to 2 components using Principal Component Analysis (PCA) for visualization
pca = PCA(n_components=2)
X_pca_train = pca.fit_transform(X_train_dense)
X_pca_test = pca.transform(X_test_dense)

# 7. Define a dictionary of different classifiers to train and evaluate
classifiers = {
    "MultinomialNB": MultinomialNB(),
    "BernoulliNB": BernoulliNB(),
    "LinearSVC": LinearSVC(),
    "SVC": SVC(gamma="scale"),
}

# 8. Train each classifier, evaluate accuracy, identify errors, and compute confusion matrices
results = {}
for name, clf in classifiers.items():
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = np.mean(preds == y_test)
    err_idx = np.where(preds != y_test)[0]
    cm = confusion_matrix(y_test, preds)
    results[name] = {"preds": preds, "acc": acc, "err": err_idx, "cm": cm}

# 9. Print the accuracy score for each model
for name in results:
    print(f"{name} Accuracy: {results[name]['acc']:.3f}")

# 10. Visualize the results using subplots (Scatter plots + Confusion matrices)
fig, axs = plt.subplots(2, len(classifiers), figsize=(18, 10))
titles = list(classifiers.keys())

for i, name in enumerate(titles):
    preds = results[name]['preds']
    err = results[name]['err']
    cm = results[name]['cm']
    
    # Row 1: Scatter plot of PCA-reduced test data (correct vs misclassified samples)
    for j, cls in enumerate(np.unique(y_test)):
        axs[0, i].scatter(
            X_pca_test[y_test == cls, 0],
            X_pca_test[y_test == cls, 1],
            label=labels[j],
            marker=markers[j]
        )
    axs[0, i].scatter(
        X_pca_test[err, 0], X_pca_test[err, 1],
        c='red', marker='x', s=80, label='error'
    )
    axs[0, i].set_title(f"{name} (acc={results[name]['acc']:.2f})")
    axs[0, i].legend(ncol=1, loc='upper left')
    
    # Row 2: Confusion Matrix Heatmap
    axs[1, i].imshow(cm, cmap='cool')
    axs[1, i].set_title(f"Confusion Matrix - {name}")
    axs[1, i].set_xticks(range(len(np.unique(y))))
    axs[1, i].set_yticks(range(len(np.unique(y))))
    axs[1, i].set_xticklabels(np.unique(y))
    axs[1, i].set_yticklabels(np.unique(y))
    
    # Annotate confusion matrix cells with text counts
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            axs[1, i].text(c, r, cm[r, c], ha='center', va='center', color='black')

plt.tight_layout()
plt.show()

# 11. Test custom, unseen text samples across all trained models
test_samples = [
    "meduim strong 100.0",
    "Large mild 133.33",
    "small none 190.35"
]

X_new = vectorizer.transform(test_samples).toarray()
print("\n===== Sample Predictions =====\n")

for i, sample in enumerate(test_samples):
    print(f"Sample: {sample}")
    for name, model in classifiers.items():
        pred = model.predict(X_new[i].reshape(1, -1))[0]
        print(f"  {name}: {pred}")
    print("-" * 40)