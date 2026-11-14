import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from scipy.spatial import distance
from scipy.stats import multivariate_normal

# Load data
iris = load_iris()
X = iris.data
y = iris.target
labels = iris.target_names

# Split data (no stratify - same as teacher)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# Scale data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Calculate means and covariances
means, covs = [], []
for i in np.unique(y_train):
    Xc = X_train[y_train == i]
    means.append(np.mean(Xc, axis=0))
    covs.append(np.cov(Xc, rowvar=False))
means = np.array(means)

# Euclidean classifier
def classify_euclidean(x):
    d = [distance.euclidean(x, m) for m in means]
    return np.argmin(d)

# Mahalanobis classifier
def classify_mahalanobis(x):
    d = [distance.mahalanobis(x, means[i], np.linalg.inv(covs[i])) 
         for i in range(len(means))]
    return np.argmin(d)

# Bayesian classifier
def classify_bayesian(x):
    probs = [multivariate_normal.pdf(x, mean=means[i], cov=covs[i]) 
             for i in range(len(means))]
    return np.argmax(probs)

# Evaluate function
def evaluate(classifier):
    preds = np.array([classifier(x) for x in X_test])
    acc = np.mean(preds == y_test)
    errors = np.where(preds != y_test)[0]
    cm = confusion_matrix(y_test, preds)
    return preds, acc, errors, cm

# Run classifiers
pred_eu, acc_eu, err_eu, cm_eu = evaluate(classify_euclidean)
pred_ma, acc_ma, err_ma, cm_ma = evaluate(classify_mahalanobis)
pred_ba, acc_ba, err_ba, cm_ba = evaluate(classify_bayesian)

# PCA for visualization
pca = PCA(n_components=2)
X_test_2d = pca.fit_transform(X_test)

# Print results
print(f"Euclidean Accuracy:  {acc_eu:.4f} ({acc_eu*100:.2f}%)")
print(f"Mahalanobis Accuracy: {acc_ma:.4f} ({acc_ma*100:.2f}%)")
print(f"Bayesian Accuracy:   {acc_ba:.4f} ({acc_ba*100:.2f}%)")

# Plot results
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

results = [
    ('Euclidean', pred_eu, acc_eu, err_eu, cm_eu),
    ('Mahalanobis', pred_ma, acc_ma, err_ma, cm_ma),
    ('Bayesian', pred_ba, acc_ba, err_ba, cm_ba)
]

colors = ['red', 'blue', 'green']

for col, (name, pred, acc, errors, cm) in enumerate(results):
    # Top: scatter plot
    ax = axes[0, col]
    for i in range(3):
        mask = y_test == i
        ax.scatter(X_test_2d[mask, 0], X_test_2d[mask, 1], 
                  c=colors[i], label=labels[i], alpha=0.7, edgecolor='k')
    
    if len(errors) > 0:
        ax.scatter(X_test_2d[errors, 0], X_test_2d[errors, 1],
                  c='black', marker='X', s=100, label=f'Errors ({len(errors)})')
    
    ax.set_title(f'{name}\nAccuracy: {acc*100:.2f}%')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Bottom: confusion matrix
    ax = axes[1, col]
    im = ax.imshow(cm, cmap='Blues')
    
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                   color='white' if cm[i, j] > cm.max()/2 else 'black',
                   fontweight='bold')
    
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels, rotation=30)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'{name}: Confusion Matrix')

plt.tight_layout()
plt.savefig('iris_results.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================
# TEST NEW SAMPLES
# ============================================

# New samples to classify (sepal length, sepal width, petal length, petal width)
new_samples = np.array([
    [5.0, 3.6, 1.4, 0.2],   # Sample 1
    [4.2, 3.0, 4.1, 1.5],   # Sample 2
    [6.8, 3.1, 5.2, 2.3]    # Sample 3
])

# Dictionary of classifiers
classifiers = {
    "ECU": classify_euclidean,
    "MAH": classify_mahalanobis,
    "BAY": classify_bayesian
}

# Function to classify new samples
def result_classify(test_samples, classifier):
    # Scale the new samples using the SAME scaler from training
    samples = scaler.transform(test_samples)
    
    # Classify each sample
    result = [classifier(s) for s in samples]
    
    # Print results
    for i, r in enumerate(result):
        print(f"Sample {i+1} -> Class: {labels[r]}")

# Test all classifiers
for name, model in classifiers.items():
    print(f"\nClassification by {name}:")
    result_classify(new_samples, model)