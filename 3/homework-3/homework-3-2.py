import numpy as np
import matplotlib.pyplot as plt
from penguins_data import load_penguins
from sklearn.preprocessing import StandardScaler
from scipy.spatial import distance

penguins = load_penguins()

# flipper length + flipper width.
X = penguins.data[:, 2:]
y = penguins.target
labels = penguins.target_names
markers = ['o', 's', '^']

scaler = StandardScaler()
X = scaler.fit_transform(X)

means  = [np.mean(X[y == i], axis=0) for i in np.unique(y)]
covs   = [np.cov(X[y == i], rowvar=False) for i in np.unique(y)]
incovs = [np.linalg.inv(c) for c in covs]

def classify_euclidean(x):
    d = [distance.euclidean(x, m) for m in means]
    return np.argmin(d)

def classify_cityblock(x):
    d = [distance.cityblock(x, m) for m in means]
    return np.argmin(d)

def classify_chebyshev(x):
    d = [distance.chebyshev(x, m) for m in means]
    return np.argmin(d)

def classify_mahalanobis(x):
    d = [distance.mahalanobis(x, means[i], incovs[i]) for i in range(len(means))]
    return np.argmin(d)

pred_eu   = np.array([classify_euclidean(x)   for x in X])
pred_city = np.array([classify_cityblock(x)   for x in X])
pred_cheb = np.array([classify_chebyshev(x)   for x in X])
pred_mah  = np.array([classify_mahalanobis(x) for x in X])

numobs = len(y)

bad_eu   = pred_eu   != y
bad_city = pred_city != y
bad_cheb = pred_cheb != y
bad_mah  = pred_mah  != y

b_eu   = np.sum(bad_eu)   / numobs
b_city = np.sum(bad_city) / numobs
b_cheb = np.sum(bad_cheb) / numobs
b_mah  = np.sum(bad_mah)  / numobs

print('euclidean  ', round(float(b_eu), 3),   f'({np.sum(bad_eu)}/{numobs})')
print('cityblock  ', round(float(b_city), 3), f'({np.sum(bad_city)}/{numobs})')
print('chebyshev  ', round(float(b_cheb), 3), f'({np.sum(bad_cheb)}/{numobs})')
print('mahalanobis', round(float(b_mah), 3),  f'({np.sum(bad_mah)}/{numobs})')

def plot_result(X, y, bad, markers, title):
    plt.figure(figsize=(6, 5))
    for i, label in enumerate(labels):
        plt.scatter(X[y == i, 0], X[y == i, 1], label=label, marker=markers[i])
    plt.scatter(X[bad, 0], X[bad, 1], color='m', s=50, label='error', marker='x')
    plt.xlabel('flipper length (scaled)')
    plt.ylabel('flipper width (scaled)')
    plt.title(title)
    plt.legend()

plot_result(X, y, bad_eu,   markers, f'euclid distance - error ratio = {b_eu:.2f}')
plot_result(X, y, bad_city, markers, f'cityblock distance - error ratio = {b_city:.2f}')
plot_result(X, y, bad_cheb, markers, f'chebyshev distance - error ratio = {b_cheb:.2f}')
plot_result(X, y, bad_mah,  markers, f'mahalanobis distance - error ratio = {b_mah:.2f}')

plt.show()