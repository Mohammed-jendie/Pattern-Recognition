import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from scipy.spatial import distance

iris = load_iris()
#iris is dataset about iris flower (sepal & petal) 
# the first,second for sepal length and width and the third,fourth for petal
X= iris.data[:,:2] #length & width
y=iris.target
labels = iris.target_names
markers = ['o','s','^'] #cirle,square,tra

plt.figure(figsize=(6,6))
for i,label in enumerate(labels):
    plt.scatter(X[y==i,0],X[y==i,1],label=label,marker=markers[i])
plt.legend()

scaler = StandardScaler()
X = scaler.fit_transform(X)

means = [np.mean(X[y==i],axis=0) for i in np.unique(y)]
covs = [np.cov(X[y==i],rowvar= False )for i in np.unique(y)] #properites by default on rows
incovs = [np.linalg.inv(c) for c in covs]

def classify_euclidean(x) :
    d = [distance.euclidean(x, m) for m in means]
    return np.argmin(d)
def classify_mahalanobis(x) :
    d = [distance.mahalanobis(x, means[i], incovs[i]) for i in range(len(means))]
    return np.argmin(d)

pred_eu = np.array([classify_euclidean(x) for x in X] )
pred_mah = np.array([classify_mahalanobis(x) for x in X] )

numobs = len(y) 

bad_eu = pred_eu != y
bad_mah = pred_mah != y


b_eu = np.sum(bad_eu) / numobs
b_mah = np.sum(bad_mah) / numobs

print(b_eu)
print(b_mah)

def plot_result(X,y,bad,markers,title) :
    plt.figure(figsize=(6,5))
    for i,label in enumerate(labels) :
        plt.scatter(X[y==i,0],X[y==i,1],label=label,marker=markers[i])
    plt.scatter(X[bad,0] , X[bad,1] , color='m' , s=50 , label='error',marker='x')
    plt.xlabel('sepal length (scaled)')
    plt.ylabel('sepal width (scaled)')
    plt.title(title)
    plt.legend()

plot_result(X, y, bad_eu, markers, f'ecud distance - error ratio = {b_eu:.2f}')
plot_result(X, y, bad_mah, markers, f'mah distance - error ratio = {b_mah:.2f}')




