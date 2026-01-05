import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

data = {
    "CustomerID": [1, 2, 3, 4, 5, 6],
    "Income": [15, 15, 16, 16, 17, 17],
    "Score": [39, 81, 6, 77, 40, 76]
}

df = pd.DataFrame(data)

X = df[['Income', 'Score']].values

# Dendrogram
linked = linkage(X, method='ward')

plt.figure(figsize=(8,5))
dendrogram(linked,
           labels=df['CustomerID'].values,
           distance_sort='ascending')
plt.title("Dendrogram - Hierarchical Clustering")
plt.xlabel("Customer ID")
plt.ylabel("Euclidean Distance")
plt.savefig("dendrogram.png")

# Agglomerative Clustering (2 clusters)
cluster = AgglomerativeClustering(n_clusters=2, linkage='ward')
df['Cluster'] = cluster.fit_predict(X)

print(df)
