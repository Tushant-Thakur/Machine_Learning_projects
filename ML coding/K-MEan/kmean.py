import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import pandas as pd

data = {
    "CustomerID": [1, 2, 3, 4, 5],
    "Income": [15, 20, 25, 70, 80],
    "Score": [39, 81, 6, 75, 12]
}

df = pd.DataFrame(data)

X = df[['Income', 'Score']]

kmeans = KMeans(n_clusters=2, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

print("Cluster Centers:")
print(kmeans.cluster_centers_)
print("\nCluster Labels:")
print(df[['CustomerID', 'Cluster']])

# Plotting
plt.scatter(df['Income'], df['Score'], c=df['Cluster'])
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, marker='X')
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means")
plt.savefig("kmeans_clusters.png")
