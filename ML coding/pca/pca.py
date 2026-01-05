import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Sample customer dataset (you can replace with Kaggle dataset)
data = {
    "SpendingHabits": [50, 60, 45, 80, 90, 30, 55, 75],
    "TransactionFreq": [10, 15, 7, 20, 25, 5, 12, 18],
    "CashAdvances": [200, 300, 150, 400, 450, 100, 220, 350]
}

df = pd.DataFrame(data)

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# PCA with 2 components
pca = PCA(n_components=2)
pca_result = pca.fit_transform(X_scaled)

df["PC1"] = pca_result[:, 0]
df["PC2"] = pca_result[:, 1]

print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print(df)

# Scatter plot
plt.figure(figsize=(7, 5))
plt.scatter(df["PC1"], df["PC2"])
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA – Customer Behavior Visualization")
plt.grid(True)
plt.savefig("pca_customer_behavior.png")
