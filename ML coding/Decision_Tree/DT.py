import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Dataset
data = {
    'Age': ['<30', '<30', '>=30', '>=30'],
    'Eats_Pizza': ['Yes', 'No', 'Yes', 'No'],
    'Exercises': ['No', 'Morning', 'No', 'Morning'],
    'Fitness': ['Unfit', 'Fit', 'Unfit', 'Fit']
}

df = pd.DataFrame(data)

# Encoding
df_encoded = df.replace({
    '<30': 0, '>=30': 1,
    'Yes': 1, 'No': 0,
    'Morning': 1
})

X = df_encoded[['Age', 'Eats_Pizza', 'Exercises']]
y = df_encoded['Fitness'].replace({'Unfit': 0, 'Fit': 1})

# Model Training
model = DecisionTreeClassifier(criterion="entropy")
model.fit(X, y)

# Plot Tree
plt.figure(figsize=(8,5))
plot_tree(model, feature_names=X.columns, class_names=['Unfit','Fit'], filled=True)
plt.savefig("decision_tree.png")

# Predictions
new_person_1 = [[0, 1, 0]]   # 25-year-old, eats pizza, no exercise
new_person_2 = [[1, 0, 1]]   # 40-year-old, morning exercise

print("Prediction for 25-year-old pizza eater:", model.predict(new_person_1))
print("Prediction for 40-year-old morning exerciser:", model.predict(new_person_2))
