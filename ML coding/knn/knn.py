import numpy as np
from math import sqrt
from collections import Counter

# Existing dataset
points = [
    (75, 10, "No"),
    (90, 5, "No"),
    (50, 15, "Yes"),
    (60, 8, "Yes")
]

# New customer
new_point = (70, 7)

distances = []

# Euclidean Distance Calculation
for p in points:
    d = sqrt((new_point[0] - p[0])**2 + (new_point[1] - p[1])**2)
    distances.append((d, p[2]))

# Sort based on distance
distances.sort(key=lambda x: x[0])

# Choose k = 3 nearest neighbors
k = 3
neighbors = distances[:k]

# Majority vote
result = Counter([n[1] for n in neighbors]).most_common(1)[0][0]

print("Distances (sorted):", distances)
print("3 nearest neighbors:", neighbors)
print("Predicted Churn:", result)
