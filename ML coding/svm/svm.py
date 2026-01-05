import numpy as np

def svm_decision(x1, x2):
    return x1 - 3*x2 + 10

x1 = 600
x2 = 2

result = svm_decision(x1, x2)

if result > 0:
    prediction = "+1 (Legitimate)"
else:
    prediction = "-1 (Fraudulent)"

print("Decision Function Output:", result)
print("Predicted Class:", prediction)
