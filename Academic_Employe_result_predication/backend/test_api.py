import requests

academic_data = {
    "gender": "female",
    "lunch": "standard",
    "parental level of education": "bachelor's degree",
    "math score": 78,
    "reading score": 85,
    "writing score": 82
}

placement_data = {
    "gender": "M",
    "ssc_p": 78.0,
    "hsc_p": 75.0,
    "degree_p": 72.0,
    "etest_p": 68.0,
    "mba_p": 71.0,
    "workex": "Yes",
    "specialisation": "Mkt&Fin"
}

print("📘 Academic Prediction:", requests.post("http://127.0.0.1:5000/predict/academic", json=academic_data).json())
print("💼 Placement Prediction:", requests.post("http://127.0.0.1:5000/predict/placement", json=placement_data).json())
