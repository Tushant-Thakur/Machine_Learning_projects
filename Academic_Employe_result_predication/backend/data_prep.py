import pandas as pd
import os

# Resolve dataset paths dynamically
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

def clean_student_data():
    path = os.path.join(DATA_DIR, "StudentsPerformance.csv")
    df = pd.read_csv(path)
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    return df

def clean_placement_data():
    path = os.path.join(DATA_DIR, "Placement_Data_Full_Class.csv")
    df = pd.read_csv(path)
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    return df

if __name__ == "__main__":
    students = clean_student_data()
    placements = clean_placement_data()

    students.to_csv(os.path.join(DATA_DIR, "students_clean.csv"), index=False)
    placements.to_csv(os.path.join(DATA_DIR, "placement_clean.csv"), index=False)

    print("✅ Cleaned datasets saved successfully!")

