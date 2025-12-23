import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd

def preprocess_data(input_path, output_path):
    df = pd.read_csv(input_path)

    df = df.drop_duplicates()

    df = df.drop(columns=['student_id', 'gender', 'school_type', 'parent_education', 'travel_time', 'extra_activities', 'overall_score', 'final_score'])

    numeric_features = df.select_dtypes(include=['float64', 'int64']).columns
    categorical_features = df.select_dtypes(include=['object']).columns

    scaler = StandardScaler()
    df[numeric_features] = scaler.fit_transform(df[numeric_features])

    encoder = LabelEncoder()
    df[categorical_features] = df[categorical_features].apply(encoder.fit_transform)

    numeric_features_for_outlier = df.select_dtypes(include=['float64', 'int64']).columns

    for col in numeric_features_for_outlier:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
    
    os.makedirs(output_path, exist_ok=True)
    df.to_csv(os.path.join(output_path, "Student_Performance_Preprocessing.csv"), index=False)

    return df

if __name__ == "__main__ ":
  BASE_DIR = os.path.dirname(os.path.abspath(__file__))
  INPUT_PATH = os.path.join(BASE_DIR, "Student_Performance_raw.csv")
  OUTPUT_PATH = os.path.join(BASE_DIR, "Student_Performance_Preprocessing")
  preprocess_data(INPUT_PATH, OUTPUT_PATH)