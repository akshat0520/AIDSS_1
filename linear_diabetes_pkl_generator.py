import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# 1. Load the Datasets
# Ensure the CSV files are in the same directory or provide full paths
df_train = pd.read_csv('diabetes_training.csv')
df_test = pd.read_csv('diabetes_testing.csv')

# 2. Define Features and Target
# Based on your previous model schema
features = ['gender', 'age', 'hypertension', 'heart_disease', 
            'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level']
target = 'diabetes_risk_score'

X_train = df_train[features]
y_train = df_train[target]

# 3. Create the Preprocessing Pipeline
# This matches the structure seen in Source 2
numeric_features = ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 'blood_glucose_level']
categorical_features = ['gender', 'smoking_history']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# 4. Create the Full Pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# 5. Train the Model
print("Training model...")
model_pipeline.fit(X_train, y_train)

# 6. Evaluate (Optional)
score = model_pipeline.score(df_test[features], df_test[target])
print(f"Model R2 Score on Test Data: {score:.4f}")

# 7. Save the Model as PKL
output_filename = 'diabetes_linear_model.pkl'
with open(output_filename, 'wb') as f:
    pickle.dump(model_pipeline, f)

print(f"Model saved successfully as {output_filename}")