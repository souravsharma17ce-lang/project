import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

# Generate sample insurance data
np.random.seed(42)
n_samples = 1000

data = {
    'age': np.random.randint(18, 80, n_samples),
    'sex': np.random.choice(['male', 'female'], n_samples),
    'bmi': np.random.uniform(15, 50, n_samples),
    'children': np.random.randint(0, 6, n_samples),
    'smoker': np.random.choice(['yes', 'no'], n_samples),
    'region': np.random.choice(['southwest', 'southeast', 'northwest', 'northeast'], n_samples)
}

# Create DataFrame
df = pd.DataFrame(data)

# Generate target variable (charges) based on features
# Realistic formula for insurance charges
df['charges'] = (
    250 * df['age'] +
    50 * df['bmi'] +
    1000 * (df['smoker'] == 'yes').astype(int) +
    300 * df['children'] +
    np.random.normal(0, 1000, n_samples)  # Add some noise
)

# Ensure charges are positive
df['charges'] = df['charges'].clip(lower=0)

print("Dataset created with shape:", df.shape)
print(df.head())

# Prepare features and target
X = df.drop('charges', axis=1)
y = df['charges']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['age', 'bmi', 'children']),
        ('cat', OneHotEncoder(drop='first'), ['sex', 'smoker', 'region'])
    ])

# Create full pipeline with model
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', LinearRegression())
])

# Train model
print("\nTraining model...")
pipeline.fit(X_train, y_train)

# Evaluate
train_score = pipeline.score(X_train, y_train)
test_score = pipeline.score(X_test, y_test)
print(f"Train R² Score: {train_score:.4f}")
print(f"Test R² Score: {test_score:.4f}")

# Save model
model_path = "INSURENCE.pkl"
with open(model_path, "wb") as f:
    pickle.dump(pipeline, f)

print(f"\n✅ Model saved to {model_path}")

# Test the model with sample data
test_input = pd.DataFrame([{
    'age': 30,
    'sex': 'male',
    'bmi': 25.0,
    'children': 0,
    'smoker': 'no',
    'region': 'southwest'
}])

prediction = pipeline.predict(test_input)[0]
print(f"\nTest prediction for 30-year-old male, non-smoker: ₹{prediction:.2f}")
