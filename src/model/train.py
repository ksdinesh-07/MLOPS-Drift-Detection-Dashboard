import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os
import json

print("Starting model training...")

# Generate synthetic dataset
def generate_training_data(n_samples=10000):
    np.random.seed(42)
    
    # Create realistic customer features
    data = {
        'age': np.random.normal(45, 15, n_samples),
        'income': np.random.normal(60000, 20000, n_samples),
        'credit_score': np.random.normal(700, 50, n_samples),
        'account_tenure': np.random.exponential(5, n_samples),
        'num_transactions': np.random.poisson(20, n_samples),
        'customer_satisfaction': np.random.uniform(1, 5, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create target (churn) with realistic relationships
    churn_prob = (
        0.3 * (df['age'] < 30).astype(int) +
        0.2 * (df['income'] < 40000).astype(int) +
        0.25 * (df['credit_score'] < 650).astype(int) +
        0.15 * (df['account_tenure'] < 1).astype(int) +
        0.1 * (df['num_transactions'] < 10).astype(int)
    )
    
    df['churn'] = (churn_prob + np.random.normal(0, 0.1, n_samples)) > 0.5
    df['churn'] = df['churn'].astype(int)
    
    return df

# Generate and prepare data
print(" Generating training data...")
df = generate_training_data()
X = df.drop('churn', axis=1)
y = df['churn']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

# Train model
print("🤖 Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Calculate accuracy
accuracy = model.score(X_test, y_test)
print(f" Model accuracy: {accuracy:.3f}")

# Save model
os.makedirs('models', exist_ok=True)
model_path = 'models/churn_model.pkl'
joblib.dump(model, model_path)
print(f" Model saved to {model_path}")

# Save reference statistics for drift detection
reference_stats = {
    'mean': X_train.mean().to_dict(),
    'std': X_train.std().to_dict(),
    'quantiles': X_train.quantile([0.25, 0.5, 0.75]).to_dict()
}

stats_path = 'models/reference_stats.pkl'
joblib.dump(reference_stats, stats_path)
print(f" Reference statistics saved to {stats_path}")

# Also save as JSON for easy viewing
with open('models/reference_stats.json', 'w') as f:
    # Convert numpy values to Python floats
    json_stats = {
        'mean': {k: float(v) for k, v in reference_stats['mean'].items()},
        'std': {k: float(v) for k, v in reference_stats['std'].items()}
    }
    json.dump(json_stats, f, indent=2)

print("\n Training complete! Files saved in 'models/' directory")
print("\n Feature names:", list(X.columns))
