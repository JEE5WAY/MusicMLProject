import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
# NEW IMPORT FOR SAVING
import joblib

# 1. Load the data
df = pd.read_csv('data/raw/dataset.csv')

# 2. Clean the data
df = df.drop(columns=['Unnamed: 0'])
df = df.dropna()
df = df.drop_duplicates()

# 3. Define Features (X) and Target (y)
feature_cols = ['danceability', 'energy', 'loudness', 'tempo']
X = df[feature_cols]
y = df['popularity']

# 4. Split into Train and Test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Initialize the Model
model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)

# 6. Train the Model
print("Training the Random Forest model...")
model.fit(X_train, y_train)

# 7. Test and Evaluate
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n================ EVALUATION RESULTS ================")
print(f"Mean Absolute Error (MAE): {mae:.2f} points")
print(f"R-squared (R2) Score: {r2:.4f}")
print("====================================================")

# 8. NEW: Save the trained model to a file
# This creates a portable 'music_model.joblib' file inside your models directory
model_path = 'models/music_model.joblib'
joblib.dump(model, model_path)

print(f"\nSuccessfully exported trained AI model to: {model_path}")
