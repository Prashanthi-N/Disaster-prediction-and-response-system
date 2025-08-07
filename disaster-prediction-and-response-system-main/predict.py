import pandas as pd
import joblib

# === Load model and encoder ===
model = joblib.load("disaster_classifier_top5_gb_model.pkl")
label_encoder = joblib.load("label_encoder_top5.pkl")

# === Load test data ===
df = pd.read_csv("DisasterDeclarationsSummaries.csv", low_memory=False)

# === Filter to only top 5 incident types ===
top_5_types = df['incidentType'].value_counts().head(5).index.tolist()
df = df[df['incidentType'].isin(top_5_types)].copy()

# === Feature engineering ===
df['declarationDate'] = pd.to_datetime(df['declarationDate'], errors='coerce')
df['month'] = df['declarationDate'].dt.month

def get_season(month):
    if month in [12, 1, 2]: return 'Winter'
    elif month in [3, 4, 5]: return 'Spring'
    elif month in [6, 7, 8]: return 'Summer'
    elif month in [9, 10, 11]: return 'Fall'
    return 'Unknown'

df['season'] = df['month'].apply(get_season)

# === Select model input features ===
features = [
    'state', 'region', 'fyDeclared', 'tribalRequest',
    'fipsStateCode', 'fipsCountyCode', 'declarationType',
    'month', 'season'
]

# === Drop rows with missing values in features ===
df = df[features + ['incidentType']].dropna()

# === Save test.csv (raw input features only) ===
df[features].to_csv("test.csv", index=False)

# === Predict and save results ===
X = df[features]
y_pred = model.predict(X)
df['Predicted_Disaster_Type'] = label_encoder.inverse_transform(y_pred)

# === Save test_with_predictions.csv ===
df.to_csv("test_with_predictions.csv", index=False)
print("✅ Prediction complete. Files saved:\n- test.csv\n- test_with_predictions.csv")
