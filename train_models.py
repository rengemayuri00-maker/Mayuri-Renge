import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv('/home/claude/project.csv')
df['date'] = pd.to_datetime(df['date'], dayfirst=True)
df['month'] = df['date'].dt.month
df['day_of_year'] = df['date'].dt.dayofyear

# Fix outlier pressure
df['meanpressure'] = df['meanpressure'].apply(lambda x: np.nan if x < 900 else x)
df['meanpressure'] = df['meanpressure'].fillna(df['meanpressure'].median())

features = ['humidity', 'wind_speed', 'meanpressure', 'month', 'day_of_year']
target = 'meantemp'

X = df[features].values
y = df[target].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

models = {
    'Linear Regression':    (LinearRegression(), True),
    'Ridge Regression':     (Ridge(alpha=1.0), True),
    'Lasso Regression':     (Lasso(alpha=0.1), True),
    'Random Forest':        (RandomForestRegressor(n_estimators=100, random_state=42), False),
    'Gradient Boosting':    (GradientBoostingRegressor(n_estimators=100, random_state=42), False),
    'SVR':                  (SVR(kernel='rbf', C=10, epsilon=0.5), True),
}

results = {}
for name, (model, use_sc) in models.items():
    Xtr = X_train_sc if use_sc else X_train
    Xte = X_test_sc if use_sc else X_test
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    results[name] = {'RMSE': round(rmse,4), 'MAE': round(mae,4), 'R2': round(r2,4)}
    print(f"{name:25s} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")

best_name = max(results, key=lambda k: results[k]['R2'])
print(f"\n✅ Best Model: {best_name} (R²={results[best_name]['R2']})")

best_model, best_use_sc = models[best_name]
# Retrain on full data
full_scaler = StandardScaler()
X_all_sc = full_scaler.fit_transform(X)
if best_use_sc:
    best_model.fit(X_all_sc, y)
else:
    best_model.fit(X, y)

joblib.dump(best_model, '/home/claude/best_model.pkl')
joblib.dump(full_scaler, '/home/claude/scaler.pkl')

meta = {'best_model_name': best_name, 'uses_scaler': best_use_sc, 'features': features, 'results': results}
with open('/home/claude/model_meta.json', 'w') as f:
    json.dump(meta, f, indent=2)
print("Done.")
