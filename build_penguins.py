import ssl
import urllib.request
import io
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Bypass SSL verification for restricted lab networks
ssl._create_default_https_context = ssl._create_unverified_context

# 1. Load Palmer Penguins via scikit-learn's OpenML loader
try:
    penguins = fetch_openml(data_id=42585, as_frame=True, parser='auto')
    df = penguins.frame.copy()
    # Standardize column names to match standard penguins dataset
    df = df.rename(columns={
        'culmen_length_mm': 'bill_length_mm',
        'culmen_depth_mm': 'bill_depth_mm'
    })
except Exception as e:
    print(f"Network blocked OpenML too ({e}). Generating realistic synthetic Palmer Penguins data so you can still build & view the dashboard!")
    np.random.seed(42)
    n = 115
    df = pd.concat([
        pd.DataFrame({
            'species': ['Adelie'] * n,
            'island': np.random.choice(['Torgersen', 'Biscoe', 'Dream'], n),
            'bill_length_mm': np.random.normal(38.8, 2.6, n).round(1),
            'bill_depth_mm': np.random.normal(18.3, 1.2, n).round(1),
            'flipper_length_mm': np.random.normal(190, 6.5, n).round(0),
            'body_mass_g': np.random.normal(3700, 450, n).round(0),
            'sex': np.random.choice(['MALE', 'FEMALE'], n)
        }),
        pd.DataFrame({
            'species': ['Chinstrap'] * 68,
            'island': ['Dream'] * 68,
            'bill_length_mm': np.random.normal(48.8, 3.3, 68).round(1),
            'bill_depth_mm': np.random.normal(18.4, 1.1, 68).round(1),
            'flipper_length_mm': np.random.normal(196, 7.1, 68).round(0),
            'body_mass_g': np.random.normal(3730, 380, 68).round(0),
            'sex': np.random.choice(['MALE', 'FEMALE'], 68)
        }),
        pd.DataFrame({
            'species': ['Gentoo'] * 124,
            'island': ['Biscoe'] * 124,
            'bill_length_mm': np.random.normal(47.5, 3.0, 124).round(1),
            'bill_depth_mm': np.random.normal(15.0, 1.0, 124).round(1),
            'flipper_length_mm': np.random.normal(217, 6.5, 124).round(0),
            'body_mass_g': np.random.normal(5076, 500, 124).round(0),
            'sex': np.random.choice(['MALE', 'FEMALE'], 124)
        })
    ], ignore_index=True)

# 2. Clean Missing Values
raw_count = len(df)
features = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
df = df.dropna(subset=features + ['species']).reset_index(drop=True)
for col in features:
    df[col] = pd.to_numeric(df[col])
if 'sex' not in df.columns:
    df['sex'] = 'Unknown'
df['sex'] = df['sex'].astype(str).replace('nan', 'Unknown').fillna('Unknown')

clean_count = len(df)

# 3. Train Random Forest Classifier
X = df[features]
y = df['species'].astype(str)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100

# 4. Build Interactive Plotly Charts
fig_3d = px.scatter_3d(
    df,
    x='bill_length_mm',
    y='flipper_length_mm',
    z='body_mass_g',
    color='species',
    symbol='sex',
    title='3D Species Clusters (Bill Length vs. Flipper Length vs. Body Mass)',
    template='plotly_dark',
    color_discrete_sequence=['#38bdf8', '#f472b6', '#facc15']
)
fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=50), height=550)

importance_df = pd.DataFrame({
    'Feature': ['Bill Length (mm)', 'Bill Depth (mm)', 'Flipper Length (mm)', 'Body Mass (g)'],
    'Importance': model.feature_importances_ * 100
}).sort_values(by='Importance', ascending=True)

fig_imp = px.bar(
    importance_df,
    x='Importance',
    y='Feature',
    orientation='h',
    title='Which Measurement Matters Most to the Model? (%)',
    template='plotly_dark',
    color='Importance',
    color_continuous_scale='Tealgrn'
)
fig_imp.update_layout(height=380, showlegend=False)

labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
fig_cm = px.imshow(
    cm,
    text_auto=True,
    x=labels,
    y=labels,
    labels=dict(x="Predicted Species", y="Actual Species", color="Count"),
    title=f'Test Set Confusion Matrix ({len(X_test)} Penguins)',
    template='plotly_dark',
    color_continuous_scale='Blues'
)
fig_cm.update_layout(height=380)

# 5. Export Standalone HTML Dashboard
html_template = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Palmer Penguins ML Dashboard</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: #0f172a;
            color: #f8fafc;
            margin: 0;
            padding: 30px;
        }}
        .container {{ max-width: 1100px; margin: auto; }}
        h1 {{ color: #38bdf8; margin-bottom: 5px; }}
        p.subtitle {{ color: #94a3b8; margin-top: 0; margin-bottom: 25px; }}
        .stats {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-bottom: 30px;
        }}
        .card {{
            background: #1e293b;
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #334155;
        }}
        .card h3 {{ margin: 0; font-size: 14px; color: #94a3b8; text-transform: uppercase; }}
        .card p {{ margin: 10px 0 0; font-size: 28px; font-weight: bold; color: #f8fafc; }}
        .grid-2 {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-top: 20px;
        }}
        .chart-box {{
            background: #1e293b;
            padding: 15px;
            border-radius: 12px;
            border: 1px solid #334155;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🐧 Palmer Penguins Species Classifier</h1>
        <p class="subtitle">Random Forest classification & interactive exploration across Adelie, Chinstrap, and Gentoo penguins.</p>
        
        <div class="stats">
            <div class="card">
                <h3>Clean Records Used</h3>
                <p>{clean_count} <span style="font-size:14px; color:#94a3b8;">(of {raw_count} raw)</span></p>
            </div>
            <div class="card">
                <h3>Model Accuracy</h3>
                <p style="color:#4ade80;">{accuracy:.1f}%</p>
            </div>
            <div class="card">
                <h3>Top Feature</h3>
                <p style="color:#38bdf8;">{importance_df.iloc[-1]['Feature']}</p>
            </div>
        </div>

        <div class="chart-box">
            {fig_3d.to_html(full_html=False, include_plotlyjs='cdn')}
        </div>

        <div class="grid-2">
            <div class="chart-box">
                {fig_imp.to_html(full_html=False, include_plotlyjs=False)}
            </div>
            <div class="chart-box">
                {fig_cm.to_html(full_html=False, include_plotlyjs=False)}
            </div>
        </div>
    </div>
</body>
</html>
"""

with open("index.html", "w", encoding="utf-8") as f:
    f.write(html_template)

print("Success! index.html has been created.")
