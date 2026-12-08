# 🐧 Palmer Penguins Species Classifier & Interactive Dashboard

An end-to-end machine learning classification and data visualization project built with **Python**, **scikit-learn**, and **Plotly**, deployed as an interactive static web dashboard via GitHub Pages.

🔗 **Live Interactive Dashboard:** https://boomir2924-byte.github.io/palmer-penguins-classifier/


---

## 📌 Project Overview

This project classifies three Antarctic penguin species (**Adelie**, **Chinstrap**, and **Gentoo**) using physical morphological measurements from the Palmer Archipelago (Antarctica) dataset. Rather than stopping at a Jupyter Notebook, the Python pipeline compiles the model diagnostics and interactive 3D visualizations into a standalone HTML dashboard.

### Key Features
* **Automated Data Cleaning:** Handles missing values (`NaN`) and standardizes categorical fields (`species`, `sex`) across raw survey records.
* **Random Forest Classification:** Trains a 100-tree ensemble classifier (`scikit-learn`) on bill length, bill depth, flipper length, and body mass.
* **Interactive 3D Cluster Exploration:** Rotate, zoom, and filter species clusters in 3D space (`Plotly`) differentiated by species color and biological sex markers.
* **Model Interpretability:** Visualizes **Feature Importance** percentages and a **Confusion Matrix** heatmap evaluated on a 25% holdout test split.

---

## 🛠️ Tech Stack

| Category | Tools Used |
| :--- | :--- |
| **Language** | Python 3.12 |
| **Data Processing** | `pandas`, `numpy` |
| **Machine Learning** | `scikit-learn` (Random Forest, Train/Test Split, Metrics) |
| **Data Visualization** | `plotly` (`plotly.express`) |
| **Deployment** | HTML5 / CSS3, GitHub Pages |

---

## 📂 Repository Structure

```text
palmer-penguins-classifier/
├── build_penguins.py   # Data ingestion, cleaning, model training & HTML generator
├── index.html          # Generated standalone interactive web dashboard
└── README.md           # Project documentation
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd palmer-penguins-classifier
   ```

2. **Install dependencies:**
   ```bash
   pip install pandas scikit-learn plotly
   ```

3. **Generate the dashboard:**
   ```bash
   python build_penguins.py
   ```

4. **View in browser:**
   Open the generated `index.html` file in any modern web browser.

---

## 📊 Model Insights

* **Top Predictive Features:** **Bill Length (mm)** and **Flipper Length (mm)** provide the strongest separation between *Adelie*, *Chinstrap*, and *Gentoo* species.
* **Cluster Separation:** *Gentoo* penguins form a distinct high-mass, long-flipper cluster, whereas *Adelie* and *Chinstrap* overlap in body mass and flipper length but separate cleanly along bill length.
