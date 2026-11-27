# 🧠 PersonaAI — Interactive Personality Type Predictor

An end-to-end Machine Learning web application that predicts personality types with **97% accuracy** using a Logistic Regression classifier, packaged inside an interactive 4-step **Streamlit** wizard with dynamic **Plotly** radar visualizations.
Demo link : https://personality-type-detector-using-logistic.onrender.com/
---

## ✨ Features

* **Guided 4-Step Behavioral Wizard:** Breaks 26 psychological and behavioral traits into four structured dimensions (*Social & Interpersonal*, *Work Style & Structure*, *Exploration & Mindset*, and *Lifestyle & Interests*) with persistent session state.
* **High-Accuracy ML Pipeline:** Powered by a Scikit-Learn Logistic Regression model paired with `StandardScaler` feature normalization and `LabelEncoder` class decoding.
* **Interactive Analytics & UI:** Features custom CSS animations, class probability breakdowns, and a live 4-axis Plotly Radar Chart mapping the user's behavioral profile.
* **Configurable Trait Scale:** Sidebar controls allow adjusting the input scoring scale to match custom dataset ranges.

---

## 🛠️ Tech Stack

* **Frontend & UI:** Streamlit, Custom CSS3, Plotly
* **Machine Learning:** Scikit-Learn (`LogisticRegression`, `StandardScaler`, `LabelEncoder`)
* **Data Processing:** Pandas, NumPy
* **Model Serialization:** Pickle

---

## 📊 Model Overview

* **Algorithm:** Logistic Regression
* **Validation Accuracy:** ~97%
* **Dropped Features:** `emotional_stability`, `stress_handling`, `creativity` (removed during feature selection)

### Active Input Features (26 Traits)

| Dimension | Features |
| :--- | :--- |
| **Social & Interpersonal** | `social_energy`, `alone_time_preference`, `talkativeness`, `group_comfort`, `party_liking`, `listening_skill`, `empathy`, `friendliness` |
| **Work Style & Structure** | `organization`, `leadership`, `public_speaking_comfort`, `routine_preference`, `planning`, `work_style_collaborative`, `decision_speed` |
| **Exploration & Mindset** | `deep_reflection`, `risk_taking`, `curiosity`, `excitement_seeking`, `spontaneity`, `adventurousness` |
| **Lifestyle & Interests** | `reading_habit`, `sports_interest`, `online_social_usage`, `travel_desire`, `gadget_usage` |

---

## 📁 Project Structure

```text
├── model building/
│   ├── logistic Que.ipynb                 # Data preprocessing, feature selection & model training
│   └── personality_synthetic_dataset.csv  # Dataset used for training & evaluation
├── app.py                                 # Streamlit 4-step web application
├── personality_model.pkl                  # Serialized bundle (model, scaler, label encoder & feature order)
├── requirements.txt                       # Python dependencies
└── README.md                              # Project documentation
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone [https://github.com/nachiket-mr360/personality_type_detector_using_logistic_regression.git](https://github.com/nachiket-mr360/personality_type_detector_using_logistic_regression.git)
cd personality_type_detector_using_logistic_regression
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

*(Or install directly via `pip install streamlit pandas numpy scikit-learn plotly`)*

### 3. Run the Application

```bash
streamlit run app.py
```
---

---
---

## 📸 How It Works

1. **Configure Scale:** Set the minimum and maximum trait scores in the left sidebar to match the dataset range.
2. **Complete the 4 Steps:** Rate yourself across all 26 behavioral sliders using the **Next →** and **← Previous** navigation controls.
3. **Analyze & Visualize:** Click **✨ Analyze & Predict** on the final step to view your predicted personality type, model confidence score, probability breakdown, and behavioral radar chart.