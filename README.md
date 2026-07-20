# Multi-Label Disease Prediction and Remedy Recommendation System

## Overview
A highly unique, professional, and explainable AI-powered application that predicts potential diseases based on a given set of symptoms using an XGBoost `MultiOutputClassifier`. It includes a smart confidence-threshold filtering system, SHAP-based feature importance visualization, and an advanced rule-based remedy engine for personalized medical suggestions.

## Features
- **Multi-Label Prediction:** Uses XGBoost for identifying multiple concurrent disease probabilities.
- **Explainable AI (SHAP):** Visualizes the contribution of each symptom to the prediction.
- **Contextual Remedy Engine:** Returns specific diets, hydration levels, severity, and emergency warning signs based on predicted diseases.
- **Confidence Filtering:** Ignores low-probability predictions, preventing unnecessary panics.

## Architecture
- `app.py`: Streamlit main UI module displaying interactive widgets.
- `predict.py`: Inference and evaluation engine, builds SHAP insights locally.
- `train_model.py`: Automates dataset loading, MLP binarization, training, saving matrices and evaluation.
- `remedy_engine.py`: Dynamic JSON-style structural recommendation maps defining severity and urgency protocols.
- `utils.py`: Reusable functional logic isolating strict input validation safely.
- `dataset/`: Hosts the proprietary logical `.csv` generated for realistic distribution handling.

## How to Run locally
1. Install dependencies: 
   ```bash
   pip install -r requirements.txt
   ```
2. Run model training and validation: 
   ```bash
   python train_model.py
   ```
3. Launch Streamlit Application: 
   ```bash
   streamlit run app.py
   ```

## Viva Q&A
**Q1: Why XGBoost with MultiOutputClassifier?**
A1: Traditional classifiers predict single categorical targets. By wrapping XGBoost in a MultiOutputClassifier, we accommodate scenarios where symptoms indicate mixed pathogens (e.g., Asthma + Cold independently). XGBoost natively offers high performance and deals well with sparse symptomatic vectors generated via MultiLabelBinarizer.

**Q2: What is the purpose of SHAP in this project?**
A2: SHAP provides local feature interpretability, allowing both users and domain experts to see *why* the model predicted a certain disease based on the magnitude and direction of symptomatic impact, significantly growing trustworthiness in Medical AI structures.

## Implementation Steps
1. Hand-crafted synthetic symptom dataset creation supporting multiple diseases overlapping per row.
2. Building an isolated remedy engine architecture to allow scalability.
3. Training `MultiLabelBinarizer` objects avoiding typical one-hot-encoding memory pitfalls.
4. Integrating SHAP via `TreeExplainer` specifically targeting sub-estimators mapped inside multi-output layers.
5. Deploying an aesthetically fluid Streamlit frontend focusing on UX metrics.
