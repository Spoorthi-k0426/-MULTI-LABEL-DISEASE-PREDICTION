"""
train_model.py
--------------
Handles data loading, preprocessing, model training, evaluation and saving.
Uses MultiOutputClassifier wrapping XGBClassifier for multi-label disease prediction.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (
    hamming_loss, precision_score, recall_score, f1_score,
    classification_report, multilabel_confusion_matrix
)
import joblib
import os
import sys
from utils import get_logger
import warnings

warnings.filterwarnings('ignore')
logger = get_logger("train_model")


def load_and_preprocess(csv_path):
    """
    Load the CSV dataset and parse semicolon-delimited symptom/disease lists.
    Returns symptom lists and disease lists as Python lists of lists.
    """
    logger.info(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Parse semicolon-separated values within each cell
    df['Symptoms'] = df['Symptoms'].apply(
        lambda x: [s.strip().lower() for s in str(x).split(';') if s.strip()]
    )
    df['Diseases'] = df['Diseases'].apply(
        lambda x: [d.strip() for d in str(x).split(';') if d.strip()]
    )

    # Drop any rows that ended up with empty symptoms or diseases
    df = df[df['Symptoms'].map(len) > 0]
    df = df[df['Diseases'].map(len) > 0]

    logger.info(f"Loaded {len(df)} valid rows.")
    return df


def train_system():
    """
    Full training pipeline: load → binarize → split → train → evaluate → save.
    """
    try:
        # ------ 1. Load & preprocess ------
        df = load_and_preprocess('dataset/sample_dataset.csv')

        # ------ 2. Binarize symptoms (features) and diseases (labels) ------
        logger.info("Binarizing symptoms and disease labels...")
        mlb_symptoms = MultiLabelBinarizer()
        X = mlb_symptoms.fit_transform(df['Symptoms'])

        mlb_diseases = MultiLabelBinarizer()
        y = mlb_diseases.fit_transform(df['Diseases'])

        logger.info(f"Feature space: {X.shape[1]} unique symptoms")
        logger.info(f"Label space  : {y.shape[1]} unique diseases → {list(mlb_diseases.classes_)}")

        # ------ 3. Train / test split ------
        logger.info("Splitting dataset (80/20)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # ------ 4. Build MultiOutput XGBoost classifier ------
        logger.info("Initializing XGBoost MultiOutput Classifier...")
        base_xgb = XGBClassifier(
            max_depth=4,
            learning_rate=0.15,
            n_estimators=120,
            eval_metric='logloss',
            use_label_encoder=False,
            random_state=42,
            verbosity=0
        )
        clf = MultiOutputClassifier(base_xgb)

        # ------ 5. Train ------
        logger.info("Training model...")
        clf.fit(X_train, y_train)

        # ------ 6. Evaluate ------
        logger.info("Evaluating model on test set...")
        y_pred = clf.predict(X_test)

        ham = hamming_loss(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec  = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1   = f1_score(y_test, y_pred, average='macro', zero_division=0)

        logger.info("=========== Evaluation Metrics ===========")
        logger.info(f"  Hamming Loss : {ham:.4f}")
        logger.info(f"  Precision    : {prec:.4f}")
        logger.info(f"  Recall       : {rec:.4f}")
        logger.info(f"  F1-Score     : {f1:.4f}")
        logger.info("==========================================")

        # Multi-label confusion matrices (one per disease)
        mcm = multilabel_confusion_matrix(y_test, y_pred)
        for idx, disease in enumerate(mlb_diseases.classes_):
            tn, fp, fn, tp = mcm[idx].ravel()
            logger.info(f"  [{disease}]  TP={tp}  FP={fp}  FN={fn}  TN={tn}")

        # ------ 7. Sample predictions ------
        logger.info("Running sample prediction on first 3 test rows...")
        for i in range(min(3, len(X_test))):
            probs_row = clf.predict_proba(X_test[i:i+1])
            results = {}
            for j, disease in enumerate(mlb_diseases.classes_):
                if isinstance(probs_row, list):
                    p = probs_row[j]
                    if p.shape[1] == 2:
                        results[disease] = float(p[0][1])
                    else:
                        results[disease] = float(p[0][0]) if clf.estimators_[j].classes_[0] == 1 else 0.0
                else:
                    results[disease] = float(probs_row[0][j])
            top3 = sorted(results.items(), key=lambda x: x[1], reverse=True)[:3]
            logger.info(f"  Sample {i+1} top-3: {top3}")

        # ------ 8. Save artefacts ------
        os.makedirs('models', exist_ok=True)
        joblib.dump(clf, 'models/clf_model.joblib')
        joblib.dump(mlb_symptoms, 'models/mlb_symptoms.joblib')
        joblib.dump(mlb_diseases, 'models/mlb_diseases.joblib')

        logger.info("Training complete — models saved to 'models/' directory.")

    except Exception as e:
        logger.error(f"Error during training: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    train_system()
