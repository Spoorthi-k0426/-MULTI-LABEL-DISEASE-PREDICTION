"""
predict.py
----------
Inference module: loads saved models, accepts symptom lists, returns ranked
disease probabilities and SHAP explanations.
"""

import joblib
import numpy as np
import shap
import warnings
from utils import validate_symptoms

warnings.filterwarnings('ignore')


class DiseasePredictor:
    """
    Loads the trained MultiOutputClassifier and binarizers,
    provides prediction and SHAP explanation functionality.
    """

    def __init__(self, model_dir='models'):
        try:
            self.clf = joblib.load(f'{model_dir}/clf_model.joblib')
            self.mlb_symptoms = joblib.load(f'{model_dir}/mlb_symptoms.joblib')
            self.mlb_diseases = joblib.load(f'{model_dir}/mlb_diseases.joblib')
            self.known_symptoms = list(self.mlb_symptoms.classes_)
            self.known_diseases = list(self.mlb_diseases.classes_)
        except Exception as e:
            raise RuntimeError(f"Could not load models from '{model_dir}/': {e}")

    # ------------------------------------------------------------------ #
    #  Core prediction                                                     #
    # ------------------------------------------------------------------ #
    def predict(self, symptoms_list):
        """
        Parameters
        ----------
        symptoms_list : list[str]
            Raw symptom strings from the user.

        Returns
        -------
        disease_probs : dict[str, float] | None
            Mapping of disease name → positive-class probability.
        valid_symptoms : list[str]
            Symptoms that matched the training vocabulary.
        unknown : list[str]
            Symptoms the model does not recognise.
        """
        # Normalise input
        symptoms_list = [str(s).strip().lower() for s in symptoms_list]
        valid_symptoms, unknown = validate_symptoms(symptoms_list, self.known_symptoms)

        if not valid_symptoms:
            return None, [], symptoms_list

        # Binarize
        X_input = self.mlb_symptoms.transform([valid_symptoms])

        # Extract per-disease probabilities
        probabilities = self.clf.predict_proba(X_input)

        disease_probs = {}
        for i, disease in enumerate(self.known_diseases):
            try:
                if isinstance(probabilities, list):
                    p = probabilities[i]
                    if p.shape[1] == 2:
                        # Normal case: estimator saw both 0 and 1 during training
                        prob_positive = float(p[0][1])
                    else:
                        # Edge case: estimator only saw one class
                        seen_class = int(self.clf.estimators_[i].classes_[0])
                        prob_positive = float(p[0][0]) if seen_class == 1 else 0.0
                else:
                    prob_positive = float(probabilities[0][i])
            except Exception:
                prob_positive = 0.0

            disease_probs[disease] = prob_positive

        return disease_probs, valid_symptoms, unknown

    # ------------------------------------------------------------------ #
    #  SHAP explanations                                                   #
    # ------------------------------------------------------------------ #
    def get_shap_values(self, symptoms_list, disease_name):
        """
        Compute SHAP values for a specific disease estimator
        given a list of (valid) symptom strings.

        Returns (explainer, shap_values_1d, feature_names) or (None, None, None).
        """
        try:
            disease_idx = self.known_diseases.index(disease_name)
        except ValueError:
            return None, None, None

        try:
            X_input = self.mlb_symptoms.transform([symptoms_list])
            estimator = self.clf.estimators_[disease_idx]

            explainer = shap.TreeExplainer(estimator)
            raw_shap = explainer.shap_values(X_input)

            # raw_shap may be a list (binary classification) or ndarray
            if isinstance(raw_shap, list):
                # Use class-1 values when available
                shap_vals = raw_shap[1][0] if len(raw_shap) > 1 else raw_shap[0][0]
            elif raw_shap.ndim == 3:
                shap_vals = raw_shap[0, :, 1] if raw_shap.shape[2] == 2 else raw_shap[0, :, 0]
            else:
                shap_vals = raw_shap[0]

            feature_names = np.array(self.known_symptoms)
            return explainer, shap_vals, feature_names

        except Exception as e:
            print(f"SHAP computation error for '{disease_name}': {e}")
            return None, None, None
