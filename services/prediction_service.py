"""Prediction service: model prediction and risk classification."""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


class PredictionService:
    """Encapsulates prediction and risk-level logic."""
    
    def __init__(self, predictor, scaler, feature_columns: list):
        """Store model, scaler and expected feature order."""
        self.predictor = predictor
        self.scaler = scaler
        self.feature_columns = feature_columns
    
    def predict_default_probability(self, features: Dict[str, float]) -> float:
        """Return model probability (0-1) for provided features."""
        # Create DataFrame with features in correct order
        df = pd.DataFrame([features], columns=self.feature_columns)
        
        # Scale features
        X_scaled = self.scaler.transform(df[self.feature_columns])
        
        # Get probability for positive class (default)
        idx_pos = int(np.where(self.predictor.classes_ == 1)[0][0])
        probability = self.predictor.predict_proba(X_scaled)[0][idx_pos]
        
        return float(probability)
    
    def classify_risk_level(self, probability: float) -> str:
        """Map probability percentage to risk band."""
        if probability < 30:
            return "Low"
        elif probability < 60:
            return "Medium"
        else:
            return "High"
    
    def predict_with_risk_level(self, features: Dict[str, float]) -> Tuple[float, str]:
        """Convenience: return (prob%, risk_level)."""
        prob = self.predict_default_probability(features)
        prob_percentage = round(prob * 100, 2)
        risk_level = self.classify_risk_level(prob_percentage)
        
        return prob_percentage, risk_level
