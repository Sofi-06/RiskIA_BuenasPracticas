"""Model and scaler loading utilities."""

import joblib
import os
from typing import Tuple, Any


class ModelLoader:
    """Helpers to load ML artifacts from disk."""
    
    @staticmethod
    def load_model(model_path: str) -> Any:
        """Load and return model at model_path (raises if missing)."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            return joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load model from {model_path}: {e}")
    
    @staticmethod
    def load_scaler(scaler_path: str) -> Any:
        """Load and return scaler at scaler_path (raises if missing)."""
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
        
        try:
            return joblib.load(scaler_path)
        except Exception as e:
            raise Exception(f"Failed to load scaler from {scaler_path}: {e}")
    
    @staticmethod
    def load_prediction_artifacts(
        model_path: str = "xgboost_model.pkl",
        scaler_path: str = "scaler.pkl"
    ) -> Tuple[Any, Any]:
        """Load model and scaler and return (model, scaler)."""
        model = ModelLoader.load_model(model_path)
        scaler = ModelLoader.load_scaler(scaler_path)
        return model, scaler
