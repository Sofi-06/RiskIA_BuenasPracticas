"""Feature engineering helpers (DTI, prepare features)."""

from typing import Dict


class FeatureEngineer:
    """Helpers to transform and prepare model features."""
    
    @staticmethod
    def calculate_dti_ratio(income: float, expenses: float) -> float:
        """Return DTI ratio (expenses / income), 0.0 if income <= 0."""
        if income <= 0:
            return 0.0
        return round(expenses / income, 4)
    
    @staticmethod
    def prepare_features(
        form_data: Dict[str, float],
        feature_columns: list,
        fixed_interest_rate: float = 9.25
    ) -> Dict[str, float]:
        """Build feature dict in model order, apply fixed rate and DTI."""
        features = {}
        
        # Extract features in correct order (excluding DTIRatio initially)
        for col in feature_columns:
            if col == "DTIRatio":
                continue
            if col in form_data:
                features[col] = float(form_data[col])
        
        # Apply fixed interest rate
        features["InterestRate"] = fixed_interest_rate
        
        # Calculate DTI ratio if we have the necessary data
        if "Income" in form_data and "MonthlyExpenses" in form_data:
            features["DTIRatio"] = FeatureEngineer.calculate_dti_ratio(
                form_data["Income"],
                form_data["MonthlyExpenses"]
            )
        
        return features
