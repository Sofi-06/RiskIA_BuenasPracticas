"""
Main Application Module.

This module initializes and configures the Flask application,
following SOLID principles.
"""

import os
from flask import Flask, render_template, request, flash
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect
from dotenv import load_dotenv

# Import SHAP safely; the project can run without it if not installed
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False

from forms import LoanForm
from models import db, LoanApplication
from services.prediction_service import PredictionService
from services import explanation_service
from services.explanation_service import ExplanationService

from repositories.loan_repository import LoanApplicationRepository
from utils.model_loader import ModelLoader
from utils.feature_engineer import FeatureEngineer

# ✅ Load environment variables (must be before creating the app)
load_dotenv()

# ✅ Verify API key is being read
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    print("⚠️  Warning: OPENAI_API_KEY not found in environment variables.")
else:
    print("🔑 OpenAI API key loaded successfully.")

# Initialize Flask application
app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev_secret")
app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv(
    "DATABASE_URL", "sqlite:///loan_applications.db"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["WTF_CSRF_ENABLED"] = False

print("🔗 Database URL:", app.config["SQLALCHEMY_DATABASE_URI"])

# Initialize extensions
db.init_app(app)
csrf = CSRFProtect(app)

# Feature columns expected by the model
FEATURE_COLUMNS = [
    "Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed",
    "NumCreditLines", "InterestRate", "LoanTerm", "DTIRatio",
    "EmploymentType", "MaritalStatus", "HasMortgage", "HasDependents",
    "LoanPurpose", "HasCoSigner", "Education_num"
]

FIXED_INTEREST_RATE = 9.25

# Load ML artifacts
try:
    predictor, scaler = ModelLoader.load_prediction_artifacts()
    explainer = None
    if SHAP_AVAILABLE:
        try:
            explainer = shap.TreeExplainer(predictor)
        except Exception:
            try:
                explainer = shap.Explainer(predictor)
            except Exception:
                explainer = None
    print("✅ ML artifacts loaded successfully")
except Exception as e:
    print(f"❌ Error loading ML artifacts: {e}")
    raise

# ✅ Initialize services
prediction_service = PredictionService(predictor, scaler, FEATURE_COLUMNS)
explanation_service = ExplanationService(
    explainer, 
    scaler, 
    openai_api_key  # ← ahora toma directamente la clave ya cargada
)
loan_repository = LoanApplicationRepository()


@app.route("/", methods=["GET", "POST"])
def index():
    """Main route for loan application submission."""
    form = LoanForm()
    prob = None
    risk_level = None
    explanation_data = None

    if form.validate_on_submit():
        try:
            print("📩 Request received:", request.form)
            form_data = _extract_form_data(form)

            features = FeatureEngineer.prepare_features(
                form_data, FEATURE_COLUMNS, FIXED_INTEREST_RATE
            )

            prob, risk_level = prediction_service.predict_with_risk_level(features)
            print(f"📊 Prediction: {prob}% ({risk_level} risk)")

            explanation_data = explanation_service.generate_explanation(
                features, FEATURE_COLUMNS, prob, risk_level
            )

            _save_loan_application(
                form.email.data, form.documento.data, prob, features
            )

            return render_template(
                "index.html",
                form=LoanForm(),
                prob=prob,
                risk_level=risk_level,
                explanation_data=explanation_data,
            )

        except Exception as e:
            flash(f"❌ Error processing request: {e}", "danger")
            print(f"❌ Error: {e}")
    else:
        if request.method == "POST":
            print("❌ Validation errors:", form.errors)
            for field, errors in form.errors.items():
                for error in errors:
                    flash(f"{form[field].label.text}: {error}", "danger")

    return render_template(
        "index.html",
        form=form,
        prob=prob,
        risk_level=risk_level,
        explanation_data=explanation_data,
    )


@app.route("/test-insert")
def test_insert():
    """Test route for database connectivity."""
    try:
        low_risk = loan_repository.create(
            email="low.risk@example.com",
            documento="123456789",
            prediccion=25.5,
            Age=45.0, 
            Income=120000.0, 
            LoanAmount=25000.0, 
            CreditScore=850.0,
            MonthsEmployed=120.0, 
            NumCreditLines=2.0, 
            InterestRate=0.95, 
            LoanTerm=24.0,
            DTIRatio=0.15, 
            EmploymentType=1.0, 
            MaritalStatus=1.0, 
            HasMortgage=1.0,
            HasDependents=0.0, 
            LoanPurpose=2.0, 
            HasCoSigner=1.0, 
            Education_num=4.0
        )

        high_risk = loan_repository.create(
            email="high.risk@example.com",
            documento="987654321",
            prediccion=85.5,
            Age=22.0, 
            Income=25000.0, 
            LoanAmount=45000.0, 
            CreditScore=520.0,
            MonthsEmployed=3.0, 
            NumCreditLines=8.0, 
            InterestRate=0.95, 
            LoanTerm=60.0,
            DTIRatio=0.95, 
            EmploymentType=0.0, 
            MaritalStatus=0.0, 
            HasMortgage=0.0,
            HasDependents=1.0, 
            LoanPurpose=1.0, 
            HasCoSigner=0.0, 
            Education_num=1.0
        )
        
        return f"✅ Insert successful:\n\nBAJO RIESGO:\n{low_risk}\n\nALTO RIESGO:\n{high_risk}"
    except Exception as e:
        return f"❌ Insert error: {e}"


def _extract_form_data(form: LoanForm) -> dict:
    """Extract relevant data from form."""
    return {col: float(getattr(form, col).data)
            for col in FEATURE_COLUMNS
            if hasattr(form, col) and col != "DTIRatio"} | {
        "MonthlyExpenses": float(form.MonthlyExpenses.data),
        "Income": float(form.Income.data)
    }


def _save_loan_application(email: str, document: str, prediction: float, features: dict) -> None:
    """Save loan application to database."""
    try:
        loan_repository.create(
            email=email,
            documento=document,
            prediccion=prediction,
            **features
        )
        flash("✅ Application saved successfully", "success")
        print("✅ Application saved to database")
    except Exception as e:
        flash(f"❌ Error saving application: {e}", "danger")
        print(f"❌ Database error: {e}")
        raise


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        print("✅ Database tables created")
    app.run(debug=True)
