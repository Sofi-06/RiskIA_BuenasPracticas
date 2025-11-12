"""Database models (SQLAlchemy)."""

from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()


class LoanApplication(db.Model):
    """LoanApplication model storing applicant data and prediction."""
    
    __tablename__ = "loan_applications"
    __table_args__ = (
        db.Index("ix_loan_applications_created_at", "created_at"),
    )

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)

    # Personal identification data
    email = db.Column(db.String(120), nullable=False)
    documento = db.Column(db.String(50), nullable=False)

    # Applicant demographic and financial features
    Age = db.Column(db.Float, nullable=False)
    Income = db.Column(db.Float, nullable=False)
    LoanAmount = db.Column(db.Float, nullable=False)
    CreditScore = db.Column(db.Float, nullable=False)
    MonthsEmployed = db.Column(db.Float, nullable=False)
    NumCreditLines = db.Column(db.Float, nullable=False)
    InterestRate = db.Column(db.Float, nullable=False)
    LoanTerm = db.Column(db.Float, nullable=False)
    DTIRatio = db.Column(db.Float, nullable=False)

    # Categorical features (encoded as numeric)
    EmploymentType = db.Column(db.Float, nullable=False)
    MaritalStatus = db.Column(db.Float, nullable=False)
    HasMortgage = db.Column(db.Float, nullable=False)
    HasDependents = db.Column(db.Float, nullable=False)
    LoanPurpose = db.Column(db.Float, nullable=False)
    HasCoSigner = db.Column(db.Float, nullable=False)
    Education_num = db.Column(db.Float, nullable=False)

    # Prediction result
    prediccion = db.Column(db.Float, nullable=False)

    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.now, nullable=False)

    def __repr__(self):
        """Readable summary used for logging and debugging."""
        return (
            f"PREDICCIÓN DE MORA: {self.prediccion:.1f}% | "
            f"Edad: {self.Age} años, "
            f"Ingreso: ${self.Income:,.0f}, "
            f"Monto préstamo: ${self.LoanAmount:,.0f}, "
            f"Score crediticio: {self.CreditScore:.0f}, "
            f"DTI: {self.DTIRatio*100:.1f}%"
        )
