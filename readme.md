# Credit Risk Assessment System# Plataforma de Análisis de Riesgo Crediticio



A Flask-based web application for predicting credit default risk using machine learning and SHAP explainability, following SOLID principles.Este proyecto es una aplicación web construida con Flask que utiliza un modelo de Machine Learning (XGBoost) para predecir la probabilidad de mora en solicitudes de préstamos.



## 📋 Table of ContentsLa aplicación no solo entrega una predicción, sino que también ofrece una explicación detallada y personalizada del resultado utilizando **SHAP** (SHapley Additive exPlanations) y la **API de OpenAI**, haciendo el resultado comprensible para el usuario final.



- [Overview](#overview)## Características

- [Architecture](#architecture)

- [SOLID Principles](#solid-principles)- **Formulario Web**: Interfaz amigable para ingresar los datos de la solicitud de crédito.

- [Features](#features)- **Predicción de Riesgo**: Utiliza un modelo XGBoost pre-entrenado para calcular la probabilidad de mora.

- [Installation](#installation)- **Clasificación de Riesgo**: Categoriza el resultado en "Bajo", "Medio" o "Alto" para una comprensión rápida.

- [Usage](#usage)- **Explicabilidad con IA**:

- [Project Structure](#project-structure)    - Genera una explicación en lenguaje natural utilizando la API de OpenAI (GPT-4o-mini) que actúa como un asesor financiero.

- [API Documentation](#api-documentation)    - Ofrece un diagnóstico experto y recomendaciones personalizadas para mejorar el perfil crediticio.

- **Visualización de Datos (SHAP)**:

## 🎯 Overview    - **Gráfico de Fuerza (Force Plot)**: Gráfico interactivo que muestra las fuerzas que empujan la predicción hacia un lado u otro.

    - **Gráfico de Cascada (Waterfall Plot)**: Muestra el impacto aditivo de cada factor en la predicción.

This system provides credit risk assessment by analyzing applicant data and predicting the probability of loan default. It uses:    - **Gráfico de Decisión (Decision Plot)**: Ilustra el camino que toma la predicción desde el valor base hasta el resultado final.

    - **Gráfico de Resumen (Summary Plot)**: Muestra la importancia global de cada característica para el modelo.

- **XGBoost** machine learning model for prediction- **Persistencia de Datos**: Guarda cada solicitud y su resultado en una base de datos SQLite.

- **SHAP (SHapley Additive exPlanations)** for model interpretability

- **OpenAI GPT** for natural language explanations## Instalación

- **Flask** web framework for the application

- **SQLAlchemy** for database managementSigue estos pasos para configurar y ejecutar el proyecto en tu entorno local.



## 🏗️ Architecture### 1. Prerrequisitos



The application follows a **layered architecture** pattern:- Python 3.8 o superior.

- Git.

```

┌─────────────────────────────────────┐### 2. Clonar el Repositorio

│     Presentation Layer (Routes)     │

│    - Form handling                  │```bash

│    - Request/Response               │git clone <URL-del-repositorio>

└──────────────┬──────────────────────┘cd estesi

               │```

┌──────────────▼──────────────────────┐

│      Business Logic Layer           │### 3. Crear un Entorno Virtual

│    - PredictionService              │

│    - ExplanationService             │Es una buena práctica aislar las dependencias del proyecto.

└──────────────┬──────────────────────┘

               │```bash

┌──────────────▼──────────────────────┐# En Windows

│      Data Access Layer              │python -m venv .venv

│    - LoanApplicationRepository      │.venv\Scripts\activate

└──────────────┬──────────────────────┘

               │# En macOS/Linux

┌──────────────▼──────────────────────┐python3 -m venv .venv

│       Database Layer                │source .venv/bin/activate

│    - LoanApplication Model          │```

└─────────────────────────────────────┘

```### 4. Instalar Dependencias



## 🎨 SOLID Principles ImplementationLas siguientes librerías son necesarias para el funcionamiento del proyecto. Puedes instalarlas todas con un solo comando:



This project strictly adheres to SOLID principles:```bash

pip install flask flask_sqlalchemy flask_wtf python-dotenv joblib pandas shap matplotlib openai xgboost scikit-learn psycopg2-binary email_validator

### 1. Single Responsibility Principle (SRP)```

Each class has one and only one reason to change:

**Desglose de Librerías:**

- **PredictionService**: Handles only prediction logic- `flask`, `flask_sqlalchemy`, `flask_wtf`: Para el framework web, la base de datos y los formularios.

- **ExplanationService**: Handles only explanation generation- `python-dotenv`: Para cargar variables de entorno como las claves de API.

- **LoanApplicationRepository**: Handles only database operations- `joblib`: Para cargar el modelo de Machine Learning (`.pkl`).

- **FeatureEngineer**: Handles only feature transformation- `pandas`: Para la manipulación de datos.

- **ModelLoader**: Handles only model/artifact loading- `scikit-learn`: Para cargar el escalador de datos (`scaler.pkl`).

- `xgboost`: Requerido por el modelo de predicción.

### 2. Open/Closed Principle (OCP)- `shap`: Para la generación de todos los gráficos de explicabilidad.

Classes are open for extension but closed for modification:- `matplotlib`: Dependencia de SHAP para crear los gráficos estáticos.

- `openai`: Para conectar con la API de OpenAI y generar las explicaciones en texto.

- Services can be extended through inheritance

- New prediction models can be added without modifying existing code### 5. Configurar Variables de Entorno

- New explanation formats can be added via new methods

Crea un archivo llamado `.env` en la raíz del proyecto y añade tu clave secreta de OpenAI y una clave para Flask.

### 3. Liskov Substitution Principle (LSP)

All services implement consistent interfaces that can be substituted:```

# .env

- Services can be mocked for testingOPENAI_API_KEY="tu_clave_secreta_de_openai_aqui"

- Different implementations can be swapped without breaking codeSECRET_KEY="una_clave_secreta_aleatoria_para_flask"

```

### 4. Interface Segregation Principle (ISP)

Services expose only the methods their clients need:## Uso



- PredictionService exposes only prediction-related methodsUna vez que las dependencias estén instaladas y el archivo `.env` configurado, puedes ejecutar la aplicación con el siguiente comando:

- ExplanationService exposes only explanation-related methods

- Repositories expose only data access methods```bash

python app.py

### 5. Dependency Inversion Principle (DIP)```

High-level modules depend on abstractions, not concrete implementations:

La aplicación estará disponible en `http://127.0.0.1:5000` en tu navegador web.

- Services are injected into routes (dependency injection)
- Repository pattern abstracts database operations
- ModelLoader abstracts artifact loading

## ✨ Features

- **Credit Default Prediction**: ML-based probability calculation
- **Risk Classification**: Automatic categorization (Low/Medium/High)
- **Interactive Visualizations**: SHAP force, waterfall, decision plots
- **Natural Language Explanations**: AI-generated expert advice
- **Data Persistence**: Store all applications in database
- **Form Validation**: Client and server-side validation
- **Responsive Design**: Mobile-friendly wizard interface

## 📦 Installation

### Prerequisites

- Python 3.8+
- pip
- Virtual environment (recommended)

### Steps

1. **Clone the repository**
```bash
git clone <repository-url>
cd estesiConShap
```

2. **Create virtual environment**
```bash
python -m venv .venv
```

3. **Activate virtual environment**
```bash
# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate
```

4. **Install dependencies**
```bash
pip install flask flask_sqlalchemy flask_wtf python-dotenv joblib pandas shap matplotlib openai xgboost scikit-learn psycopg2-binary email_validator
```

5. **Set up environment variables**

Create a `.env` file in the project root:

```env
SECRET_KEY=your-secret-key-here
DATABASE_URL=sqlite:///loan_applications.db
OPENAI_API_KEY=your-openai-api-key-here
```

6. **Run the application**

**Option A: Use refactored version (SOLID - recommended)**
```bash
python app_refactored.py
```

**Option B: Use original version**
```bash
python app.py
```

7. **Access the application**

Open your browser and navigate to: `http://localhost:5000`

## 🚀 Usage

### Submitting a Loan Application

1. Fill out all required fields in the multi-step wizard form:
   - **Step 1**: Contact Information (email, document)
   - **Step 2**: Personal Information (age, marital status, education, dependents)
   - **Step 3**: Financial & Employment (income, expenses, employment type, months employed)
   - **Step 4**: Loan Details (amount, term, interest rate, purpose)
   - **Step 5**: Credit & Guarantees (credit score, credit lines, mortgage, co-signer)

2. Click **"Predecir"** (Predict) to submit

3. View results in the modal:
   - Default probability percentage
   - Risk level classification badge
   - AI-generated diagnosis and recommendations
   - Technical SHAP visualizations (expandable)

### Testing Database Connection

Navigate to `/test-insert` to verify database operations work correctly.

## 📁 Project Structure

```
estesiConShap/
├── app.py                      # Original Flask application
├── app_refactored.py           # Refactored application (SOLID) ⭐
├── models.py                   # Database models
├── forms.py                    # WTForms definitions
├── explanation.py              # Legacy explanation module
├── xgboost_model.pkl           # Trained ML model
├── scaler.pkl                  # Feature scaler
├── .env                        # Environment variables
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── services/                   # Business logic layer (SRP)
│   ├── __init__.py
│   ├── prediction_service.py  # Prediction logic
│   └── explanation_service.py # Explanation generation
│
├── repositories/               # Data access layer (DIP)
│   ├── __init__.py
│   └── loan_repository.py     # Database operations
│
├── utils/                      # Utilities (SRP)
│   ├── __init__.py
│   ├── model_loader.py        # ML artifact loading
│   └── feature_engineer.py    # Feature transformation
│
├── prediccion_mora/            # Legacy prediction module
│   └── prediccion_mora.py
│
├── templates/                  # HTML templates
│   └── index.html             # Main wizard form
│
├── static/                     # Static assets
│   ├── styles.css             # Custom responsive CSS
│   ├── logo.png               # Application logo
│   └── fondo.jpg              # Background image
│
└── instance/                   # Instance-specific files
    └── loan_applications.db   # SQLite database
```

## 📚 API Documentation

### Services

#### PredictionService

Handles all credit default prediction logic.

```python
class PredictionService:
    """Service responsible for credit default prediction."""
    
    def __init__(self, predictor, scaler, feature_columns: list):
        """Initialize with ML model, scaler, and feature columns."""
    
    def predict_default_probability(self, features: Dict[str, float]) -> float:
        """
        Predict the probability of loan default.
        
        Args:
            features: Dictionary containing feature values
            
        Returns:
            Probability of default as float between 0 and 1
        """
        
    def classify_risk_level(self, probability: float) -> str:
        """
        Classify risk level based on probability.
        
        Args:
            probability: Default probability (0-100)
            
        Returns:
            'Low', 'Medium', or 'High'
        """
        
    def predict_with_risk_level(self, features: Dict[str, float]) -> Tuple[float, str]:
        """
        Predict probability and classify risk in one call.
        
        Returns:
            Tuple of (probability_percentage, risk_level)
        """
```

#### ExplanationService

Generates model explanations using SHAP and OpenAI.

```python
class ExplanationService:
    """Service responsible for generating model explanations."""
    
    def __init__(self, explainer, scaler, openai_api_key: Optional[str] = None):
        """Initialize with SHAP explainer, scaler, and optional OpenAI key."""
    
    def generate_explanation(
        self, 
        features: Dict[str, float],
        feature_names: list,
        probability: float,
        risk_level: str
    ) -> Optional[Dict]:
        """
        Generate complete explanation including plots and natural language text.
        
        Returns:
            Dictionary containing:
            - waterfall_plot_html: SHAP waterfall visualization
            - decision_plot_html: SHAP decision path
            - summary_plot_html: Global feature importance
            - force_plot_html: Interactive force plot
            - text_explanation: AI-generated natural language explanation
        """
```

#### LoanApplicationRepository

Manages loan application data persistence.

```python
class LoanApplicationRepository:
    """Repository for managing LoanApplication entity persistence."""
    
    def create(self, email: str, document: str, prediction: float, **features) -> LoanApplication:
        """Create and persist a new loan application."""
        
    def find_by_id(self, application_id: int) -> Optional[LoanApplication]:
        """Find a loan application by its ID."""
        
    def find_by_email(self, email: str) -> list:
        """Find all loan applications for a given email."""
        
    def find_all(self, limit: Optional[int] = None) -> list:
        """Retrieve all loan applications."""
        
    def update(self, application: LoanApplication) -> LoanApplication:
        """Update an existing loan application."""
        
    def delete(self, application_id: int) -> bool:
        """Delete a loan application by ID."""
```

### Utilities

#### FeatureEngineer

Handles feature transformation and engineering.

```python
class FeatureEngineer:
    """Utility class for feature engineering operations."""
    
    @staticmethod
    def calculate_dti_ratio(income: float, expenses: float) -> float:
        """
        Calculate Debt-to-Income (DTI) ratio.
        
        Returns:
            DTI ratio as decimal (e.g., 0.25 for 25%)
        """
        
    @staticmethod
    def prepare_features(
        form_data: Dict[str, float],
        feature_columns: list,
        fixed_interest_rate: float = 9.25
    ) -> Dict[str, float]:
        """
        Prepare features from form data for model prediction.
        
        Returns:
            Dictionary with prepared features
        """
```

#### ModelLoader

Utility for loading ML models and artifacts.

```python
class ModelLoader:
    """Utility class for loading ML models and preprocessing artifacts."""
    
    @staticmethod
    def load_model(model_path: str) -> Any:
        """Load a machine learning model from disk."""
        
    @staticmethod
    def load_scaler(scaler_path: str) -> Any:
        """Load a data scaler from disk."""
        
    @staticmethod
    def load_prediction_artifacts(
        model_path: str = "xgboost_model.pkl",
        scaler_path: str = "scaler.pkl"
    ) -> Tuple[Any, Any]:
        """Load both model and scaler for prediction."""
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `SECRET_KEY` | Flask secret key for sessions | Yes |
| `DATABASE_URL` | Database connection string | Yes |
| `OPENAI_API_KEY` | OpenAI API key for NL explanations | Optional* |

*Required for natural language explanations feature

### Model Features

The XGBoost model expects these 16 features in order:

1. **Age**: Applicant's age (18-100)
2. **Income**: Monthly income
3. **LoanAmount**: Requested loan amount
4. **CreditScore**: Credit score (0-1000)
5. **MonthsEmployed**: Months in current employment
6. **NumCreditLines**: Number of active credit lines
7. **InterestRate**: Interest rate (fixed at 9.25%)
8. **LoanTerm**: Loan term in months
9. **DTIRatio**: Debt-to-Income ratio (calculated)
10. **EmploymentType**: 0=Unemployed, 1=Part-time, 2=Full-time, 3=Self-employed
11. **MaritalStatus**: 1=Married, 2=Single, 3=Divorced
12. **HasMortgage**: 0=No, 1=Yes
13. **HasDependents**: 0=No, 1=Yes
14. **LoanPurpose**: 1=Business, 2=Home, 3=Education, 4=Other, 5=Auto
15. **HasCoSigner**: 0=No, 1=Yes
16. **Education_num**: 1=None, 2=High School, 3=Bachelor, 4=Master, 5=PhD

## 🤝 Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. **Follow SOLID principles** in all new code
4. Add comprehensive docstrings (in English)
5. Write unit tests if applicable
6. Commit changes (`git commit -m 'Add AmazingFeature'`)
7. Push to branch (`git push origin feature/AmazingFeature`)
8. Open a Pull Request

### Code Style Guidelines

- **Follow PEP 8** Python style guide
- **Use type hints** for all function parameters and returns
- **Write docstrings** for all public classes and methods (Google style)
- **Keep functions small** - ideally under 20 lines
- **One class per file** for services and repositories
- **Maintain SOLID principles** - every class should have a single responsibility
- **Use meaningful names** - be descriptive but concise

## 📝 License

This project is licensed under the MIT License.

## 👥 Authors

- Development Team

## 🙏 Acknowledgments

- **XGBoost** for the machine learning framework
- **SHAP** for model interpretability
- **OpenAI** for natural language generation
- **Flask** community for the excellent web framework
- **Bootstrap** for responsive UI components

## 📞 Support

For issues, questions, or suggestions, please open an issue in the repository.

---

**Note**: This project includes both the original `app.py` and a refactored `app_refactored.py` version. The refactored version follows SOLID principles and is recommended for production use and further development.
