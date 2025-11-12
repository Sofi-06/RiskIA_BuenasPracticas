"""Repository: data access for LoanApplication (create/find/update/delete)."""

from typing import Optional
from models import db, LoanApplication


class LoanApplicationRepository:
    """Encapsulate DB operations for LoanApplication."""
    
    def __init__(self, db_session=None):
        """Optionally accept a DB session, otherwise use global db.session."""
        self.session = db_session if db_session else db.session
    
    def create(
        self, 
        email: str, 
        documento: str, 
        prediccion: float, 
        **features
    ) -> LoanApplication:
        """Create and commit a LoanApplication instance; returns it."""
        try:
            application = LoanApplication(
                email=email,
                documento=documento,
                prediccion=prediccion,
                **features
            )
            self.session.add(application)
            self.session.commit()
            return application
        except Exception as e:
            self.session.rollback()
            raise e
    
    def find_by_id(self, application_id: int) -> Optional[LoanApplication]:
        """Return LoanApplication by id or None."""
        return self.session.query(LoanApplication).filter_by(
            id=application_id
        ).first()
    
    def find_by_email(self, email: str) -> list:
        """Return list of LoanApplication for an email."""
        return self.session.query(LoanApplication).filter_by(
            email=email
        ).all()
    
    def find_all(self, limit: Optional[int] = None) -> list:
        """Return all LoanApplication records (optionally limited)."""
        query = self.session.query(LoanApplication).order_by(
            LoanApplication.created_at.desc()
        )
        if limit:
            query = query.limit(limit)
        return query.all()
    
    def update(self, application: LoanApplication) -> LoanApplication:
        """Commit session changes for given application and return it."""
        try:
            self.session.commit()
            return application
        except Exception as e:
            self.session.rollback()
            raise e
    
    def delete(self, application_id: int) -> bool:
        """Delete application by id; return True if removed."""
        try:
            application = self.find_by_id(application_id)
            if application:
                self.session.delete(application)
                self.session.commit()
                return True
            return False
        except Exception as e:
            self.session.rollback()
            raise e
