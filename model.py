# Model.py
# Model training and prediction

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np
from config import MODEL_PARAMS


class ThreatDetectionModel:
    """Class to handle model training and prediction"""
    
    def __init__(self):
        self.model = None
        self.is_trained = False
    
    def train(self, X_train, y_train):
        """Train Random Forest model"""
        print("Training Random Forest model...")
        self.model = RandomForestClassifier(**MODEL_PARAMS)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print("Model training completed!")
        return self.model
    
    def predict(self, X):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model is not trained yet!")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        if not self.is_trained:
            raise ValueError("Model is not trained yet!")
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        if not self.is_trained:
            raise ValueError("Model is not trained yet!")
        
        y_pred = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(
            y_test, 
            y_pred,
            target_names=['Normal', 'Attack'],
            output_dict=True
        )
        
        return {
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'classification_report': report,
            'predictions': y_pred
        }
    
    def get_feature_importance(self):
        """Get feature importances"""
        if not self.is_trained:
            raise ValueError("Model is not trained yet!")
        return self.model.feature_importances_
    
    def generate_random_traffic(self, feature_names, scaler):
        """Generate random network traffic for simulation"""
        # Create random network traffic features
        random_traffic = np.random.rand(1, len(feature_names))
        
        # Make some features more realistic
        random_traffic[0, 0] = np.random.randint(0, 100)  # duration
        random_traffic[0, 4] = np.random.randint(0, 5000)  # src_bytes
        random_traffic[0, 5] = np.random.randint(0, 5000)  # dst_bytes
        
        # Scale the features
        random_traffic_scaled = scaler.transform(random_traffic)
        
        return random_traffic_scaled
