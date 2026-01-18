# Data_loader.py
# Dataset loading and preprocessing

import pandas as pd
import numpy as np
import requests
import io
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from config import COLUMN_NAMES, DATASET_URL, TEST_SIZE, RANDOM_STATE


class DataLoader:
    """Class to handle dataset loading and preprocessing"""
    
    def __init__(self):
        self.scaler = None
        self.label_encoders = {}
        self.le_target = None
        self.feature_names = []
    
    def load_dataset(self):
        """Load NSL-KDD dataset from GitHub"""
        try:
            print("Downloading NSL-KDD dataset...")
            response = requests.get(DATASET_URL)
            response.raise_for_status()
            
            # Read data
            data = pd.read_csv(io.StringIO(response.text), names=COLUMN_NAMES)
            
            # Drop difficulty column
            data = data.drop('difficulty', axis=1)
            
            # Simplify labels (binary classification: normal vs attack)
            data['label'] = data['label'].apply(
                lambda x: 'normal' if x == 'normal' else 'attack'
            )
            
            print(f"Dataset loaded successfully! Shape: {data.shape}")
            return data
            
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            return None
    
    def preprocess_data(self, data):
        """Preprocess the dataset"""
        # Separate features and target
        X = data.drop('label', axis=1)
        y = data['label']
        
        # Identify categorical columns
        categorical_cols = X.select_dtypes(include=['object']).columns
        
        # Label encode categorical features
        self.label_encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.label_encoders[col] = le
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Encode target
        self.le_target = LabelEncoder()
        y_encoded = self.le_target.fit_transform(y)
        
        return X_scaled, y_encoded
    
    def split_data(self, X, y):
        """Split data into train and test sets"""
        return train_test_split(
            X, y, 
            test_size=TEST_SIZE, 
            random_state=RANDOM_STATE, 
            stratify=y
        )
    
    def get_preprocessing_objects(self):
        """Return preprocessing objects for later use"""
        return {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'le_target': self.le_target,
            'feature_names': self.feature_names
        }
