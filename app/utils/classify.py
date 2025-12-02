"""
Document Classification Module
Loads trained ML models and performs document classification
"""

import os
import pickle
from typing import Tuple


class DocumentClassifier:
    """
    Document classifier that uses TF-IDF vectorization and Logistic Regression
    to categorize documents into one of five categories: Invoice, Resume, Letter, Report, Other
    """
    
    def __init__(self, model_path: str, vectorizer_path: str):
        """
        Initialize classifier by loading saved models
        
        Args:
            model_path: Path to classifier.pkl
            vectorizer_path: Path to vectorizer.pkl
            
        Raises:
            FileNotFoundError: If model files are not found
            Exception: If model loading fails
        """
        # Check if model files exist
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Classification model not found at {model_path}. "
                "Please run the training script first: python ml/train_model.py"
            )
        
        if not os.path.exists(vectorizer_path):
            raise FileNotFoundError(
                f"Vectorizer not found at {vectorizer_path}. "
                "Please run the training script first: python ml/train_model.py"
            )
        
        try:
            # Load the trained classifier
            with open(model_path, 'rb') as f:
                self.classifier = pickle.load(f)
            
            # Load the fitted vectorizer
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
                
        except Exception as e:
            raise Exception(
                f"Failed to load classification model: {str(e)}. "
                "Please retrain the model using: python ml/train_model.py"
            )
    
    def predict(self, text: str) -> Tuple[str, float]:
        """
        Classify document text into one of five categories
        
        Args:
            text: Extracted document text
        
        Returns:
            Tuple of (predicted_category, confidence_score)
            Categories: 'Invoice', 'Resume', 'Letter', 'Report', 'Other'
            Confidence: Float between 0.0 and 100.0 (percentage)
            
        Raises:
            Exception: If classification fails
        """
        try:
            # Handle empty text
            if not text or not text.strip():
                # Return 'Other' with low confidence for empty text
                return ('Other', 0.0)
            
            # Transform text to feature vector using the fitted vectorizer
            X = self.vectorizer.transform([text])
            
            # Predict category
            predicted_category = self.classifier.predict(X)[0]
            
            # Get prediction probabilities for confidence score
            probabilities = self.classifier.predict_proba(X)[0]
            
            # Get the maximum probability (confidence for predicted class)
            confidence = max(probabilities)
            
            # Convert confidence to percentage (0-100)
            confidence_percentage = confidence * 100.0
            
            return (predicted_category, confidence_percentage)
            
        except Exception as e:
            raise Exception(f"Classification failed: {str(e)}")
