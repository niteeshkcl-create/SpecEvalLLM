import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from typing import List, Dict, Any, Optional

class StrategyPredictor:
    """Predicts the optimal speculative decoding strategy for a given input."""
    
    def __init__(self, model_path: Optional[str] = None):
        self.strategies = ["standard", "medusa", "eagle", "spectr", "rest"]
        if model_path:
            self.model = joblib.load(model_path)
        else:
            self.model = RandomForestClassifier(n_estimators=100)
            self._is_trained = False

    def train(self, training_data: List[Dict[str, Any]]):
        """
        Trains the classifier on historical performance data.
        training_data should be a list of dicts with 'features' and 'best_strategy'.
        """
        X = [list(item['features'].values()) for item in training_data]
        y = [self.strategies.index(item['best_strategy']) for item in training_data]
        
        self.model.fit(X, y)
        self._is_trained = True
        print("Model trained successfully.")

    def predict(self, features: Dict[str, Any]) -> str:
        if not self._is_trained:
            # Fallback to standard if not trained
            return "standard"
            
        X = [list(features.values())]
        idx = self.model.predict(X)[0]
        return self.strategies[idx]

    def save(self, path: str):
        joblib.dump(self.model, path)
