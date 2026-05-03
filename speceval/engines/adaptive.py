from .base import BaseEngine, InferenceResult
from ..selector.features import FeatureExtractor
from ..selector.predictor import StrategyPredictor
from typing import Dict

class AdaptiveEngine(BaseEngine):
    """
    Adaptive engine that routes requests to the optimal strategy 
    based on input characteristics.
    """
    
    def __init__(self, engines: Dict[str, BaseEngine], predictor: StrategyPredictor):
        # We don't call super().__init__ with a single model because we manage multiple
        self.engines = engines
        self.predictor = predictor
        self.feature_extractor = FeatureExtractor()
        self.logger = self._setup_logger()
        self.logger.info(f"AdaptiveEngine initialized with strategies: {list(engines.keys())}")

    def generate(self, prompt: str, max_new_tokens: int = 128, **kwargs) -> InferenceResult:
        # 1. Extract features
        features = self.feature_extractor.extract(prompt)
        
        # 2. Predict best strategy
        strategy_name = self.predictor.predict(features)
        self.logger.info(f"Routing request to strategy: {strategy_name}")
        
        # 3. Get corresponding engine
        engine = self.engines.get(strategy_name, self.engines.get("standard"))
        
        # 4. Generate
        result = engine.generate(prompt, max_new_tokens, **kwargs)
        
        # 5. Add routing metadata
        if result.metadata is None:
            result.metadata = {}
        result.metadata["routed_strategy"] = strategy_name
        result.metadata["input_features"] = features
        
        return result
