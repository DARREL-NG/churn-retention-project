"""Wrapper sklearn autour d'un modèle Keras + preprocesseur pré-fitté."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class WrappedMLP(BaseEstimator, ClassifierMixin):
    def __init__(self, preprocessor, keras_model):
        self.preprocessor = preprocessor
        self.keras_model  = keras_model
        self.classes_     = np.array([0, 1])

    def predict_proba(self, X):
        Xt = self.preprocessor.transform(X)
        p  = self.keras_model.predict(Xt, verbose=0).flatten()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
