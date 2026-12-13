from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class BaseModel(ABC):
    name = "BaseModel"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "fit" in cls.__dict__:
            from tracking.swanlab_tracker import tracked_fit
            cls.fit = tracked_fit(cls.fit)

    @abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray, *args, **kwargs) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def predict_surv_fn(self, X: np.ndarray) -> list:
        raise NotImplementedError
