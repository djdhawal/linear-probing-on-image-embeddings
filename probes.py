import numpy as np
from sklearn.linear_model import LogisticRegression


class MMProbe:
    """Difference-of-means probe. Simplest possible linear probe."""

    def __init__(self, direction: np.ndarray, midpoint: np.ndarray):
        self.direction = direction
        self.midpoint = midpoint

    @staticmethod
    def from_data(acts: np.ndarray, labels: np.ndarray) -> "MMProbe":
        pos_mean = acts[labels == 1].mean(axis=0)
        neg_mean = acts[labels == 0].mean(axis=0)
        direction = pos_mean - neg_mean
        midpoint = (pos_mean + neg_mean) / 2
        return MMProbe(direction, midpoint)

    def predict(self, acts: np.ndarray) -> np.ndarray:
        return ((acts - self.midpoint) @ self.direction > 0).astype(float)

    def accuracy(self, acts: np.ndarray, labels: np.ndarray) -> float:
        return (self.predict(acts) == labels).mean()


class LRProbe:
    """Logistic regression probe via sklearn."""

    def __init__(self, clf: LogisticRegression):
        self.clf = clf
        self.direction = clf.coef_[0]

    @staticmethod
    def from_data(
        acts: np.ndarray, labels: np.ndarray, max_iter: int = 1000
    ) -> "LRProbe":
        clf = LogisticRegression(max_iter=max_iter, C=1.0, solver="lbfgs")
        clf.fit(acts, labels)
        return LRProbe(clf)

    def predict(self, acts: np.ndarray) -> np.ndarray:
        return self.clf.predict(acts)

    def accuracy(self, acts: np.ndarray, labels: np.ndarray) -> float:
        return self.clf.score(acts, labels)
