"""Prototype: train a model in chunks that continue from each other.

Reference for the first OpenSpec change, not library code. Run it to compare
three chunks against one ``fit``:

    uv run --with scikit-learn,lightgbm,xgboost python docs/prototypes/resume.py
"""

import inspect
from dataclasses import dataclass

from sklearn.base import clone


@dataclass(frozen=True)
class Resume:
    """How a model continues: the parameter for how many steps to train, and
    ``fit``'s argument for the earlier model."""

    length: str
    argument: str

    def fit_to(self, model, previous, done, step, X, y):
        """Train from ``done`` steps to ``step`` in total."""
        chunk = clone(model).set_params(**{self.length: step - done})
        return chunk.fit(X, y, **({self.argument: previous} if done else {}))


KNOWN = [Resume("n_estimators", "init_model"),
         Resume("n_estimators", "xgb_model")]


def detect(model):
    """The known way to continue ``model``, or None. Imports no library."""
    arguments = inspect.signature(model.fit).parameters
    for resume in KNOWN:
        if resume.length in model.get_params() and resume.argument in arguments:
            return resume
    return None


if __name__ == "__main__":
    import numpy as np
    from lightgbm import LGBMClassifier
    from sklearn.datasets import make_classification
    from sklearn.linear_model import RidgeClassifier
    from xgboost import XGBClassifier

    X, y = make_classification(3000, 15, n_informative=8, n_classes=3,
                               random_state=0)
    train, test = slice(0, 2000), slice(2000, None)
    sampling = dict(subsample=0.6, colsample_bytree=0.6)
    for label, model in [
        ("LightGBM", LGBMClassifier(verbosity=-1, random_state=0)),
        ("LightGBM, sampling", LGBMClassifier(
            verbosity=-1, random_state=0, subsample_freq=1, **sampling)),
        ("XGBoost", XGBClassifier(random_state=0)),
        ("XGBoost, sampling", XGBClassifier(random_state=0, **sampling)),
        ("Ridge", RidgeClassifier()),
    ]:
        resume = detect(model)
        if resume is None:
            print(f"{label:20} cannot continue: plain fit")
            continue
        fitted, done = None, 0
        for step in (10, 30, 60):
            fitted = resume.fit_to(model, fitted, done, step,
                                   X[train], y[train])
            done = step
        whole = clone(model).set_params(**{resume.length: 60})
        whole.fit(X[train], y[train])
        gap = np.abs(fitted.predict_proba(X[test])
                     - whole.predict_proba(X[test])).max()
        print(f"{label:20} {resume.argument:11} largest probability gap "
              f"{gap:.1e}  accuracy {fitted.score(X[test], y[test]):.3f} "
              f"vs {whole.score(X[test], y[test]):.3f}")
    print("XGBoost n_estimators default:", XGBClassifier().n_estimators)
