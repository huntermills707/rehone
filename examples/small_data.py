"""Score every config by cross-validation, for data too small for one split."""

import numpy as np
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from rehone import CVSearch

X, y = make_classification(n_samples=400, n_features=10, n_informative=4,
                           flip_y=0.1, random_state=0)

# The best score of a search is too optimistic, as it is the best of many. So
# hold back some rows to judge the final model on. This split shuffles: for rows
# sorted by time, hold back the last ones instead, and use cv=TimeSeriesSplit(5)
# below, as cv=5 would train on later rows than it scores on.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=100, stratify=y, random_state=0)

# Few trials, to be quick: use 30 or more on your data
search = CVSearch(RandomForestClassifier(random_state=0),
                  {"max_depth": IntDistribution(2, 12),
                   "max_features": FloatDistribution(0.1, 1.0)},
                  cv=5, n_trials=10)
search.fit(X_train, y_train)

results = search.cv_results_
best = np.nanargmin(results["rank_test_score"])  # a failed trial has no rank
print("\nBest config:", search.best_params_)
print("Its score in each fold:",
      " ".join(f"{results[f'split{fold}_test_score'][best]:.3f}"
               for fold in range(5)))
print(f"Mean: {results['mean_test_score'][best]:.3f}, "
      f"spread between folds: {results['std_test_score'][best]:.3f}")
print("On the rows held back: "
      f"{search.best_estimator_.score(X_test, y_test):.3f}")
