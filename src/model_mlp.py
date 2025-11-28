"""
model_mlp.py
Build pipeline and run time-series GridSearchCV for MLPRegressor.
"""

from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV


def build_pipeline(preprocessor, random_state: int = 42):
    mlp = MLPRegressor(random_state=random_state,
                       early_stopping=True,
                       validation_fraction=0.1,
                       n_iter_no_change=20,
                       tol=1e-4)
    pipe = Pipeline([
        ("preproc", preprocessor),
        ("est", mlp)
    ])
    return pipe


def grid_search_time_series(pipe, X, y, param_grid: dict, n_splits: int = 5, scoring: str = "neg_mean_absolute_error", n_jobs: int = -1, verbose: int = 2):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    grid = GridSearchCV(pipe, param_grid=param_grid, cv=tscv, scoring=scoring, n_jobs=n_jobs, verbose=verbose)
    grid.fit(X, y)
    return grid
