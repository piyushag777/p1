
import os
import sys
import dill

from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

from src.exception import CustomException


def save_object(file_path, obj):
    """
    Save a Python object using dill.
    """
    try:
        directory = os.path.dirname(file_path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    """
    Load a previously saved Python object.
    """
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(
    X_train,
    y_train,
    X_test,
    y_test,
    models,
    param,
    cv=3,
    n_jobs=-1,
    verbose=0
):
    """
    Train and tune multiple regression models using GridSearchCV.

    Returns:
        test_report: Test R2 scores of all models.
        best_models: Best fitted estimator for every model.
        cv_report: Cross-validation R2 scores of all models.
    """

    try:

        test_report = {}
        best_models = {}
        cv_report = {}

        # Validate input data
        if len(X_train) != len(y_train):
            raise ValueError(
                "Training features and target have different lengths."
            )

        if len(X_test) != len(y_test):
            raise ValueError(
                "Testing features and target have different lengths."
            )

        if len(y_train) < 2:
            raise ValueError(
                "At least two training samples are required."
            )

        if len(y_test) < 2:
            raise ValueError(
                "At least two testing samples are required."
            )

        effective_cv = min(cv, len(y_train))

        if effective_cv < 2:
            raise ValueError(
                "Cross-validation requires at least two folds."
            )

        # Train and tune every model
        for model_name, model in models.items():

            if model_name not in param:
                raise KeyError(
                    f"Parameter grid missing for model: {model_name}"
                )

            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param[model_name],
                cv=effective_cv,
                scoring="r2",
                n_jobs=n_jobs,
                verbose=verbose,
                refit=True,
                error_score="raise"
            )

            # Hyperparameter tuning
            grid_search.fit(X_train, y_train)

            # Get best fitted model
            best_model = grid_search.best_estimator_

            # Predictions
            train_predictions = best_model.predict(X_train)
            test_predictions = best_model.predict(X_test)

            # Calculate R2 scores
            train_score = r2_score(
                y_train,
                train_predictions
            )

            test_score = r2_score(
                y_test,
                test_predictions
            )

            # Store evaluation results
            test_report[model_name] = float(test_score)

            best_models[model_name] = best_model

            cv_report[model_name] = float(
                grid_search.best_score_
            )

        # Return all results to ModelTrainer
        return test_report, best_models, cv_report

    except Exception as e:
        raise CustomException(e, sys)
