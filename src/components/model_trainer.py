
import os
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor
from xgboost import XGBRegressor

from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from src.exception import CustomException
from src.logger import logging
from src.pipeline.utils import save_object, evaluate_models


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join(
        "artifacts", "model.pkl"
    )


class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(
        self, train_array, test_array, preprocessor_path=None
    ):

        try:

            logging.info("Splitting transformed arrays into X and y.")

            # Separate input and target features
            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            # Define regression models
            models = {
                "Random Forest": RandomForestRegressor(
                    random_state=42
                ),

                "Decision Tree": DecisionTreeRegressor(
                    random_state=42
                ),

                "Gradient Boosting": GradientBoostingRegressor(
                    random_state=42
                ),

                "Linear Regression": LinearRegression(),

                "K-Neighbors Regressor": KNeighborsRegressor(),

                "XGBoost": XGBRegressor(
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=1
                ),

                "CatBoost": CatBoostRegressor(
                    verbose=False,
                    random_seed=42,
                    allow_writing_files=False
                ),

                "AdaBoost": AdaBoostRegressor(
                    random_state=42
                )
            }

            # Hyperparameter grids
            params = {

                "Decision Tree": {
                    "criterion": [
                        "squared_error",
                        "absolute_error",
                        "poisson"
                    ],
                    "max_depth": [None, 5, 10],
                    "min_samples_split": [2, 5]
                },

                "Random Forest": {
                    "n_estimators": [100, 200],
                    "max_depth": [None, 10],
                    "min_samples_split": [2, 5],
                    "max_features": [1.0, "sqrt"]
                },

                "Gradient Boosting": {
                    "learning_rate": [0.1, 0.05],
                    "n_estimators": [100, 200],
                    "subsample": [0.8, 1.0],
                    "max_depth": [2, 3]
                },

                "Linear Regression": {
                    "fit_intercept": [True, False]
                },

                "K-Neighbors Regressor": {
                    "n_neighbors": [3, 5, 7],
                    "weights": ["uniform", "distance"],
                    "p": [1, 2]
                },

                "XGBoost": {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.1, 0.05],
                    "max_depth": [3, 5]
                },

                "CatBoost": {
                    "iterations": [100, 200],
                    "depth": [6, 8],
                    "learning_rate": [0.1, 0.05]
                },

                "AdaBoost": {
                    "n_estimators": [50, 100],
                    "learning_rate": [0.1, 1.0]
                }
            }

            logging.info(
                "Starting model training and hyperparameter tuning."
            )

            # Evaluate all models using GridSearchCV
            model_report, tuned_models, cv_report = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                param=params,
                cv=3,
                n_jobs=-1,
                verbose=0
            )

            # Select best model using cross-validation score
            best_model_name = max(
                cv_report,
                key=cv_report.get
            )

            best_model = tuned_models[best_model_name]

            best_cv_score = cv_report[best_model_name]

            best_test_score = model_report[best_model_name]

            logging.info(
                f"Best Model: {best_model_name}"
            )

            logging.info(
                f"Best CV R2 Score: {best_cv_score}"
            )

            logging.info(
                f"Best Test R2 Score: {best_test_score}"
            )

            if best_cv_score < 0:
                logging.warning(
                    "Best model has a negative cross-validation R2 score."
                )

            # Save the best tuned model
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            logging.info(
                "Best tuned model saved successfully."
            )

            return {
                "best_model_name": best_model_name,
                "best_cv_score": best_cv_score,
                "test_r2_score": best_test_score,
                "model_report": model_report,
                "cv_report": cv_report,
                "model_path": self.model_trainer_config.trained_model_file_path
            }

        except Exception as e:
            raise CustomException(e, sys)
