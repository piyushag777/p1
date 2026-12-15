
import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


@dataclass
class DataIngestionConfig:

    source_data_path: str = os.path.join(
        "notebook", "data", "stud.csv"
    )

    train_data_path: str = os.path.join(
        "artifacts", "train.csv"
    )

    test_data_path: str = os.path.join(
        "artifacts", "test.csv"
    )

    raw_data_path: str = os.path.join(
        "artifacts", "data.csv"
    )


class DataIngestion:

    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):

        logging.info("Starting data ingestion.")

        try:

            source_path = self.ingestion_config.source_data_path

            if not os.path.exists(source_path):
                raise FileNotFoundError(
                    f"Dataset not found at: {source_path}"
                )

            data = pd.read_csv(source_path)

            logging.info(
                f"Dataset loaded successfully. Shape: {data.shape}"
            )

            if data.empty:
                raise ValueError("The input dataset is empty.")

            # Split dataset
            train_set, test_set = train_test_split(
                data,
                test_size=0.2,
                random_state=42
            )

            # Create artifacts directory
            os.makedirs(
                os.path.dirname(
                    self.ingestion_config.train_data_path
                ),
                exist_ok=True
            )

            # Save train data
            train_set.to_csv(
                self.ingestion_config.train_data_path,
                index=False
            )

            # Save test data
            test_set.to_csv(
                self.ingestion_config.test_data_path,
                index=False
            )

            # Save raw data
            data.to_csv(
                self.ingestion_config.raw_data_path,
                index=False
            )

            logging.info(
                "Train, test and raw data saved successfully."
            )

            # IMPORTANT: Return file paths, not DataFrames
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":

    try:

        # 1. Data Ingestion
        data_ingestion = DataIngestion()

        train_data_path, test_data_path = (
            data_ingestion.initiate_data_ingestion()
        )

        # 2. Data Transformation
        data_transformation = DataTransformation()

        train_array, test_array, preprocessor_path = (
            data_transformation.initiate_data_transformation(
                train_data_path,
                test_data_path
            )
        )

        # 3. Model Training
        model_trainer = ModelTrainer()

        training_result = model_trainer.initiate_model_trainer(
            train_array,
            test_array
        )

        print("\nModel training completed.")
        print(
            f"Best model: {training_result['best_model_name']}"
        )

        print(
            f"Best CV R2: {training_result['best_cv_score']:.4f}"
        )

        print(
            f"Test R2: {training_result['test_r2_score']:.4f}"
        )

        print(
            f"Saved model: {training_result['model_path']}"
        )

        print(
            f"Saved preprocessor: {preprocessor_path}"
        )

    except Exception as e:
        logging.exception("Error occurred in training pipeline.")
        print(e)
        raise
