
import os
import sys
import pandas as pd

from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from pathlib import Path

from src.exception import CustomException
from src.logger import logging

from src.components.data_transformation import DataTransformation


@dataclass
class DataIngestionConfig:
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str = os.path.join("artifacts", "test.csv")
    raw_data_path: str = os.path.join("artifacts", "data.csv")


class DataIngestion:

    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):

        logging.info("Entered the data ingestion method or component")

        try:
            # Finding project root directory
            project_root = Path(__file__).resolve().parents[2]

            # Reading the original dataset
            data_path = project_root / "notebook" / "data" / "stud.csv"

            df = pd.read_csv(data_path)

            logging.info("Read the dataset as dataframe")

            # Creating artifacts directory
            artifact_dir = project_root / "artifacts"
            artifact_dir.mkdir(parents=True, exist_ok=True)

            # Saving raw dataset
            raw_path = project_root / self.ingestion_config.raw_data_path
            df.to_csv(raw_path, index=False)

            logging.info("Raw dataset saved successfully")

            # Train test split
            logging.info("Train test split initiated")

            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42
            )

            # Saving training and testing datasets
            train_path = project_root / self.ingestion_config.train_data_path
            test_path = project_root / self.ingestion_config.test_data_path

            train_set.to_csv(train_path, index=False)
            test_set.to_csv(test_path, index=False)

            logging.info("Ingestion of the data is completed")

            return (
                str(train_path),
                str(test_path)
            )

        except Exception as e:
            logging.error("Error occurred during data ingestion")
            raise CustomException(e, sys)


if __name__ == "__main__":

    # Data Ingestion
    obj = DataIngestion()

    train_data, test_data = obj.initiate_data_ingestion()

    # Data Transformation
    data_transformation = DataTransformation()

    train_arr, test_arr, preprocessor_path = (
        data_transformation.initiate_data_transformation(
            train_data,
            test_data
        )
    )

    print("Data ingestion completed")
    print("Train data:", train_data)
    print("Test data:", test_data)

    print("Data transformation completed")
