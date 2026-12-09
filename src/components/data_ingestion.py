
import os
import sys
import pandas as pd

from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from pathlib import Path

from src.exception import CustomException
from src.logger import logging


# Configuration for data ingestion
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
            # Get the project root directory
            project_root = Path(__file__).resolve().parents[2]

            # Read the original dataset
            data_path = project_root / "notebook" / "data" / "stud.csv"

            df = pd.read_csv(data_path)

            logging.info("Read the dataset as a dataframe")

            # Create artifacts directory
            artifacts_path = project_root / "artifacts"
            os.makedirs(artifacts_path, exist_ok=True)

            # Save the raw dataset
            raw_data_path = project_root / self.ingestion_config.raw_data_path

            df.to_csv(raw_data_path, index=False, header=True)

            logging.info("Raw dataset saved successfully")

            # Perform train-test split
            logging.info("Train test split initiated")

            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42
            )

            # Save training dataset
            train_data_path = project_root / self.ingestion_config.train_data_path

            train_set.to_csv(
                train_data_path,
                index=False,
                header=True
            )

            # Save testing dataset
            test_data_path = project_root / self.ingestion_config.test_data_path

            test_set.to_csv(
                test_data_path,
                index=False,
                header=True
            )

            logging.info("Data ingestion completed")

            return (
                str(train_data_path),
                str(test_data_path)
            )

        except Exception as e:
            raise CustomException(e, sys)


# Execute data ingestion when this file is run directly
if __name__ == "__main__":

    obj = DataIngestion()

    train_data, test_data = obj.initiate_data_ingestion()

    print("Training data saved at:", train_data)
    print("Testing data saved at:", test_data)
