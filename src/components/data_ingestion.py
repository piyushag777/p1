
import os
import sys
import pandas as pd

from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from pathlib import Path

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str = os.path.join("artifacts", "test.csv")
    raw_data_path: str = os.path.join("artifacts", "data.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Data ingestion started")

        try:
            project_root = Path(__file__).resolve().parents[2]

            data_path = project_root / "notebook" / "data" / "stud.csv"

            artifact_dir = project_root / "artifacts"
            artifact_dir.mkdir(parents=True, exist_ok=True)

            logging.info("Reading the dataset")

            df = pd.read_csv(data_path)

            logging.info("Saving the raw dataset")

            raw_path = project_root / self.ingestion_config.raw_data_path
            df.to_csv(raw_path, index=False)

            logging.info("Train test split initiated")

            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42
            )

            train_path = project_root / self.ingestion_config.train_data_path
            test_path = project_root / self.ingestion_config.test_data_path

            train_set.to_csv(train_path, index=False)
            test_set.to_csv(test_path, index=False)

            logging.info("Data ingestion completed successfully")

            return (
                str(train_path),
                str(test_path)
            )

        except Exception as e:
            logging.error("Error occurred during data ingestion")
            raise CustomException(e, sys)


if __name__ == "__main__":
    obj = DataIngestion()
    train_data, test_data = obj.initiate_data_ingestion()

    print("Train data:", train_data)
    print("Test data:", test_data)
