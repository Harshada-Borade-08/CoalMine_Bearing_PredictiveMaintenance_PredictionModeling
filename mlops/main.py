from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from src.logger import logger
from src.model_builder import model_building


def main():

    logger.info("Data ingestion started")

    df = data_ingestion()

    logger.info(f"Columns: {list(df.columns)}")

    X_train_resample, X_test_transform, y_train_resample, y_test = data_preprocessing(df)

    logger.info(f"X_train_resample Shape: {X_train_resample.shape}")
    logger.info(f"X_test_transform Shape: {X_test_transform.shape}")
    logger.info(f"y_train_resample Shape: {y_train_resample.shape}")
    logger.info(f"y_test Shape: {y_test.shape}")

    logger.info("Data preprocessing completed successfully")


if __name__ == "__main__":
    main()
