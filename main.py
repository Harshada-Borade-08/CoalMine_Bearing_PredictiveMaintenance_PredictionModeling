from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from src.logger import logger
from src.model_builder import model_building
from src.model_predictor import model_predict
from src.model_evaluator import model_evaluate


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

    # Step 3: Model Building
    automl = model_building(
        X_train_resample,
        X_test_transform,
        y_train_resample,
        y_test
    )

    logger.info("Model building completed successfully")

    # Step 4: Model Prediction
    y_pred = model_predict(
        X_test_transform,
        automl
    )

    logger.info("Model prediction completed successfully")

    # Step 5: Model Evaluation
    report, conf_matrix = model_evaluate(
        y_test,
        y_pred
    )

    logger.info("Model evaluation completed successfully")
    logger.info(f"Classification Report:\n{report}")
    logger.info(f"Confusion Matrix:\n{conf_matrix}")


if __name__ == "__main__":
    main()