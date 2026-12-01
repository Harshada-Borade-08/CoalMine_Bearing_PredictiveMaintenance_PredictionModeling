from flaml import AutoML
from src.logger import logger


def model_building(X_train_resample, X_test_transform, y_train_resample, y_test):
    try:
        logger.info("Model Building Started with FLAML AutoML...")

        # Initialize AutoML
        automl = AutoML()

        settings = {
            "time_budget": 300,          # Training time in seconds
            "metric": "f1",             # For imbalanced classification
            "task": "classification",
            "log_file_name": "flaml.log",
            "seed": 1
        }

        # Train AutoML
        automl.fit(
            X_train=X_train_resample,
            y_train=y_train_resample,
            **settings
        )

        logger.info("Model Training Completed Successfully")
        logger.info(f"Best Estimator: {automl.best_estimator}")
        logger.info(f"Best Config: {automl.best_config}")
        logger.info(f"Best Validation Loss: {automl.best_loss}")

        return automl

    except Exception as e:
        logger.error(f"Error occurred during model building: {str(e)}")
        raise