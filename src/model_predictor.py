from src.logger import logger


def model_predict(X_test_transform, automl):
    try:
        logger.info("Model Prediction Started...")

        # Predict on test data
        y_pred = automl.predict(X_test_transform)

        logger.info("Model Prediction Completed Successfully")

        return y_pred

    except Exception as e:
        logger.error(f"Error occurred during model prediction: {str(e)}")
        raise