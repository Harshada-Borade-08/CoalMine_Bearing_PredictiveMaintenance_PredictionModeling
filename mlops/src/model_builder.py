from sklearn.ensemble import RandomForestClassifier
from src.logger import logger


def model_building(X_train_resample, y_train_resample):
    try:
        logger.info("Model Building Started...")

        # Create Model
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=1,
            class_weight='balanced'
        )

        # Train Model
        model.fit(X_train_resample, y_train_resample)

        logger.info("Model Training Completed Successfully")

        return model

    except Exception as e:
        logger.error(f"Error occurred during model building: {str(e)}")
        raise