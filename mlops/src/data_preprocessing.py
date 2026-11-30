import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from imblearn.over_sampling import SMOTE

from src.logger import logger


def data_preprocessing(df):
    try:
        logger.info("Data Preprocessing Started......")

        # Step1: Drop duplicated records
        df = df.drop_duplicates()

        # Step2: Feature Engineering (Optional)

        # Step3: Split dataset into X and y
        X = df.drop(columns=[
            'record_id',
            'timestamp',
            'mine_id',
            'conveyor_id',
            'idler_id',
            'failure_within_7_days'
        ])

        y = df['failure_within_7_days']

        logger.info(f'Independent Columns: {list(X.columns)}')
        logger.info('Target Column: failure_within_7_days')

        # Step4: Train Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,
            random_state=1
        )

        logger.info(f'After data split into train and test : the train Data | test Data -----> {X_test.shape}')
        

        # Step5: Segregate numerical and categorical columns
        numerical_col = X_train.select_dtypes(
            exclude=['object']
        ).columns

        categorical_col = X_train.select_dtypes(
            include=['object']
        ).columns

        logger.info(f'Numerical Columns: {list(numerical_col)}')
        logger.info(f'Categorical Columns: {list(categorical_col)}')

        # Step6: Build Categorical Pipeline
        categorical_pipeline = Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(handle_unknown='ignore'))
        ])

        # Step7: Build Numerical Pipeline
        numerical_pipeline = Pipeline([
            ('impute', KNNImputer()),
            ('scaling', MinMaxScaler())
        ])

        # Step8: Column Transformer
        transformer = ColumnTransformer([
            ('numerical_pipeline', numerical_pipeline, numerical_col),
            ('categorical_pipeline', categorical_pipeline, categorical_col)
        ])

        # Step9: Fit Transformer on Train Data
        X_train_transform = transformer.fit_transform(X_train)

        # Transform Test Data
        X_test_transform = transformer.transform(X_test)

        logger.info('Data Transformation Completed')

        # Step10: Apply SMOTE
        sm = SMOTE(random_state=1)

        X_train_resample, y_train_resample = sm.fit_resample(
            X_train_transform,
            y_train
        )

        logger.info(f'Before balanced the Target Column: {y_train.shape} | After Balance the Target column : {y_train_resample.shape}')
       

        # Step11: Return Processed Data
        logger.info('Data Preprocessing Completed Successfully....')

        return (
            X_train_resample,
            X_test_transform,
            y_train_resample,
            y_test
        )

    except Exception as e:
        logger.error(f"Error occurred: {str(e)}")
        raise