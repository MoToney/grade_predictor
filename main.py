from typing import Optional
import joblib
import yaml
import logging
from src.data.load_data import load_csv
from src.data.preprocess_data import preprocess_and_transform, split_data
from src.features.select_features import remove_highly_correlated, drop_unwanted_columns
from src.features.build_features import add_feature_engineering
from src.models.train_model import train_model
from src.models.evaluate_model import evaluate_model
from src.utils.logger import get_logger


def main(config_path: str, file: Optional[str] = None, model: Optional[str] = 'random_forest'):
    # Setup logging
    logger = get_logger(__name__)
    logger.info(f"Starting pipeline with config: {config_path}")

    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        target_column = config.get('target_column', 'G3')
        model_names = config.get('models', [])

    if not file:
        # Load raw data
        data_path = config['data']['filepath']
        df = load_csv(data_path, sep=';')
        # Basic preprocessing
        df, y, preprocessor = preprocess_and_transform(df, target_column=target_column, model_type="tree")
        # Feature engineering
        df = add_feature_engineering(df)
        df = remove_highly_correlated(df)
    else:
        df = load_csv(file)
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in provided file: {file}")

    X_train, X_test, y_train, y_test = split_data(df, target_column=target_column)

    if model == 'all':
        # Train and evaluate each model listed in config
        for model_name in model_names:
            logger.info(f"Training model: {model_name}")
            try:
                model, best_params, best_score = train_model(
                    X_train, y_train, model_name=model_name, config=config)
                logger.info(f"Evaluating model: {model_name}")
                evaluate_model(model, X_test, y_test)

                # Save model and preprocessor
                model_save_path = f"models/{model_name}.joblib"
                joblib.dump(model, model_save_path)
                logger.info(f"Saved {model_name} model.")
                if not file:
                    preprocessor_save_path = f"models/{model_name}_preprocessor.joblib"
                    joblib.dump(preprocessor, preprocessor_save_path)
                    logger.info(f"Saved {model_name} preprocessor.")

            except Exception as e:
                logger.error(f"Failed training {model_name}: {e}")
    elif model in model_names:
        logger.info(f"Training model: {model}")
        try:
            model, best_params, best_score = train_model(
                X_train, y_train, model_name=model, config=config)

            logger.info(f"Evaluating model: {model}")
            evaluate_model(model, X_test, y_test)

            # Save model and preprocessor
            model_save_path = f"models/{model}.joblib"
            joblib.dump(model, model_save_path)
            logger.info(f"Saved {model} model.")
            if not file:
                preprocessor_save_path = f"models/{model}_preprocessor.joblib"
                joblib.dump(preprocessor, preprocessor_save_path)
                logger.info(f"Saved {model} preprocessor.")

        except Exception as e:
            logger.error(f"Failed training {model}: {e}")

    logger.info("Pipeline execution complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run ML training pipeline.")
    parser.add_argument('--config', type=str, default='src/config/config.yaml', help='Path to config file.')
    parser.add_argument('--file', type=str, default='src/data/processed/processed_no_correlated_features.csv',
                        help='Optional file path to override default input.')
    parser.add_argument('--model', type=str, default='random_forest', )
    args = parser.parse_args()
    main(config_path=args.config, file=args.file, model=args.model)
