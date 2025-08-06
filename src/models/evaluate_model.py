from src.features.build_features import add_feature_engineering
from src.features.select_features import remove_highly_correlated
from src.utils.helpers import load_config  # if you moved it out from train_model
from src.models.train_model import train_model  # ensure this trains a single model
from src.data.load_data import load_csv
from src.data.preprocess_data import preprocess_and_transform

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.utils.logger import get_logger

logger = get_logger(__name__)


def evaluate_regression(y_test, y_pred):
    """Calculate common regression metrics."""
    rmse = root_mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    logger.info(f"Regression Evaluation: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

    return {'rmse': rmse, 'mae': mae, 'r2': r2}


def evaluate_model(model, X_test, y_test):
    """Generic evaluation function that routes to appropriate metrics."""
    y_pred = model.predict(X_test)
    return evaluate_regression(y_test, y_pred)


def train_and_evaluate_model(X_train, y_train, X_test, y_test, model_name, config):
    logger.info(f"Training model: {model_name}")
    model, bp, bs = train_model(X_train, y_train, model_name, config)
    logger.info(f"Evaluating model: {model}")
    evaluate_model(model, X_test, y_test)
    return None


"""def evaluate_model_from_config(model_name: str, config_path: str = '../config/config.yaml'):
    config = load_config(config_path)

    # Get hyperparameter grid for model_name if needed (or None)
    model_params = config.get('param_grid', {}).get(model_name, None)

    # Load and preprocess data
    df = load_csv(config["data"]["filepath"])
    # Preprocess data accordingly; make sure to handle target and splitting
    df = preprocess_and_transform(df)
    df = build_features(df)
    df = remove_highly_correlated(df)
    # For example:
    from sklearn.model_selection import train_test_split
    target_column = config.get('target_column', 'G3')

    y = df[target_column]
    X = df.drop(columns=[target_column])
    test_size = config.get('test_size', 0.2)
    random_state = config.get('random_state', 42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    # Train the model with train_model()
    model, best_params, best_score = train_model(X_train, y_train, config, model_name)

    # Evaluate
    evaluate_model(model, X_test, y_test)


evaluate_model_from_config("random_forest")"""
