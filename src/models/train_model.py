import time
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVR
import joblib
import os

from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_MAP = {
    'random_forest': RandomForestRegressor,
    'extra_trees': ExtraTreesRegressor,
    'gradient_boosting': GradientBoostingRegressor,
    'svm': SVR,
    'cat_boost': CatBoostRegressor,
}


def train_model(X_train, y_train, config, model_name, save_dir='models/'):
    if model_name not in MODEL_MAP and model_name != 'stacking':
        raise ValueError(f"Model '{model_name}' not supported.")

    if model_name == 'stacking':
        rf = joblib.load(os.path.join(save_dir, 'random_forest_best_model.pkl'))
        gbt = joblib.load(os.path.join(save_dir, 'gradient_boosting_best_model.pkl'))
        svm = SVR()
        base_models = [
            ('rf', rf),
            ('gbt', gbt),
            ('svm', svm)
        ]
        meta_model = LinearRegression()
        model = StackingRegressor(
            estimators=base_models,
            final_estimator=meta_model,
            cv=5,
            n_jobs=-1
        )
        param_grid = None
    else:
        ModelClass = MODEL_MAP[model_name]
        param_grid = config.get('param_grid', {}).get(model_name, None)
        random_state = config.get('random_state', 8)

        model_init_params = {}
        if 'random_state' in ModelClass().get_params().keys():
            model_init_params['random_state'] = random_state

        model = ModelClass(**model_init_params)

    try:
        logger.info(f"Training {model_name} model...")

        start_time = time.time()

        if param_grid:
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                scoring=config.get('scoring_metric', 'neg_mean_squared_error'),
                cv=5,
                n_jobs=-1,
                verbose=1
            )

            grid_search.fit(X_train, y_train)

            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_score = grid_search.best_score_

            logger.info(f"{model_name} best params: {best_params}")
            logger.info(f"{model_name} best CV score: {best_score}")



        else:
            model.fit(X_train, y_train)
            best_model = model
            best_params = None
            best_score = None

        end_time = time.time()
        logger.info(f"{model_name} training completed in {end_time - start_time:.2f} seconds")

        # Save the trained model
        save_model(best_model, model_name, save_dir=save_dir)

        return best_model, best_params, best_score

    except Exception as e:
        logger.error(f"Error training {model_name}: {str(e)}")
        return None, None, None


def save_model(model, model_name, save_dir='models/'):
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f"{model_name}_best_model.pkl")
    joblib.dump(model, filepath)
    logger.info(f"Saved {model_name} model to {filepath}")
