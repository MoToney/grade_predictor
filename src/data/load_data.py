import pandas as pd
import os

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_csv(filepath: str, **kwargs) -> pd.DataFrame:
    """
    create DataFrame from csv file path
    """
    logger.info(f"Loading data from {filepath}")

    if not os.path.exists(filepath):
        logger.error(f"File not found: {filepath}")
        raise FileNotFoundError(f"No such file: {filepath}")

    df = pd.read_csv(filepath, **kwargs)
    logger.info(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")

    return df
