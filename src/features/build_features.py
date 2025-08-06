import pandas as pd


def average_grades(df: pd.DataFrame) -> pd.DataFrame:
    """Create a new feature averaging G1 and G2 grades."""
    df['G1_G2_avg'] = df[['G1', 'G2']].mean(axis=1)
    return df


def average_parent_education(df: pd.DataFrame) -> pd.DataFrame:
    """Average of mother and father education levels."""
    df['parent_edu_avg'] = df[['Medu', 'Fedu']].mean(axis=1)
    return df


def combined_alcohol_feature_weighted(df: pd.DataFrame, weekday_weight=0.7, weekend_weight=0.3) -> pd.DataFrame:
    """Create a combined alcohol consumption feature weighted towards weekday use."""
    total_weight = weekday_weight + weekend_weight
    df['alc_weighted'] = (df['Dalc'] * weekday_weight + df['Walc'] * weekend_weight) / total_weight
    return df


def flag_long_commute(df: pd.DataFrame, threshold=2) -> pd.DataFrame:
    """Flag long commute if traveltime > threshold."""
    df['long_commute_flag'] = (df['traveltime'] > threshold).astype(int)
    return df


def flag_low_support_poor_health(df: pd.DataFrame) -> pd.DataFrame:
    """Flag if family support is 'no' and health is low (<3)."""
    # Assuming famsup is 'yes'/'no'; if boolean, adjust accordingly
    df['low_support_poor_health'] = ((df['famsup'] == 0.0) & (df['health'] < 3)).astype(int)
    return df


def flag_is_alone(df: pd.DataFrame) -> pd.DataFrame:
    """Flag if student lives apart from both parents and guardian is not mother or father."""
    df['is_alone'] = ((df['Pstatus'] == 'A') & (~df['guardian'].isin(['mother', 'father']))).astype(int)
    return df


def flag_single_parent(df: pd.DataFrame) -> pd.DataFrame:
    """Flag if parents live apart (Pstatus == 'A')."""
    df['single_parent'] = (df['Pstatus'] == 'A').astype(int)
    return df


def flag_high_absences(df: pd.DataFrame, threshold: int = 15) -> pd.DataFrame:
    """Flag if absences exceed a high threshold."""
    df['high_absences'] = (df['absences'] > threshold).astype(int)
    return df


def flag_multiple_failures(df: pd.DataFrame) -> pd.DataFrame:
    """Flag students with 2 or more failures."""
    df['multiple_failures'] = (df['failures'] >= 2).astype(int)
    return df


def interaction_studytime_freetime(df: pd.DataFrame) -> pd.DataFrame:
    """Example: sum up study times from different periods."""
    df['total_study_time'] = df['studytime'] * df['freetime']  # example logic
    return df


def interaction_studytime_goout(df: pd.DataFrame) -> pd.DataFrame:
    """Create interaction feature multiplying studytime and goout."""
    df['studytime_goout_interaction'] = df['studytime'] * df['goout']
    return df


def study_alcohol_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Ratio of studytime to alcohol consumption. Add small constant to avoid division by zero."""
    df['study_alc_ratio'] = df['studytime'] / (df['Dalc'] + df['Walc'] + 0.1)
    return df


def bin_absences(df: pd.DataFrame) -> pd.DataFrame:
    """Bin absences into low, medium, high."""
    df['absences_binned'] = pd.cut(
        df['absences'],
        bins=[-1, 5, 15, df['absences'].max()],
        labels=['low', 'medium', 'high']
    )
    df['absences_binned'] = df['absences_binned'].map({'low': 0, 'medium': 1, 'high': 2})
    return df


def bin_failures(df: pd.DataFrame) -> pd.DataFrame:
    """Bin failures into none, one, multiple."""
    df['failures_binned'] = pd.cut(
        df['failures'],
        bins=[-1, 0, 1, df['failures'].max()],
        labels=['none', 'one', 'multiple']
    )
    df['failures_binned'] = df['failures_binned'].map({'none': 0, 'one': 1, 'multiple': 2})
    return df


def grade_improvement(df: pd.DataFrame) -> pd.DataFrame:
    df['grade_improvement'] = df['G2'] - df['G1']
    return df


def interaction_alc_goout(df: pd.DataFrame) -> pd.DataFrame:
    # Use your weighted alcohol feature if it exists; otherwise combine Dalc and Walc similarly here
    if 'alc_weighted' not in df.columns:
        total_weight = 0.7 + 0.3
        df['alc_weighted'] = (df['Dalc'] * 0.7 + df['Walc'] * 0.3) / total_weight

    df['alc_goout_interaction'] = df['alc_weighted'] * df['goout']
    return df


def engagement_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    factors how many positive things the student is engaged in
    """
    df['engagement_score'] = df[['activities', 'nursery', 'higher', 'internet', 'paid']].replace(
        {'yes': 1, 'no': 0}).sum(
        axis=1)
    return df


def at_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    factors failures, absences, low support, health, if single parent, or alone
    """
    df['risk_index'] = df[
        ['multiple_failures', 'high_absences', 'low_support_poor_health', 'is_alone', 'single_parent']].sum(axis=1)
    return df


def parent_similarity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluates how similar the parents education and jobs are
    """
    df['parent_edu_diff'] = (df['Medu'] - df['Fedu']).abs()

    # Job match flag: 1 if both parents have the same job, else 0
    df['parent_job_match'] = (df['Mjob'] == df['Fjob']).astype(int)
    return df


def add_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = average_grades(df)
    df = average_parent_education(df)
    df = combined_alcohol_feature_weighted(df)
    df = flag_long_commute(df)
    df = flag_low_support_poor_health(df)
    df = flag_is_alone(df)
    df = flag_single_parent(df)
    df = flag_high_absences(df)
    df = flag_multiple_failures(df)
    df = interaction_studytime_freetime(df)
    df = interaction_studytime_goout(df)
    df = study_alcohol_ratio(df)
    df = bin_absences(df)
    df = bin_failures(df)
    df = grade_improvement(df)
    df = interaction_alc_goout(df)
    df = engagement_score(df)
    df = at_risk_score(df)
    df = parent_similarity(df)
    return df
