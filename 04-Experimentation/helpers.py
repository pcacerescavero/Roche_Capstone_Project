import re
import polars as pl

def to_snake_case(col_name: str) -> str:
    """
    Converts a columns names to snake_case
    """
    col_name = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', col_name)
    col_name = re.sub(r'([a-z\d])([A-Z])', r'\1_\2', col_name)
    col_name = col_name.replace(" ", "_")
    col_name = col_name.lower()
    col_name = re.sub(r'__+', '_', col_name)  # Adding this to remove double underscores
    col_name = col_name.strip("_")
    return col_name


def rename_columns_snake_case(df: pl.DataFrame) -> pl.DataFrame:
    new_cols = [to_snake_case(c) for c in df.columns]
    return df.rename(dict(zip(df.columns, new_cols)))