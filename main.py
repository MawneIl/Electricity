import pandas as pd
from my_library import load_pipeline, make_forecast

ARTIFACT_DIR = "Model"

if __name__ == "__main__":
    model, artifacts = load_pipeline(ARTIFACT_DIR)
    
    # Пример запуска на новых сырых данных (должно быть минимум 8760 + 336 часов из-за lag_Year)
    df_new_raw = pd.read_parquet("new_data.parquet")
    predictions = make_forecast(df_new_raw, model, artifacts, horizon=168)
    print(predictions.head())