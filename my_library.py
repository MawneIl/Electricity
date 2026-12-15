import os
import shutil
import ssl
import urllib.request
from pathlib import Path
from tqdm.auto import tqdm
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import holidays

from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

from darts import TimeSeries
from darts.dataprocessing.transformers import Scaler
from darts.models import TiDEModel


# Функция-обертка для отображения прогресс-бара при скачивании
class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_url(url: str, output_path: Path):
    # Создаем контекст без проверки сертификата (для обхода просроченного SSL на UCI)
    ssl_context = ssl._create_unverified_context()
    
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, context=ssl_context) as response:
        total_size = int(response.headers.get('Content-Length', 0)) or None
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path.name, total=total_size) as t:
            with open(output_path, 'wb') as out_file:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    t.update(len(chunk))


# Функция для предобработки и создания признаков
def preprocess_and_feature_engineer(
    df_raw: pd.DataFrame,
    start_date: str = "2012-01-01"
    ):
  '''
  Выполняет предобработку данных:
    - очищает от аномалий перехода времени;
    - приводит данные к шагу в один час.
  Конструирует признаки (создает фичи):
    - hour, dayofweek, month, dayofyear
    - hour_sin / hour_cos на основе hour;
    - dow_sin / dow_cos на основе dayofweek;
    - month_sin / month_cos на основе month;
    - doy_sin / doy_cos на основе dayofyear;
    - is_weekend - бинарный выходной;
    - is_holiday - бинарный праздник;
    - is_holiday_eve - бинарный праздник вчера;
    - is_holiday_after - бинанрный праздник завтра;
    - lag_24h - сутки назад;
    - lag_48h - двое суток назад;
    - lag_168h - неделю назад;
    - lag_Year - год назад;
    - rolling_mean_24h - скользящее среднее за сутки;
    - rolling_std_24h - скользящее отклонение за сутки.

    Праздники и переход времени взяты для Португалии,
    так как из пояснений к датасету - временные метки указаны в Португальском формате.
  '''

  # 1. суммируем потребление клиентов и переводим в кВт·ч
  total_15min = df_raw.sum(axis=1) / 4.0
  total_15min.name = 'total_energy_kwh'

  # 2. очищаем от аномалий DST из-за перехода на летнее/зимнее время
  idx = total_15min.index

  # Весна (март)
  for date in total_15min[idx.month == 3].index.normalize().unique():
    hour_1_mask = (total_15min.index.normalize() == date) & (total_15min.index.hour == 1)
    hour_vals = total_15min[hour_1_mask]
    if len(hour_vals) == 4 and (hour_vals == 0).all():
      total_15min.loc[hour_vals.index] = np.nan

  # Осень (октябрь)
  for date in total_15min[idx.month == 10].index.normalize().unique():
    h1_mask = (total_15min.index.normalize() == date) & (total_15min.index.hour == 1)
    h0_mask = (total_15min.index.normalize() == date) & (total_15min.index.hour == 0)
    h2_mask = (total_15min.index.normalize() == date) & (total_15min.index.hour == 2)

    h1, h0, h2 = total_15min[h1_mask], total_15min[h0_mask], total_15min[h2_mask]
    if len(h1) == 4 and len(h0) == 4 and len(h2) == 4:
      if h1.mean() > 1.5 * max(h0.mean(), h2.mean()):
        total_15min.loc[h1.index] = total_15min.loc[h1.index] / 2.0

  # 3. Переводим данные с 15 минутного на часовой шаг
  hourly = total_15min.resample("1h").sum(min_count=4)
  hourly = hourly.interpolate(method='time', limit=3, limit_area='inside')

  # # Оставляем только данные с 2012-01-01 00:00:00
  # hourly = hourly.loc['2012-01-01':]
  if start_date is not None:
    hourly = hourly.loc[start_date:]
    print(f"[prepare] Данные обрезаны с {start_date}. "
          f"Строк: {len(hourly)}, диапазон: {hourly.index.min()} → {hourly.index.max()}")

  # 4. Добавляем временные фичи
  df = pd.DataFrame({'total_energy_kwh': hourly})
  idx = df.index

  df['hour'] = idx.hour
  df['dayofweek'] = idx.dayofweek
  df['dayofyear'] = idx.dayofyear
  df['month'] = idx.month
  df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)

  # Циклические признаки
  df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
  df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
  df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
  df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
  df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
  df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
  df['doy_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365.25)
  df['doy_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365.25)

  # 5. Добавляем праздники
  pt_holidays = holidays.PT(years=range(2012, 2030)) # уже с 2012
  df['is_holiday'] = [1 if d in pt_holidays else 0 for d in idx.date]       # праздник сегодня
  df['is_holiday_eve'] = df['is_holiday'].shift(-1).fillna(0).astype(int)   # праздник вчера
  df['is_holiday_after'] = df['is_holiday'].shift(1).fillna(0).astype(int)  # праздник завтра

  # 6. Добавляем лаги в часах
  TARGET = 'total_energy_kwh'

  # первые 8760 часов (год) выпадут в NaN и будут удалены dropna().
  df['lag_24h'] = df[TARGET].shift(24)
  df['lag_48h'] = df[TARGET].shift(48)
  df['lag_168h'] = df[TARGET].shift(168)
  df['lag_Year'] = df[TARGET].shift(24*365)

  df['rolling_mean_24h'] = df[TARGET].rolling(window=24).mean()
  df['rolling_std_24h'] = df[TARGET].rolling(window=24).std()

  # Убираем строки с NaN
  df_final = df.dropna().copy()

  return df_final


def plot_results(y_to_train,
                 y_to_test, y_forecast,
                 plot_conf_int=True,
                 left_bound=None, right_bound=None):

  '''
  Строит график временного ряда с тренировочными, тестовыми и предсказанными значениями.
  Дополнительно: временной интервал
  '''

  plt.figure(figsize=(15, 7))
  plt.plot(y_to_train, label='train')
  plt.plot(y_to_test, label='test')
  plt.plot(y_to_test.index, y_forecast, label='prediction')

  if plot_conf_int:
    plt.fill_between(y_to_test.index,
                     left_bound, right_bound,
                     alpha=0.23, color='grey',
                     label='intervals')
  plt.legend()
  plt.show()


def add_method_comparison(method: str, y_true, y_forecast, exec_time,compare_table=None) -> pd.DataFrame:
  '''
  Подсчитывает метрики и заносит в общую таблицу.
  '''
  result_row = {
      'method': method,
      "MSE": mean_squared_error(y_true=y_true, y_pred=y_forecast),
      "MAE": mean_absolute_error(y_true=y_true, y_pred=y_forecast),
      "MAPE": mean_absolute_percentage_error(y_true=y_true, y_pred=y_forecast),
      "time": exec_time
  }

  if compare_table is None:
      compare_table = pd.DataFrame([result_row])
  else:
      if method in list(compare_table['method']):
          compare_table = compare_table[compare_table['method'] != method]

      compare_table = pd.concat([compare_table, pd.DataFrame([result_row])])
      compare_table.index = np.arange(len(compare_table))
  return compare_table


def predict_tide_forecast(
    model: TiDEModel,
    scaler_target: Scaler,
    scaler_cov: Scaler,
    covariates_df: pd.DataFrame,
    target_col: str,
    n_steps: int = 168,
    covariate_columns: list[str] | None = None,
    historical_series: TimeSeries | None = None,
    return_intervals: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Делает прогноз на заданное количество шагов с помощью обученной модели TiDEModel.

    Args:
        model: Обученная модель TiDEModel.
        scaler_target: Обученный Scaler для целевой переменной.
        scaler_cov: Обученный Scaler для ковариат.
        covariates_df: DataFrame с ковариатами (должен покрывать период истории и
          горизонт прогноза).
        target_col: Название целевой переменной (TARGET).
        n_steps: Необходимое количество предсказанных значений (горизонт
          прогноза).
        covariate_columns: Список колонок с ковариатами. Если None, берутся
          стандартные признаки.
        historical_series: Исторический ряд таргета (уже масштабированный),
          если прогноз строится не сразу после train-выборки.
        return_intervals: Если True, дополнительно возвращает границы
          доверительного интервала (left, right).

    Returns:
        DataFrame `tide_forecast_df` с медианным прогнозом (квантиль 0.5)
        или кортеж (tide_forecast_df, tide_left, tide_right).
    """
    if covariate_columns is None:
        covariate_columns = [
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "doy_sin",
            "doy_cos",
            "is_weekend",
            "is_holiday",
            "lag_Year",
        ]

    # 1. Подготовка и масштабирование ковариат
    df_cov = covariates_df.copy()
    df_cov["index"] = pd.to_datetime(df_cov.index)

    covariates_series = TimeSeries.from_dataframe(
        df_cov, time_col="index", value_cols=covariate_columns, freq="1h"
    ).astype(np.float32)

    covariates_scaled = scaler_cov.transform(covariates_series)

    # 2. Получение прогноза в масштабированном виде
    tide_forecast_scaled = model.predict(
        n=n_steps,
        series=historical_series,
        future_covariates=covariates_scaled,
        predict_likelihood_parameters=True,
    )

    # 3. Обратное масштабирование
    tide_forecast = scaler_target.inverse_transform(tide_forecast_scaled)

    # 4. Формирование итогового DataFrame
    tide_forecast_df = tide_forecast[f"{target_col}_q0.500"].to_dataframe()
    tide_forecast_df.columns = [target_col]

    if return_intervals:
        tide_left = tide_forecast[f"{target_col}_q0.025"].values().flatten()
        tide_right = tide_forecast[f"{target_col}_q0.975"].values().flatten()
        return tide_forecast_df, tide_left, tide_right

    return tide_forecast_df


def load_pipeline(artifact_dir: str):
    ''' Загружаеn скейлеры и настройки

    Args:
        artifact_dir: папка с моделью и артифактами.    
    '''
    artifacts = joblib.load(os.path.join(artifact_dir, "pipeline_artifacts.joblib"))
    
    # Загружаем модель с принудительным маппингом на CPU (безопасно для любого ПК,
    # даже если обучали на GPU, а запуск без видеокарты)
    model = TiDEModel.load(
        os.path.join(artifact_dir, "tide_model.pkl"),
        map_location="cpu"
    )
    # Переключаем внутренний тренер PyTorch Lightning на CPU (или "auto", если там тоже есть GPU)
    model.trainer_params = {"accelerator": "cpu"}
    
    return model, artifacts

def make_forecast(df_raw: pd.DataFrame, model, artifacts, horizon: int = 168):
    ''' Подготавливает сырые данные для прогноза и делает прогноз на указанный горизонт

    Args:
        df_raw: сырые данные,
        model: обученная модель,
        artifacts: артифакты модели,
        horizon: горизонт предсказания (по умолчанию часовое потребление на неделю)
    '''
    # 1. Прогоняем сырые данные через пайплайн фичей
    # start_date=None, чтобы не обрезать свежие данные, но нужно минимум 1 год истории для lag_Year!
    df_prep = preprocess_and_feature_engineer(df_raw, start_date=None)
    df_prep['index'] = pd.to_datetime(df_prep.index)
    
    target_col = artifacts["target_col"]
    cov_cols = artifacts["covariate_columns"]
    
    # 2. Формируем TimeSeries
    series = TimeSeries.from_dataframe(df_prep, "index", target_col, freq='1h').astype(np.float32)
    cov_series = TimeSeries.from_dataframe(df_prep, "index", cov_cols, freq='1h').astype(np.float32)
    
    # 3. Масштабируем СОХРАНЕННЫМИ скейлерами
    series_scaled = artifacts["scaler_target"].transform(series)
    cov_scaled = artifacts["scaler_cov"].transform(cov_series)
    
    # 4. Делаем прогноз
    # Берем последние 336 часов истории (input_chunk_length) для предсказания следующих 168 часов
    history_series = series_scaled[-artifacts["input_chunk_length"]:]
    
    forecast_scaled = model.predict(
        n=horizon,
        series=history_series,
        future_covariates=cov_scaled,
        num_samples=500
    )
    
    # 5. Обратное масштабирование
    forecast = artifacts["scaler_target"].inverse_transform(forecast_scaled)
    
    # Собираем итоговый DataFrame с доверительным интервалом
    result_df = pd.DataFrame(index=forecast.time_index)
    result_df["forecast_median"] = forecast.quantile(0.5).values().flatten()
    result_df["lower_95"] = forecast.quantile(0.025).values().flatten()
    result_df["upper_95"] = forecast.quantile(0.975).values().flatten()
    
    return result_df