"""
Модуль для инженерии признаков временных рядов
Включает создание лагов, скользящих статистик, временных признаков, 
признаков волатильности и анализ корреляций
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import plotly.io as pio
from scipy import stats
from datetime import datetime


def create_lag_features(df, column, lags=[1, 7, 30]):
    """
    Создание лаговых признаков для указанного столбца
    
    Параметры:
    ----------
    df : pd.DataFrame
        Исходный датафрейм
    column : str
        Название столбца для создания лагов
    lags : list
        Список лагов для создания
    
    Возвращает:
    ----------
    pd.DataFrame : датафрейм с новыми лаговыми признаками
    dict : информация о созданных признаках
    """
    df_with_lags = df.copy()
    created_features = []
    
    for lag in lags:
        feature_name = f"{column}_lag_{lag}"
        df_with_lags[feature_name] = df_with_lags[column].shift(lag)
        created_features.append({
            'name': feature_name,
            'lag': lag,
            'type': 'lag',
            'original_column': column,
            'missing_values': df_with_lags[feature_name].isnull().sum()
        })
    
    info = {
        'created_features': created_features,
        'total_created': len(created_features),
        'lags_used': lags
    }
    
    return df_with_lags, info


def create_temporal_features(df, date_column):
    """
    Создание временных признаков из столбца с датой
    
    Параметры:
    ----------
    df : pd.DataFrame
        Исходный датафрейм
    date_column : str
        Название столбца с датой
    
    Возвращает:
    ----------
    pd.DataFrame : датафрейм с новыми временными признаками
    dict : информация о созданных признаках
    """
    df_with_temporal = df.copy()
    created_features = []
    
    # Убеждаемся, что столбец с датой в формате datetime
    if not pd.api.types.is_datetime64_any_dtype(df_with_temporal[date_column]):
        df_with_temporal[date_column] = pd.to_datetime(df_with_temporal[date_column], errors='coerce', utc=True)
    
    # Обработка timezone-aware datetime: конвертируем в naive для совместимости
    if df_with_temporal[date_column].dt.tz is not None:
        df_with_temporal[date_column] = df_with_temporal[date_column].dt.tz_localize(None)
    
    # Извлекаем дату для работы
    date_series = df_with_temporal[date_column]
    
    # 1. День недели (0=понедельник, 6=воскресенье)
    df_with_temporal['day_of_week'] = date_series.dt.dayofweek
    created_features.append({
        'name': 'day_of_week',
        'type': 'temporal',
        'description': 'День недели (0-6)'
    })
    
    # 2. Месяц (1-12)
    df_with_temporal['month'] = date_series.dt.month
    created_features.append({
        'name': 'month',
        'type': 'temporal',
        'description': 'Месяц (1-12)'
    })
    
    # 3. Квартал (1-4)
    df_with_temporal['quarter'] = date_series.dt.quarter
    created_features.append({
        'name': 'quarter',
        'type': 'temporal',
        'description': 'Квартал (1-4)'
    })
    
    # 4. День месяца (1-31)
    df_with_temporal['day_of_month'] = date_series.dt.day
    created_features.append({
        'name': 'day_of_month',
        'type': 'temporal',
        'description': 'День месяца (1-31)'
    })
    
    # 5. Неделя года (1-53)
    df_with_temporal['week_of_year'] = date_series.dt.isocalendar().week
    created_features.append({
        'name': 'week_of_year',
        'type': 'temporal',
        'description': 'Неделя года (1-53)'
    })
    
    # 6. Год
    df_with_temporal['year'] = date_series.dt.year
    created_features.append({
        'name': 'year',
        'type': 'temporal',
        'description': 'Год'
    })
    
    # 7. Циклические признаки через sin/cos для дня недели
    # Нормализуем к диапазону [0, 2π]
    day_of_week_normalized = 2 * np.pi * df_with_temporal['day_of_week'] / 7
    df_with_temporal['day_of_week_sin'] = np.sin(day_of_week_normalized)
    df_with_temporal['day_of_week_cos'] = np.cos(day_of_week_normalized)
    created_features.append({
        'name': 'day_of_week_sin',
        'type': 'cyclic',
        'description': 'Циклический признак дня недели (sin)'
    })
    created_features.append({
        'name': 'day_of_week_cos',
        'type': 'cyclic',
        'description': 'Циклический признак дня недели (cos)'
    })
    
    # 8. Циклические признаки для месяца
    month_normalized = 2 * np.pi * df_with_temporal['month'] / 12
    df_with_temporal['month_sin'] = np.sin(month_normalized)
    df_with_temporal['month_cos'] = np.cos(month_normalized)
    created_features.append({
        'name': 'month_sin',
        'type': 'cyclic',
        'description': 'Циклический признак месяца (sin)'
    })
    created_features.append({
        'name': 'month_cos',
        'type': 'cyclic',
        'description': 'Циклический признак месяца (cos)'
    })
    
    # 9. Циклические признаки для квартала
    quarter_normalized = 2 * np.pi * df_with_temporal['quarter'] / 4
    df_with_temporal['quarter_sin'] = np.sin(quarter_normalized)
    df_with_temporal['quarter_cos'] = np.cos(quarter_normalized)
    created_features.append({
        'name': 'quarter_sin',
        'type': 'cyclic',
        'description': 'Циклический признак квартала (sin)'
    })
    created_features.append({
        'name': 'quarter_cos',
        'type': 'cyclic',
        'description': 'Циклический признак квартала (cos)'
    })
    
    # 10. Циклические признаки для дня месяца
    day_of_month_normalized = 2 * np.pi * df_with_temporal['day_of_month'] / 31
    df_with_temporal['day_of_month_sin'] = np.sin(day_of_month_normalized)
    df_with_temporal['day_of_month_cos'] = np.cos(day_of_month_normalized)
    created_features.append({
        'name': 'day_of_month_sin',
        'type': 'cyclic',
        'description': 'Циклический признак дня месяца (sin)'
    })
    created_features.append({
        'name': 'day_of_month_cos',
        'type': 'cyclic',
        'description': 'Циклический признак дня месяца (cos)'
    })
    
    # 11. Признак выходного дня
    df_with_temporal['is_weekend'] = (df_with_temporal['day_of_week'] >= 5).astype(int)
    created_features.append({
        'name': 'is_weekend',
        'type': 'temporal',
        'description': 'Выходной день (1) или рабочий (0)'
    })
    
    info = {
        'created_features': created_features,
        'total_created': len(created_features),
        'feature_types': {
            'temporal': len([f for f in created_features if f['type'] == 'temporal']),
            'cyclic': len([f for f in created_features if f['type'] == 'cyclic'])
        }
    }
    
    return df_with_temporal, info


def create_volatility_features(df, column, windows=[7, 30, 90]):
    """
    Создание признаков волатильности (скользящий коэффициент вариации)
    
    Параметры:
    ----------
    df : pd.DataFrame
        Исходный датафрейм
    column : str
        Название столбца
    windows : list
        Список размеров окон для расчета волатильности
    
    Возвращает:
    ----------
    pd.DataFrame : датафрейм с новыми признаками волатильности
    dict : информация о созданных признаках
    """
    df_with_volatility = df.copy()
    created_features = []
    
    for window in windows:
        # Скользящее среднее
        rolling_mean = df_with_volatility[column].rolling(window=window, min_periods=1).mean()
        
        # Скользящее стандартное отклонение
        rolling_std = df_with_volatility[column].rolling(window=window, min_periods=1).std()
        
        # Коэффициент вариации (CV = std / mean)
        # Избегаем деления на ноль
        feature_name = f"{column}_volatility_cv_{window}"
        df_with_volatility[feature_name] = np.where(
            rolling_mean != 0,
            rolling_std / rolling_mean,
            np.nan
        )
        created_features.append({
            'name': feature_name,
            'window': window,
            'type': 'volatility',
            'original_column': column,
            'missing_values': df_with_volatility[feature_name].isnull().sum()
        })
        
        # Дополнительно: скользящая дисперсия
        feature_name_var = f"{column}_volatility_var_{window}"
        df_with_volatility[feature_name_var] = df_with_volatility[column].rolling(window=window, min_periods=1).var()
        created_features.append({
            'name': feature_name_var,
            'window': window,
            'type': 'volatility',
            'original_column': column,
            'missing_values': df_with_volatility[feature_name_var].isnull().sum()
        })
    
    info = {
        'created_features': created_features,
        'total_created': len(created_features),
        'windows_used': windows
    }
    
    return df_with_volatility, info


def create_holiday_features(df, date_column, country='RU', custom_holidays=None):
    """
    Создание признаков праздничных дней
    
    Параметры:
    ----------
    df : pd.DataFrame
        Исходный датафрейм
    date_column : str
        Название столбца с датой
    country : str
        Код страны для определения праздников ('RU', 'US', и т.д.)
    custom_holidays : list
        Список пользовательских праздников (datetime объекты или строки)
    
    Возвращает:
    ----------
    pd.DataFrame : датафрейм с новыми признаками праздников
    dict : информация о созданных признаках
    """
    df_with_holidays = df.copy()
    created_features = []
    
    # Убеждаемся, что столбец с датой в формате datetime
    if not pd.api.types.is_datetime64_any_dtype(df_with_holidays[date_column]):
        df_with_holidays[date_column] = pd.to_datetime(df_with_holidays[date_column], errors='coerce', utc=True)
    
    # Обработка timezone-aware datetime: конвертируем в naive для совместимости
    if df_with_holidays[date_column].dt.tz is not None:
        df_with_holidays[date_column] = df_with_holidays[date_column].dt.tz_localize(None)
    
    date_series = df_with_holidays[date_column]
    
    # Базовые праздники для России (можно расширить)
    if country == 'RU':
        # Новый год и Рождество
        df_with_holidays['is_new_year'] = (
            (date_series.dt.month == 1) & (date_series.dt.day <= 8)
        ).astype(int)
        created_features.append({
            'name': 'is_new_year',
            'type': 'holiday',
            'description': 'Новогодние праздники (1-8 января)'
        })
        
        # 23 февраля - День защитника Отечества
        df_with_holidays['is_defender_day'] = (
            (date_series.dt.month == 2) & (date_series.dt.day == 23)
        ).astype(int)
        created_features.append({
            'name': 'is_defender_day',
            'type': 'holiday',
            'description': '23 февраля'
        })
        
        # 8 марта - Международный женский день
        df_with_holidays['is_women_day'] = (
            (date_series.dt.month == 3) & (date_series.dt.day == 8)
        ).astype(int)
        created_features.append({
            'name': 'is_women_day',
            'type': 'holiday',
            'description': '8 марта'
        })
        
        # 1 мая - День труда
        df_with_holidays['is_labor_day'] = (
            (date_series.dt.month == 5) & (date_series.dt.day == 1)
        ).astype(int)
        created_features.append({
            'name': 'is_labor_day',
            'type': 'holiday',
            'description': '1 мая'
        })
        
        # 9 мая - День Победы
        df_with_holidays['is_victory_day'] = (
            (date_series.dt.month == 5) & (date_series.dt.day == 9)
        ).astype(int)
        created_features.append({
            'name': 'is_victory_day',
            'type': 'holiday',
            'description': '9 мая'
        })
        
        # 12 июня - День России
        df_with_holidays['is_russia_day'] = (
            (date_series.dt.month == 6) & (date_series.dt.day == 12)
        ).astype(int)
        created_features.append({
            'name': 'is_russia_day',
            'type': 'holiday',
            'description': '12 июня'
        })
        
        # 4 ноября - День народного единства
        df_with_holidays['is_unity_day'] = (
            (date_series.dt.month == 11) & (date_series.dt.day == 4)
        ).astype(int)
        created_features.append({
            'name': 'is_unity_day',
            'type': 'holiday',
            'description': '4 ноября'
        })
    
    # Обработка пользовательских праздников
    if custom_holidays:
        holiday_dates = []
        for holiday in custom_holidays:
            if isinstance(holiday, str):
                dt = pd.to_datetime(holiday, utc=True)
                # Конвертируем timezone-aware в naive для совместимости
                if dt.tz is not None:
                    dt = dt.tz_localize(None)
                holiday_dates.append(dt)
            else:
                # Если уже datetime, проверяем timezone
                if hasattr(holiday, 'tz') and holiday.tz is not None:
                    holiday_dates.append(holiday.tz_localize(None) if hasattr(holiday, 'tz_localize') else holiday)
                else:
                    holiday_dates.append(holiday)
        
        df_with_holidays['is_custom_holiday'] = date_series.isin(holiday_dates).astype(int)
        created_features.append({
            'name': 'is_custom_holiday',
            'type': 'holiday',
            'description': 'Пользовательские праздники'
        })
    
    # Общий признак праздничного дня
    holiday_columns = [col for col in df_with_holidays.columns if col.startswith('is_') and col != 'is_weekend']
    if holiday_columns:
        df_with_holidays['is_holiday'] = df_with_holidays[holiday_columns].any(axis=1).astype(int)
        created_features.append({
            'name': 'is_holiday',
            'type': 'holiday',
            'description': 'Любой праздничный день'
        })
    
    info = {
        'created_features': created_features,
        'total_created': len(created_features),
        'country': country
    }
    
    return df_with_holidays, info


def create_rolling_features(df, column, windows=[7, 30, 90], statistics=['mean', 'std', 'min', 'max']):
    """
    Создание скользящих статистик для указанного столбца
    
    Параметры:
    ----------
    df : pd.DataFrame
        Исходный датафрейм
    column : str
        Название столбца
    windows : list
        Список размеров окон
    statistics : list
        Список статистик для расчета ('mean', 'std', 'min', 'max', 'median')
    
    Возвращает:
    ----------
    pd.DataFrame : датафрейм с новыми признаками
    dict : информация о созданных признаках
    """
    df_with_rolling = df.copy()
    created_features = []
    
    for window in windows:
        for stat in statistics:
            feature_name = f"{column}_rolling_{stat}_{window}"
            
            if stat == 'mean':
                df_with_rolling[feature_name] = df_with_rolling[column].rolling(window=window, min_periods=1).mean()
            elif stat == 'std':
                df_with_rolling[feature_name] = df_with_rolling[column].rolling(window=window, min_periods=1).std()
            elif stat == 'min':
                df_with_rolling[feature_name] = df_with_rolling[column].rolling(window=window, min_periods=1).min()
            elif stat == 'max':
                df_with_rolling[feature_name] = df_with_rolling[column].rolling(window=window, min_periods=1).max()
            elif stat == 'median':
                df_with_rolling[feature_name] = df_with_rolling[column].rolling(window=window, min_periods=1).median()
            elif stat == 'sum':
                df_with_rolling[feature_name] = df_with_rolling[column].rolling(window=window, min_periods=1).sum()
            
            created_features.append({
                'name': feature_name,
                'window': window,
                'statistic': stat,
                'type': 'rolling',
                'original_column': column,
                'missing_values': df_with_rolling[feature_name].isnull().sum()
            })
    
    info = {
        'created_features': created_features,
        'total_created': len(created_features),
        'windows_used': windows,
        'statistics_used': statistics
    }
    
    return df_with_rolling, info


def create_all_features(df, target_column, date_column, feature_columns=None, 
                       target_lags=[1, 7, 30], feature_lags=[1, 7],
                       rolling_windows=[7, 30, 90], rolling_stats=['mean', 'std', 'min', 'max'],
                       include_temporal=True, include_volatility=True, include_holidays=False,
                       holiday_country='RU', custom_holidays=None):
    """
    Создание всех признаков для временного ряда
    
    Параметры:
    ----------
    df : pd.DataFrame
        Исходный датафрейм
    target_column : str
        Целевая переменная
    date_column : str
        Столбец с датой для создания временных признаков
    feature_columns : list
        Список дополнительных признаков для лагов
    target_lags : list
        Лаги для целевой переменной (по умолчанию: [1, 7, 30])
    feature_lags : list
        Лаги для дополнительных признаков
    rolling_windows : list
        Размеры окон для скользящих статистик (по умолчанию: [7, 30, 90])
    rolling_stats : list
        Статистики для расчета (по умолчанию: ['mean', 'std', 'min', 'max'])
    include_temporal : bool
        Включать ли временные признаки (день недели, месяц, квартал, циклические)
    include_volatility : bool
        Включать ли признаки волатильности
    include_holidays : bool
        Включать ли праздничные метки
    holiday_country : str
        Код страны для определения праздников
    custom_holidays : list
        Список пользовательских праздников
    
    Возвращает:
    ----------
    pd.DataFrame : датафрейм со всеми новыми признаками
    dict : полная информация о созданных признаках
    """
    df_engineered = df.copy()
    all_info = {
        'temporal': {},
        'target_lags': {},
        'target_rolling': {},
        'target_volatility': {},
        'feature_lags': {},
        'feature_rolling': {},
        'holidays': {},
        'total_features_created': 0
    }
    
    # 0. Временные признаки (день недели, месяц, квартал, циклические)
    if include_temporal and date_column in df_engineered.columns:
        df_engineered, temporal_info = create_temporal_features(df_engineered, date_column)
        all_info['temporal'] = temporal_info
        all_info['total_features_created'] += temporal_info['total_created']
    
    # 1. Лаги целевой переменной
    df_engineered, lag_info = create_lag_features(df_engineered, target_column, lags=target_lags)
    all_info['target_lags'] = lag_info
    all_info['total_features_created'] += lag_info['total_created']
    
    # 2. Скользящие статистики целевой переменной
    df_engineered, rolling_info = create_rolling_features(
        df_engineered, target_column, 
        windows=rolling_windows, 
        statistics=rolling_stats
    )
    all_info['target_rolling'] = rolling_info
    all_info['total_features_created'] += rolling_info['total_created']
    
    # 3. Признаки волатильности для целевой переменной
    if include_volatility:
        df_engineered, volatility_info = create_volatility_features(
            df_engineered, target_column, windows=rolling_windows
        )
        all_info['target_volatility'] = volatility_info
        all_info['total_features_created'] += volatility_info['total_created']
    
    # 4. Праздничные метки
    if include_holidays and date_column in df_engineered.columns:
        df_engineered, holiday_info = create_holiday_features(
            df_engineered, date_column, 
            country=holiday_country, 
            custom_holidays=custom_holidays
        )
        all_info['holidays'] = holiday_info
        all_info['total_features_created'] += holiday_info['total_created']
    
    # 5. Лаги для дополнительных признаков
    if feature_columns:
        feature_lag_info = {}
        for feature in feature_columns:
            if feature in df_engineered.columns and pd.api.types.is_numeric_dtype(df_engineered[feature]):
                df_engineered, f_lag_info = create_lag_features(
                    df_engineered, feature, lags=feature_lags
                )
                feature_lag_info[feature] = f_lag_info
                all_info['total_features_created'] += f_lag_info['total_created']
        
        all_info['feature_lags'] = feature_lag_info
    
    # 6. Скользящие статистики для дополнительных признаков (опционально)
    if feature_columns:
        feature_rolling_info = {}
        for feature in feature_columns:
            if feature in df_engineered.columns and pd.api.types.is_numeric_dtype(df_engineered[feature]):
                df_engineered, f_rolling_info = create_rolling_features(
                    df_engineered, feature, 
                    windows=rolling_windows[:1],  # Только первое окно для признаков
                    statistics=['mean']  # Только среднее для признаков
                )
                feature_rolling_info[feature] = f_rolling_info
                all_info['total_features_created'] += f_rolling_info['total_created']
        
        all_info['feature_rolling'] = feature_rolling_info
    
    return df_engineered, all_info


def calculate_lag_correlations(df, target_column, lag_columns):
    """
    Расчет корреляции между лаговыми признаками и целевой переменной
    
    Параметры:
    ----------
    df : pd.DataFrame
        Датафрейм с данными
    target_column : str
        Целевая переменная
    lag_columns : list
        Список лаговых признаков
    
    Возвращает:
    ----------
    pd.DataFrame : таблица корреляций
    """
    correlations = []
    
    for lag_col in lag_columns:
        if lag_col in df.columns:
            # Удаляем NaN одновременно из обоих столбцов
            valid_data = df[[target_column, lag_col]].dropna()
            
            # Проверяем, что есть достаточно данных
            if len(valid_data) < 3:
                continue
            
            try:
                # Pearson корреляция
                pearson_corr, pearson_p = stats.pearsonr(
                    valid_data[target_column], 
                    valid_data[lag_col]
                )
                
                # Spearman корреляция
                spearman_corr, spearman_p = stats.spearmanr(
                    valid_data[target_column], 
                    valid_data[lag_col]
                )
            except Exception as e:
                # Если не удается вычислить корреляцию, пропускаем
                continue
            
            # Извлекаем лаг из имени
            if '_lag_' in lag_col:
                lag_value = int(lag_col.split('_lag_')[-1])
            else:
                lag_value = None
            
            correlations.append({
                'Feature': lag_col,
                'Lag': lag_value,
                'Pearson_r': pearson_corr,
                'Pearson_p': pearson_p,
                'Spearman_r': spearman_corr,
                'Spearman_p': spearman_p,
                'Abs_Pearson_r': abs(pearson_corr),
                'Significant': 'Да' if pearson_p < 0.05 else 'Нет'
            })
    
    corr_df = pd.DataFrame(correlations)
    
    # Сортируем по абсолютной корреляции
    if not corr_df.empty:
        corr_df = corr_df.sort_values('Abs_Pearson_r', ascending=False)
    
    return corr_df


def check_multicollinearity_vif(df, feature_columns):
    """
    Проверка мультиколлинеарности через VIF (Variance Inflation Factor)
    
    Параметры:
    ----------
    df : pd.DataFrame
        Датафрейм с данными
    feature_columns : list
        Список признаков для проверки
    
    Возвращает:
    ----------
    pd.DataFrame : таблица с VIF значениями
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    
    # Выбираем только указанные признаки и удаляем NaN
    df_features = df[feature_columns].dropna()
    
    if len(df_features) < 10:
        return pd.DataFrame({
            'Feature': feature_columns,
            'VIF': ['Недостаточно данных'] * len(feature_columns)
        })
    
    vif_data = []
    
    for i, feature in enumerate(feature_columns):
        try:
            vif = variance_inflation_factor(df_features.values, i)
            vif_data.append({
                'Feature': feature,
                'VIF': vif,
                'Status': 'Высокая' if vif > 10 else ('Умеренная' if vif > 5 else 'Низкая')
            })
        except:
            vif_data.append({
                'Feature': feature,
                'VIF': np.nan,
                'Status': 'Ошибка расчета'
            })
    
    vif_df = pd.DataFrame(vif_data)
    vif_df = vif_df.sort_values('VIF', ascending=False)
    
    return vif_df


def analyze_feature_importance_correlation(df, target_column, feature_columns, top_n=10):
    """
    Анализ важности признаков через корреляцию с целевой переменной
    
    Параметры:
    ----------
    df : pd.DataFrame
        Датафрейм с данными
    target_column : str
        Целевая переменная
    feature_columns : list
        Список признаков
    top_n : int
        Количество топ признаков для отображения
    
    Возвращает:
    ----------
    pd.DataFrame : таблица важности признаков
    """
    importance_data = []
    
    for feature in feature_columns:
        if feature in df.columns and feature != target_column:
            # Удаляем NaN для корректного расчета
            valid_data = df[[target_column, feature]].dropna()
            
            if len(valid_data) > 10:
                try:
                    corr, p_value = stats.pearsonr(valid_data[target_column], valid_data[feature])
                    
                    importance_data.append({
                        'Feature': feature,
                        'Correlation': corr,
                        'Abs_Correlation': abs(corr),
                        'P_value': p_value,
                        'Significant': 'Да' if p_value < 0.05 else 'Нет',
                        'Valid_samples': len(valid_data)
                    })
                except:
                    continue
    
    importance_df = pd.DataFrame(importance_data)
    
    if not importance_df.empty:
        importance_df = importance_df.sort_values('Abs_Correlation', ascending=False).head(top_n)
    
    return importance_df


def create_lag_correlation_plot(corr_df):
    """
    Создание графика корреляций лагов с целевой переменной
    
    Параметры:
    ----------
    corr_df : pd.DataFrame
        Таблица корреляций
    
    Возвращает:
    ----------
    plotly.graph_objects.Figure : график
    """
    if corr_df.empty:
        return None
    
    fig = go.Figure()
    
    # Pearson корреляция
    fig.add_trace(go.Bar(
        x=corr_df['Feature'],
        y=corr_df['Pearson_r'],
        name='Pearson',
        marker_color='steelblue',
        text=corr_df['Pearson_r'].round(3),
        textposition='outside',
        hovertemplate='%{x}<br>Корреляция: %{y:.4f}<extra></extra>'
    ))
    
    # Добавляем линии значимости
    fig.add_hline(y=0.7, line_dash="dash", line_color="green", 
                  annotation_text="Сильная корреляция (0.7)")
    fig.add_hline(y=0.3, line_dash="dash", line_color="orange", 
                  annotation_text="Умеренная корреляция (0.3)")
    fig.add_hline(y=-0.3, line_dash="dash", line_color="orange")
    fig.add_hline(y=-0.7, line_dash="dash", line_color="green")
    
    fig.update_layout(
        title="Корреляция лаговых признаков с целевой переменной",
        xaxis_title="Признак",
        yaxis_title="Корреляция (Pearson)",
        yaxis_range=[-1.1, 1.1],
        height=500,
        showlegend=True,
        hovermode='x unified'
    )
    
    return fig


def create_feature_importance_plot(importance_df):
    """
    Создание графика важности признаков
    
    Параметры:
    ----------
    importance_df : pd.DataFrame
        Таблица важности признаков
    
    Возвращает:
    ----------
    plotly.graph_objects.Figure : график
    """
    if importance_df.empty:
        return None
    
    # Цветовая шкала в зависимости от корреляции
    colors = ['green' if x > 0.7 else 'orange' if x > 0.3 else 'gray' 
              for x in importance_df['Abs_Correlation']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=importance_df['Feature'],
        x=importance_df['Abs_Correlation'],
        orientation='h',
        marker_color=colors,
        text=importance_df['Abs_Correlation'].round(3),
        textposition='outside',
        hovertemplate='%{y}<br>|Корреляция|: %{x:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Топ признаков по корреляции с целевой переменной",
        xaxis_title="Абсолютная корреляция",
        yaxis_title="Признак",
        height=max(400, len(importance_df) * 30),
        showlegend=False
    )
    
    return fig


def create_rolling_features_plot(df, date_column, original_column, rolling_features):
    """
    Визуализация исходного ряда и скользящих статистик
    
    Параметры:
    ----------
    df : pd.DataFrame
        Датафрейм с данными
    date_column : str
        Столбец с датой
    original_column : str
        Исходный столбец
    rolling_features : list
        Список скользящих признаков для отображения
    
    Возвращает:
    ----------
    plotly.graph_objects.Figure : график
    """
    fig = go.Figure()
    
    # Исходный ряд
    fig.add_trace(go.Scatter(
        x=df[date_column],
        y=df[original_column],
        mode='lines',
        name='Исходный ряд',
        line=dict(color='lightblue', width=1),
        opacity=0.6
    ))
    
    # Скользящие признаки
    colors = px.colors.qualitative.Plotly
    for idx, feature in enumerate(rolling_features):
        if feature in df.columns:
            fig.add_trace(go.Scatter(
                x=df[date_column],
                y=df[feature],
                mode='lines',
                name=feature,
                line=dict(color=colors[idx % len(colors)], width=2)
            ))
    
    fig.update_layout(
        title=f"Исходный ряд и скользящие признаки: {original_column}",
        xaxis_title="Дата",
        yaxis_title="Значение",
        height=500,
        hovermode='x unified',
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    return fig


def get_feature_statistics(df, feature_columns):
    """
    Получение статистики по созданным признакам
    
    Параметры:
    ----------
    df : pd.DataFrame
        Датафрейм с данными
    feature_columns : list
        Список признаков
    
    Возвращает:
    ----------
    pd.DataFrame : таблица статистики
    """
    stats_data = []
    
    for feature in feature_columns:
        if feature in df.columns:
            data = df[feature]
            stats_data.append({
                'Feature': feature,
                'Mean': data.mean(),
                'Std': data.std(),
                'Min': data.min(),
                'Max': data.max(),
                'Missing': data.isnull().sum(),
                'Missing_%': (data.isnull().sum() / len(data)) * 100
            })
    
    stats_df = pd.DataFrame(stats_data)
    
    return stats_df

