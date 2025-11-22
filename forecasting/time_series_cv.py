"""
Модуль для кросс-валидации временных рядов

Реализует три схемы кросс-валидации:
1. Скользящее окно (Rolling Window) - фиксированная длина обучения, сдвиг по времени
2. Расширяющееся окно (Expanding Window) - обучение растёт со временем
3. TimeSeriesSplit (sklearn) - стандартная схема из sklearn

Для каждой схемы:
- Оценивает среднее качество по фолдам
- Анализирует стабильность метрик во времени
- Визуализирует динамику ошибки по фолдам

Пример использования:
-------------------
import numpy as np
from forecasting.time_series_cv import (
    rolling_window_cv,
    expanding_window_cv,
    time_series_split_cv,
    compare_cv_schemes,
    visualize_cv_results
)

# Подготовка данных
y = np.array([...])  # Временной ряд

# Кросс-валидация
results_rolling = rolling_window_cv(
    y=y,
    model_type='linear',
    train_size=100,
    test_size=20,
    n_splits=5
)

# Визуализация
fig = visualize_cv_results(results_rolling)
fig.show()
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable, Any
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')


# Функция для вычисления MAPE (может отсутствовать в старых версиях sklearn)
def mean_absolute_percentage_error(y_true, y_pred):
    """Вычисление средней абсолютной процентной ошибки"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    # Избегаем деления на ноль
    mask = y_true != 0
    if not mask.any():
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def _prepare_features(y: np.ndarray, max_lag: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Подготовка признаков для модели на основе лагов
    
    Параметры:
    ----------
    y : np.ndarray
        Временной ряд
    max_lag : int
        Максимальный лаг для признаков
    
    Возвращает:
    ----------
    X : np.ndarray
        Матрица признаков
    y_target : np.ndarray
        Целевая переменная
    """
    n = len(y)
    if n <= max_lag:
        return np.array([]).reshape(0, max_lag), np.array([])
    
    X_list = []
    y_list = []
    
    for i in range(max_lag, n):
        X_list.append(y[i-max_lag:i])
        y_list.append(y[i])
    
    return np.array(X_list), np.array(y_list)


def _create_model(model_type: str = 'linear', model_params: Optional[Dict] = None):
    """
    Создание модели в зависимости от типа
    
    Параметры:
    ----------
    model_type : str
        Тип модели: 'linear', 'ridge'
    model_params : dict
        Параметры модели
    
    Возвращает:
    ----------
    model : sklearn model
        Обученная модель
    """
    model_params = model_params or {}
    
    if model_type == 'linear':
        return LinearRegression()
    elif model_type == 'ridge':
        alpha = model_params.get('alpha', 1.0)
        return Ridge(alpha=alpha)
    else:
        raise ValueError(f"Неизвестный тип модели: {model_type}")


def rolling_window_cv(
    y: np.ndarray,
    model_type: str = 'linear',
    model_params: Optional[Dict] = None,
    train_size: int = 100,
    test_size: int = 20,
    n_splits: int = 5,
    max_lag: int = 10,
    step_size: Optional[int] = None
) -> Dict[str, Any]:
    """
    Кросс-валидация со скользящим окном
    
    Фиксированная длина обучения, сдвиг по времени.
    Каждый фолд использует одинаковый размер обучающей выборки.
    
    Параметры:
    ----------
    y : np.ndarray
        Временной ряд
    model_type : str
        Тип модели: 'linear', 'ridge'
    model_params : dict
        Параметры модели
    train_size : int
        Размер обучающей выборки для каждого фолда
    test_size : int
        Размер тестовой выборки для каждого фолда
    n_splits : int
        Количество фолдов
    max_lag : int
        Максимальный лаг для признаков
    step_size : int, optional
        Шаг сдвига окна. Если None, равен test_size
    
    Возвращает:
    ----------
    results : dict
        Словарь с результатами кросс-валидации:
        - 'fold_scores': список метрик для каждого фолда
        - 'mean_scores': средние метрики
        - 'std_scores': стандартное отклонение метрик
        - 'fold_details': детальная информация по каждому фолду
        - 'scheme': 'rolling_window'
    """
    if step_size is None:
        step_size = test_size
    
    n = len(y)
    min_required = train_size + test_size + max_lag
    if n < min_required:
        raise ValueError(
            f"Недостаточно данных. Требуется минимум {min_required} точек, "
            f"получено {n}"
        )
    
    fold_scores = []
    fold_details = []
    
    # Вычисляем максимальный стартовый индекс
    max_start = n - train_size - test_size - max_lag + 1
    
    # Генерируем фолды
    for fold_idx in range(n_splits):
        start_idx = fold_idx * step_size
        
        # Проверяем, что у нас достаточно данных для этого фолда
        if start_idx + train_size + test_size + max_lag > n:
            break
        
        # Обучающая выборка
        train_start = start_idx
        train_end = train_start + train_size
        y_train = y[train_start:train_end]
        
        # Тестовая выборка
        test_start = train_end
        test_end = test_start + test_size
        if test_end > n:
            break
        y_test = y[test_start:test_end]
        
        # Подготовка признаков для обучения
        X_train, y_train_target = _prepare_features(y_train, max_lag)
        if len(X_train) == 0:
            continue
        
        # Подготовка признаков для теста
        # Используем последние max_lag точек из обучающей выборки
        # и последовательно предсказываем тестовые значения
        model = _create_model(model_type, model_params)
        model.fit(X_train, y_train_target)
        
        # Прогнозирование на тестовой выборке
        # Используем реальные значения для следующего шага, если доступны
        predictions = []
        current_window = y_train[-max_lag:].copy()
        
        for i in range(test_size):
            X_pred = current_window.reshape(1, -1)
            pred = model.predict(X_pred)[0]
            predictions.append(pred)
            # Обновляем окно: используем реальное значение, если доступно, иначе прогноз
            if i < len(y_test):
                current_window = np.append(current_window[1:], y_test[i])
            else:
                current_window = np.append(current_window[1:], pred)
        
        predictions = np.array(predictions)
        
        # Вычисление метрик
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mape = mean_absolute_percentage_error(y_test, predictions)
        
        fold_scores.append({
            'fold': fold_idx + 1,
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'train_start': train_start,
            'train_end': train_end,
            'train_size': len(y_train),
            'test_start': test_start,
            'test_end': test_end,
            'test_size': len(y_test)
        })
        
        fold_details.append({
            'fold': fold_idx + 1,
            'y_train': y_train,
            'y_test': y_test,
            'predictions': predictions,
            'mae': mae,
            'rmse': rmse,
            'mape': mape
        })
    
    if len(fold_scores) == 0:
        raise ValueError("Не удалось создать ни одного фолда. Увеличьте размер данных или уменьшите train_size/test_size.")
    
    # Вычисление средних метрик
    scores_df = pd.DataFrame(fold_scores)
    mean_scores = {
        'mae': scores_df['mae'].mean(),
        'rmse': scores_df['rmse'].mean(),
        'mape': scores_df['mape'].mean()
    }
    std_scores = {
        'mae': scores_df['mae'].std(),
        'rmse': scores_df['rmse'].std(),
        'mape': scores_df['mape'].std()
    }
    
    return {
        'fold_scores': fold_scores,
        'mean_scores': mean_scores,
        'std_scores': std_scores,
        'fold_details': fold_details,
        'scheme': 'rolling_window',
        'n_splits': len(fold_scores),
        'train_size': train_size,
        'test_size': test_size
    }


def expanding_window_cv(
    y: np.ndarray,
    model_type: str = 'linear',
    model_params: Optional[Dict] = None,
    initial_train_size: int = 100,
    test_size: int = 20,
    n_splits: int = 5,
    max_lag: int = 10,
    step_size: Optional[int] = None
) -> Dict[str, Any]:
    """
    Кросс-валидация с расширяющимся окном
    
    Обучение растёт со временем. Каждый следующий фолд включает
    данные из предыдущих фолдов.
    
    Параметры:
    ----------
    y : np.ndarray
        Временной ряд
    model_type : str
        Тип модели: 'linear', 'ridge'
    model_params : dict
        Параметры модели
    initial_train_size : int
        Начальный размер обучающей выборки
    test_size : int
        Размер тестовой выборки для каждого фолда
    n_splits : int
        Количество фолдов
    max_lag : int
        Максимальный лаг для признаков
    step_size : int, optional
        Шаг сдвига окна. Если None, равен test_size
    
    Возвращает:
    ----------
    results : dict
        Словарь с результатами кросс-валидации
    """
    if step_size is None:
        step_size = test_size
    
    n = len(y)
    min_required = initial_train_size + test_size + max_lag
    if n < min_required:
        raise ValueError(
            f"Недостаточно данных. Требуется минимум {min_required} точек, "
            f"получено {n}"
        )
    
    fold_scores = []
    fold_details = []
    
    # Вычисляем максимальный размер обучающей выборки
    max_train_size = n - test_size - max_lag
    
    for fold_idx in range(n_splits):
        # Размер обучающей выборки увеличивается с каждым фолдом
        train_size = initial_train_size + fold_idx * step_size
        
        # Обучающая выборка (расширяется от начала)
        train_start = 0
        train_end = train_size
        if train_end > n - test_size - max_lag:
            break
        y_train = y[train_start:train_end]
        
        # Тестовая выборка сдвигается вместе с обучающей
        test_start = train_end
        test_end = test_start + test_size
        if test_end > n:
            break
        y_test = y[test_start:test_end]
        
        # Подготовка признаков для обучения
        X_train, y_train_target = _prepare_features(y_train, max_lag)
        if len(X_train) == 0:
            continue
        
        # Обучение модели
        model = _create_model(model_type, model_params)
        model.fit(X_train, y_train_target)
        
        # Прогнозирование на тестовой выборке
        # Используем реальные значения для следующего шага, если доступны
        predictions = []
        current_window = y_train[-max_lag:].copy()
        
        for i in range(test_size):
            X_pred = current_window.reshape(1, -1)
            pred = model.predict(X_pred)[0]
            predictions.append(pred)
            # Обновляем окно: используем реальное значение, если доступно, иначе прогноз
            if i < len(y_test):
                current_window = np.append(current_window[1:], y_test[i])
            else:
                current_window = np.append(current_window[1:], pred)
        
        predictions = np.array(predictions)
        
        # Вычисление метрик
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mape = mean_absolute_percentage_error(y_test, predictions)
        
        fold_scores.append({
            'fold': fold_idx + 1,
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'train_size': len(y_train),
            'train_start': train_start,
            'train_end': train_end,
            'test_start': test_start,
            'test_end': test_end,
            'test_size': len(y_test)
        })
        
        fold_details.append({
            'fold': fold_idx + 1,
            'y_train': y_train,
            'y_test': y_test,
            'predictions': predictions,
            'mae': mae,
            'rmse': rmse,
            'mape': mape
        })
    
    if len(fold_scores) == 0:
        raise ValueError("Не удалось создать ни одного фолда. Увеличьте размер данных или уменьшите initial_train_size/test_size.")
    
    # Вычисление средних метрик
    scores_df = pd.DataFrame(fold_scores)
    mean_scores = {
        'mae': scores_df['mae'].mean(),
        'rmse': scores_df['rmse'].mean(),
        'mape': scores_df['mape'].mean()
    }
    std_scores = {
        'mae': scores_df['mae'].std(),
        'rmse': scores_df['rmse'].std(),
        'mape': scores_df['mape'].std()
    }
    
    return {
        'fold_scores': fold_scores,
        'mean_scores': mean_scores,
        'std_scores': std_scores,
        'fold_details': fold_details,
        'scheme': 'expanding_window',
        'n_splits': len(fold_scores),
        'initial_train_size': initial_train_size,
        'test_size': test_size
    }


def time_series_split_cv(
    y: np.ndarray,
    model_type: str = 'linear',
    model_params: Optional[Dict] = None,
    n_splits: int = 5,
    max_lag: int = 10,
    test_size: Optional[int] = None
) -> Dict[str, Any]:
    """
    Кросс-валидация с использованием TimeSeriesSplit из sklearn
    
    Параметры:
    ----------
    y : np.ndarray
        Временной ряд
    model_type : str
        Тип модели: 'linear', 'ridge'
    model_params : dict
        Параметры модели
    n_splits : int
        Количество фолдов
    max_lag : int
        Максимальный лаг для признаков
    test_size : int, optional
        Размер тестовой выборки. Если None, вычисляется автоматически
    
    Возвращает:
    ----------
    results : dict
        Словарь с результатами кросс-валидации
    """
    n = len(y)
    min_required = (n_splits + 1) * max_lag + 10
    if n < min_required:
        raise ValueError(
            f"Недостаточно данных. Требуется минимум {min_required} точек, "
            f"получено {n}"
        )
    
    # Создаем TimeSeriesSplit
    if test_size is None:
        tscv = TimeSeriesSplit(n_splits=n_splits)
    else:
        # Если указан test_size, используем его для всех фолдов
        gap = 0
        tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size, gap=gap)
    
    fold_scores = []
    fold_details = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(y)):
        y_train = y[train_idx]
        y_test = y[test_idx]
        
        # Подготовка признаков для обучения
        X_train, y_train_target = _prepare_features(y_train, max_lag)
        if len(X_train) == 0:
            continue
        
        # Обучение модели
        model = _create_model(model_type, model_params)
        model.fit(X_train, y_train_target)
        
        # Прогнозирование на тестовой выборке
        # Используем реальные значения для следующего шага
        predictions = []
        current_window = y_train[-max_lag:].copy()
        
        for i in range(len(y_test)):
            X_pred = current_window.reshape(1, -1)
            pred = model.predict(X_pred)[0]
            predictions.append(pred)
            # Всегда используем реальное значение для следующего шага
            current_window = np.append(current_window[1:], y_test[i])
        
        predictions = np.array(predictions)
        
        # Вычисление метрик
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mape = mean_absolute_percentage_error(y_test, predictions)
        
        fold_scores.append({
            'fold': fold_idx + 1,
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'train_size': len(y_train),
            'test_size': len(y_test),
            'train_start': train_idx[0],
            'train_end': train_idx[-1] + 1,
            'test_start': test_idx[0],
            'test_end': test_idx[-1] + 1
        })
        
        fold_details.append({
            'fold': fold_idx + 1,
            'y_train': y_train,
            'y_test': y_test,
            'predictions': predictions,
            'mae': mae,
            'rmse': rmse,
            'mape': mape
        })
    
    if len(fold_scores) == 0:
        raise ValueError("Не удалось создать ни одного фолда.")
    
    # Вычисление средних метрик
    scores_df = pd.DataFrame(fold_scores)
    mean_scores = {
        'mae': scores_df['mae'].mean(),
        'rmse': scores_df['rmse'].mean(),
        'mape': scores_df['mape'].mean()
    }
    std_scores = {
        'mae': scores_df['mae'].std(),
        'rmse': scores_df['rmse'].std(),
        'mape': scores_df['mape'].std()
    }
    
    return {
        'fold_scores': fold_scores,
        'mean_scores': mean_scores,
        'std_scores': std_scores,
        'fold_details': fold_details,
        'scheme': 'time_series_split',
        'n_splits': len(fold_scores)
    }


def compare_cv_schemes(
    y: np.ndarray,
    model_type: str = 'linear',
    model_params: Optional[Dict] = None,
    train_size: int = 100,
    test_size: int = 20,
    n_splits: int = 5,
    max_lag: int = 10
) -> Dict[str, Dict[str, Any]]:
    """
    Сравнение всех трех схем кросс-валидации
    
    Параметры:
    ----------
    y : np.ndarray
        Временной ряд
    model_type : str
        Тип модели
    model_params : dict
        Параметры модели
    train_size : int
        Размер обучающей выборки (для rolling window)
    test_size : int
        Размер тестовой выборки
    n_splits : int
        Количество фолдов
    max_lag : int
        Максимальный лаг для признаков
    
    Возвращает:
    ----------
    results : dict
        Словарь с результатами всех схем
    """
    results = {}
    
    # Скользящее окно
    try:
        results['rolling_window'] = rolling_window_cv(
            y=y,
            model_type=model_type,
            model_params=model_params,
            train_size=train_size,
            test_size=test_size,
            n_splits=n_splits,
            max_lag=max_lag
        )
    except Exception as e:
        results['rolling_window'] = {'error': str(e)}
    
    # Расширяющееся окно
    try:
        results['expanding_window'] = expanding_window_cv(
            y=y,
            model_type=model_type,
            model_params=model_params,
            initial_train_size=train_size,
            test_size=test_size,
            n_splits=n_splits,
            max_lag=max_lag
        )
    except Exception as e:
        results['expanding_window'] = {'error': str(e)}
    
    # TimeSeriesSplit
    try:
        results['time_series_split'] = time_series_split_cv(
            y=y,
            model_type=model_type,
            model_params=model_params,
            n_splits=n_splits,
            max_lag=max_lag,
            test_size=test_size
        )
    except Exception as e:
        results['time_series_split'] = {'error': str(e)}
    
    return results


def visualize_cv_results(
    results: Dict[str, Any],
    y_full: Optional[np.ndarray] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Визуализация результатов кросс-валидации
    
    Создает графики:
    1. Динамика ошибки по фолдам (MAE, RMSE, MAPE)
    2. Распределение метрик по фолдам
    3. Прогнозы vs фактические значения для каждого фолда
    
    Параметры:
    ----------
    results : dict
        Результаты кросс-валидации
    y_full : np.ndarray, optional
        Полный временной ряд для визуализации
    title : str, optional
        Заголовок графика
    
    Возвращает:
    ----------
    fig : plotly.graph_objects.Figure
        Интерактивный график
    """
    if 'error' in results:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Ошибка: {results['error']}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        return fig
    
    scheme = results.get('scheme', 'unknown')
    fold_scores = results.get('fold_scores', [])
    fold_details = results.get('fold_details', [])
    
    # Проверяем, что есть данные для визуализации
    if len(fold_scores) == 0 or len(fold_details) == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="Нет данных для визуализации",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        fig.update_layout(title="Кросс-валидация: нет данных")
        return fig
    
    if title is None:
        scheme_names = {
            'rolling_window': 'Скользящее окно',
            'expanding_window': 'Расширяющееся окно',
            'time_series_split': 'TimeSeriesSplit'
        }
        title = f"Кросс-валидация: {scheme_names.get(scheme, scheme)}"
    
    # Создаем subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Динамика ошибки по фолдам',
            'Распределение метрик',
            'Прогнозы по фолдам',
            'Стабильность метрик'
        ),
        specs=[[{"secondary_y": False}, {"type": "box"}],
               [{"colspan": 2}, None]]
    )
    
    # График 1: Динамика ошибки по фолдам
    folds = [f['fold'] for f in fold_scores]
    mae_values = [f['mae'] for f in fold_scores]
    rmse_values = [f['rmse'] for f in fold_scores]
    mape_values = [f['mape'] for f in fold_scores]
    
    fig.add_trace(
        go.Scatter(
            x=folds,
            y=mae_values,
            mode='lines+markers',
            name='MAE',
            line=dict(color='blue', width=2),
            marker=dict(size=8)
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=folds,
            y=rmse_values,
            mode='lines+markers',
            name='RMSE',
            line=dict(color='red', width=2),
            marker=dict(size=8)
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=folds,
            y=mape_values,
            mode='lines+markers',
            name='MAPE',
            line=dict(color='green', width=2),
            marker=dict(size=8)
        ),
        row=1, col=1
    )
    
    # График 2: Box plot распределения метрик
    fig.add_trace(
        go.Box(
            y=mae_values,
            name='MAE',
            boxmean='sd',
            marker_color='blue'
        ),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Box(
            y=rmse_values,
            name='RMSE',
            boxmean='sd',
            marker_color='red'
        ),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Box(
            y=mape_values,
            name='MAPE',
            boxmean='sd',
            marker_color='green'
        ),
        row=1, col=2
    )
    
    # График 3: Прогнозы по фолдам
    if y_full is not None:
        time_idx = np.arange(len(y_full))
        fig.add_trace(
            go.Scatter(
                x=time_idx,
                y=y_full,
                mode='lines',
                name='Исходный ряд',
                line=dict(color='gray', width=1, dash='dash'),
                opacity=0.5
            ),
            row=2, col=1
        )
    
    # Добавляем прогнозы для каждого фолда
    for detail in fold_details:
        fold_num = detail['fold']
        y_test = detail['y_test']
        predictions = detail['predictions']
        
        # Вычисляем индексы для визуализации
        # Используем информацию из fold_scores для точных индексов
        fold_info = next((f for f in fold_scores if f['fold'] == fold_num), None)
        if fold_info and 'test_start' in fold_info:
            test_start = fold_info['test_start']
            test_indices = np.arange(test_start, test_start + len(y_test))
        elif y_full is not None:
            # Fallback: пытаемся найти позицию тестовой выборки в полном ряду
            test_start = len(y_full) - len(y_test) - (len(fold_details) - fold_num) * len(y_test)
            test_indices = np.arange(test_start, test_start + len(y_test))
        else:
            test_indices = np.arange(len(y_test))
        
        fig.add_trace(
            go.Scatter(
                x=test_indices,
                y=y_test,
                mode='lines+markers',
                name=f'Факт (фолд {fold_num})',
                line=dict(width=2),
                marker=dict(size=4),
                showlegend=(fold_num == 1)
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=test_indices,
                y=predictions,
                mode='lines+markers',
                name=f'Прогноз (фолд {fold_num})',
                line=dict(width=2, dash='dot'),
                marker=dict(size=4),
                showlegend=(fold_num == 1)
            ),
            row=2, col=1
        )
    
    # График 4: Стабильность метрик (тренд)
    # Вычисляем скользящее среднее для оценки тренда
    if len(mae_values) >= 3:
        window = min(3, len(mae_values) // 2)
        mae_smooth = pd.Series(mae_values).rolling(window=window, center=True).mean()
        rmse_smooth = pd.Series(rmse_values).rolling(window=window, center=True).mean()
        mape_smooth = pd.Series(mape_values).rolling(window=window, center=True).mean()
        
        fig.add_trace(
            go.Scatter(
                x=folds,
                y=mae_smooth,
                mode='lines',
                name='MAE (тренд)',
                line=dict(color='blue', width=3, dash='dash'),
                showlegend=False
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=folds,
                y=rmse_smooth,
                mode='lines',
                name='RMSE (тренд)',
                line=dict(color='red', width=3, dash='dash'),
                showlegend=False
            ),
            row=2, col=1
        )
    
    # Обновляем layout
    fig.update_xaxes(title_text="Фолд", row=1, col=1)
    fig.update_yaxes(title_text="Значение метрики", row=1, col=1)
    fig.update_xaxes(title_text="Метрика", row=1, col=2)
    fig.update_yaxes(title_text="Значение", row=1, col=2)
    fig.update_xaxes(title_text="Время", row=2, col=1)
    fig.update_yaxes(title_text="Значение", row=2, col=1)
    
    fig.update_layout(
        title=title,
        height=900,
        showlegend=True,
        hovermode='x unified'
    )
    
    return fig


def create_cv_comparison_report(
    all_results: Dict[str, Dict[str, Any]]
) -> pd.DataFrame:
    """
    Создание сравнительного отчета по всем схемам кросс-валидации
    
    Параметры:
    ----------
    all_results : dict
        Словарь с результатами всех схем
    
    Возвращает:
    ----------
    report : pd.DataFrame
        Таблица сравнения схем
    """
    report_data = []
    
    for scheme_name, results in all_results.items():
        if 'error' in results:
            report_data.append({
                'Схема': scheme_name,
                'Средний MAE': np.nan,
                'Средний RMSE': np.nan,
                'Средний MAPE': np.nan,
                'Std MAE': np.nan,
                'Std RMSE': np.nan,
                'Std MAPE': np.nan,
                'Количество фолдов': 0,
                'Ошибка': results['error']
            })
        else:
            mean_scores = results['mean_scores']
            std_scores = results['std_scores']
            n_splits = results['n_splits']
            
            report_data.append({
                'Схема': scheme_name,
                'Средний MAE': mean_scores['mae'],
                'Средний RMSE': mean_scores['rmse'],
                'Средний MAPE': mean_scores['mape'],
                'Std MAE': std_scores['mae'],
                'Std RMSE': std_scores['rmse'],
                'Std MAPE': std_scores['mape'],
                'Количество фолдов': n_splits,
                'Ошибка': None
            })
    
    return pd.DataFrame(report_data)


def visualize_cv_comparison(
    all_results: Dict[str, Dict[str, Any]],
    y_full: Optional[np.ndarray] = None
) -> go.Figure:
    """
    Визуализация сравнения всех схем кросс-валидации
    
    Параметры:
    ----------
    all_results : dict
        Словарь с результатами всех схем
    y_full : np.ndarray, optional
        Полный временной ряд
    
    Возвращает:
    ----------
    fig : plotly.graph_objects.Figure
        Интерактивный график сравнения
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Сравнение средних метрик',
            'Сравнение стабильности (std)',
            'Динамика MAE по схемам',
            'Динамика RMSE по схемам'
        )
    )
    
    scheme_names = {
        'rolling_window': 'Скользящее окно',
        'expanding_window': 'Расширяющееся окно',
        'time_series_split': 'TimeSeriesSplit'
    }
    
    colors = {'rolling_window': 'blue', 'expanding_window': 'red', 'time_series_split': 'green'}
    
    # График 1: Сравнение средних метрик
    schemes = []
    mae_means = []
    rmse_means = []
    mape_means = []
    
    for scheme_name, results in all_results.items():
        if 'error' not in results and 'mean_scores' in results:
            schemes.append(scheme_names.get(scheme_name, scheme_name))
            mae_means.append(results['mean_scores']['mae'])
            rmse_means.append(results['mean_scores']['rmse'])
            mape_means.append(results['mean_scores']['mape'])
    
    if schemes and mae_means:
        fig.add_trace(
            go.Bar(x=schemes, y=mae_means, name='MAE', marker_color='blue'),
            row=1, col=1
        )
        fig.add_trace(
            go.Bar(x=schemes, y=rmse_means, name='RMSE', marker_color='red'),
            row=1, col=1
        )
        fig.add_trace(
            go.Bar(x=schemes, y=mape_means, name='MAPE', marker_color='green'),
            row=1, col=1
        )
    else:
        # Добавляем сообщение, если нет данных
        fig.add_annotation(
            text="Нет данных для сравнения",
            xref="x1", yref="y1",
            x=0.5, y=0.5,
            showarrow=False,
            row=1, col=1
        )
    
    # График 2: Сравнение стабильности
    schemes_std = []
    mae_stds = []
    rmse_stds = []
    mape_stds = []
    
    for scheme_name, results in all_results.items():
        if 'error' not in results and 'std_scores' in results:
            schemes_std.append(scheme_names.get(scheme_name, scheme_name))
            mae_stds.append(results['std_scores']['mae'])
            rmse_stds.append(results['std_scores']['rmse'])
            mape_stds.append(results['std_scores']['mape'])
    
    if schemes_std and mae_stds:
        fig.add_trace(
            go.Bar(x=schemes_std, y=mae_stds, name='Std MAE', marker_color='blue', showlegend=False),
            row=1, col=2
        )
        fig.add_trace(
            go.Bar(x=schemes_std, y=rmse_stds, name='Std RMSE', marker_color='red', showlegend=False),
            row=1, col=2
        )
        fig.add_trace(
            go.Bar(x=schemes_std, y=mape_stds, name='Std MAPE', marker_color='green', showlegend=False),
            row=1, col=2
        )
    else:
        # Добавляем сообщение, если нет данных
        fig.add_annotation(
            text="Нет данных для сравнения",
            xref="x2", yref="y2",
            x=0.5, y=0.5,
            showarrow=False,
            row=1, col=2
        )
    
    # Графики 3 и 4: Динамика по фолдам
    has_dynamic_data = False
    for scheme_name, results in all_results.items():
        if 'error' not in results and 'fold_scores' in results and len(results['fold_scores']) > 0:
            fold_scores = results['fold_scores']
            folds = [f['fold'] for f in fold_scores]
            mae_vals = [f['mae'] for f in fold_scores]
            rmse_vals = [f['rmse'] for f in fold_scores]
            
            if len(folds) > 0 and len(mae_vals) > 0:
                has_dynamic_data = True
                color = colors.get(scheme_name, 'gray')
                scheme_label = scheme_names.get(scheme_name, scheme_name)
                
                fig.add_trace(
                    go.Scatter(
                        x=folds,
                        y=mae_vals,
                        mode='lines+markers',
                        name=scheme_label,
                        line=dict(color=color, width=2),
                        marker=dict(size=6)
                    ),
                    row=2, col=1
                )
                
                fig.add_trace(
                    go.Scatter(
                        x=folds,
                        y=rmse_vals,
                        mode='lines+markers',
                        name=scheme_label,
                        line=dict(color=color, width=2),
                        marker=dict(size=6),
                        showlegend=False
                    ),
                    row=2, col=2
                )
    
    if not has_dynamic_data:
        # Добавляем сообщения, если нет данных
        fig.add_annotation(
            text="Нет данных для динамики",
            xref="x3", yref="y3",
            x=0.5, y=0.5,
            showarrow=False,
            row=2, col=1
        )
        fig.add_annotation(
            text="Нет данных для динамики",
            xref="x4", yref="y4",
            x=0.5, y=0.5,
            showarrow=False,
            row=2, col=2
        )
    
    # Обновляем layout
    fig.update_xaxes(title_text="Схема", row=1, col=1)
    fig.update_yaxes(title_text="Среднее значение", row=1, col=1)
    fig.update_xaxes(title_text="Схема", row=1, col=2)
    fig.update_yaxes(title_text="Стандартное отклонение", row=1, col=2)
    fig.update_xaxes(title_text="Фолд", row=2, col=1)
    fig.update_yaxes(title_text="MAE", row=2, col=1)
    fig.update_xaxes(title_text="Фолд", row=2, col=2)
    fig.update_yaxes(title_text="RMSE", row=2, col=2)
    
    fig.update_layout(
        title="Сравнение схем кросс-валидации",
        height=900,
        showlegend=True
    )
    
    return fig

