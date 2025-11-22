"""
Модуль для сравнения различных стратегий многошагового прогнозирования временных рядов

Реализует три стратегии:
1. Рекурсивная (Recursive) - одна модель, итеративное использование прогнозов
2. Прямая (Direct) - отдельная модель для каждого шага
3. Гибридная (Hybrid) - комбинация рекурсивной и прямой стратегий

Сравнение по:
- Точности (MAE, RMSE на каждом шаге)
- Времени вычислений
- Накоплению ошибки

Пример использования:
-------------------
import numpy as np
from forecasting.forecasting_strategies import compare_strategies, visualize_comparison

# Подготовка данных
y_train = np.array([...])  # Обучающий ряд
y_test = np.array([...])   # Тестовый ряд (истинные значения)

# Сравнение стратегий
results = compare_strategies(
    y_train=y_train,
    y_test=y_test,
    model_type='linear',  # или 'ridge', 'arima'
    max_lag=10,
    recursive_steps=5
)

# Визуализация
figures = visualize_comparison(results, y_test, y_train)
figures['forecasts'].show()  # График прогнозов
figures['metrics'].show()    # Метрики по шагам
figures['accumulation'].show()  # Накопление ошибки
figures['time'].show()       # Время вычислений
"""

import pandas as pd
import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Callable
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')


class ForecastingStrategy:
    """Базовый класс для стратегий прогнозирования"""
    
    def __init__(self, model_type: str = 'linear', model_params: Optional[Dict] = None):
        """
        Параметры:
        ----------
        model_type : str
            Тип модели: 'linear', 'ridge', 'arima'
        model_params : dict
            Параметры модели
        """
        self.model_type = model_type
        self.model_params = model_params or {}
        self.models = []
        self.training_time = 0
        self.forecasting_time = 0
        
    def _create_model(self):
        """Создание модели в зависимости от типа"""
        if self.model_type == 'linear':
            return LinearRegression()
        elif self.model_type == 'ridge':
            alpha = self.model_params.get('alpha', 1.0)
            return Ridge(alpha=alpha)
        elif self.model_type == 'arima':
            order = self.model_params.get('order', (1, 1, 1))
            return ARIMA(order=order)
        else:
            raise ValueError(f"Неизвестный тип модели: {self.model_type}")
    
    def _prepare_features(self, y: np.ndarray, max_lag: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Подготовка признаков для модели
        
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
            max_lag = max(1, n // 2)
        
        X_list = []
        y_list = []
        
        for i in range(max_lag, n):
            X_list.append(y[i-max_lag:i])
            y_list.append(y[i])
        
        if len(X_list) == 0:
            # Если данных недостаточно, используем все доступные
            X_list = [y[:-1]]
            y_list = [y[-1]]
        
        return np.array(X_list), np.array(y_list)
    
    def fit(self, y_train: np.ndarray, max_lag: int = 10):
        """Обучение модели"""
        raise NotImplementedError
    
    def predict(self, y_history: np.ndarray, horizon: int) -> np.ndarray:
        """Прогнозирование на horizon шагов вперед"""
        raise NotImplementedError


class RecursiveStrategy(ForecastingStrategy):
    """
    Рекурсивная стратегия прогнозирования
    
    Одна модель обучается для прогнозирования одного шага вперед.
    Затем прогнозы используются как входные данные для следующих прогнозов.
    """
    
    def fit(self, y_train: np.ndarray, max_lag: int = 10):
        """Обучение одной модели для прогнозирования одного шага"""
        start_time = time.time()
        
        X, y = self._prepare_features(y_train, max_lag)
        
        if self.model_type == 'arima':
            # Для ARIMA используем весь ряд
            self.model = self._create_model()
            self.model = self.model.fit(y_train)
        else:
            self.model = self._create_model()
            self.model.fit(X, y)
        
        self.max_lag = max_lag
        self.training_time = time.time() - start_time
    
    def predict(self, y_history: np.ndarray, horizon: int) -> np.ndarray:
        """Рекурсивное прогнозирование"""
        start_time = time.time()
        
        predictions = []
        current_window = y_history.copy()
        
        for step in range(horizon):
            if self.model_type == 'arima':
                # Для ARIMA нужно переобучить модель на текущем окне или использовать get_forecast
                # Используем более простой подход - переобучаем на текущем окне
                try:
                    # Создаем новую модель на текущем окне
                    temp_model = self._create_model()
                    temp_model = temp_model.fit(current_window)
                    forecast = temp_model.forecast(steps=1)
                    pred = forecast[0]
                except:
                    # Если не удалось, используем простое среднее последних значений
                    pred = np.mean(current_window[-min(5, len(current_window)):])
            else:
                # Для sklearn моделей
                if len(current_window) >= self.max_lag:
                    X_pred = current_window[-self.max_lag:].reshape(1, -1)
                else:
                    # Если данных меньше, чем max_lag, используем все доступные
                    X_pred = current_window.reshape(1, -1)
                    # Дополняем нулями если нужно
                    if len(current_window) < self.max_lag:
                        padding = np.zeros(self.max_lag - len(current_window))
                        X_pred = np.concatenate([padding, current_window]).reshape(1, -1)
                
                pred = self.model.predict(X_pred)[0]
            
            predictions.append(pred)
            # Добавляем прогноз в окно для следующего шага
            current_window = np.append(current_window, pred)
        
        self.forecasting_time = time.time() - start_time
        return np.array(predictions)


class DirectStrategy(ForecastingStrategy):
    """
    Прямая стратегия прогнозирования
    
    Отдельная модель обучается для каждого горизонта прогнозирования.
    Каждая модель предсказывает свой конкретный шаг вперед.
    """
    
    def fit(self, y_train: np.ndarray, max_lag: int = 10):
        """Обучение отдельной модели для каждого шага"""
        start_time = time.time()
        
        self.max_lag = max_lag
        self.models = []
        
        # Определяем максимальный горизонт на основе данных
        max_horizon = min(len(y_train) - max_lag, 20)  # Ограничиваем для разумного времени
        
        for h in range(1, max_horizon + 1):
            X_list = []
            y_list = []
            
            for i in range(max_lag, len(y_train) - h + 1):
                X_list.append(y_train[i-max_lag:i])
                y_list.append(y_train[i + h - 1])
            
            if len(X_list) == 0:
                continue
            
            X = np.array(X_list)
            y = np.array(y_list)
            
            if self.model_type == 'arima':
                # Для ARIMA используем весь ряд, но с учетом горизонта
                model = self._create_model()
                model = model.fit(y_train)
                self.models.append((h, model))
            else:
                model = self._create_model()
                model.fit(X, y)
                self.models.append((h, model))
        
        self.training_time = time.time() - start_time
    
    def predict(self, y_history: np.ndarray, horizon: int) -> np.ndarray:
        """Прямое прогнозирование с использованием отдельных моделей"""
        start_time = time.time()
        
        predictions = []
        current_window = y_history.copy()
        
        for step in range(1, horizon + 1):
            # Ищем модель для этого шага
            model_found = False
            pred = None
            for h, model in self.models:
                if h == step:
                    if self.model_type == 'arima':
                        # Для ARIMA переобучаем на текущем окне
                        try:
                            temp_model = self._create_model()
                            temp_model = temp_model.fit(current_window)
                            forecast = temp_model.forecast(steps=step)
                            pred = forecast[step - 1] if step <= len(forecast) else forecast[-1]
                        except:
                            pred = np.mean(current_window[-min(5, len(current_window)):])
                    else:
                        # Для прямой стратегии используем исходную историю (y_history)
                        # так как каждая модель предсказывает свой шаг независимо
                        if len(y_history) >= self.max_lag:
                            X_pred = y_history[-self.max_lag:].reshape(1, -1)
                        else:
                            padding = np.zeros(self.max_lag - len(y_history))
                            X_pred = np.concatenate([padding, y_history]).reshape(1, -1)
                        pred = model.predict(X_pred)[0]
                    
                    predictions.append(pred)
                    model_found = True
                    break
            
            # Если модель для этого шага не найдена, используем последнюю доступную или рекурсивный подход
            if not model_found:
                if len(self.models) > 0:
                    # Используем последнюю модель для рекурсивного прогноза
                    last_h, last_model = self.models[-1]
                    if self.model_type == 'arima':
                        try:
                            temp_model = self._create_model()
                            temp_model = temp_model.fit(current_window)
                            forecast = temp_model.forecast(steps=1)
                            pred = forecast[0]
                        except:
                            pred = np.mean(current_window[-min(5, len(current_window)):])
                    else:
                        # Для рекурсивного подхода используем current_window
                        if len(current_window) >= self.max_lag:
                            X_pred = current_window[-self.max_lag:].reshape(1, -1)
                        else:
                            padding = np.zeros(self.max_lag - len(current_window))
                            X_pred = np.concatenate([padding, current_window]).reshape(1, -1)
                        pred = last_model.predict(X_pred)[0]
                    predictions.append(pred)
                    # Обновляем окно для рекурсивного подхода
                    current_window = np.append(current_window, pred)
                else:
                    # Если моделей нет, используем простое среднее последних значений
                    pred = np.mean(current_window[-min(5, len(current_window)):])
                    predictions.append(pred)
                    current_window = np.append(current_window, pred)
            # Для прямой стратегии не обновляем окно, так как каждая модель работает независимо
        
        self.forecasting_time = time.time() - start_time
        return np.array(predictions)


class HybridStrategy(ForecastingStrategy):
    """
    Гибридная стратегия прогнозирования
    
    Рекурсивная стратегия для ближайших шагов,
    прямая стратегия для дальних шагов.
    """
    
    def __init__(self, model_type: str = 'linear', model_params: Optional[Dict] = None,
                 recursive_steps: int = 5):
        """
        Параметры:
        ----------
        recursive_steps : int
            Количество шагов для рекурсивной стратегии
        """
        super().__init__(model_type, model_params)
        self.recursive_steps = recursive_steps
        self.recursive_model = None
        self.direct_models = []
    
    def fit(self, y_train: np.ndarray, max_lag: int = 10):
        """Обучение рекурсивной и прямой моделей"""
        start_time = time.time()
        
        self.max_lag = max_lag
        
        # Обучаем рекурсивную модель
        X, y = self._prepare_features(y_train, max_lag)
        if self.model_type == 'arima':
            self.recursive_model = self._create_model()
            self.recursive_model = self.recursive_model.fit(y_train)
        else:
            self.recursive_model = self._create_model()
            self.recursive_model.fit(X, y)
        
        # Обучаем прямые модели для дальних шагов
        max_horizon = min(len(y_train) - max_lag, 20)
        
        for h in range(self.recursive_steps + 1, max_horizon + 1):
            X_list = []
            y_list = []
            
            for i in range(max_lag, len(y_train) - h + 1):
                X_list.append(y_train[i-max_lag:i])
                y_list.append(y_train[i + h - 1])
            
            if len(X_list) == 0:
                continue
            
            X = np.array(X_list)
            y_target = np.array(y_list)
            
            if self.model_type == 'arima':
                model = self._create_model()
                model = model.fit(y_train)
                self.direct_models.append((h, model))
            else:
                model = self._create_model()
                model.fit(X, y_target)
                self.direct_models.append((h, model))
        
        self.training_time = time.time() - start_time
    
    def predict(self, y_history: np.ndarray, horizon: int) -> np.ndarray:
        """Гибридное прогнозирование"""
        start_time = time.time()
        
        predictions = []
        current_window = y_history.copy()
        
        for step in range(1, horizon + 1):
            if step <= self.recursive_steps:
                # Используем рекурсивную стратегию
                if self.model_type == 'arima':
                    # Для ARIMA переобучаем на текущем окне
                    try:
                        temp_model = self._create_model()
                        temp_model = temp_model.fit(current_window)
                        forecast = temp_model.forecast(steps=1)
                        pred = forecast[0]
                    except:
                        pred = np.mean(current_window[-min(5, len(current_window)):])
                else:
                    if len(current_window) >= self.max_lag:
                        X_pred = current_window[-self.max_lag:].reshape(1, -1)
                    else:
                        padding = np.zeros(self.max_lag - len(current_window))
                        X_pred = np.concatenate([padding, current_window]).reshape(1, -1)
                    pred = self.recursive_model.predict(X_pred)[0]
                
                predictions.append(pred)
                current_window = np.append(current_window, pred)
            else:
                # Используем прямую стратегию
                model_found = False
                pred = None
                for h, model in self.direct_models:
                    if h == step:
                        if self.model_type == 'arima':
                            # Для ARIMA переобучаем на текущем окне
                            try:
                                temp_model = self._create_model()
                                temp_model = temp_model.fit(current_window)
                                forecast = temp_model.forecast(steps=step)
                                pred = forecast[step - 1] if step <= len(forecast) else forecast[-1]
                            except:
                                pred = np.mean(current_window[-min(5, len(current_window)):])
                        else:
                            # Для прямой стратегии используем исходную историю, но можно использовать current_window
                            # Используем current_window для более точного прогноза
                            if len(current_window) >= self.max_lag:
                                X_pred = current_window[-self.max_lag:].reshape(1, -1)
                            else:
                                padding = np.zeros(self.max_lag - len(current_window))
                                X_pred = np.concatenate([padding, current_window]).reshape(1, -1)
                            pred = model.predict(X_pred)[0]
                        
                        predictions.append(pred)
                        model_found = True
                        break
                
                if not model_found:
                    # Если модель не найдена, продолжаем рекурсивно
                    if self.model_type == 'arima':
                        try:
                            temp_model = self._create_model()
                            temp_model = temp_model.fit(current_window)
                            forecast = temp_model.forecast(steps=1)
                            pred = forecast[0]
                        except:
                            pred = np.mean(current_window[-min(5, len(current_window)):])
                    else:
                        if len(current_window) >= self.max_lag:
                            X_pred = current_window[-self.max_lag:].reshape(1, -1)
                        else:
                            padding = np.zeros(self.max_lag - len(current_window))
                            X_pred = np.concatenate([padding, current_window]).reshape(1, -1)
                        pred = self.recursive_model.predict(X_pred)[0]
                    
                    predictions.append(pred)
                
                # Обновляем окно для следующего шага
                current_window = np.append(current_window, pred)
        
        self.forecasting_time = time.time() - start_time
        return np.array(predictions)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Расчет метрик качества прогноза
    
    Параметры:
    ----------
    y_true : np.ndarray
        Истинные значения
    y_pred : np.ndarray
        Прогнозируемые значения
    
    Возвращает:
    ----------
    dict : словарь с метриками (MAE, RMSE)
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    return {
        'MAE': mae,
        'RMSE': rmse
    }


def calculate_error_accumulation(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Расчет накопления ошибки по шагам
    
    Параметры:
    ----------
    y_true : np.ndarray
        Истинные значения для каждого шага
    y_pred : np.ndarray
        Прогнозируемые значения для каждого шага
    
    Возвращает:
    ----------
    np.ndarray : накопленная ошибка на каждом шаге
    """
    errors = np.abs(y_true - y_pred)
    cumulative_errors = np.cumsum(errors)
    return cumulative_errors


def compare_strategies(y_train: np.ndarray, y_test: np.ndarray,
                      model_type: str = 'linear', model_params: Optional[Dict] = None,
                      max_lag: int = 10, recursive_steps: int = 5) -> Dict:
    """
    Сравнение трех стратегий прогнозирования
    
    Параметры:
    ----------
    y_train : np.ndarray
        Обучающий временной ряд
    y_test : np.ndarray
        Тестовый временной ряд (истинные значения для проверки)
    model_type : str
        Тип модели: 'linear', 'ridge', 'arima'
    model_params : dict
        Параметры модели
    max_lag : int
        Максимальный лаг для признаков
    recursive_steps : int
        Количество шагов для рекурсивной части в гибридной стратегии
    
    Возвращает:
    ----------
    dict : результаты сравнения
    """
    horizon = len(y_test)
    
    # Инициализация стратегий
    recursive = RecursiveStrategy(model_type, model_params)
    direct = DirectStrategy(model_type, model_params)
    hybrid = HybridStrategy(model_type, model_params, recursive_steps)
    
    results = {
        'recursive': {},
        'direct': {},
        'hybrid': {}
    }
    
    # Обучение и прогнозирование для каждой стратегии
    for name, strategy in [('recursive', recursive), ('direct', direct), ('hybrid', hybrid)]:
        try:
            # Обучение
            strategy.fit(y_train, max_lag)
            
            # Для прогнозирования используем только последние значения из обучающего ряда
            # Используем достаточно значений для инициализации модели (минимум max_lag, но лучше больше)
            history_length = max(max_lag, min(50, len(y_train)))
            y_history = y_train[-history_length:]
            
            # Прогнозирование
            predictions = strategy.predict(y_history, horizon)
            
            # Метрики на каждом шаге
            step_metrics = []
            for step in range(min(horizon, len(predictions))):
                if step < len(y_test):
                    step_mae = mean_absolute_error([y_test[step]], [predictions[step]])
                    step_rmse = np.sqrt(mean_squared_error([y_test[step]], [predictions[step]]))
                    step_metrics.append({
                        'step': step + 1,
                        'MAE': step_mae,
                        'RMSE': step_rmse,
                        'true': y_test[step],
                        'pred': predictions[step]
                    })
            
            # Общие метрики
            if len(predictions) == len(y_test):
                overall_metrics = calculate_metrics(y_test, predictions)
            else:
                min_len = min(len(predictions), len(y_test))
                overall_metrics = calculate_metrics(y_test[:min_len], predictions[:min_len])
            
            # Накопление ошибки
            if len(predictions) == len(y_test):
                error_accumulation = calculate_error_accumulation(y_test, predictions)
            else:
                min_len = min(len(predictions), len(y_test))
                error_accumulation = calculate_error_accumulation(
                    y_test[:min_len], predictions[:min_len]
                )
            
            results[name] = {
                'predictions': predictions,
                'step_metrics': step_metrics,
                'overall_metrics': overall_metrics,
                'error_accumulation': error_accumulation,
                'training_time': strategy.training_time,
                'forecasting_time': strategy.forecasting_time,
                'total_time': strategy.training_time + strategy.forecasting_time
            }
        except Exception as e:
            results[name] = {
                'error': str(e),
                'predictions': None,
                'step_metrics': [],
                'overall_metrics': {},
                'error_accumulation': None,
                'training_time': 0,
                'forecasting_time': 0,
                'total_time': 0
            }
    
    return results


def create_comparison_report(results: Dict, y_test: np.ndarray) -> pd.DataFrame:
    """
    Создание отчета сравнения стратегий
    
    Параметры:
    ----------
    results : dict
        Результаты сравнения стратегий
    y_test : np.ndarray
        Истинные значения
    
    Возвращает:
    ----------
    pd.DataFrame : отчет сравнения
    """
    report_data = []
    
    for strategy_name, strategy_results in results.items():
        if 'error' in strategy_results:
            continue
        
        # Общие метрики
        overall = strategy_results['overall_metrics']
        
        report_data.append({
            'Стратегия': strategy_name.capitalize(),
            'Общий MAE': overall.get('MAE', np.nan),
            'Общий RMSE': overall.get('RMSE', np.nan),
            'Время обучения (с)': strategy_results['training_time'],
            'Время прогнозирования (с)': strategy_results['forecasting_time'],
            'Общее время (с)': strategy_results['total_time']
        })
    
    return pd.DataFrame(report_data)


def create_stepwise_comparison(results: Dict) -> pd.DataFrame:
    """
    Создание сравнения метрик по шагам
    
    Параметры:
    ----------
    results : dict
        Результаты сравнения стратегий
    
    Возвращает:
    ----------
    pd.DataFrame : сравнение по шагам
    """
    step_data = []
    
    # Определяем максимальное количество шагов
    max_steps = 0
    for strategy_results in results.values():
        if 'step_metrics' in strategy_results:
            max_steps = max(max_steps, len(strategy_results['step_metrics']))
    
    for step in range(max_steps):
        step_row = {'Шаг': step + 1}
        
        for strategy_name, strategy_results in results.items():
            if 'step_metrics' in strategy_results and step < len(strategy_results['step_metrics']):
                step_metrics = strategy_results['step_metrics'][step]
                step_row[f'{strategy_name.capitalize()}_MAE'] = step_metrics['MAE']
                step_row[f'{strategy_name.capitalize()}_RMSE'] = step_metrics['RMSE']
            else:
                step_row[f'{strategy_name.capitalize()}_MAE'] = np.nan
                step_row[f'{strategy_name.capitalize()}_RMSE'] = np.nan
        
        step_data.append(step_row)
    
    return pd.DataFrame(step_data)


def visualize_comparison(results: Dict, y_test: np.ndarray, y_train: Optional[np.ndarray] = None):
    """
    Визуализация результатов сравнения стратегий
    
    Параметры:
    ----------
    results : dict
        Результаты сравнения стратегий
    y_test : np.ndarray
        Истинные значения тестовой выборки
    y_train : np.ndarray, optional
        Обучающий ряд для отображения полной картины
    
    Возвращает:
    ----------
    dict : словарь с графиками Plotly
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    
    figures = {}
    
    # 1. График прогнозов
    fig_forecasts = go.Figure()
    
    # Добавляем обучающие данные если есть
    if y_train is not None:
        train_indices = np.arange(len(y_train))
        fig_forecasts.add_trace(go.Scatter(
            x=train_indices,
            y=y_train,
            mode='lines',
            name='Обучающие данные',
            line=dict(color='gray', dash='dot')
        ))
    
    # Истинные значения теста
    test_start = len(y_train) if y_train is not None else 0
    test_indices = np.arange(test_start, test_start + len(y_test))
    fig_forecasts.add_trace(go.Scatter(
        x=test_indices,
        y=y_test,
        mode='lines+markers',
        name='Истинные значения',
        line=dict(color='black', width=2),
        marker=dict(size=6)
    ))
    
    # Прогнозы каждой стратегии
    colors = {'recursive': 'blue', 'direct': 'red', 'hybrid': 'green'}
    for strategy_name, strategy_results in results.items():
        if 'error' in strategy_results or strategy_results['predictions'] is None:
            continue
        
        predictions = strategy_results['predictions']
        if len(predictions) > 0:
            pred_indices = np.arange(test_start, test_start + len(predictions))
            fig_forecasts.add_trace(go.Scatter(
                x=pred_indices,
                y=predictions,
                mode='lines+markers',
                name=f'Прогноз ({strategy_name.capitalize()})',
                line=dict(color=colors.get(strategy_name, 'purple'), width=2),
                marker=dict(size=5)
            ))
    
    fig_forecasts.update_layout(
        title='Сравнение прогнозов различных стратегий',
        xaxis_title='Время',
        yaxis_title='Значение',
        hovermode='x unified',
        height=500
    )
    figures['forecasts'] = fig_forecasts
    
    # 2. График метрик по шагам
    fig_metrics = make_subplots(
        rows=2, cols=1,
        subplot_titles=('MAE по шагам', 'RMSE по шагам'),
        vertical_spacing=0.1
    )
    
    for strategy_name, strategy_results in results.items():
        if 'error' in strategy_results or 'step_metrics' not in strategy_results:
            continue
        
        step_metrics = strategy_results['step_metrics']
        if len(step_metrics) == 0:
            continue
        
        steps = [m['step'] for m in step_metrics]
        mae_values = [m['MAE'] for m in step_metrics]
        rmse_values = [m['RMSE'] for m in step_metrics]
        
        fig_metrics.add_trace(
            go.Scatter(
                x=steps,
                y=mae_values,
                mode='lines+markers',
                name=f'{strategy_name.capitalize()}',
                line=dict(color=colors.get(strategy_name, 'purple'))
            ),
            row=1, col=1
        )
        
        fig_metrics.add_trace(
            go.Scatter(
                x=steps,
                y=rmse_values,
                mode='lines+markers',
                name=f'{strategy_name.capitalize()}',
                line=dict(color=colors.get(strategy_name, 'purple')),
                showlegend=False
            ),
            row=2, col=1
        )
    
    fig_metrics.update_xaxes(title_text='Шаг прогнозирования', row=2, col=1)
    fig_metrics.update_yaxes(title_text='MAE', row=1, col=1)
    fig_metrics.update_yaxes(title_text='RMSE', row=2, col=1)
    fig_metrics.update_layout(
        title='Метрики качества по шагам прогнозирования',
        height=600,
        hovermode='x unified'
    )
    figures['metrics'] = fig_metrics
    
    # 3. График накопления ошибки
    fig_accumulation = go.Figure()
    
    for strategy_name, strategy_results in results.items():
        if 'error' in strategy_results or strategy_results['error_accumulation'] is None:
            continue
        
        error_accumulation = strategy_results['error_accumulation']
        steps = np.arange(1, len(error_accumulation) + 1)
        
        fig_accumulation.add_trace(go.Scatter(
            x=steps,
            y=error_accumulation,
            mode='lines+markers',
            name=f'{strategy_name.capitalize()}',
            line=dict(color=colors.get(strategy_name, 'purple'), width=2),
            marker=dict(size=5)
        ))
    
    fig_accumulation.update_layout(
        title='Накопление ошибки по шагам',
        xaxis_title='Шаг прогнозирования',
        yaxis_title='Накопленная ошибка',
        hovermode='x unified',
        height=400
    )
    figures['accumulation'] = fig_accumulation
    
    # 4. График времени вычислений
    fig_time = go.Figure()
    
    strategies = []
    train_times = []
    forecast_times = []
    total_times = []
    
    for strategy_name, strategy_results in results.items():
        if 'error' in strategy_results:
            continue
        
        strategies.append(strategy_name.capitalize())
        train_times.append(strategy_results['training_time'])
        forecast_times.append(strategy_results['forecasting_time'])
        total_times.append(strategy_results['total_time'])
    
    if strategies:
        fig_time.add_trace(go.Bar(
            name='Время обучения',
            x=strategies,
            y=train_times,
            marker_color='lightblue'
        ))
        fig_time.add_trace(go.Bar(
            name='Время прогнозирования',
            x=strategies,
            y=forecast_times,
            marker_color='lightcoral'
        ))
        fig_time.add_trace(go.Bar(
            name='Общее время',
            x=strategies,
            y=total_times,
            marker_color='lightgreen'
        ))
        
        fig_time.update_layout(
            title='Время вычислений для различных стратегий',
            xaxis_title='Стратегия',
            yaxis_title='Время (секунды)',
            barmode='group',
            height=400
        )
        figures['time'] = fig_time
    
    return figures

