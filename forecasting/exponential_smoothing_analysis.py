"""
Модуль для анализа экспоненциального сглаживания временных рядов

Реализует:
1. SES (Simple Exponential Smoothing) - trend=None, seasonal=None
2. Хольт (аддитивный) - trend='add'
3. Хольт (мультипликативный) - trend='mul' (только если данные > 0)

Для каждой модели:
- optimized=True
- Прогноз на h шагов
- Доверительные интервалы
- Оценка качества на тестовой выборке
- Сравнение с наивным прогнозом
- Диагностика адекватности (тест Льюнга-Бокса, график остатков, Q-Q plot, Shapiro-Wilk тест)

Пример использования:
-------------------
import numpy as np
import pandas as pd
from forecasting.exponential_smoothing_analysis import analyze_exponential_smoothing

# Подготовка данных
y_train = pd.Series([...])  # Обучающий ряд
y_test = pd.Series([...])   # Тестовый ряд
h = 10  # Горизонт прогнозирования

# Анализ
results = analyze_exponential_smoothing(y_train, y_test, h=h)

# Визуализация
figures = visualize_exponential_smoothing(results, y_train, y_test)
"""

import pandas as pd
import numpy as np
import warnings
from typing import Dict, Tuple, Optional, List
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats
from scipy.stats import shapiro, probplot
from sklearn.metrics import mean_absolute_error, mean_squared_error
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')


def naive_forecast(y: pd.Series, h: int) -> np.ndarray:
    """
    Наивный прогноз: y[t+h] = y[t]
    
    Параметры:
    ----------
    y : pd.Series
        Временной ряд
    h : int
        Горизонт прогнозирования
    
    Возвращает:
    ----------
    np.ndarray : прогноз на h шагов
    """
    last_value = y.iloc[-1]
    return np.full(h, last_value)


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
    dict : словарь с метриками
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAPE (Mean Absolute Percentage Error)
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape
    }


def fit_exponential_smoothing_model(
    y: pd.Series,
    trend: Optional[str] = None,
    seasonal: Optional[str] = None,
    seasonal_periods: Optional[int] = None
) -> Tuple[ExponentialSmoothing, Dict]:
    """
    Обучение модели экспоненциального сглаживания
    
    Параметры:
    ----------
    y : pd.Series
        Временной ряд
    trend : str, optional
        Тип тренда ('add', 'mul', None)
    seasonal : str, optional
        Тип сезонности ('add', 'mul', None)
    seasonal_periods : int, optional
        Период сезонности
    
    Возвращает:
    ----------
    tuple : (обученная модель, параметры модели)
    """
    try:
        model = ExponentialSmoothing(
            y,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods
        )
        fitted_model = model.fit(optimized=True)
        
        # Получаем параметры модели
        params = {
            'smoothing_level': fitted_model.params.get('smoothing_level', np.nan),
            'smoothing_trend': fitted_model.params.get('smoothing_trend', np.nan),
            'smoothing_seasonal': fitted_model.params.get('smoothing_seasonal', np.nan),
            'initial_level': fitted_model.params.get('initial_level', np.nan),
            'initial_trend': fitted_model.params.get('initial_trend', np.nan),
            'initial_seasons': fitted_model.params.get('initial_seasons', np.nan),
            'AIC': fitted_model.aic,
            'BIC': fitted_model.bic,
            'SSE': fitted_model.sse
        }
        
        return fitted_model, params
    except Exception as e:
        raise ValueError(f"Ошибка при обучении модели: {str(e)}")


def forecast_with_intervals(
    model: ExponentialSmoothing,
    h: int,
    alpha: float = 0.05
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Построение прогноза с доверительными интервалами
    
    Параметры:
    ----------
    model : ExponentialSmoothing
        Обученная модель
    h : int
        Горизонт прогнозирования
    alpha : float
        Уровень значимости для доверительных интервалов
    
    Возвращает:
    ----------
    tuple : (прогноз, нижняя граница, верхняя граница)
    """
    forecast_result = model.forecast(steps=h)
    forecast = forecast_result.values if hasattr(forecast_result, 'values') else forecast_result
    
    # Получаем доверительные интервалы
    # Для ExponentialSmoothing используем приближение на основе стандартной ошибки остатков
    residuals = model.resid
    residuals_clean = residuals[~np.isnan(residuals)]
    
    if len(residuals_clean) > 0:
        # Стандартная ошибка остатков
        std_error = np.std(residuals_clean)
        
        # Для многошагового прогноза ошибка увеличивается
        # Используем простое приближение: ошибка растет пропорционально sqrt(h)
        z_score = stats.norm.ppf(1 - alpha / 2)
        
        # Базовый интервал для одного шага
        base_interval = z_score * std_error
        
        # Для каждого шага прогноза увеличиваем интервал
        # (упрощенное приближение, в реальности интервалы могут расширяться нелинейно)
        step_intervals = base_interval * np.sqrt(np.arange(1, h + 1))
        
        lower = forecast - step_intervals
        upper = forecast + step_intervals
    else:
        # Если остатков нет, используем фиксированный интервал
        lower = forecast.copy()
        upper = forecast.copy()
    
    return forecast, lower, upper


def ljung_box_test(residuals: np.ndarray, lags: int = 10) -> Dict:
    """
    Тест Льюнга-Бокса на автокорреляцию остатков
    
    Параметры:
    ----------
    residuals : np.ndarray
        Остатки модели
    lags : int
        Количество лагов для теста
    
    Возвращает:
    ----------
    dict : результаты теста
    """
    # Удаляем NaN значения
    residuals_clean = residuals[~np.isnan(residuals)]
    
    if len(residuals_clean) < lags + 1:
        lags = max(1, len(residuals_clean) - 1)
    
    try:
        lb_result = acorr_ljungbox(residuals_clean, lags=lags, return_df=True)
        
        return {
            'statistic': lb_result['lb_stat'].iloc[-1],
            'p_value': lb_result['lb_pvalue'].iloc[-1],
            'lags': lags,
            'is_white_noise': lb_result['lb_pvalue'].iloc[-1] > 0.05
        }
    except Exception as e:
        return {
            'statistic': np.nan,
            'p_value': np.nan,
            'lags': lags,
            'is_white_noise': None,
            'error': str(e)
        }


def shapiro_wilk_test(residuals: np.ndarray) -> Dict:
    """
    Тест Шапиро-Уилка на нормальность остатков
    
    Параметры:
    ----------
    residuals : np.ndarray
        Остатки модели
    
    Возвращает:
    ----------
    dict : результаты теста
    """
    residuals_clean = residuals[~np.isnan(residuals)]
    
    # Тест Шапиро-Уилка работает только для выборок размером от 3 до 5000
    if len(residuals_clean) < 3:
        return {
            'statistic': np.nan,
            'p_value': np.nan,
            'is_normal': None,
            'error': 'Недостаточно данных для теста'
        }
    
    if len(residuals_clean) > 5000:
        # Для больших выборок используем случайную подвыборку
        np.random.seed(42)
        residuals_clean = np.random.choice(residuals_clean, size=5000, replace=False)
    
    try:
        statistic, p_value = shapiro(residuals_clean)
        return {
            'statistic': statistic,
            'p_value': p_value,
            'is_normal': p_value > 0.05
        }
    except Exception as e:
        return {
            'statistic': np.nan,
            'p_value': np.nan,
            'is_normal': None,
            'error': str(e)
        }


def analyze_exponential_smoothing(
    y_train: pd.Series,
    y_test: pd.Series,
    h: Optional[int] = None,
    seasonal_periods: Optional[int] = None
) -> Dict:
    """
    Полный анализ экспоненциального сглаживания
    
    Параметры:
    ----------
    y_train : pd.Series
        Обучающий временной ряд
    y_test : pd.Series
        Тестовый временной ряд
    h : int, optional
        Горизонт прогнозирования (если не указан, используется len(y_test))
    seasonal_periods : int, optional
        Период сезонности
    
    Возвращает:
    ----------
    dict : результаты анализа всех моделей
    """
    if h is None:
        h = len(y_test)
    
    results = {}
    
    # 1. SES (Simple Exponential Smoothing)
    print("Обучение SES модели...")
    try:
        ses_model, ses_params = fit_exponential_smoothing_model(
            y_train, trend=None, seasonal=None
        )
        ses_forecast, ses_lower, ses_upper = forecast_with_intervals(ses_model, h)
        ses_residuals = ses_model.resid.values
        
        # Метрики на тестовой выборке
        ses_metrics = calculate_metrics(y_test.values[:h], ses_forecast[:h])
        
        # Диагностика
        ses_lb = ljung_box_test(ses_residuals)
        ses_sw = shapiro_wilk_test(ses_residuals)
        
        results['SES'] = {
            'model': ses_model,
            'params': ses_params,
            'forecast': ses_forecast,
            'lower_ci': ses_lower,
            'upper_ci': ses_upper,
            'residuals': ses_residuals,
            'fitted_values': ses_model.fittedvalues.values,
            'metrics': ses_metrics,
            'ljung_box': ses_lb,
            'shapiro_wilk': ses_sw
        }
        print("✓ SES модель обучена")
    except Exception as e:
        print(f"✗ Ошибка при обучении SES: {str(e)}")
        results['SES'] = {'error': str(e)}
    
    # 2. Хольт (аддитивный)
    print("Обучение модели Хольта (аддитивный тренд)...")
    try:
        holt_add_model, holt_add_params = fit_exponential_smoothing_model(
            y_train, trend='add', seasonal=None
        )
        holt_add_forecast, holt_add_lower, holt_add_upper = forecast_with_intervals(holt_add_model, h)
        holt_add_residuals = holt_add_model.resid.values
        
        # Метрики на тестовой выборке
        holt_add_metrics = calculate_metrics(y_test.values[:h], holt_add_forecast[:h])
        
        # Диагностика
        holt_add_lb = ljung_box_test(holt_add_residuals)
        holt_add_sw = shapiro_wilk_test(holt_add_residuals)
        
        results['Holt_Add'] = {
            'model': holt_add_model,
            'params': holt_add_params,
            'forecast': holt_add_forecast,
            'lower_ci': holt_add_lower,
            'upper_ci': holt_add_upper,
            'residuals': holt_add_residuals,
            'fitted_values': holt_add_model.fittedvalues.values,
            'metrics': holt_add_metrics,
            'ljung_box': holt_add_lb,
            'shapiro_wilk': holt_add_sw
        }
        print("✓ Модель Хольта (аддитивный) обучена")
    except Exception as e:
        print(f"✗ Ошибка при обучении Хольта (аддитивный): {str(e)}")
        results['Holt_Add'] = {'error': str(e)}
    
    # 3. Хольт (мультипликативный) - только если данные > 0
    print("Обучение модели Хольта (мультипликативный тренд)...")
    if (y_train > 0).all():
        try:
            holt_mul_model, holt_mul_params = fit_exponential_smoothing_model(
                y_train, trend='mul', seasonal=None
            )
            holt_mul_forecast, holt_mul_lower, holt_mul_upper = forecast_with_intervals(holt_mul_model, h)
            holt_mul_residuals = holt_mul_model.resid.values
            
            # Метрики на тестовой выборке
            holt_mul_metrics = calculate_metrics(y_test.values[:h], holt_mul_forecast[:h])
            
            # Диагностика
            holt_mul_lb = ljung_box_test(holt_mul_residuals)
            holt_mul_sw = shapiro_wilk_test(holt_mul_residuals)
            
            results['Holt_Mul'] = {
                'model': holt_mul_model,
                'params': holt_mul_params,
                'forecast': holt_mul_forecast,
                'lower_ci': holt_mul_lower,
                'upper_ci': holt_mul_upper,
                'residuals': holt_mul_residuals,
                'fitted_values': holt_mul_model.fittedvalues.values,
                'metrics': holt_mul_metrics,
                'ljung_box': holt_mul_lb,
                'shapiro_wilk': holt_mul_sw
            }
            print("✓ Модель Хольта (мультипликативный) обучена")
        except Exception as e:
            print(f"✗ Ошибка при обучении Хольта (мультипликативный): {str(e)}")
            results['Holt_Mul'] = {'error': str(e)}
    else:
        print("✗ Пропущено: данные содержат неположительные значения")
        results['Holt_Mul'] = {'error': 'Данные содержат неположительные значения'}
    
    # 4. Наивный прогноз
    print("Расчет наивного прогноза...")
    naive_forecast_values = naive_forecast(y_train, h)
    naive_metrics = calculate_metrics(y_test.values[:h], naive_forecast_values[:h])
    
    results['Naive'] = {
        'forecast': naive_forecast_values,
        'metrics': naive_metrics
    }
    print("✓ Наивный прогноз рассчитан")
    
    return results


def visualize_exponential_smoothing(
    results: Dict,
    y_train: pd.Series,
    y_test: pd.Series,
    title_prefix: str = "Анализ экспоненциального сглаживания"
) -> Dict[str, go.Figure]:
    """
    Визуализация результатов анализа экспоненциального сглаживания
    
    Параметры:
    ----------
    results : dict
        Результаты анализа из analyze_exponential_smoothing
    y_train : pd.Series
        Обучающий ряд
    y_test : pd.Series
        Тестовый ряд
    title_prefix : str
        Префикс для заголовков графиков
    
    Возвращает:
    ----------
    dict : словарь с графиками Plotly
    """
    figures = {}
    
    # 1. График прогнозов
    fig_forecasts = go.Figure()
    
    # Обучающие данные
    train_indices = np.arange(len(y_train))
    fig_forecasts.add_trace(go.Scatter(
        x=train_indices,
        y=y_train.values,
        mode='lines',
        name='Обучающие данные',
        line=dict(color='blue', width=2)
    ))
    
    # Тестовые данные
    test_indices = np.arange(len(y_train), len(y_train) + len(y_test))
    fig_forecasts.add_trace(go.Scatter(
        x=test_indices,
        y=y_test.values,
        mode='lines',
        name='Тестовые данные',
        line=dict(color='green', width=2)
    ))
    
    # Прогнозы моделей
    colors = {'SES': 'red', 'Holt_Add': 'orange', 'Holt_Mul': 'purple', 'Naive': 'gray'}
    
    for model_name, color in colors.items():
        if model_name in results and 'error' not in results[model_name]:
            forecast = results[model_name]['forecast']
            forecast_indices = np.arange(len(y_train), len(y_train) + len(forecast))
            
            # Прогноз
            fig_forecasts.add_trace(go.Scatter(
                x=forecast_indices,
                y=forecast,
                mode='lines',
                name=f'Прогноз {model_name}',
                line=dict(color=color, width=2, dash='dash')
            ))
            
            # Доверительные интервалы (если доступны)
            if 'lower_ci' in results[model_name] and 'upper_ci' in results[model_name]:
                lower = results[model_name]['lower_ci']
                upper = results[model_name]['upper_ci']
                
                fig_forecasts.add_trace(go.Scatter(
                    x=forecast_indices,
                    y=upper,
                    mode='lines',
                    name=f'Верхняя граница {model_name}',
                    line=dict(color=color, width=1, dash='dot'),
                    showlegend=False
                ))
                
                fig_forecasts.add_trace(go.Scatter(
                    x=forecast_indices,
                    y=lower,
                    mode='lines',
                    name=f'Нижняя граница {model_name}',
                    line=dict(color=color, width=1, dash='dot'),
                    fill='tonexty',
                    fillcolor='rgba(128, 128, 128, 0.2)',
                    showlegend=False
                ))
    
    fig_forecasts.update_layout(
        title=f'{title_prefix}: Прогнозы',
        xaxis_title='Время',
        yaxis_title='Значение',
        hovermode='x unified',
        height=500
    )
    figures['forecasts'] = fig_forecasts
    
    # 2. График остатков vs прогнозов (гомоскедастичность)
    fig_residuals = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Остатки vs Прогнозы (SES)', 'Остатки vs Прогнозы (Хольт Add)',
                       'Q-Q Plot (SES)', 'Q-Q Plot (Хольт Add)'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    row = 1
    col = 1
    for model_name in ['SES', 'Holt_Add']:
        if model_name in results and 'error' not in results[model_name]:
            residuals = results[model_name]['residuals']
            fitted = results[model_name]['fitted_values']
            
            # Остатки vs прогнозы
            fig_residuals.add_trace(
                go.Scatter(
                    x=fitted,
                    y=residuals,
                    mode='markers',
                    name=f'Остатки {model_name}',
                    marker=dict(size=4, opacity=0.6)
                ),
                row=row, col=col
            )
            
            # Q-Q plot
            residuals_clean = residuals[~np.isnan(residuals)]
            if len(residuals_clean) > 0:
                qq_data = probplot(residuals_clean, dist="norm")
                
                fig_residuals.add_trace(
                    go.Scatter(
                        x=qq_data[0][0],
                        y=qq_data[0][1],
                        mode='markers',
                        name=f'Q-Q {model_name}',
                        marker=dict(size=4, opacity=0.6)
                    ),
                    row=row+1, col=col
                )
                
                # Линия нормального распределения
                fig_residuals.add_trace(
                    go.Scatter(
                        x=qq_data[0][0],
                        y=qq_data[1][1] + qq_data[1][0] * qq_data[0][0],
                        mode='lines',
                        name='Нормальное распределение',
                        line=dict(color='red', dash='dash'),
                        showlegend=(col == 1)
                    ),
                    row=row+1, col=col
                )
            
            col += 1
            if col > 2:
                col = 1
                row += 1
    
    fig_residuals.update_layout(
        title=f'{title_prefix}: Диагностика остатков',
        height=700,
        showlegend=True
    )
    figures['residuals'] = fig_residuals
    
    # 3. Сравнение метрик
    metrics_data = []
    for model_name in ['SES', 'Holt_Add', 'Holt_Mul', 'Naive']:
        if model_name in results and 'error' not in results[model_name]:
            metrics = results[model_name]['metrics']
            metrics_data.append({
                'Модель': model_name,
                'MAE': metrics['MAE'],
                'RMSE': metrics['RMSE'],
                'MAPE': metrics['MAPE']
            })
    
    if metrics_data:
        metrics_df = pd.DataFrame(metrics_data)
        
        fig_metrics = go.Figure()
        
        x_pos = np.arange(len(metrics_df))
        width = 0.25
        
        fig_metrics.add_trace(go.Bar(
            x=metrics_df['Модель'],
            y=metrics_df['MAE'],
            name='MAE',
            offset=-width
        ))
        
        fig_metrics.add_trace(go.Bar(
            x=metrics_df['Модель'],
            y=metrics_df['RMSE'],
            name='RMSE',
            offset=0
        ))
        
        fig_metrics.add_trace(go.Bar(
            x=metrics_df['Модель'],
            y=metrics_df['MAPE'],
            name='MAPE',
            offset=width
        ))
        
        fig_metrics.update_layout(
            title=f'{title_prefix}: Сравнение метрик',
            xaxis_title='Модель',
            yaxis_title='Значение метрики',
            barmode='group',
            height=500
        )
        figures['metrics'] = fig_metrics
    
    # 4. Результаты диагностики
    diagnostic_data = []
    for model_name in ['SES', 'Holt_Add', 'Holt_Mul']:
        if model_name in results and 'error' not in results[model_name]:
            lb = results[model_name]['ljung_box']
            sw = results[model_name]['shapiro_wilk']
            
            diagnostic_data.append({
                'Модель': model_name,
                'Ljung-Box p-value': lb.get('p_value', np.nan),
                'Ljung-Box (белый шум)': 'Да' if lb.get('is_white_noise') else 'Нет',
                'Shapiro-Wilk p-value': sw.get('p_value', np.nan),
                'Shapiro-Wilk (нормальность)': 'Да' if sw.get('is_normal') else 'Нет'
            })
    
    if diagnostic_data:
        diagnostic_df = pd.DataFrame(diagnostic_data)
        figures['diagnostics_table'] = diagnostic_df
    
    return figures


def create_exponential_smoothing_report(results: Dict) -> pd.DataFrame:
    """
    Создание отчета по результатам анализа
    
    Параметры:
    ----------
    results : dict
        Результаты анализа из analyze_exponential_smoothing
    
    Возвращает:
    ----------
    pd.DataFrame : отчет в виде таблицы
    """
    report_data = []
    
    for model_name in ['SES', 'Holt_Add', 'Holt_Mul', 'Naive']:
        if model_name in results and 'error' not in results[model_name]:
            row = {'Модель': model_name}
            
            # Метрики
            if 'metrics' in results[model_name]:
                metrics = results[model_name]['metrics']
                row['MAE'] = metrics['MAE']
                row['RMSE'] = metrics['RMSE']
                row['MAPE'] = metrics['MAPE']
            
            # Параметры модели
            if 'params' in results[model_name]:
                params = results[model_name]['params']
                row['AIC'] = params.get('AIC', np.nan)
                row['BIC'] = params.get('BIC', np.nan)
                row['SSE'] = params.get('SSE', np.nan)
            
            # Диагностика
            if 'ljung_box' in results[model_name]:
                lb = results[model_name]['ljung_box']
                row['Ljung-Box p-value'] = lb.get('p_value', np.nan)
                row['Белый шум'] = 'Да' if lb.get('is_white_noise') else 'Нет'
            
            if 'shapiro_wilk' in results[model_name]:
                sw = results[model_name]['shapiro_wilk']
                row['Shapiro-Wilk p-value'] = sw.get('p_value', np.nan)
                row['Нормальность'] = 'Да' if sw.get('is_normal') else 'Нет'
            
            report_data.append(row)
    
    return pd.DataFrame(report_data)

