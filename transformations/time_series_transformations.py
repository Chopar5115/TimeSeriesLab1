"""
Модуль для трансформации временных рядов
Включает лог-трансформацию, Бокса-Кокса, дифференцирование и выбор оптимальной цепочки преобразований
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import boxcox, boxcox_normmax
from statsmodels.tsa.stattools import adfuller, kpss
import warnings
warnings.filterwarnings('ignore')


def apply_log_transform(series):
    """
    Применение лог-трансформации к временному ряду
    
    Параметры:
    ----------
    series : pd.Series
        Временной ряд (должен быть > 0)
    
    Возвращает:
    ----------
    pd.Series : лог-трансформированный ряд
    dict : информация о преобразовании
    """
    series_clean = series.dropna()
    
    # Проверка на положительные значения
    if (series_clean <= 0).any():
        raise ValueError("Лог-трансформация требует положительных значений. "
                        f"Найдено {(series_clean <= 0).sum()} неположительных значений.")
    
    # Применяем лог-трансформацию
    transformed = np.log(series_clean)
    
    info = {
        'transformation': 'log',
        'original_min': series_clean.min(),
        'original_max': series_clean.max(),
        'transformed_min': transformed.min(),
        'transformed_max': transformed.max(),
        'original_mean': series_clean.mean(),
        'transformed_mean': transformed.mean(),
        'original_std': series_clean.std(),
        'transformed_std': transformed.std()
    }
    
    return transformed, info


def inverse_log_transform(transformed_series):
    """
    Обратное лог-трансформация
    
    Параметры:
    ----------
    transformed_series : pd.Series
        Лог-трансформированный ряд
    
    Возвращает:
    ----------
    pd.Series : исходный ряд
    """
    return np.exp(transformed_series)


def apply_boxcox_transform(series, lmbda=None):
    """
    Применение преобразования Бокса-Кокса к временному ряду
    
    Параметры:
    ----------
    series : pd.Series
        Временной ряд (должен быть > 0)
    lmbda : float, optional
        Параметр λ. Если None, подбирается оптимальный
    
    Возвращает:
    ----------
    pd.Series : трансформированный ряд
    float : использованный параметр λ
    dict : информация о преобразовании
    """
    series_clean = series.dropna()
    
    # Проверка на положительные значения
    if (series_clean <= 0).any():
        raise ValueError("Преобразование Бокса-Кокса требует положительных значений. "
                        f"Найдено {(series_clean <= 0).sum()} неположительных значений.")
    
    # Подбор оптимального λ если не указан
    if lmbda is None:
        try:
            lmbda = boxcox_normmax(series_clean, method='mle')
        except:
            # Если не удалось подобрать, используем стандартное значение
            lmbda = 0.5
    
    # Применяем преобразование Бокса-Кокса
    transformed, fitted_lmbda = boxcox(series_clean, lmbda=lmbda)
    transformed = pd.Series(transformed, index=series_clean.index)
    
    info = {
        'transformation': 'boxcox',
        'lambda': fitted_lmbda,
        'original_min': series_clean.min(),
        'original_max': series_clean.max(),
        'transformed_min': transformed.min(),
        'transformed_max': transformed.max(),
        'original_mean': series_clean.mean(),
        'transformed_mean': transformed.mean(),
        'original_std': series_clean.std(),
        'transformed_std': transformed.std()
    }
    
    return transformed, fitted_lmbda, info


def inverse_boxcox_transform(transformed_series, lmbda):
    """
    Обратное преобразование Бокса-Кокса
    
    Параметры:
    ----------
    transformed_series : pd.Series
        Трансформированный ряд
    lmbda : float
        Параметр λ, использованный при преобразовании
    
    Возвращает:
    ----------
    pd.Series : исходный ряд
    """
    if abs(lmbda) < 1e-10:  # λ ≈ 0, это лог-трансформация
        return np.exp(transformed_series)
    else:
        return np.power(transformed_series * lmbda + 1, 1 / lmbda)


def apply_differencing(series, order=1, seasonal_period=None):
    """
    Применение дифференцирования к временному ряду
    
    Параметры:
    ----------
    series : pd.Series
        Временной ряд
    order : int
        Порядок дифференцирования (1, 2, ...)
    seasonal_period : int, optional
        Период для сезонного дифференцирования (например, 7 для недельной сезонности)
    
    Возвращает:
    ----------
    pd.Series : дифференцированный ряд
    dict : информация о преобразовании
    """
    series_clean = series.dropna()
    
    if seasonal_period is not None:
        # Сезонное дифференцирование
        if order > 0:
            # Комбинированное: сначала сезонное, потом обычное
            diff_series = series_clean.diff(seasonal_period)
            for i in range(order - 1):
                diff_series = diff_series.diff(1)
        else:
            diff_series = series_clean.diff(seasonal_period)
        
        diff_type = f'seasonal_diff({seasonal_period})'
        if order > 0:
            diff_type += f' + diff({order})'
    else:
        # Обычное дифференцирование
        diff_series = series_clean.copy()
        for i in range(order):
            diff_series = diff_series.diff(1)
        diff_type = f'diff({order})'
    
    diff_series = diff_series.dropna()
    
    info = {
        'transformation': 'differencing',
        'type': diff_type,
        'order': order,
        'seasonal_period': seasonal_period,
        'original_length': len(series_clean),
        'transformed_length': len(diff_series),
        'lost_points': len(series_clean) - len(diff_series)
    }
    
    return diff_series, info


def inverse_differencing(diff_series, original_first_values, order=1, seasonal_period=None):
    """
    Обратное дифференцирование
    
    Параметры:
    ----------
    diff_series : pd.Series
        Дифференцированный ряд
    original_first_values : list
        Первые значения исходного ряда (нужны для восстановления)
        Для diff(1) нужен 1 элемент, для diff(2) - 2, для seasonal_diff(7) - 7 и т.д.
    order : int
        Порядок дифференцирования
    seasonal_period : int, optional
        Период сезонного дифференцирования
    
    Возвращает:
    ----------
    pd.Series : восстановленный ряд
    """
    restored = diff_series.copy().reset_index(drop=True)
    
    if seasonal_period is not None and order > 0:
        # Комбинированное: порядок применения - сначала сезонное, потом обычное
        # Поэтому восстанавливаем в обратном порядке: сначала обычное, потом сезонное
        
        # Сначала восстанавливаем обычное дифференцирование
        # Нужны первые order значений после сезонного дифференцирования
        if len(original_first_values) < seasonal_period + order:
            raise ValueError(f"Для комбинированного дифференцирования нужно минимум "
                           f"{seasonal_period + order} начальных значений, получено {len(original_first_values)}")
        
        # Берем значения для обычного дифференцирования (после сезонного)
        diff_first_vals = original_first_values[seasonal_period:seasonal_period + order]
        
        # Восстанавливаем обычное дифференцирование
        for ord in range(order):
            if ord < len(diff_first_vals):
                first_val = diff_first_vals[ord]
                restored = pd.concat([pd.Series([first_val]), restored]).reset_index(drop=True)
                restored = restored.cumsum()
            else:
                restored = restored.cumsum()
        
        # Теперь восстанавливаем сезонное дифференцирование
        seasonal_first_vals = original_first_values[:seasonal_period]
        
        # Восстанавливаем сезонное дифференцирование
        result = restored.copy()
        for i in range(len(result)):
            if i < seasonal_period:
                result.iloc[i] = seasonal_first_vals[i]
            else:
                result.iloc[i] = result.iloc[i - seasonal_period] + restored.iloc[i]
        
        return result
    
    elif seasonal_period is not None:
        # Только сезонное дифференцирование
        if len(original_first_values) < seasonal_period:
            raise ValueError(f"Для сезонного дифференцирования с периодом {seasonal_period} "
                           f"нужно минимум {seasonal_period} начальных значений")
        
        # Восстанавливаем сезонное дифференцирование
        result = restored.copy()
        for i in range(len(result)):
            if i < seasonal_period:
                result.iloc[i] = original_first_values[i]
            else:
                result.iloc[i] = result.iloc[i - seasonal_period] + restored.iloc[i]
        
        return result
    
    else:
        # Только обычное дифференцирование
        for ord in range(order):
            if ord < len(original_first_values):
                # Добавляем первое значение перед cumsum
                first_val = original_first_values[ord]
                restored = pd.concat([pd.Series([first_val]), restored]).reset_index(drop=True)
                restored = restored.cumsum()
            else:
                restored = restored.cumsum()
        
        return restored


def check_stationarity(series, alpha=0.05):
    """
    Проверка стационарности временного ряда с помощью ADF и KPSS тестов
    
    Параметры:
    ----------
    series : pd.Series
        Временной ряд
    alpha : float
        Уровень значимости (по умолчанию 0.05)
    
    Возвращает:
    ----------
    dict : результаты тестов и общий вывод
    """
    series_clean = series.dropna()
    
    if len(series_clean) < 3:
        return {
            'adf': {'p_value': np.nan, 'is_stationary': None},
            'kpss': {'p_value': np.nan, 'is_stationary': None},
            'is_stationary': None,
            'conclusion': 'Недостаточно данных для теста'
        }
    
    # ADF тест
    try:
        adf_result = adfuller(series_clean, autolag='AIC')
        adf_pvalue = adf_result[1]
        adf_stationary = adf_pvalue < alpha
    except:
        adf_pvalue = np.nan
        adf_stationary = None
    
    # KPSS тест
    try:
        kpss_result = kpss(series_clean, regression='c', nlags='auto')
        kpss_pvalue = kpss_result[1]
        # Для KPSS: большая p-value = стационарность
        kpss_stationary = kpss_pvalue > alpha
    except:
        kpss_pvalue = np.nan
        kpss_stationary = None
    
    # Общий вывод
    if adf_stationary is not None and kpss_stationary is not None:
        if adf_stationary and kpss_stationary:
            is_stationary = True
            conclusion = "✅ Оба теста подтверждают стационарность"
        elif not adf_stationary and not kpss_stationary:
            is_stationary = False
            conclusion = "❌ Оба теста указывают на нестационарность"
        elif adf_stationary:
            is_stationary = True
            conclusion = "⚠️ ADF подтверждает стационарность, KPSS - нет"
        else:
            is_stationary = False
            conclusion = "⚠️ KPSS подтверждает стационарность, ADF - нет"
    elif adf_stationary is not None:
        is_stationary = adf_stationary
        conclusion = f"{'✅' if adf_stationary else '❌'} Только ADF тест: {'стационарен' if adf_stationary else 'нестационарен'}"
    elif kpss_stationary is not None:
        is_stationary = kpss_stationary
        conclusion = f"{'✅' if kpss_stationary else '❌'} Только KPSS тест: {'стационарен' if kpss_stationary else 'нестационарен'}"
    else:
        is_stationary = None
        conclusion = "Не удалось выполнить тесты"
    
    return {
        'adf': {
            'p_value': adf_pvalue,
            'is_stationary': adf_stationary,
            'test_statistic': adf_result[0] if 'adf_result' in locals() else np.nan
        },
        'kpss': {
            'p_value': kpss_pvalue,
            'is_stationary': kpss_stationary,
            'test_statistic': kpss_result[0] if 'kpss_result' in locals() else np.nan
        },
        'is_stationary': is_stationary,
        'conclusion': conclusion
    }


def find_optimal_transformation_chain(series, seasonal_period=None, max_diff_order=2):
    """
    Поиск оптимальной цепочки преобразований для достижения стационарности
    
    Параметры:
    ----------
    series : pd.Series
        Исходный временной ряд
    seasonal_period : int, optional
        Период сезонности (например, 7 для недельной, 12 для месячной)
    max_diff_order : int
        Максимальный порядок дифференцирования для перебора
    
    Возвращает:
    ----------
    dict : оптимальная цепочка преобразований с результатами
    """
    series_clean = series.dropna()
    results = []
    
    # Проверяем исходный ряд
    original_stationarity = check_stationarity(series_clean)
    results.append({
        'chain': ['original'],
        'series': series_clean,
        'stationarity': original_stationarity,
        'transformations': [],
        'lambda': None,
        'first_values': None
    })
    
    # 1. Лог-трансформация (если данные > 0)
    if (series_clean > 0).all():
        try:
            log_series, log_info = apply_log_transform(series_clean)
            log_stationarity = check_stationarity(log_series)
            results.append({
                'chain': ['log'],
                'series': log_series,
                'stationarity': log_stationarity,
                'transformations': [('log', None)],
                'lambda': None,
                'first_values': None,
                'log_info': log_info
            })
            
            # Лог + дифференцирование
            for diff_order in range(1, max_diff_order + 1):
                diff_series, diff_info = apply_differencing(log_series, order=diff_order)
                diff_stationarity = check_stationarity(diff_series)
                first_vals = [log_series.iloc[i] for i in range(diff_order)]
                results.append({
                    'chain': ['log', f'diff({diff_order})'],
                    'series': diff_series,
                    'stationarity': diff_stationarity,
                    'transformations': [('log', None), ('diff', diff_order)],
                    'lambda': None,
                    'first_values': first_vals,
                    'log_info': log_info,
                    'diff_info': diff_info
                })
            
            # Лог + сезонное дифференцирование
            if seasonal_period is not None:
                seasonal_diff_series, seasonal_diff_info = apply_differencing(
                    log_series, order=0, seasonal_period=seasonal_period
                )
                seasonal_stationarity = check_stationarity(seasonal_diff_series)
                first_vals = [log_series.iloc[i] for i in range(seasonal_period)]
                results.append({
                    'chain': ['log', f'seasonal_diff({seasonal_period})'],
                    'series': seasonal_diff_series,
                    'stationarity': seasonal_stationarity,
                    'transformations': [('log', None), ('seasonal_diff', seasonal_period)],
                    'lambda': None,
                    'first_values': first_vals,
                    'log_info': log_info,
                    'diff_info': seasonal_diff_info
                })
                
                # Лог + сезонное + обычное дифференцирование
                for diff_order in range(1, max_diff_order + 1):
                    # Сначала сезонное дифференцирование
                    seasonal_intermediate, _ = apply_differencing(
                        log_series, order=0, seasonal_period=seasonal_period
                    )
                    # Потом обычное дифференцирование
                    comb_diff_series, comb_diff_info = apply_differencing(
                        seasonal_intermediate, order=diff_order
                    )
                    comb_stationarity = check_stationarity(comb_diff_series)
                    # Сохраняем значения: сначала для сезонного (seasonal_period), потом для обычного (diff_order)
                    first_vals = [log_series.iloc[i] for i in range(seasonal_period + diff_order)]
                    results.append({
                        'chain': ['log', f'seasonal_diff({seasonal_period})', f'diff({diff_order})'],
                        'series': comb_diff_series,
                        'stationarity': comb_stationarity,
                        'transformations': [
                            ('log', None),
                            ('seasonal_diff', seasonal_period),
                            ('diff', diff_order)
                        ],
                        'lambda': None,
                        'first_values': first_vals,
                        'log_info': log_info,
                        'diff_info': comb_diff_info
                    })
        except Exception as e:
            pass  # Пропускаем лог-трансформацию если не применима
    
    # 2. Преобразование Бокса-Кокса (если данные > 0)
    if (series_clean > 0).all():
        try:
            boxcox_series, boxcox_lambda, boxcox_info = apply_boxcox_transform(series_clean)
            boxcox_stationarity = check_stationarity(boxcox_series)
            results.append({
                'chain': ['boxcox'],
                'series': boxcox_series,
                'stationarity': boxcox_stationarity,
                'transformations': [('boxcox', None)],
                'lambda': boxcox_lambda,
                'first_values': None,
                'boxcox_info': boxcox_info
            })
            
            # Бокса-Кокса + дифференцирование
            for diff_order in range(1, max_diff_order + 1):
                diff_series, diff_info = apply_differencing(boxcox_series, order=diff_order)
                diff_stationarity = check_stationarity(diff_series)
                first_vals = [boxcox_series.iloc[i] for i in range(diff_order)]
                results.append({
                    'chain': ['boxcox', f'diff({diff_order})'],
                    'series': diff_series,
                    'stationarity': diff_stationarity,
                    'transformations': [('boxcox', None), ('diff', diff_order)],
                    'lambda': boxcox_lambda,
                    'first_values': first_vals,
                    'boxcox_info': boxcox_info,
                    'diff_info': diff_info
                })
            
            # Бокса-Кокса + сезонное дифференцирование
            if seasonal_period is not None:
                seasonal_diff_series, seasonal_diff_info = apply_differencing(
                    boxcox_series, order=0, seasonal_period=seasonal_period
                )
                seasonal_stationarity = check_stationarity(seasonal_diff_series)
                first_vals = [boxcox_series.iloc[i] for i in range(seasonal_period)]
                results.append({
                    'chain': ['boxcox', f'seasonal_diff({seasonal_period})'],
                    'series': seasonal_diff_series,
                    'stationarity': seasonal_stationarity,
                    'transformations': [('boxcox', None), ('seasonal_diff', seasonal_period)],
                    'lambda': boxcox_lambda,
                    'first_values': first_vals,
                    'boxcox_info': boxcox_info,
                    'diff_info': seasonal_diff_info
                })
                
                # Бокса-Кокса + сезонное + обычное дифференцирование
                for diff_order in range(1, max_diff_order + 1):
                    # Сначала сезонное дифференцирование
                    seasonal_intermediate, _ = apply_differencing(
                        boxcox_series, order=0, seasonal_period=seasonal_period
                    )
                    # Потом обычное дифференцирование
                    comb_diff_series, comb_diff_info = apply_differencing(
                        seasonal_intermediate, order=diff_order
                    )
                    comb_stationarity = check_stationarity(comb_diff_series)
                    # Сохраняем значения: сначала для сезонного (seasonal_period), потом для обычного (diff_order)
                    first_vals = [boxcox_series.iloc[i] for i in range(seasonal_period + diff_order)]
                    results.append({
                        'chain': ['boxcox', f'seasonal_diff({seasonal_period})', f'diff({diff_order})'],
                        'series': comb_diff_series,
                        'stationarity': comb_stationarity,
                        'transformations': [
                            ('boxcox', None),
                            ('seasonal_diff', seasonal_period),
                            ('diff', diff_order)
                        ],
                        'lambda': boxcox_lambda,
                        'first_values': first_vals,
                        'boxcox_info': boxcox_info,
                        'diff_info': comb_diff_info
                    })
        except Exception as e:
            pass  # Пропускаем Бокса-Кокса если не применимо
    
    # 3. Только дифференцирование
    for diff_order in range(1, max_diff_order + 1):
        diff_series, diff_info = apply_differencing(series_clean, order=diff_order)
        diff_stationarity = check_stationarity(diff_series)
        first_vals = [series_clean.iloc[i] for i in range(diff_order)]
        results.append({
            'chain': [f'diff({diff_order})'],
            'series': diff_series,
            'stationarity': diff_stationarity,
            'transformations': [('diff', diff_order)],
            'lambda': None,
            'first_values': first_vals,
            'diff_info': diff_info
        })
    
    # 4. Сезонное дифференцирование
    if seasonal_period is not None:
        seasonal_diff_series, seasonal_diff_info = apply_differencing(
            series_clean, order=0, seasonal_period=seasonal_period
        )
        seasonal_stationarity = check_stationarity(seasonal_diff_series)
        first_vals = [series_clean.iloc[i] for i in range(seasonal_period)]
        results.append({
            'chain': [f'seasonal_diff({seasonal_period})'],
            'series': seasonal_diff_series,
            'stationarity': seasonal_stationarity,
            'transformations': [('seasonal_diff', seasonal_period)],
            'lambda': None,
            'first_values': first_vals,
            'diff_info': seasonal_diff_info
        })
        
        # Сезонное + обычное дифференцирование
        for diff_order in range(1, max_diff_order + 1):
            # Сначала сезонное дифференцирование
            seasonal_intermediate, _ = apply_differencing(
                series_clean, order=0, seasonal_period=seasonal_period
            )
            # Потом обычное дифференцирование
            comb_diff_series, comb_diff_info = apply_differencing(
                seasonal_intermediate, order=diff_order
            )
            comb_stationarity = check_stationarity(comb_diff_series)
            # Сохраняем значения: сначала для сезонного (seasonal_period), потом для обычного (diff_order)
            first_vals = [series_clean.iloc[i] for i in range(seasonal_period + diff_order)]
            results.append({
                'chain': [f'seasonal_diff({seasonal_period})', f'diff({diff_order})'],
                'series': comb_diff_series,
                'stationarity': comb_stationarity,
                'transformations': [
                    ('seasonal_diff', seasonal_period),
                    ('diff', diff_order)
                ],
                'lambda': None,
                'first_values': first_vals,
                'diff_info': comb_diff_info
            })
    
    # Выбираем оптимальную цепочку
    # Приоритет: стационарность > простота цепочки > качество тестов
    optimal = None
    best_score = -np.inf
    
    for result in results:
        stat = result['stationarity']
        if stat['is_stationary'] is True:
            # Оценка: стационарность + качество p-values
            score = 1000  # Базовый балл за стационарность
            
            # Бонус за хорошие p-values
            if not np.isnan(stat['adf']['p_value']):
                score += (1 - stat['adf']['p_value']) * 100
            if not np.isnan(stat['kpss']['p_value']):
                score += stat['kpss']['p_value'] * 100
            
            # Штраф за сложность цепочки
            score -= len(result['chain']) * 10
            
            if score > best_score:
                best_score = score
                optimal = result
        elif optimal is None and stat['is_stationary'] is None:
            # Если еще нет оптимального и этот результат неопределенный
            optimal = result
    
    # Если не нашли стационарный, берем лучший по p-values
    if optimal is None or optimal['stationarity']['is_stationary'] is not True:
        for result in results:
            stat = result['stationarity']
            score = 0
            
            if not np.isnan(stat['adf']['p_value']):
                score += stat['adf']['p_value'] * 50
            if not np.isnan(stat['kpss']['p_value']):
                score += (1 - stat['kpss']['p_value']) * 50
            
            if score > best_score:
                best_score = score
                optimal = result
    
    return {
        'optimal': optimal,
        'all_results': results,
        'summary': {
            'total_combinations': len(results),
            'stationary_combinations': sum(1 for r in results if r['stationarity']['is_stationary'] is True),
            'optimal_chain': optimal['chain'] if optimal else None,
            'optimal_stationary': optimal['stationarity']['is_stationary'] if optimal else None
        }
    }


def inverse_transform_chain(transformed_series, transformation_chain_result):
    """
    Обратное преобразование цепочки трансформаций
    
    Параметры:
    ----------
    transformed_series : pd.Series
        Трансформированный ряд
    transformation_chain_result : dict
        Результат из find_optimal_transformation_chain для оптимальной цепочки
    
    Возвращает:
    ----------
    pd.Series : восстановленный ряд в исходных единицах
    """
    current_series = transformed_series.copy().reset_index(drop=True)
    transformations = transformation_chain_result['transformations']
    first_values = transformation_chain_result.get('first_values', [])
    lmbda = transformation_chain_result.get('lambda')
    
    # Проверяем, есть ли комбинированное дифференцирование
    has_seasonal = any(t[0] == 'seasonal_diff' for t in transformations)
    has_diff = any(t[0] == 'diff' for t in transformations)
    is_combined = has_seasonal and has_diff
    
    if is_combined:
        # Для комбинированного дифференцирования нужно обрабатывать вместе
        # Находим параметры
        seasonal_param = next((t[1] for t in transformations if t[0] == 'seasonal_diff'), None)
        diff_param = next((t[1] for t in transformations if t[0] == 'diff'), None)
        
        if seasonal_param is not None and diff_param is not None:
            # Восстанавливаем комбинированное дифференцирование
            current_series = inverse_differencing(
                current_series,
                first_values,
                order=diff_param,
                seasonal_period=seasonal_param
            )
        elif seasonal_param is not None:
            current_series = inverse_differencing(
                current_series,
                first_values,
                order=0,
                seasonal_period=seasonal_param
            )
        elif diff_param is not None:
            current_series = inverse_differencing(
                current_series,
                first_values,
                order=diff_param
            )
    else:
        # Применяем обратные преобразования в обратном порядке
        for i in range(len(transformations) - 1, -1, -1):
            trans_type, param = transformations[i]
            
            if trans_type == 'diff':
                # Обратное дифференцирование
                if first_values and len(first_values) >= param:
                    current_series = inverse_differencing(
                        current_series,
                        first_values[:param],
                        order=param
                    )
                    first_values = first_values[param:] if len(first_values) > param else []
            
            elif trans_type == 'seasonal_diff':
                # Обратное сезонное дифференцирование
                if first_values and len(first_values) >= param:
                    current_series = inverse_differencing(
                        current_series,
                        first_values[:param],
                        order=0,
                        seasonal_period=param
                    )
                    first_values = first_values[param:] if len(first_values) > param else []
    
    # Применяем обратные трансформации (лог/бокс-кокс) в обратном порядке
    for i in range(len(transformations) - 1, -1, -1):
        trans_type, param = transformations[i]
        
        if trans_type == 'log':
            # Обратная лог-трансформация
            current_series = inverse_log_transform(current_series)
        
        elif trans_type == 'boxcox':
            # Обратное преобразование Бокса-Кокса
            if lmbda is not None:
                current_series = inverse_boxcox_transform(current_series, lmbda)
    
    return current_series

