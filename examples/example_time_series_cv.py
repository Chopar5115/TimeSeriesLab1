"""
Пример использования модуля кросс-валидации временных рядов

Демонстрирует:
- Скользящее окно (Rolling Window)
- Расширяющееся окно (Expanding Window)
- TimeSeriesSplit из sklearn
- Сравнение всех схем
- Визуализацию результатов
"""

import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forecasting.time_series_cv import (
    rolling_window_cv,
    expanding_window_cv,
    time_series_split_cv,
    compare_cv_schemes,
    visualize_cv_results,
    visualize_cv_comparison,
    create_cv_comparison_report
)


def generate_sample_timeseries(
    n: int = 300,
    trend: float = 0.1,
    seasonality: bool = True,
    noise: float = 0.5
) -> np.ndarray:
    """
    Генерация синтетического временного ряда
    
    Параметры:
    ----------
    n : int
        Количество точек
    trend : float
        Сила тренда
    seasonality : bool
        Включать ли сезонность
    noise : float
        Уровень шума
    
    Возвращает:
    ----------
    np.ndarray : временной ряд
    """
    t = np.arange(n)
    
    # Тренд
    trend_component = trend * t
    
    # Сезонность
    if seasonality:
        seasonal_component = 10 * np.sin(2 * np.pi * t / 12) + 5 * np.cos(2 * np.pi * t / 6)
    else:
        seasonal_component = 0
    
    # Шум
    noise_component = noise * np.random.randn(n)
    
    # Автокорреляция
    ar_component = np.zeros(n)
    ar_component[0] = 0
    for i in range(1, n):
        ar_component[i] = 0.5 * ar_component[i-1] + 0.3 * np.random.randn()
    
    # Комбинируем все компоненты
    y = 50 + trend_component + seasonal_component + ar_component + noise_component
    
    return y


def main():
    """Основная функция для демонстрации"""
    print("="*70)
    print("Демонстрация кросс-валидации временных рядов")
    print("="*70)
    
    # Генерируем временной ряд
    print("\n1. Генерация тестовых данных...")
    np.random.seed(42)
    y = generate_sample_timeseries(n=300, trend=0.15, seasonality=True, noise=0.8)
    print(f"   Создан временной ряд длиной {len(y)} точек")
    
    # Параметры кросс-валидации
    train_size = 100
    test_size = 20
    n_splits = 5
    max_lag = 10
    model_type = 'linear'
    
    print(f"\n2. Параметры кросс-валидации:")
    print(f"   - Размер обучающей выборки: {train_size}")
    print(f"   - Размер тестовой выборки: {test_size}")
    print(f"   - Количество фолдов: {n_splits}")
    print(f"   - Максимальный лаг: {max_lag}")
    print(f"   - Тип модели: {model_type}")
    
    # 1. Скользящее окно
    print("\n" + "="*70)
    print("3. Кросс-валидация со скользящим окном")
    print("="*70)
    try:
        results_rolling = rolling_window_cv(
            y=y,
            model_type=model_type,
            train_size=train_size,
            test_size=test_size,
            n_splits=n_splits,
            max_lag=max_lag
        )
        
        print(f"\n   Результаты ({results_rolling['n_splits']} фолдов):")
        print(f"   - Средний MAE: {results_rolling['mean_scores']['mae']:.4f} ± {results_rolling['std_scores']['mae']:.4f}")
        print(f"   - Средний RMSE: {results_rolling['mean_scores']['rmse']:.4f} ± {results_rolling['std_scores']['rmse']:.4f}")
        print(f"   - Средний MAPE: {results_rolling['mean_scores']['mape']:.4f} ± {results_rolling['std_scores']['mape']:.4f}")
        
        print("\n   Детали по фолдам:")
        for fold_score in results_rolling['fold_scores']:
            print(f"   Фолд {fold_score['fold']}: MAE={fold_score['mae']:.4f}, "
                  f"RMSE={fold_score['rmse']:.4f}, MAPE={fold_score['mape']:.4f}")
        
        # Визуализация
        fig_rolling = visualize_cv_results(results_rolling, y_full=y, title="Скользящее окно")
        fig_rolling.write_html("cv_rolling_window.html")
        print("\n   График сохранен: cv_rolling_window.html")
        
    except Exception as e:
        print(f"   Ошибка: {e}")
        results_rolling = None
    
    # 2. Расширяющееся окно
    print("\n" + "="*70)
    print("4. Кросс-валидация с расширяющимся окном")
    print("="*70)
    try:
        results_expanding = expanding_window_cv(
            y=y,
            model_type=model_type,
            initial_train_size=train_size,
            test_size=test_size,
            n_splits=n_splits,
            max_lag=max_lag
        )
        
        print(f"\n   Результаты ({results_expanding['n_splits']} фолдов):")
        print(f"   - Средний MAE: {results_expanding['mean_scores']['mae']:.4f} ± {results_expanding['std_scores']['mae']:.4f}")
        print(f"   - Средний RMSE: {results_expanding['mean_scores']['rmse']:.4f} ± {results_expanding['std_scores']['rmse']:.4f}")
        print(f"   - Средний MAPE: {results_expanding['mean_scores']['mape']:.4f} ± {results_expanding['std_scores']['mape']:.4f}")
        
        print("\n   Детали по фолдам:")
        for fold_score in results_expanding['fold_scores']:
            train_size_fold = fold_score.get('train_size', 'N/A')
            print(f"   Фолд {fold_score['fold']} (train_size={train_size_fold}): "
                  f"MAE={fold_score['mae']:.4f}, RMSE={fold_score['rmse']:.4f}, "
                  f"MAPE={fold_score['mape']:.4f}")
        
        # Визуализация
        fig_expanding = visualize_cv_results(results_expanding, y_full=y, title="Расширяющееся окно")
        fig_expanding.write_html("cv_expanding_window.html")
        print("\n   График сохранен: cv_expanding_window.html")
        
    except Exception as e:
        print(f"   Ошибка: {e}")
        results_expanding = None
    
    # 3. TimeSeriesSplit
    print("\n" + "="*70)
    print("5. Кросс-валидация с TimeSeriesSplit (sklearn)")
    print("="*70)
    try:
        results_tscv = time_series_split_cv(
            y=y,
            model_type=model_type,
            n_splits=n_splits,
            max_lag=max_lag,
            test_size=test_size
        )
        
        print(f"\n   Результаты ({results_tscv['n_splits']} фолдов):")
        print(f"   - Средний MAE: {results_tscv['mean_scores']['mae']:.4f} ± {results_tscv['std_scores']['mae']:.4f}")
        print(f"   - Средний RMSE: {results_tscv['mean_scores']['rmse']:.4f} ± {results_tscv['std_scores']['rmse']:.4f}")
        print(f"   - Средний MAPE: {results_tscv['mean_scores']['mape']:.4f} ± {results_tscv['std_scores']['mape']:.4f}")
        
        print("\n   Детали по фолдам:")
        for fold_score in results_tscv['fold_scores']:
            print(f"   Фолд {fold_score['fold']} (train_size={fold_score['train_size']}, "
                  f"test_size={fold_score['test_size']}): MAE={fold_score['mae']:.4f}, "
                  f"RMSE={fold_score['rmse']:.4f}, MAPE={fold_score['mape']:.4f}")
        
        # Визуализация
        fig_tscv = visualize_cv_results(results_tscv, y_full=y, title="TimeSeriesSplit")
        fig_tscv.write_html("cv_timeseries_split.html")
        print("\n   График сохранен: cv_timeseries_split.html")
        
    except Exception as e:
        print(f"   Ошибка: {e}")
        results_tscv = None
    
    # 4. Сравнение всех схем
    print("\n" + "="*70)
    print("6. Сравнение всех схем кросс-валидации")
    print("="*70)
    try:
        all_results = compare_cv_schemes(
            y=y,
            model_type=model_type,
            train_size=train_size,
            test_size=test_size,
            n_splits=n_splits,
            max_lag=max_lag
        )
        
        # Создание отчета
        report = create_cv_comparison_report(all_results)
        print("\n   Сравнительный отчет:")
        print(report.to_string(index=False))
        
        # Визуализация сравнения
        fig_comparison = visualize_cv_comparison(all_results, y_full=y)
        fig_comparison.write_html("cv_comparison.html")
        print("\n   График сравнения сохранен: cv_comparison.html")
        
        # Анализ стабильности
        print("\n   Анализ стабильности метрик:")
        print("   " + "-"*60)
        for scheme_name, results in all_results.items():
            if 'error' not in results:
                scheme_names = {
                    'rolling_window': 'Скользящее окно',
                    'expanding_window': 'Расширяющееся окно',
                    'time_series_split': 'TimeSeriesSplit'
                }
                scheme_label = scheme_names.get(scheme_name, scheme_name)
                std_mae = results['std_scores']['mae']
                std_rmse = results['std_scores']['rmse']
                mean_mae = results['mean_scores']['mae']
                mean_rmse = results['mean_scores']['rmse']
                
                cv_mae = (std_mae / mean_mae) * 100 if mean_mae > 0 else 0
                cv_rmse = (std_rmse / mean_rmse) * 100 if mean_rmse > 0 else 0
                
                print(f"   {scheme_label}:")
                print(f"     - Коэффициент вариации MAE: {cv_mae:.2f}%")
                print(f"     - Коэффициент вариации RMSE: {cv_rmse:.2f}%")
                if cv_mae < 10:
                    stability = "высокая"
                elif cv_mae < 20:
                    stability = "средняя"
                else:
                    stability = "низкая"
                print(f"     - Стабильность: {stability}")
        
    except Exception as e:
        print(f"   Ошибка при сравнении: {e}")
    
    print("\n" + "="*70)
    print("Анализ завершен!")
    print("="*70)
    print("\nСозданные файлы:")
    print("  - cv_rolling_window.html")
    print("  - cv_expanding_window.html")
    print("  - cv_timeseries_split.html")
    print("  - cv_comparison.html")


if __name__ == "__main__":
    main()

