"""
Пример использования модуля анализа экспоненциального сглаживания

Демонстрирует:
- Создание тестовых данных
- Анализ всех моделей экспоненциального сглаживания
- Визуализацию результатов
- Диагностику адекватности моделей
"""

import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forecasting.exponential_smoothing_analysis import (
    analyze_exponential_smoothing,
    visualize_exponential_smoothing,
    create_exponential_smoothing_report
)


def generate_sample_timeseries(n: int = 200, trend: float = 0.1, 
                                seasonality: bool = True, noise: float = 0.5) -> pd.Series:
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
    pd.Series : временной ряд
    """
    t = np.arange(n)
    
    # Тренд
    trend_component = trend * t
    
    # Сезонность
    if seasonality:
        seasonal_component = 10 * np.sin(2 * np.pi * t / 12)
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
    
    return pd.Series(y)


def main():
    """Основная функция для демонстрации"""
    print("="*60)
    print("Анализ экспоненциального сглаживания")
    print("="*60)
    print("\nГенерация тестовых данных...")
    
    # Генерируем временной ряд
    np.random.seed(42)
    full_series = generate_sample_timeseries(n=200, trend=0.15, seasonality=False, noise=0.8)
    
    # Разделяем на обучающую и тестовую выборки
    train_size = int(0.8 * len(full_series))
    y_train = full_series[:train_size]
    y_test = full_series[train_size:]
    
    print(f"Обучающая выборка: {len(y_train)} точек")
    print(f"Тестовая выборка: {len(y_test)} точек")
    print(f"Горизонт прогнозирования: {len(y_test)} шагов")
    print("\n" + "="*60)
    print("Обучение моделей")
    print("="*60 + "\n")
    
    # Анализ экспоненциального сглаживания
    results = analyze_exponential_smoothing(
        y_train=y_train,
        y_test=y_test,
        h=len(y_test)
    )
    
    print("\n" + "="*60)
    print("Сводный отчет")
    print("="*60 + "\n")
    
    # Создание отчета
    report = create_exponential_smoothing_report(results)
    print(report.to_string(index=False))
    
    print("\n" + "="*60)
    print("Детальная информация по моделям")
    print("="*60 + "\n")
    
    # Детальная информация по каждой модели
    for model_name in ['SES', 'Holt_Add', 'Holt_Mul', 'Naive']:
        if model_name in results and 'error' not in results[model_name]:
            print(f"\n{model_name}:")
            print("-" * 40)
            
            # Метрики
            if 'metrics' in results[model_name]:
                metrics = results[model_name]['metrics']
                print(f"MAE: {metrics['MAE']:.4f}")
                print(f"RMSE: {metrics['RMSE']:.4f}")
                print(f"MAPE: {metrics['MAPE']:.4f}%")
            
            # Параметры модели
            if 'params' in results[model_name]:
                params = results[model_name]['params']
                print(f"\nПараметры модели:")
                if not np.isnan(params.get('smoothing_level', np.nan)):
                    print(f"  Smoothing Level: {params['smoothing_level']:.4f}")
                if not np.isnan(params.get('smoothing_trend', np.nan)):
                    print(f"  Smoothing Trend: {params['smoothing_trend']:.4f}")
                print(f"  AIC: {params.get('AIC', np.nan):.2f}")
                print(f"  BIC: {params.get('BIC', np.nan):.2f}")
            
            # Диагностика
            if 'ljung_box' in results[model_name]:
                lb = results[model_name]['ljung_box']
                print(f"\nТест Льюнга-Бокса:")
                print(f"  Статистика: {lb.get('statistic', np.nan):.4f}")
                print(f"  p-value: {lb.get('p_value', np.nan):.4f}")
                print(f"  Белый шум: {'Да' if lb.get('is_white_noise') else 'Нет'}")
            
            if 'shapiro_wilk' in results[model_name]:
                sw = results[model_name]['shapiro_wilk']
                print(f"\nТест Шапиро-Уилка:")
                print(f"  Статистика: {sw.get('statistic', np.nan):.4f}")
                print(f"  p-value: {sw.get('p_value', np.nan):.4f}")
                print(f"  Нормальность: {'Да' if sw.get('is_normal') else 'Нет'}")
    
    print("\n" + "="*60)
    print("Создание графиков...")
    print("="*60 + "\n")
    
    # Визуализация
    figures = visualize_exponential_smoothing(results, y_train, y_test)
    
    # Сохранение графиков
    for name, fig in figures.items():
        if name != 'diagnostics_table':
            filename = f"exponential_smoothing_{name}.html"
            fig.write_html(filename)
            print(f"График сохранен: {filename}")
        else:
            # Сохраняем таблицу диагностики
            filename = f"exponential_smoothing_{name}.csv"
            fig.to_csv(filename, index=False)
            print(f"Таблица сохранена: {filename}")
    
    print("\n" + "="*60)
    print("Сравнение с наивным прогнозом")
    print("="*60 + "\n")
    
    if 'Naive' in results and 'metrics' in results['Naive']:
        naive_mae = results['Naive']['metrics']['MAE']
        naive_rmse = results['Naive']['metrics']['RMSE']
        
        for model_name in ['SES', 'Holt_Add', 'Holt_Mul']:
            if model_name in results and 'error' not in results[model_name]:
                if 'metrics' in results[model_name]:
                    model_mae = results[model_name]['metrics']['MAE']
                    model_rmse = results[model_name]['metrics']['RMSE']
                    
                    mae_improvement = ((naive_mae - model_mae) / naive_mae) * 100
                    rmse_improvement = ((naive_rmse - model_rmse) / naive_rmse) * 100
                    
                    print(f"{model_name}:")
                    print(f"  Улучшение MAE: {mae_improvement:.2f}%")
                    print(f"  Улучшение RMSE: {rmse_improvement:.2f}%")
                    print()
    
    print("="*60)
    print("Анализ завершен!")
    print("="*60)


if __name__ == "__main__":
    main()

