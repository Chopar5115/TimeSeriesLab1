"""
Пример использования модуля сравнения стратегий прогнозирования

Демонстрирует:
- Создание тестовых данных
- Сравнение трех стратегий прогнозирования
- Визуализацию результатов
"""

import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forecasting.forecasting_strategies import (
    compare_strategies,
    create_comparison_report,
    create_stepwise_comparison,
    visualize_comparison
)


def generate_sample_timeseries(n: int = 200, trend: float = 0.1, 
                                seasonality: bool = True, noise: float = 0.5) -> np.ndarray:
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
    
    return y


def main():
    """Основная функция для демонстрации"""
    print("Генерация тестовых данных...")
    
    # Генерируем временной ряд
    np.random.seed(42)
    full_series = generate_sample_timeseries(n=200, trend=0.15, seasonality=True, noise=0.8)
    
    # Разделяем на обучающую и тестовую выборки
    train_size = int(0.8 * len(full_series))
    y_train = full_series[:train_size]
    y_test = full_series[train_size:]
    
    print(f"Обучающая выборка: {len(y_train)} точек")
    print(f"Тестовая выборка: {len(y_test)} точек")
    print(f"Горизонт прогнозирования: {len(y_test)} шагов")
    print("\n" + "="*60)
    print("Сравнение стратегий прогнозирования")
    print("="*60 + "\n")
    
    # Сравнение стратегий с линейной моделью
    print("Использование линейной модели...")
    results_linear = compare_strategies(
        y_train=y_train,
        y_test=y_test,
        model_type='linear',
        max_lag=10,
        recursive_steps=5
    )
    
    # Создание отчетов
    print("\nОбщий отчет:")
    print("-" * 60)
    report = create_comparison_report(results_linear, y_test)
    print(report.to_string(index=False))
    
    print("\n\nСравнение по шагам (первые 10 шагов):")
    print("-" * 60)
    stepwise = create_stepwise_comparison(results_linear)
    print(stepwise.head(10).to_string(index=False))
    
    # Визуализация
    print("\n\nСоздание графиков...")
    figures = visualize_comparison(results_linear, y_test, y_train)
    
    # Сохранение графиков
    for name, fig in figures.items():
        filename = f"forecasting_comparison_{name}.html"
        fig.write_html(filename)
        print(f"График сохранен: {filename}")
    
    # Дополнительный анализ: сравнение с Ridge регрессией
    print("\n" + "="*60)
    print("Сравнение с Ridge регрессией")
    print("="*60 + "\n")
    
    results_ridge = compare_strategies(
        y_train=y_train,
        y_test=y_test,
        model_type='ridge',
        model_params={'alpha': 1.0},
        max_lag=10,
        recursive_steps=5
    )
    
    print("\nОбщий отчет (Ridge):")
    print("-" * 60)
    report_ridge = create_comparison_report(results_ridge, y_test)
    print(report_ridge.to_string(index=False))
    
    # Сравнение накопления ошибки
    print("\n\nАнализ накопления ошибки:")
    print("-" * 60)
    for strategy_name, strategy_results in results_linear.items():
        if 'error' in strategy_results:
            continue
        error_accum = strategy_results['error_accumulation']
        if error_accum is not None and len(error_accum) > 0:
            final_error = error_accum[-1]
            print(f"{strategy_name.capitalize()}: финальная накопленная ошибка = {final_error:.2f}")
    
    print("\n" + "="*60)
    print("Анализ завершен!")
    print("="*60)


if __name__ == "__main__":
    main()

