"""
Пример использования модуля трансформации временных рядов
"""

import pandas as pd
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformations.time_series_transformations import (
    apply_log_transform,
    apply_boxcox_transform,
    apply_differencing,
    check_stationarity,
    find_optimal_transformation_chain,
    inverse_transform_chain
)

# Пример 1: Лог-трансформация
print("=" * 60)
print("Пример 1: Лог-трансформация")
print("=" * 60)

# Создаем тестовые данные
data = pd.Series(np.exp(np.linspace(0, 5, 100)) + np.random.normal(0, 0.1, 100))
log_data, log_info = apply_log_transform(data)
print(f"Исходные данные: min={data.min():.2f}, max={data.max():.2f}")
print(f"После лог-трансформации: min={log_data.min():.2f}, max={log_data.max():.2f}")
print(f"Стационарность исходных: {check_stationarity(data)['is_stationary']}")
print(f"Стационарность после лог: {check_stationarity(log_data)['is_stationary']}")

# Пример 2: Преобразование Бокса-Кокса
print("\n" + "=" * 60)
print("Пример 2: Преобразование Бокса-Кокса")
print("=" * 60)

boxcox_data, lambda_val, boxcox_info = apply_boxcox_transform(data)
print(f"Оптимальный λ: {lambda_val:.4f}")
print(f"После Бокса-Кокса: min={boxcox_data.min():.2f}, max={boxcox_data.max():.2f}")
print(f"Стационарность после Бокса-Кокса: {check_stationarity(boxcox_data)['is_stationary']}")

# Пример 3: Дифференцирование
print("\n" + "=" * 60)
print("Пример 3: Дифференцирование")
print("=" * 60)

diff_data, diff_info = apply_differencing(data, order=1)
print(f"Исходная длина: {len(data)}, после diff(1): {len(diff_data)}")
print(f"Стационарность после diff(1): {check_stationarity(diff_data)['is_stationary']}")

# Сезонное дифференцирование
seasonal_data, seasonal_info = apply_differencing(data, order=0, seasonal_period=7)
print(f"После seasonal_diff(7): {len(seasonal_data)}")
print(f"Стационарность после seasonal_diff(7): {check_stationarity(seasonal_data)['is_stationary']}")

# Комбинированное
combined_data, combined_info = apply_differencing(data, order=1, seasonal_period=7)
print(f"После seasonal_diff(7) + diff(1): {len(combined_data)}")
print(f"Стационарность: {check_stationarity(combined_data)['is_stationary']}")

# Пример 4: Поиск оптимальной цепочки преобразований
print("\n" + "=" * 60)
print("Пример 4: Поиск оптимальной цепочки преобразований")
print("=" * 60)

# Создаем нестационарный ряд с трендом и сезонностью
trend = np.linspace(0, 10, 100)
seasonal = 5 * np.sin(2 * np.pi * np.arange(100) / 7)
noise = np.random.normal(0, 0.5, 100)
non_stationary = trend + seasonal + noise + 10  # +10 чтобы все значения были положительными

non_stationary_series = pd.Series(non_stationary)

# Ищем оптимальную цепочку
result = find_optimal_transformation_chain(
    non_stationary_series,
    seasonal_period=7,
    max_diff_order=2
)

print(f"Всего протестировано комбинаций: {result['summary']['total_combinations']}")
print(f"Стационарных комбинаций: {result['summary']['stationary_combinations']}")
print(f"\nОптимальная цепочка: {' -> '.join(result['optimal']['chain'])}")
print(f"Стационарность: {result['optimal']['stationarity']['is_stationary']}")
print(f"ADF p-value: {result['optimal']['stationarity']['adf']['p_value']:.4f}")
print(f"KPSS p-value: {result['optimal']['stationarity']['kpss']['p_value']:.4f}")
print(f"Вывод: {result['optimal']['stationarity']['conclusion']}")

# Пример 5: Обратное преобразование
print("\n" + "=" * 60)
print("Пример 5: Обратное преобразование")
print("=" * 60)

# Берем оптимальную цепочку
optimal_result = result['optimal']
transformed_series = optimal_result['series']

# Восстанавливаем исходный ряд
restored_series = inverse_transform_chain(transformed_series, optimal_result)

# Сравниваем
print(f"Исходная длина: {len(non_stationary_series)}")
print(f"Трансформированная длина: {len(transformed_series)}")
print(f"Восстановленная длина: {len(restored_series)}")

# Сравниваем первые несколько значений (если возможно)
if len(restored_series) > 0:
    overlap = min(len(non_stationary_series), len(restored_series))
    if overlap > 10:
        # Сравниваем последние значения (первые потеряны при дифференцировании)
        original_tail = non_stationary_series.iloc[-overlap:].values
        restored_tail = restored_series.iloc[-overlap:].values
        mse = np.mean((original_tail - restored_tail) ** 2)
        print(f"MSE между исходным и восстановленным (последние {overlap} значений): {mse:.4f}")

print("\n" + "=" * 60)
print("Все примеры выполнены!")
print("=" * 60)

