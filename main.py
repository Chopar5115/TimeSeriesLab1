import pandas as pd
import numpy as np
import pytz
from scipy import stats


def process_real_estate_data(file_path):
    """
    Обрабатывает данные о недвижимости: приводит временные метки к единому формату,
    удаляет дубликаты, проверяет монотонность, обрабатывает пропуски и выбросы,
    ресемплирует ряд до ежедневной частоты.
    """
    # 1. Загрузка данных
    df = pd.read_csv(file_path, parse_dates=['datesold'])

    # 2. Приведение временных меток к единому формату и временной зоне
    df['datesold'] = pd.to_datetime(df['datesold']).dt.tz_localize(pytz.timezone('Europe/Moscow'))

    # 3. Удаление дубликатов по времени (оставляем первую запись)
    df = df.drop_duplicates(subset=['datesold'], keep='first')

    # 4. Сортировка по времени и проверка монотонности
    df = df.sort_values('datesold')
    is_monotonic = df['datesold'].is_monotonic_increasing
    print(f"Временной ряд монотонно возрастает: {is_monotonic}")

    if not is_monotonic:
        print("Предупреждение: временной ряд не монотонный! Возможны пропуски данных.")

    # 5. Обработка пропусков в цене
    print(f"Количество пропусков в ценах: {df['price'].isnull().sum()}")

    if df['price'].isnull().sum() > 0:
        missing_percentage = (df['price'].isnull().sum() / len(df)) * 100
        print(f"Процент пропусков: {missing_percentage:.2f}%")

        if missing_percentage < 5:
            # Удаление если <5%
            df = df.dropna(subset=['price'])
            print("Пропуски удалены (менее 5%)")
        else:
            # Интерполяция и скользящее среднее
            df['price'] = df['price'].interpolate(method='linear')
            df['price'] = df['price'].fillna(df['price'].rolling(window=3, min_periods=1).mean())
            print("Пропуски заполнены с помощью интерполяции и скользящего среднего")

    # 6. Обнаружение и обработка выбросов методом IQR
    Q1 = df['price'].quantile(0.25)
    Q3 = df['price'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers_mask = (df['price'] < lower_bound) | (df['price'] > upper_bound)
    print(f"Обнаружено выбросов: {outliers_mask.sum()}")

    if outliers_mask.sum() > 0:
        # Замена выбросов медианным значением
        median_price = df['price'].median()
        df.loc[outliers_mask, 'price'] = median_price
        print("Выбросы заменены медианным значением")

    # 7. Ресемплирование до ежедневной частоты
    # Устанавливаем дату как индекс
    df.set_index('datesold', inplace=True)

    # Создаем полный временной диапазон
    full_range = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq='D',
        tz='Europe/Moscow'
    )

    # Ресемплируем данные
    resampled_df = df.resample('D').agg({
        'postcode': 'first',
        'price': 'mean',
        'propertyType': 'first',
        'bedrooms': 'first'
    })

    # Интерполируем пропущенные значения после ресемплирования
    resampled_df['price'] = resampled_df['price'].interpolate(method='linear')
    resampled_df['postcode'] = resampled_df['postcode'].fillna(method='ffill')
    resampled_df['propertyType'] = resampled_df['propertyType'].fillna(method='ffill')
    resampled_df['bedrooms'] = resampled_df['bedrooms'].fillna(method='ffill')

    # 8. Сброс индекса для возврата к обычному DataFrame
    resampled_df.reset_index(inplace=True)
    resampled_df.rename(columns={'index': 'datesold'}, inplace=True)

    print(f"Исходный размер данных: {len(df)} записей")
    print(f"После ресемплирования: {len(resampled_df)} записей")
    print(f"Диапазон дат: от {resampled_df['datesold'].min()} до {resampled_df['datesold'].max()}")

    return resampled_df


def analyze_data(df):
    """
    Дополнительная функция для анализа обработанных данных
    """
    print("\n" + "=" * 50)
    print("АНАЛИЗ ОБРАБОТАННЫХ ДАННЫХ")
    print("=" * 50)

    print(f"Общее количество записей: {len(df)}")
    print(f"Диапазон дат: {df['datesold'].min()} - {df['datesold'].max()}")
    print(f"Количество уникальных дней: {df['datesold'].nunique()}")
    print(f"Средняя цена: {df['price'].mean():.2f}")
    print(f"Медианная цена: {df['price'].median():.2f}")
    print(f"Минимальная цена: {df['price'].min():.2f}")
    print(f"Максимальная цена: {df['price'].max():.2f}")

    # Проверка на пропуски
    print(f"\nПропуски в данных:")
    for column in df.columns:
        missing = df[column].isnull().sum()
        print(f"  {column}: {missing} пропусков")


# Пример использования
if __name__ == "__main__":
    # Замените 'your_file.csv' на путь к вашему CSV-файлу
    file_path = 'your_file.csv'

    try:
        # Обработка данных
        processed_df = process_real_estate_data(file_path)

        # Анализ результатов
        analyze_data(processed_df)

        # Сохранение обработанных данных (опционально)
        processed_df.to_csv('processed_real_estate_data.csv', index=False)
        print(f"\nОбработанные данные сохранены в 'processed_real_estate_data.csv'")

    except FileNotFoundError:
        print(f"Файл {file_path} не найден!")
    except Exception as e:
        print(f"Произошла ошибка: {e}")