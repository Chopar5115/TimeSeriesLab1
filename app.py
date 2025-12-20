"""
Главный файл приложения Streamlit для лабораторного практикума № 3.
Объединяет все этапы анализа временных рядов:
- Этап 1: Предобработка и преобразования
- Этап 2: Feature engineering
- Этап 3: Стратегии прогнозирования
- Этап 4: Кросс-валидация
- Этап 5: Построение моделей
- Этап 6: Диагностика моделей
- Этап 7: Оценка качества и статистическое сравнение
- Этап 9: Выводы и рекомендации
"""

import io
import warnings
from typing import Callable, Dict, List, Optional, Tuple

# Подавляем FutureWarning от sklearn ДО импорта (не критично, но засоряет вывод)
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')
warnings.filterwarnings('ignore', message='.*force_all_finite.*')  # Подавляем конкретное предупреждение

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from stages import stage1, stage2, stage3, stage4, stage5, stage6, stage7, stage9


st.set_page_config(page_title="🧪 Лабораторный практикум № 3", page_icon="📊", layout="wide")


ALPHA = 0.05
DEFAULT_LAGS = [1, 2, 7, 30]
DEFAULT_ROLLING_WINDOWS = [7, 30]
DEFAULT_SPLIT = (70, 15, 15)
DEFAULT_HORIZONS = [1, 7, 14]  # Оптимизировано: для курса доллара достаточно 14 дней (2 недели)

MODEL_FACTORIES: Dict[str, Callable[[], object]] = {
    "LinearRegression": lambda: LinearRegression(),
    "RandomForestRegressor": lambda: RandomForestRegressor(
        n_estimators=100,  # Оптимизировано: уменьшено с 200 до 100 для ускорения
        max_depth=10,  # Оптимизировано: ограничена глубина для ускорения (было None)
        random_state=42, 
        n_jobs=-1
    ),
}

try:
    import pmdarima as pm

    PMDARIMA_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    PMDARIMA_AVAILABLE = False

try:
    from arch import arch_model

    ARCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    ARCH_AVAILABLE = False

try:
    from tbats import TBATS

    TBATS_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    TBATS_AVAILABLE = False

PROPHET_AVAILABLE = False
try:
    from prophet import Prophet  # type: ignore

    PROPHET_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    try:
        from fbprophet import Prophet  # type: ignore

        PROPHET_AVAILABLE = True
    except ImportError:
        PROPHET_AVAILABLE = False


def load_dataset(uploaded_file: io.BytesIO) -> pd.DataFrame:
    if uploaded_file is None:
        raise ValueError("Файл не найден.")

    file_name = uploaded_file.name.lower()
    if file_name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if file_name.endswith(".parquet"):
        return pd.read_parquet(uploaded_file)

    raise ValueError("Поддерживаются только файлы CSV и Parquet.")


def find_datetime_columns(df: pd.DataFrame) -> List[str]:
    candidates: List[str] = []
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            candidates.append(column)
            continue

        converted = pd.to_datetime(series, errors="coerce")
        if converted.notna().sum() >= int(0.8 * len(series)):
            candidates.append(column)
    return candidates


def main() -> None:
    st.title("🧪 Лабораторный практикум № 3")
    st.markdown("### Сравнительный анализ классических моделей временных рядов")
    st.info("💡 **Оптимизация:** Для ускорения работы горизонт прогнозирования по умолчанию установлен на 7 дней. "
            "Размер обучающей выборки автоматически ограничивается для больших датасетов. "
            "Медленные модели (TBATS, SARIMA) можно пропустить через соответствующий чекбокс.")

    with st.expander("📚 Краткая теория", expanded=False):
        st.markdown(
            """
            **Этапы практикума**

            - **Этап 1. Предобработка и преобразования** — анализ лог/Box–Cox трансформаций и дифференцирований с проверкой стационарности (ADF, KPSS).
            - **Этап 2. Feature engineering** — генерация лагов, скользящих статистик, календарных и циклических признаков, хронологическое разбиение выборок.
            - **Этап 3. Стратегии прогнозирования** — тестирование прямой, рекурсивной и гибридной схем на выбранных моделях и горизонтах `h`.
            - **Этап 4. Кросс-валидация** — расширяющееся окно, скользящее окно, TimeSeriesSplit.
            - **Этап 5. Построение моделей** — сравнение классических и продвинутых моделей на отложенном горизонте.
            - **Этап 6. Диагностика моделей** — тесты Льюнга-Бокса, Шапиро-Уилка, Breusch-Pagan, ACF/PACF остатков.
            - **Этап 7. Оценка качества и статистическое сравнение** — метрики качества, тест Diebold–Mariano, ранжирование моделей.
            - **Этап 9. Выводы и рекомендации** — комплексная оценка моделей, обоснование выбора лучшей модели, рекомендации по продакшену.
            """
        )

    # Боковая панель - загрузка файла
    st.sidebar.markdown("### 📁 Загрузка данных")
    uploaded_file = st.sidebar.file_uploader(
        "Выберите файл",
        type=["csv", "parquet"],
        help="Поддерживаются файлы CSV и Parquet",
        label_visibility="collapsed"
    )

    # Основная область - загрузка и настройки
    if uploaded_file is None:
        st.info("👆 Загрузите файл в боковой панели, чтобы продолжить работу.")
        return

    # Загружаем файл
    try:
        df = load_dataset(uploaded_file)
        st.session_state["df"] = df
        st.session_state["file_loaded"] = True
    except Exception as exc:  # pragma: no cover - streamlit feedback
        st.error(f"❌ Не удалось загрузить файл: {exc}")
        st.stop()

    # Если данные загружены
    if st.session_state.get("file_loaded", False):
        df = st.session_state["df"]
        
        st.markdown("---")
        
        # Информация о загруженном файле
        st.success(f"✅ Файл загружен: {uploaded_file.name if uploaded_file else 'Неизвестный файл'}")
        
        # Информация о данных
        st.subheader("📋 Информация о данных")
        
        # Определяем столбец с датой для метрик
        date_columns_for_metrics = [
            col for col in df.columns 
            if df[col].dtype == "object" or pd.api.types.is_datetime64_any_dtype(df[col])
        ]
        date_col_for_metrics = date_columns_for_metrics[0] if date_columns_for_metrics else None
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Строк", f"{df.shape[0]:,}")
        with col2:
            st.metric("📑 Столбцов", f"{df.shape[1]:,}")
        with col3:
            if date_col_for_metrics:
                try:
                    date_start = str(df[date_col_for_metrics].min())[:10]
                except Exception:
                    date_start = "N/A"
            else:
                date_start = "N/A"
            st.metric("📅 Дата начала", date_start)
        with col4:
            if date_col_for_metrics:
                try:
                    date_end = str(df[date_col_for_metrics].max())[:10]
                except Exception:
                    date_end = "N/A"
            else:
                date_end = "N/A"
            st.metric("📅 Дата конца", date_end)
        
        st.markdown("---")
        
        # Предпросмотр данных
        st.subheader("👀 Предпросмотр данных")
        
        with st.expander("📋 Просмотр данных и статистика", expanded=False):
            st.dataframe(df.head(10), use_container_width=True)
            
            if date_col_for_metrics:
                try:
                    st.write(f"**📅 Диапазон дат:**")
                    st.write(f"{df[date_col_for_metrics].min()} - {df[date_col_for_metrics].max()}")
                except Exception:
                    st.info("Не удалось определить диапазон дат")
            
            st.markdown("---")
            
            # Статистика по всем числовым столбцам
            st.markdown("#### 📈 Статистика по всем числовым столбцам")
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                st.dataframe(df[numeric_cols].describe(), use_container_width=True)
            else:
                st.info("Нет числовых столбцов для статистики")
        
        st.markdown("---")

        # Проверяем наличие числовых колонок
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_columns:
            st.error("❌ В наборе данных нет числовых колонок для анализа.")
            st.stop()

        # Инициализация состояния
        if "lab3_state" not in st.session_state:
            st.session_state["lab3_state"] = {
                "stage1_completed": False,
                "stage2_completed": False,
                "stage3_completed": False,
                "stage4_completed": False,
                "stage5_completed": False,
                "stage6_completed": False,
                "stage7_completed": False,
                "stage9_completed": False,
            }
        lab_state = st.session_state["lab3_state"]

        # Проверка смены файла
        current_file_name = getattr(uploaded_file, "name", None)
        if "analysis_data" not in st.session_state:
            st.session_state["analysis_data"] = None
            st.session_state["active_file_name"] = current_file_name
            lab_state.update(
                {
                    "stage1_completed": False,
                    "stage2_completed": False,
                    "stage3_completed": False,
                    "stage4_completed": False,
                    "stage5_completed": False,
                    "stage6_completed": False,
                    "stage7_completed": False,
                    "stage9_completed": False,
                }
            )
        elif st.session_state.get("active_file_name") != current_file_name:
            st.session_state["analysis_data"] = None
            st.session_state["active_file_name"] = current_file_name
            lab_state.update(
                {
                    "stage1_completed": False,
                    "stage2_completed": False,
                    "stage3_completed": False,
                    "stage4_completed": False,
                    "stage5_completed": False,
                    "stage6_completed": False,
                    "stage7_completed": False,
                    "stage9_completed": False,
                }
            )

        analysis_data = st.session_state.get("analysis_data")
        
        # Этап 1: Предобработка и преобразования
        st.markdown("---")
        st.subheader("🔄 Этап 1. Предобработка и преобразования")
        st.caption("Анализ лог/Box–Cox трансформаций и дифференцирований с проверкой стационарности (ADF, KPSS).")
        
        with st.expander("📚 Теория по предобработке и преобразованиям", expanded=False):
            st.markdown(
            """
            **Инструменты стационирования временных рядов:**
            
            - **Логарифмическое преобразование**: Стабилизирует дисперсию, подходит для данных с экспоненциальным ростом.
              Формула: `Y(t) = log(X(t))` или `Y(t) = log(X(t) + c)` для неположительных значений.
            
            - **Преобразование Box-Cox**: Более гибкое преобразование, параметризуемое λ (лямбда).
              Формула: `Y(t) = (X(t)^λ - 1) / λ` для λ ≠ 0, и `Y(t) = log(X(t))` для λ = 0.
              Автоматический подбор λ минимизирует дисперсию или максимизирует логарифм правдоподобия.
            
            - **Дифференцирование первого порядка**: Устраняет тренд в данных.
              Формула: `Y(t) = X(t) - X(t-1)`. Применяется, если ряд нестационарен по среднему.
            
            - **Сезонное дифференцирование**: Устраняет сезонные компоненты.
              Формула: `Y(t) = X(t) - X(t-s)`, где s — период сезонности.
            
            **Проверка стационарности:**
            
            - **Тест ADF (Augmented Dickey-Fuller)**: 
              - H0: ряд нестационарен (есть единичный корень)
              - Если p-value < 0.05 → отвергаем H0 → ряд стационарен
              - Критические значения: -3.43 (1%), -2.86 (5%), -2.57 (10%)
            
            - **Тест KPSS (Kwiatkowski-Phillips-Schmidt-Shin)**:
              - H0: ряд стационарен (около детерминированного тренда)
              - Если p-value < 0.05 → отвергаем H0 → ряд нестационарен
              - Дополняет ADF тест для более надежной проверки
            
            **Цель блока:** Подобрать оптимальную цепочку преобразований, обеспечивающую стационарность ряда
            для последующего моделирования классическими методами (ARIMA, SARIMA и др.).
            """
            )
        
        analysis_data = stage1(df, analysis_data, lab_state, ALPHA)
        st.session_state["analysis_data"] = analysis_data

        # Этап 2: Feature engineering
        st.markdown("---")
        st.subheader("🧮 Этап 2. Feature engineering")
        st.caption("Генерация лагов, скользящих статистик, календарных и циклических признаков, хронологическое разбиение выборок.")
        
        with st.expander("📚 Теория по feature engineering", expanded=False):
            st.markdown(
            """
            **Зачем нужен feature engineering для временных рядов?**
            
            Добавление временных признаков позволяет моделям учитывать различные паттерны в данных:
            
            - **Временные признаки** (день недели, месяц, квартал, год):
              - Позволяют модели учесть календарные закономерности
              - Например, понедельник может отличаться от пятницы по поведению временного ряда
            
            - **Циклические признаки** (sin/cos преобразования для времени):
              - Сохраняют информацию о повторяющихся паттернах
              - Понедельник и воскресенье близки по значению (цикличность недели)
              - Формула: `sin(2π * t / период)`, `cos(2π * t / период)`
            
            - **Лаги** (`lag_1`, `lag_7`, `lag_30`):
              - Дают модели доступ к прошлым значениям ряда
              - `lag_k` = значение ряда в момент времени `t-k`
              - Критически важны для моделей машинного обучения (LinearRegression, RandomForest)
            
            - **Скользящие статистики** (среднее, стандартное отклонение, минимум, максимум):
              - Отражают локальный контекст и динамику ряда
              - Скользящее среднее: `MA(t, w) = mean(X[t-w:t])`
              - Помогают уловить тренды и волатильность в окне размера `w`
            
            - **Волатильность** (коэффициент вариации):
              - Показывает стабильность/изменчивость ряда в выбранном окне
              - `CV(t, w) = std(X[t-w:t]) / mean(X[t-w:t])`
            
            - **Календарные признаки** (выходные дни, праздники):
              - Помогают учесть внешние факторы, влияющие на поведение ряда
              - Могут значительно улучшить качество прогноза для бизнес-метрик
            """
            )
        
        analysis_data = stage2(analysis_data, lab_state, DEFAULT_LAGS, DEFAULT_ROLLING_WINDOWS, DEFAULT_SPLIT)
        st.session_state["analysis_data"] = analysis_data

        # Этап 3: Стратегии прогнозирования
        st.markdown("---")
        st.subheader("🔮 Этап 3. Стратегии прогнозирования и горизонты")
        st.caption("Тестирование прямой, рекурсивной и гибридной схем на выбранных моделях и горизонтах h=1, 7, 30.")
        
        with st.expander("📚 Теория по стратегиям прогнозирования", expanded=False):
            st.markdown(
            """
            **Подходы к многопериодному прогнозу:**
            
            - **Рекурсивная стратегия (Recursive)**:
              - Обучается одна модель для шага `t+1`
              - Прогнозы последовательно подаются на вход для прогноза следующих шагов
              - Формула: `ŷ_{t+1} = f(X_t)`, `ŷ_{t+2} = f(X_t, ŷ_{t+1})`, ...
              - **Преимущества**: Требует обучения только одной модели, быстро работает
              - **Недостатки**: Накопление ошибок при увеличении горизонта прогноза
            
            - **Прямая стратегия (Direct)**:
              - Обучается отдельная модель для каждого шага `t+h`
              - Каждая модель предсказывает значение напрямую на горизонте `h`
              - Формула: `ŷ_{t+h} = f_h(X_t)` для каждого `h ∈ [1, H]`
              - **Преимущества**: Устойчивее к ошибкам, нет накопления ошибок
              - **Недостатки**: Требует обучения H моделей (больше вычислений)
            
            - **Гибридная стратегия (Hybrid)**:
              - Комбинирует подходы: рекурсия для ближайших шагов, прямые модели для дальних горизонтов
              - Формула: рекурсивная для `h ≤ k`, прямая для `h > k`
              - **Преимущества**: Баланс между точностью и вычислительной сложностью
              - **Недостатки**: Требует настройки параметра `k` (количество рекурсивных шагов)
            
            **Метрики сравнения:**
            - `MAE` (Mean Absolute Error) и `RMSE` (Root Mean Squared Error) на каждом шаге горизонта
            - `MAPE` (Mean Absolute Percentage Error) — процентная ошибка
            - Время обучения/прогноза каждой стратегии
            - Накопление ошибки (сумма абсолютных ошибок по шагам)
            
            **Рекомендации:**
            - Для коротких горизонтов (h ≤ 3): рекурсивная стратегия
            - Для длинных горизонтов (h > 7): прямая или гибридная стратегия
            - Для критичных приложений: прямая стратегия (максимальная точность)
            """
            )
        
        analysis_data = stage3(analysis_data, lab_state, MODEL_FACTORIES, DEFAULT_HORIZONS, DEFAULT_SPLIT)
        st.session_state["analysis_data"] = analysis_data

        # Этап 4: Кросс-валидация
        st.markdown("---")
        st.subheader("🧪 Этап 4. Кросс-валидация временных рядов")
        st.caption("Расширяющееся окно, скользящее окно, TimeSeriesSplit. Оценка стабильности качества моделей.")
        
        with st.expander("📚 Теория по кросс-валидации временных рядов", expanded=False):
            st.markdown(
            """
            **Схемы кросс-валидации для временных рядов:**
            
            - **Расширяющееся окно (Expanding Window)**:
              - Обучающее окно растет со временем, добавляя новые наблюдения
              - Формула: Train = [0, t], Test = [t+1, t+h] для каждого фолда
              - **Преимущества**: Использует всю доступную историю для обучения
              - **Недостатки**: Старые данные могут быть менее релевантными для прогноза
            
            - **Скользящее окно (Sliding Window)**:
              - Использует фиксированное обучающее окно и последовательно сдвигает его вперед
              - Формула: Train = [t-w, t], Test = [t+1, t+h] для каждого фолда
              - **Преимущества**: Учитывает только недавнюю историю (актуальные паттерны)
              - **Недостатки**: Может потерять долгосрочные зависимости
            
            - **TimeSeriesSplit (sklearn)**:
              - Реализует последовательное разделение на обучающую и тестовую выборки
              - Гарантирует отсутствие утечки будущего в обучающую выборку
              - Формула: Train = [0, t_i], Test = [t_i+1, t_i+h] для каждого фолда `i`
              - **Преимущества**: Стандартизированный подход, легко интерпретировать
              - **Недостатки**: Может быть ограничен размером данных
            
            **Оценка качества:**
            - Для каждой схемы оцениваем метрики (MAE, RMSE, MAPE) на каждом фолде
            - Вычисляем средние метрики и их стандартное отклонение по фолдам
            - Низкое стандартное отклонение → модель стабильна на разных временных интервалах
            - Высокое стандартное отклонение → модель чувствительна к выбору обучающей выборки
            
            **Цель блока:** Оценить стабильность качества моделей без утечки будущего и выбрать
            оптимальную схему кросс-валидации для ваших данных.
            """
            )
        
        analysis_data = stage4(analysis_data, lab_state, MODEL_FACTORIES)
        st.session_state["analysis_data"] = analysis_data

        source_df = analysis_data.get("source_df")
        datetime_column = analysis_data.get("datetime_column")
        target_column = analysis_data.get("target_column")

        # Этап 5: Построение моделей
        st.markdown("---")
        st.subheader("📊 Этап 5. Построение моделей")
        st.caption("Сравнение классических и продвинутых моделей (AR, MA, ARMA, ARIMA, SARIMA, SARIMAX, GARCH, TBATS, Prophet, VAR, VECM, Naive, SES) на отложенном горизонте.")
        
        with st.expander("📚 Теория по построению моделей временных рядов", expanded=False):
            st.markdown(
            """
            **Классические модели временных рядов:**
            
            - **Базовые модели (AR, MA, ARMA, ARIMA, SARIMA, SARIMAX)**:
              - **AR (Autoregressive)**: `X(t) = c + Σ(φ_i * X(t-i)) + ε(t)`
              - **MA (Moving Average)**: `X(t) = μ + Σ(θ_i * ε(t-i)) + ε(t)`
              - **ARMA (p, q)**: Комбинация AR и MA компонент
              - **ARIMA (p, d, q)**: ARMA с дифференцированием порядка `d`
              - **SARIMA (p, d, q)(P, D, Q)[m]**: ARIMA с сезонной компонентой периода `m`
              - **SARIMAX**: SARIMA с экзогенными переменными
              - Подбор параметров через AIC/BIC или `auto_arima` (автоматический выбор)
            
            - **Модели волатильности (GARCH)**:
              - Моделируют изменяющуюся во времени дисперсию (волатильность)
              - **GARCH(1,1)**: `σ²(t) = ω + α*ε²(t-1) + β*σ²(t-1)`
              - Обучается на остатках ARIMA модели
              - Используется для финансовых данных и данных с кластеризацией волатильности
            
            - **Сезонные модели (TBATS, Prophet)**:
              - **TBATS**: Обрабатывает сложную сезонность (множественные периоды, нелинейные тренды)
              - **Prophet**: Автоматически учитывает тренды, сезонность и праздники
              - Подходят для бизнес-метрик с множественной сезонностью
            
            - **Многомерные модели (VAR, VECM)**:
              - **VAR (Vector Autoregression)**: Моделирует несколько взаимосвязанных временных рядов
              - **VECM (Vector Error Correction Model)**: VAR для коинтегрированных рядов
              - Требуют ≥2 рядов; VECM — только при наличии коинтеграции
            
            - **Бенчмарки (Naive, Seasonal Naive, SES)**:
              - **Naive**: `ŷ(t+1) = y(t)` (последнее значение)
              - **Seasonal Naive**: `ŷ(t+1) = y(t-s)` (значение сезона назад)
              - **SES (Simple Exponential Smoothing)**: Взвешенное среднее с экспоненциальным убыванием весов
            
            **Преобразования:**
            - Все модели используют Box-Cox преобразование для стабилизации дисперсии
            - После прогноза выполняется обратное преобразование Box-Cox
            - Доверительные интервалы также трансформируются обратно
            
            **Цель блока:** Сравнить классические и продвинутые модели на отложенном горизонте
            и выбрать лучшую модель по метрикам качества.
            """
            )
        
        analysis_data = stage5(
            analysis_data,
            lab_state,
            source_df,
            datetime_column,
            target_column,
            MODEL_FACTORIES,
            pm if PMDARIMA_AVAILABLE else None,
            arch_model if ARCH_AVAILABLE else None,
            TBATS if TBATS_AVAILABLE else None,
            Prophet if PROPHET_AVAILABLE else None,
            PMDARIMA_AVAILABLE,
            ARCH_AVAILABLE,
            TBATS_AVAILABLE,
            PROPHET_AVAILABLE,
        )
        st.session_state["analysis_data"] = analysis_data

        # Этап 6: Диагностика моделей
        st.markdown("---")
        st.subheader("🔍 Этап 6. Диагностика моделей")
        st.caption("Тесты Льюнга-Бокса, Шапиро-Уилка, Breusch-Pagan, ACF/PACF остатков. Диагностика обязательна для топ-3 моделей.")
        
        with st.expander("📚 Теория по диагностике моделей", expanded=False):
            st.markdown(
            """
            **Статистические тесты для диагностики остатков:**
            
            - **Тест Льюнга-Бокса (Ljung-Box)**:
              - Проверяет наличие автокорреляции в остатках модели
              - H0: остатки не имеют автокорреляции (белый шум)
              - Если p-value > 0.05 → остатки — белый шум (модель адекватна)
              - Если p-value ≤ 0.05 → есть автокорреляция (модель требует улучшения)
              - **Интерпретация**: Хорошая модель должна иметь остатки, похожие на белый шум
            
            - **Тест Бройша-Пагана (Breusch-Pagan)**:
              - Проверяет гомоскедастичность остатков (постоянство дисперсии)
              - H0: остатки гомоскедастичны (дисперсия постоянна)
              - Если p-value > 0.05 → гомоскедастичность (модель адекватна)
              - Если p-value ≤ 0.05 → гетероскедастичность (дисперсия меняется)
              - **Визуальный анализ**: График остатки vs прогнозы (должен быть без паттернов)
            
            - **Тест Шапиро-Уилка (Shapiro-Wilk)**:
              - Проверяет нормальность распределения остатков
              - H0: остатки распределены нормально
              - Если p-value > 0.05 → нормальность (желательно для некоторых моделей)
              - Если p-value ≤ 0.05 → распределение ненормальное
              - **Визуальный анализ**: Q-Q plot (квантиль-квантиль график)
            
            **Визуализация диагностики:**
            
            - **ACF/PACF остатков**:
              - ACF (Autocorrelation Function): Автокорреляция остатков по лагам
              - PACF (Partial Autocorrelation Function): Частичная автокорреляция остатков
              - Для хорошей модели: все значения ACF/PACF должны быть в пределах доверительных интервалов
              - Выход за пределы интервалов → наличие автокорреляции в остатках
            
            - **График остатков во времени**:
              - Остатки должны быть случайными, без трендов и паттернов
              - Наличие паттернов → модель не улавливает некоторые зависимости
            
            - **Гистограмма остатков**:
              - Показывает распределение остатков
              - Для нормальных остатков: колоколообразная форма (нормальное распределение)
            
            **Цель блока:** Проверить адекватность модели через анализ остатков и определить,
            требуется ли улучшение модели или выбор другой модели.
            """
            )
        
        analysis_data = stage6(analysis_data, lab_state)
        st.session_state["analysis_data"] = analysis_data

        # Этап 7: Оценка качества и статистическое сравнение
        st.markdown("---")
        st.subheader("📈 Этап 7. Оценка качества и статистическое сравнение")
        st.caption("Метрики качества (MAE, RMSE, MAPE, MASE, SMAPE, R², RMSLE), тест Diebold–Mariano, ранжирование моделей.")
        
        with st.expander("📚 Теория по оценке качества и статистическому сравнению", expanded=False):
            st.markdown(
            """
            **Метрики качества прогноза:**
            
            - **MAE (Mean Absolute Error)**: `MAE = mean(|y_true - y_pred|)`
              - Средняя абсолютная ошибка, устойчива к выбросам
            
            - **RMSE (Root Mean Squared Error)**: `RMSE = sqrt(mean((y_true - y_pred)²))`
              - Квадратичная ошибка, чувствительна к большим ошибкам
            
            - **MAPE (Mean Absolute Percentage Error)**: `MAPE = mean(|y_true - y_pred| / |y_true|) * 100`
              - Процентная ошибка, позволяет сравнивать модели на разных масштабах
            
            - **MASE (Mean Absolute Scaled Error)**: `MASE = MAE / MAE_naive`
              - Масштабированная ошибка относительно наивного прогноза
              - MASE < 1 → модель лучше наивного прогноза
              - MASE > 1 → модель хуже наивного прогноза
            
            - **SMAPE (Symmetric MAPE)**: `SMAPE = mean(|y_true - y_pred| / ((|y_true| + |y_pred|) / 2)) * 100`
              - Симметричная версия MAPE, лучше работает при малых значениях
            
            - **R² (Coefficient of Determination)**: `R² = 1 - SS_res / SS_tot`
              - Коэффициент детерминации, показывает долю объясненной дисперсии
              - R² = 1 → идеальный прогноз, R² = 0 → модель не лучше среднего
            
            - **RMSLE (Root Mean Squared Logarithmic Error)**: `RMSLE = sqrt(mean((log(y_true+1) - log(y_pred+1))²))`
              - Логарифмическая ошибка, подходит для лог-рядов
            
            **Статистическое сравнение моделей:**
            
            - **Тест Diebold–Mariano (DM Test)**:
              - Сравнивает точность прогнозов двух моделей
              - H0: Средняя квадратичная ошибка двух моделей одинакова
              - Если p-value < 0.05 → модели статистически различаются
              - Если p-value ≥ 0.05 → различие незначимо
              - **Использование**: Выбор лучшей модели из двух альтернатив
            
            **Ранжирование моделей:**
            
            - **Взвешенная оценка**: Комбинация метрик качества и статистических тестов
              - Формула: `Score = w1 * MASE + w2 * (1 - p(LB)) + w3 * (1 - p(SW))`
              - Учитывает качество прогноза (MASE) и адекватность модели (p-values тестов)
              - Меньшее значение → лучшая модель
            
            **Цель блока:** Сравнить все модели по метрикам качества, провести статистическое
            сравнение и ранжировать модели для выбора лучшей.
            """
            )
        
        analysis_data = stage7(analysis_data, lab_state)
        st.session_state["analysis_data"] = analysis_data

        # Этап 9: Выводы и рекомендации
        st.markdown("---")
        st.subheader("🎯 Этап 9. Выводы и рекомендации")
        st.caption("Комплексная оценка моделей, обоснование выбора лучшей модели, рекомендации по продакшену (Prophet vs SARIMAX, TBATS, обновление модели).")
        
        with st.expander("📚 Теория по выводам и рекомендациям", expanded=False):
            st.markdown(
            """
            **Комплексная оценка моделей:**
            
            Выбор лучшей модели должен учитывать несколько критериев:
            
            1. **Качество прогноза (метрики)**:
               - MAE, RMSE, MAPE, MASE — чем меньше, тем лучше
               - R² — чем больше, тем лучше
               - Сравнение на разных горизонтах (h=1, 7, 30)
            
            2. **Адекватность модели (статистические тесты)**:
               - Тест Льюнга-Бокса: p-value > 0.05 → остатки — белый шум
               - Тест Шапиро-Уилка: p-value > 0.05 → остатки нормальны
               - Тест Бройша-Пагана: p-value > 0.05 → гомоскедастичность
               - Хорошая модель должна проходить все тесты
            
            3. **Интерпретируемость**:
               - Классические модели (ARIMA, SARIMA) — высокая интерпретируемость
               - Машинное обучение (RandomForest) — низкая интерпретируемость
               - Выбор зависит от требований бизнеса и регуляций
            
            4. **Вычислительная сложность**:
               - Время обучения и прогнозирования
               - Требования к ресурсам (память, CPU)
               - Частота обновления модели в продакшене
            
            **Рекомендации по продакшену:**
            
            - **Prophet vs SARIMAX**:
              - Prophet: Множественная сезонность, выбросы, автоматическая обработка праздников
              - SARIMAX: Одна четкая сезонность, высокая интерпретируемость, контроль параметров
            
            - **TBATS**:
              - Используйте для сложной сезонности (нестандартные периоды)
              - Не нужен при простой сезонности (одна периодичность)
              - Требует много данных (минимум 2-3 сезона)
            
            - **Обновление модели**:
              - Простые модели (Naive, SES): ежедневно
              - Средние модели (ARIMA, LinearRegression): еженедельно
              - Сложные модели (SARIMA, TBATS, Prophet): ежемесячно
              - Мониторинг качества: переобучение при ухудшении метрик на 20%
            
            **Цель блока:** Предоставить комплексную оценку всех моделей, обосновать выбор
            лучшей модели и дать рекомендации по использованию в продакшене.
            """
            )
        
        analysis_data = stage9(analysis_data, lab_state)
        st.session_state["analysis_data"] = analysis_data

if __name__ == "__main__":
    main()


