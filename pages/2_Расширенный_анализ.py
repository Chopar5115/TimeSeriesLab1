"""
Вторая страница приложения: Расширенный анализ временных рядов
Реализует этапы 3.1-3.6:
- 3.1: Декомпозиция и анализ остатков
- 3.2: Feature Engineering
- 3.3: Многошаговое прогнозирование
- 3.4: Кросс-валидация
- 3.5: Преобразования и стационарность
- 3.6: Экспоненциальное сглаживание
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Импорт модулей анализа
from analysis.decomposition_analysis import (
    perform_decomposition,
    comprehensive_decomposition_analysis,
    find_optimal_seasonal_period,
    analyze_residuals_comprehensive,
    compare_decomposition_models,
    create_decomposition_plot,
    create_comprehensive_residuals_plot
)
from features.feature_engineering import (
    create_all_features,
    get_feature_statistics,
    calculate_lag_correlations,
    analyze_feature_importance_correlation,
    create_lag_correlation_plot,
    create_feature_importance_plot
)
from forecasting.forecasting_strategies import (
    compare_strategies,
    visualize_comparison
)
from forecasting.time_series_cv import (
    rolling_window_cv,
    expanding_window_cv,
    time_series_split_cv,
    compare_cv_schemes,
    visualize_cv_results,
    visualize_cv_comparison
)
from transformations.time_series_transformations import (
    apply_log_transform,
    apply_boxcox_transform,
    apply_differencing,
    check_stationarity,
    find_optimal_transformation_chain,
    inverse_boxcox_transform,
    inverse_differencing
)
from forecasting.exponential_smoothing_analysis import (
    analyze_exponential_smoothing,
    visualize_exponential_smoothing
)
from statsmodels.tsa.stattools import adfuller, kpss

# Конфигурация страницы
st.set_page_config(
    page_title="Расширенный анализ временных рядов",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Расширенный анализ временных рядов")
st.markdown("---")

# Проверка наличия данных
if st.session_state.df is None:
    st.warning("⚠️ Пожалуйста, загрузите данные на главной странице")
    st.info("👈 Перейдите на главную страницу и загрузите данные")
    st.stop()

# Получение данных
df = st.session_state.df_preprocessed if st.session_state.df_preprocessed is not None else st.session_state.df

# Выбор переменных (всегда показываем selectbox, используя сохраненные значения по умолчанию)
st.header("🎯 Выбор переменных")
col1, col2 = st.columns(2)

# Получаем список доступных столбцов
available_columns = df.columns.tolist()

# Определяем индекс по умолчанию для столбца даты
default_date_idx = 0
if 'date_column' in st.session_state and st.session_state.date_column in available_columns:
    default_date_idx = available_columns.index(st.session_state.date_column)

with col1:
    date_column = st.selectbox(
        "Столбец с датой/временем:",
        available_columns,
        index=default_date_idx,
        key="page2_date_column"
    )

# Определяем индекс по умолчанию для целевой переменной
available_target_columns = [col for col in available_columns if col != date_column]
default_target_idx = 0
if 'target_column' in st.session_state and st.session_state.target_column in available_target_columns:
    default_target_idx = available_target_columns.index(st.session_state.target_column)

with col2:
    target_column = st.selectbox(
        "Целевая переменная:",
        available_target_columns,
        index=default_target_idx,
        key="page2_target_column"
    )

# Сохраняем выбранные значения в session_state
st.session_state.date_column = date_column
st.session_state.target_column = target_column

# Преобразование даты
try:
    df[date_column] = pd.to_datetime(df[date_column], utc=True)
    # Если данные timezone-aware, конвертируем в naive datetime для совместимости
    if df[date_column].dt.tz is not None:
        df[date_column] = df[date_column].dt.tz_localize(None)
    df = df.sort_values(date_column).reset_index(drop=True)
    series = df.set_index(date_column)[target_column].dropna()
except Exception as e:
    st.error(f"❌ Ошибка обработки данных: {str(e)}")
    st.stop()

# Вкладки для каждого этапа
tabs = st.tabs([
    "3.1 Декомпозиция",
    "3.2 Feature Engineering",
    "3.3 Многошаговое прогнозирование",
    "3.4 Кросс-валидация",
    "3.5 Преобразования",
    "3.6 Экспоненциальное сглаживание"
])

# ========== ЭТАП 3.1: ДЕКОМПОЗИЦИЯ И АНАЛИЗ ОСТАТКОВ ==========
with tabs[0]:
    st.header("3.1. Углублённая декомпозиция и анализ остатков")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        decomp_period = st.number_input(
            "Период сезонности:",
            min_value=2,
            max_value=365,
            value=7,
            help="Период сезонности (7, 30, 365 и др.)"
        )
    
    with col2:
        decomp_model = st.selectbox(
            "Тип модели:",
            ["additive", "multiplicative"],
            format_func=lambda x: "Аддитивная" if x == "additive" else "Мультипликативная"
        )
    
    with col3:
        if st.button("🔍 Подобрать оптимальный период", use_container_width=True):
            with st.spinner("Подбор оптимального периода..."):
                try:
                    optimal_result = find_optimal_seasonal_period(
                        series,
                        candidate_periods=[7, 12, 24, 30, 52, 90, 365]
                    )
                    if 'error' not in optimal_result:
                        st.session_state.optimal_period = optimal_result['best_period']
                        st.session_state.optimal_model = optimal_result['best_model']
                        st.success(f"✅ Оптимальный период: {optimal_result['best_period']} ({optimal_result['best_model']})")
                        decomp_period = optimal_result['best_period']
                        decomp_model = optimal_result['best_model']
                except Exception as e:
                    st.error(f"❌ Ошибка: {str(e)}")
    
    if st.button("🧩 Выполнить декомпозицию", type="primary", use_container_width=True):
        with st.spinner("Выполняется декомпозиция..."):
            try:
                # Комплексный анализ декомпозиции
                decomp_results = comprehensive_decomposition_analysis(
                    series,
                    period=decomp_period,
                    model=decomp_model
                )
                
                if 'error' in decomp_results:
                    st.error(f"❌ {decomp_results['error']}")
                else:
                    st.session_state.decomp_results = decomp_results
                    st.success("✅ Декомпозиция завершена!")
            except Exception as e:
                st.error(f"❌ Ошибка: {str(e)}")
    
    # Отображение результатов декомпозиции
    if 'decomp_results' in st.session_state:
        results = st.session_state.decomp_results
        
        # Визуализация компонент
        st.subheader("📊 Визуализация компонент")
        decomp_plot = create_decomposition_plot(results['decomposition'])
        st.plotly_chart(decomp_plot, use_container_width=True)
        
        # Анализ остатков
        st.subheader("🔬 Анализ остатков")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📈 Комплексный анализ остатков", use_container_width=True):
                with st.spinner("Анализ остатков..."):
                    try:
                        residuals = results['decomposition']['resid']
                        resid_analysis = analyze_residuals_comprehensive(residuals)
                        st.session_state.resid_analysis = resid_analysis
                        st.success("✅ Анализ остатков завершён!")
                    except Exception as e:
                        st.error(f"❌ Ошибка: {str(e)}")
        
        with col2:
            if st.button("⚖️ Сравнить модели", use_container_width=True):
                with st.spinner("Сравнение моделей..."):
                    try:
                        comparison = compare_decomposition_models(
                            series,
                            period=decomp_period,
                            models=['additive', 'multiplicative']
                        )
                        st.session_state.decomp_comparison = comparison
                        if 'best_model' in comparison:
                            st.success(f"✅ Лучшая модель: {comparison['best_model']}")
                    except Exception as e:
                        st.error(f"❌ Ошибка: {str(e)}")
        
        # Результаты анализа остатков
        if 'resid_analysis' in st.session_state:
            resid_analysis = st.session_state.resid_analysis
            residuals = results['decomposition']['resid']
            
            # Общая оценка
            if 'overall_quality' in resid_analysis:
                quality = resid_analysis['overall_quality']
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Оценка качества", f"{quality['score']:.1f}%")
                with col2:
                    st.metric("Рейтинг", quality['rating'])
                with col3:
                    st.metric("Проверок пройдено", f"{quality['passed']}/{quality['total']}")
            
            # Визуализация остатков
            fig_resid = create_comprehensive_residuals_plot(resid_analysis, residuals)
            st.plotly_chart(fig_resid, use_container_width=True)
            
            # Детальная информация
            with st.expander("📋 Детальная информация о тестах"):
                # ADF тест
                if 'adf_test' in resid_analysis and 'error' not in resid_analysis['adf_test']:
                    adf = resid_analysis['adf_test']
                    st.write(f"**ADF тест:** p-value = {adf['p_value']:.4f}, {adf['interpretation']}")
                
                # KPSS тест
                if 'kpss_test' in resid_analysis and 'error' not in resid_analysis['kpss_test']:
                    kpss_test = resid_analysis['kpss_test']
                    st.write(f"**KPSS тест:** p-value = {kpss_test['p_value']:.4f}, {kpss_test['interpretation']}")
                
                # Ljung-Box тест
                if 'ljung_box_test' in resid_analysis and 'error' not in resid_analysis['ljung_box_test']:
                    lb = resid_analysis['ljung_box_test']
                    st.write(f"**Ljung-Box тест:** p-value = {lb['p_value']:.4f}, {lb['interpretation']}")
        
        # Сравнение моделей
        if 'decomp_comparison' in st.session_state:
            comparison = st.session_state.decomp_comparison
            st.subheader("⚖️ Сравнение моделей декомпозиции")
            
            col1, col2 = st.columns(2)
            for model in ['additive', 'multiplicative']:
                if model in comparison and 'error' not in comparison[model]:
                    with col1 if model == 'additive' else col2:
                        st.write(f"**{model.capitalize()} модель**")
                        if 'quality_score' in comparison[model]:
                            st.metric("Оценка качества", f"{comparison[model]['quality_score']:.2f}%")
                        if model == comparison.get('best_model'):
                            st.success("🏆 Лучшая модель")

# ========== ЭТАП 3.2: FEATURE ENGINEERING ==========
with tabs[1]:
    st.header("3.2. Расширенный feature engineering")
    
    col1, col2 = st.columns(2)
    
    with col1:
        target_lags = st.multiselect(
            "Лаги целевой переменной:",
            [1, 7, 30, 90],
            default=[1, 7, 30],
            help="Выберите лаги для создания признаков"
        )
        
        rolling_windows = st.multiselect(
            "Окна для скользящих статистик:",
            [7, 30, 90],
            default=[7, 30, 90]
        )
    
    with col2:
        include_temporal = st.checkbox("Временные признаки", value=True)
        include_volatility = st.checkbox("Признаки волатильности", value=True)
        include_holidays = st.checkbox("Праздничные метки", value=False)
    
    if st.button("🔧 Создать признаки", type="primary", use_container_width=True):
        with st.spinner("Создание признаков..."):
            try:
                df_features, features_info = create_all_features(
                    df.reset_index(),
                    target_column=target_column,
                    date_column=date_column,
                    target_lags=target_lags if target_lags else [1, 7, 30],
                    rolling_windows=rolling_windows if rolling_windows else [7, 30, 90],
                    include_temporal=include_temporal,
                    include_volatility=include_volatility,
                    include_holidays=include_holidays
                )
                
                st.session_state.engineered_features = df_features
                st.session_state.feature_engineering_info = features_info
                st.success(f"✅ Создано {features_info['total_features_created']} признаков!")
            except Exception as e:
                st.error(f"❌ Ошибка: {str(e)}")
    
    # Отображение результатов
    if 'engineered_features' in st.session_state and st.session_state.engineered_features is not None:
        df_features = st.session_state.engineered_features
        features_info = st.session_state.feature_engineering_info
        
        st.subheader("📊 Статистика признаков")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Всего признаков", features_info['total_features_created'])
        with col2:
            st.metric("Временных признаков", features_info.get('temporal', {}).get('total_created', 0))
        with col3:
            st.metric("Лаговых признаков", features_info.get('target_lags', {}).get('total_created', 0))
        
        # Визуализация корреляций лагов
        if 'target_lags' in features_info:
            st.subheader("📈 Корреляции лагов")
            try:
                lag_cols = [f"{target_column}_lag_{lag}" for lag in target_lags if f"{target_column}_lag_{lag}" in df_features.columns]
                if lag_cols:
                    # Сначала вычисляем корреляции
                    corr_df = calculate_lag_correlations(
                        df_features.dropna(subset=[target_column]),
                        target_column,
                        lag_cols
                    )
                    # Затем строим график
                    if not corr_df.empty:
                        fig_lag = create_lag_correlation_plot(corr_df)
                        if fig_lag:
                            st.plotly_chart(fig_lag, use_container_width=True)
                    else:
                        st.info("Недостаточно данных для расчета корреляций")
            except Exception as e:
                st.warning(f"Не удалось построить график корреляций: {str(e)}")
        
        # Важность признаков
        st.subheader("🎯 Важность признаков")
        try:
            # Получаем все числовые признаки кроме даты и целевой переменной
            all_feature_names = [col for col in df_features.columns 
                                if col not in [date_column, target_column] 
                                and pd.api.types.is_numeric_dtype(df_features[col])]
            
            if all_feature_names:
                # Сначала вычисляем важность признаков
                importance_df = analyze_feature_importance_correlation(
                    df_features,
                    target_column,
                    all_feature_names,
                    top_n=15
                )
                # Затем строим график
                if not importance_df.empty:
                    fig_importance = create_feature_importance_plot(importance_df)
                    if fig_importance:
                        st.plotly_chart(fig_importance, use_container_width=True)
                else:
                    st.info("Недостаточно данных для анализа важности")
            else:
                st.info("Нет признаков для анализа важности")
        except Exception as e:
            st.warning(f"Не удалось построить график важности: {str(e)}")
        
        # Просмотр данных
        with st.expander("👀 Просмотр созданных признаков"):
            st.dataframe(df_features.head(20), use_container_width=True)

# ========== ЭТАП 3.3: МНОГОШАГОВОЕ ПРОГНОЗИРОВАНИЕ ==========
with tabs[2]:
    st.header("3.3. Стратегии многошагового прогнозирования")
    
    # Разделение на train/test
    split_ratio = st.slider(
        "Доля обучающей выборки:",
        min_value=0.5,
        max_value=0.9,
        value=0.8,
        step=0.05
    )
    
    split_idx = int(len(series) * split_ratio)
    y_train = series.iloc[:split_idx].values
    y_test = series.iloc[split_idx:].values
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_type = st.selectbox(
            "Тип модели:",
            ["linear", "ridge"],
            help="Тип модели для прогнозирования"
        )
    
    with col2:
        max_lag = st.number_input(
            "Максимальный лаг:",
            min_value=5,
            max_value=50,
            value=10
        )
    
    recursive_steps = st.number_input(
        "Шаги для рекурсивной части (гибридная стратегия):",
        min_value=1,
        max_value=20,
        value=5
    )
    
    if st.button("🚀 Сравнить стратегии", type="primary", use_container_width=True):
        with st.spinner("Сравнение стратегий..."):
            try:
                results = compare_strategies(
                    y_train=y_train,
                    y_test=y_test,
                    model_type=model_type,
                    max_lag=max_lag,
                    recursive_steps=recursive_steps
                )
                
                st.session_state.forecasting_strategies = results
                st.success("✅ Сравнение завершено!")
            except Exception as e:
                st.error(f"❌ Ошибка: {str(e)}")
    
    # Отображение результатов
    if 'forecasting_strategies' in st.session_state:
        results = st.session_state.forecasting_strategies
        
        # Визуализация
        st.subheader("📊 Визуализация сравнения")
        try:
            figures = visualize_comparison(results, y_test, y_train)
            
            if 'forecasts' in figures:
                st.plotly_chart(figures['forecasts'], use_container_width=True)
            
            if 'metrics' in figures:
                st.plotly_chart(figures['metrics'], use_container_width=True)
            
            if 'accumulation' in figures:
                st.plotly_chart(figures['accumulation'], use_container_width=True)
        except Exception as e:
            st.warning(f"Ошибка визуализации: {str(e)}")
        
        # Таблица метрик
        st.subheader("📈 Метрики по стратегиям")
        metrics_data = []
        for strategy_name, strategy_results in results.items():
            if 'error' not in strategy_results and 'overall_metrics' in strategy_results:
                metrics = strategy_results['overall_metrics']
                metrics_data.append({
                    'Стратегия': strategy_name.capitalize(),
                    'MAE': f"{metrics['MAE']:.4f}",
                    'RMSE': f"{metrics['RMSE']:.4f}",
                    'Время обучения (с)': f"{strategy_results.get('training_time', 0):.4f}",
                    'Время прогноза (с)': f"{strategy_results.get('forecasting_time', 0):.4f}"
                })
        
        if metrics_data:
            st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)

# ========== ЭТАП 3.4: КРОСС-ВАЛИДАЦИЯ ==========
with tabs[3]:
    st.header("3.4. Кросс-валидация для временных рядов")
    
    y_full = series.values
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        train_size = st.number_input(
            "Размер обучающей выборки:",
            min_value=50,
            max_value=len(y_full) // 2,
            value=max(50, min(100, len(y_full) // 3))
        )
    
    with col2:
        test_size = st.number_input(
            "Размер тестовой выборки:",
            min_value=10,
            max_value=50,
            value=20
        )
    
    with col3:
        n_splits = st.number_input(
            "Количество фолдов:",
            min_value=3,
            max_value=10,
            value=5
        )
    
    cv_schemes = st.multiselect(
        "Схемы кросс-валидации:",
        ["rolling_window", "expanding_window", "time_series_split"],
        default=["rolling_window", "expanding_window"]
    )
    
    if st.button("🔄 Запустить кросс-валидацию", type="primary", use_container_width=True):
        with st.spinner("Выполняется кросс-валидация..."):
            try:
                cv_results = {}
                
                if "rolling_window" in cv_schemes:
                    cv_results['rolling_window'] = rolling_window_cv(
                        y=y_full,
                        model_type='linear',
                        train_size=train_size,
                        test_size=test_size,
                        n_splits=n_splits
                    )
                
                if "expanding_window" in cv_schemes:
                    cv_results['expanding_window'] = expanding_window_cv(
                        y=y_full,
                        model_type='linear',
                        initial_train_size=train_size,
                        test_size=test_size,
                        n_splits=n_splits
                    )
                
                if "time_series_split" in cv_schemes:
                    cv_results['time_series_split'] = time_series_split_cv(
                        y=y_full,
                        model_type='linear',
                        n_splits=n_splits,
                        test_size=test_size
                    )
                
                st.session_state.cv_results = cv_results
                st.success("✅ Кросс-валидация завершена!")
            except Exception as e:
                st.error(f"❌ Ошибка: {str(e)}")
    
    # Отображение результатов
    if 'cv_results' in st.session_state:
        cv_results = st.session_state.cv_results
        
        # Визуализация для каждой схемы
        for scheme_name, results in cv_results.items():
            if 'error' in results:
                st.error(f"Ошибка в схеме {scheme_name}: {results['error']}")
                continue
            
            st.subheader(f"📊 {scheme_name.replace('_', ' ').title()}")
            
            # Метрики
            if 'mean_scores' in results:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Средний MAE", f"{results['mean_scores']['mae']:.4f}")
                with col2:
                    st.metric("Средний RMSE", f"{results['mean_scores']['rmse']:.4f}")
                with col3:
                    st.metric("Средний MAPE", f"{results['mean_scores']['mape']:.2f}%")
            
            # Визуализация
            try:
                fig_cv = visualize_cv_results(results, y_full)
                st.plotly_chart(fig_cv, use_container_width=True)
            except Exception as e:
                st.warning(f"Ошибка визуализации: {str(e)}")
        
        # Сравнение схем
        if len(cv_results) > 1:
            st.subheader("⚖️ Сравнение схем кросс-валидации")
            try:
                # Передаем cv_results напрямую в visualize_cv_comparison
                fig_comp = visualize_cv_comparison(cv_results, y_full)
                st.plotly_chart(fig_comp, use_container_width=True)
                
                # Таблица сравнения
                st.subheader("📊 Таблица сравнения метрик")
                comparison_data = []
                for scheme_name, results in cv_results.items():
                    if 'error' not in results and 'mean_scores' in results:
                        scheme_names = {
                            'rolling_window': 'Скользящее окно',
                            'expanding_window': 'Расширяющееся окно',
                            'time_series_split': 'TimeSeriesSplit'
                        }
                        comparison_data.append({
                            'Схема': scheme_names.get(scheme_name, scheme_name),
                            'Средний MAE': f"{results['mean_scores']['mae']:.4f}",
                            'Средний RMSE': f"{results['mean_scores']['rmse']:.4f}",
                            'Средний MAPE': f"{results['mean_scores']['mape']:.2f}%",
                            'Std MAE': f"{results['std_scores']['mae']:.4f}",
                            'Std RMSE': f"{results['std_scores']['rmse']:.4f}",
                            'Количество фолдов': results.get('n_splits', 0)
                        })
                
                if comparison_data:
                    st.dataframe(pd.DataFrame(comparison_data), use_container_width=True)
            except Exception as e:
                st.warning(f"Ошибка сравнения: {str(e)}")
                import traceback
                st.error(traceback.format_exc())

# ========== ЭТАП 3.5: ПРЕОБРАЗОВАНИЯ И СТАЦИОНАРНОСТЬ ==========
with tabs[4]:
    st.header("3.5. Приведение к стационарности и преобразования")
    
    # Проверка исходной стационарности
    st.subheader("📊 Исходный ряд")
    original_stationarity = check_stationarity(series)
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**ADF тест:**")
        st.write(f"- p-value: {original_stationarity['adf']['p_value']:.4f}")
        st.write(f"- Стационарен: {'✅' if original_stationarity['adf']['is_stationary'] else '❌'}")
    
    with col2:
        st.write("**KPSS тест:**")
        st.write(f"- p-value: {original_stationarity['kpss']['p_value']:.4f}")
        st.write(f"- Стационарен: {'✅' if original_stationarity['kpss']['is_stationary'] else '❌'}")
    
    st.write(f"**Вывод:** {original_stationarity['conclusion']}")
    
    # Преобразования
    st.subheader("🔧 Преобразования")
    
    transformation_type = st.selectbox(
        "Тип преобразования:",
        ["Лог-трансформация", "Box-Cox", "Дифференцирование", "Оптимальная цепочка"]
    )
    
    transformed_series = None
    transform_info = {}
    
    if transformation_type == "Лог-трансформация":
        if st.button("📈 Применить лог-трансформацию", use_container_width=True):
            with st.spinner("Применение лог-трансформации..."):
                try:
                    if (series > 0).all():
                        transformed_series, transform_info = apply_log_transform(series)
                        st.session_state.transformed_series = transformed_series
                        st.session_state.transform_info = transform_info
                        st.success("✅ Лог-трансформация применена!")
                    else:
                        st.error("❌ Лог-трансформация требует положительных значений")
                except Exception as e:
                    st.error(f"❌ Ошибка: {str(e)}")
    
    elif transformation_type == "Box-Cox":
        if st.button("📊 Применить Box-Cox", use_container_width=True):
            with st.spinner("Применение Box-Cox..."):
                try:
                    if (series > 0).all():
                        transformed_series, lambda_val, transform_info = apply_boxcox_transform(series)
                        st.session_state.transformed_series = transformed_series
                        st.session_state.transform_lambda = lambda_val
                        st.session_state.transform_info = transform_info
                        st.success(f"✅ Box-Cox применён (λ = {lambda_val:.4f})!")
                    else:
                        st.error("❌ Box-Cox требует положительных значений")
                except Exception as e:
                    st.error(f"❌ Ошибка: {str(e)}")
    
    elif transformation_type == "Дифференцирование":
        col1, col2 = st.columns(2)
        with col1:
            diff_order = st.number_input("Порядок дифференцирования:", min_value=1, max_value=3, value=1)
        with col2:
            seasonal_diff = st.checkbox("Сезонное дифференцирование")
            if seasonal_diff:
                seasonal_period = st.number_input("Период сезонности:", min_value=2, max_value=365, value=7)
            else:
                seasonal_period = None
        
        if st.button("📉 Применить дифференцирование", use_container_width=True):
            with st.spinner("Применение дифференцирования..."):
                try:
                    transformed_series, _ = apply_differencing(series, order=diff_order)
                    if seasonal_diff and seasonal_period:
                        transformed_series, _ = apply_differencing(transformed_series, order=1, seasonal_period=seasonal_period)
                    st.session_state.transformed_series = transformed_series
                    st.success("✅ Дифференцирование применено!")
                except Exception as e:
                    st.error(f"❌ Ошибка: {str(e)}")
    
    elif transformation_type == "Оптимальная цепочка":
        seasonal_period_opt = st.number_input(
            "Период сезонности (для оптимальной цепочки):",
            min_value=2,
            max_value=365,
            value=7
        )
        
        if st.button("🎯 Найти оптимальную цепочку", use_container_width=True):
            with st.spinner("Поиск оптимальной цепочки..."):
                try:
                    optimal_chain = find_optimal_transformation_chain(
                        series,
                        seasonal_period=seasonal_period_opt if seasonal_period_opt > 0 else None
                    )
                    st.session_state.optimal_chain = optimal_chain
                    st.success("✅ Оптимальная цепочка найдена!")
                except Exception as e:
                    st.error(f"❌ Ошибка: {str(e)}")
    
    # Отображение результатов преобразований
    if 'transformed_series' in st.session_state:
        transformed_series = st.session_state.transformed_series
        
        # Визуализация
        st.subheader("📈 Сравнение исходного и преобразованного ряда")
        fig_compare = go.Figure()
        
        fig_compare.add_trace(go.Scatter(
            x=series.index,
            y=series.values,
            mode='lines',
            name='Исходный ряд',
            line=dict(color='blue')
        ))
        
        fig_compare.add_trace(go.Scatter(
            x=transformed_series.index,
            y=transformed_series.values,
            mode='lines',
            name='Преобразованный ряд',
            line=dict(color='red')
        ))
        
        fig_compare.update_layout(
            title="Сравнение рядов",
            xaxis_title="Дата",
            yaxis_title="Значение",
            height=400
        )
        st.plotly_chart(fig_compare, use_container_width=True)
        
        # Проверка стационарности после преобразования
        st.subheader("🔬 Стационарность после преобразования")
        transformed_stationarity = check_stationarity(transformed_series)
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("**ADF тест:**")
            st.write(f"- p-value: {transformed_stationarity['adf']['p_value']:.4f}")
            st.write(f"- Стационарен: {'✅' if transformed_stationarity['adf']['is_stationary'] else '❌'}")
        
        with col2:
            st.write("**KPSS тест:**")
            st.write(f"- p-value: {transformed_stationarity['kpss']['p_value']:.4f}")
            st.write(f"- Стационарен: {'✅' if transformed_stationarity['kpss']['is_stationary'] else '❌'}")
        
        st.write(f"**Вывод:** {transformed_stationarity['conclusion']}")
    
    # Оптимальная цепочка
    if 'optimal_chain' in st.session_state:
        optimal_chain = st.session_state.optimal_chain
        
        st.subheader("🎯 Результаты поиска оптимальной цепочки")
        
        if 'best_chain' in optimal_chain:
            best = optimal_chain['best_chain']
            st.write(f"**Лучшая цепочка:** {', '.join(best['chain'])}")
            st.write(f"**Стационарность:** {'✅' if best['stationarity']['is_stationary'] else '❌'}")
            
            # Визуализация лучшей цепочки
            if 'series' in best:
                fig_best = go.Figure()
                fig_best.add_trace(go.Scatter(
                    x=best['series'].index,
                    y=best['series'].values,
                    mode='lines',
                    name='Преобразованный ряд',
                    line=dict(color='green')
                ))
                fig_best.update_layout(
                    title="Ряд после оптимальной цепочки преобразований",
                    height=400
                )
                st.plotly_chart(fig_best, use_container_width=True)

# ========== ЭТАП 3.6: ЭКСПОНЕНЦИАЛЬНОЕ СГЛАЖИВАНИЕ ==========
with tabs[5]:
    st.header("3.6. Модели экспоненциального сглаживания")
    
    # Разделение на train/test
    split_ratio_es = st.slider(
        "Доля обучающей выборки:",
        min_value=0.5,
        max_value=0.9,
        value=0.8,
        step=0.05,
        key="es_split"
    )
    
    split_idx_es = int(len(series) * split_ratio_es)
    y_train_es = series.iloc[:split_idx_es]
    y_test_es = series.iloc[split_idx_es:]
    
    h = st.number_input(
        "Горизонт прогнозирования:",
        min_value=1,
        max_value=len(y_test_es),
        value=min(20, len(y_test_es))
    )
    
    seasonal_periods_es = st.number_input(
        "Период сезонности (опционально):",
        min_value=0,
        max_value=365,
        value=0,
        help="0 = без сезонности"
    )
    
    if st.button("📈 Анализ экспоненциального сглаживания", type="primary", use_container_width=True):
        with st.spinner("Обучение моделей..."):
            try:
                results_es = analyze_exponential_smoothing(
                    y_train=y_train_es,
                    y_test=y_test_es,
                    h=h,
                    seasonal_periods=seasonal_periods_es if seasonal_periods_es > 0 else None
                )
                
                st.session_state.es_results = results_es
                st.success("✅ Анализ завершён!")
            except Exception as e:
                st.error(f"❌ Ошибка: {str(e)}")
    
    # Отображение результатов
    if 'es_results' in st.session_state:
        results_es = st.session_state.es_results
        
        # Визуализация
        st.subheader("📊 Визуализация моделей")
        try:
            figures_es = visualize_exponential_smoothing(results_es, y_train_es, y_test_es)
            
            if 'forecasts' in figures_es:
                st.plotly_chart(figures_es['forecasts'], use_container_width=True)
            
            if 'residuals' in figures_es:
                st.plotly_chart(figures_es['residuals'], use_container_width=True)
            
            if 'qq_plots' in figures_es:
                st.plotly_chart(figures_es['qq_plots'], use_container_width=True)
        except Exception as e:
            st.warning(f"Ошибка визуализации: {str(e)}")
        
        # Сравнение моделей
        st.subheader("⚖️ Сравнение моделей")
        models_comparison = []
        
        for model_name in ['SES', 'Holt_Add', 'Holt_Mul', 'Naive']:
            if model_name in results_es and 'error' not in results_es[model_name]:
                if 'metrics' in results_es[model_name]:
                    metrics = results_es[model_name]['metrics']
                    models_comparison.append({
                        'Модель': model_name,
                        'MAE': f"{metrics.get('MAE', 0):.4f}",
                        'RMSE': f"{metrics.get('RMSE', 0):.4f}",
                        'MAPE': f"{metrics.get('MAPE', 0):.2f}%"
                    })
        
        if models_comparison:
            st.dataframe(pd.DataFrame(models_comparison), use_container_width=True)
        
        # Диагностика для каждой модели
        st.subheader("🔬 Диагностика моделей")
        
        for model_name in ['SES', 'Holt_Add', 'Holt_Mul']:
            if model_name in results_es and 'error' not in results_es[model_name]:
                with st.expander(f"📋 {model_name}"):
                    model_results = results_es[model_name]
                    
                    # Параметры модели
                    if 'params' in model_results:
                        st.write("**Параметры:**")
                        params = model_results['params']
                        col1, col2 = st.columns(2)
                        with col1:
                            if 'smoothing_level' in params:
                                st.write(f"- Уровень сглаживания: {params['smoothing_level']:.4f}")
                            if 'smoothing_trend' in params:
                                st.write(f"- Тренд сглаживания: {params['smoothing_trend']:.4f}")
                        with col2:
                            if 'AIC' in params:
                                st.write(f"- AIC: {params['AIC']:.2f}")
                            if 'BIC' in params:
                                st.write(f"- BIC: {params['BIC']:.2f}")
                    
                    # Тесты остатков
                    if 'ljung_box' in model_results:
                        lb = model_results['ljung_box']
                        st.write(f"**Ljung-Box тест:** p-value = {lb.get('p_value', 0):.4f}")
                        if lb.get('p_value', 0) > 0.05:
                            st.success("✅ Остатки не имеют автокорреляции")
                        else:
                            st.warning("⚠️ Обнаружена автокорреляция в остатках")
                    
                    if 'shapiro_wilk' in model_results:
                        sw = model_results['shapiro_wilk']
                        st.write(f"**Shapiro-Wilk тест:** p-value = {sw.get('p_value', 0):.4f}")
                        if sw.get('p_value', 0) > 0.05:
                            st.success("✅ Остатки нормально распределены")
                        else:
                            st.warning("⚠️ Остатки не нормально распределены")

st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
    Расширенный анализ временных рядов | © 2025
    </div>
    """,
    unsafe_allow_html=True
)

