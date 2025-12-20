# app.py - Полное приложение для Лабораторного практикума №4

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
import warnings
import sys
import os

# Добавляем текущую директорию в путь ДО импорта модулей
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings('ignore')

# Теперь импортируем модули
# ============================================================
# ИМПОРТ МОДУЛЕЙ
# ============================================================
try:
    from feature_engineering import show_feature_engineering_ui, _display_feature_engineering_results, create_time_series_features
    FEATURE_ENGINEERING_ENABLED = True
    print("✅ Модуль feature_engineering загружен")
except ImportError as e:
    FEATURE_ENGINEERING_ENABLED = False
    print(f"❌ Ошибка загрузки feature_engineering: {e}")

try:
    from validation_module import show_validation_interface
    VALIDATION_MODULE_ENABLED = True
    print("✅ Модуль validation_module загружен")
except ImportError as e:
    VALIDATION_MODULE_ENABLED = False
    print(f"❌ Ошибка загрузки validation_module: {e}")

try:
    from modeling_module import show_modeling_interface
    MODELING_MODULE_ENABLED = True
except ImportError as e:
    MODELING_MODULE_ENABLED = False
    print(f"❌ Ошибка загрузки modeling_module: {e}")

try:
    from forecasting_strategies import show_forecasting_strategies_interface
    FORECASTING_MODULE_ENABLED = True
except ImportError as e:
    FORECASTING_MODULE_ENABLED = False
    print(f"❌ Ошибка загрузки forecasting_strategies: {e}")

try:
    from advanced_modeling import show_advanced_modeling_interface
    ADVANCED_MODELING_ENABLED = True
except ImportError as e:
    ADVANCED_MODELING_ENABLED = False
    print(f"❌ Ошибка загрузки advanced_modeling: {e}")

try:
    from diagnostics_module import show_model_diagnostics_interface
    DIAGNOSTICS_MODULE_ENABLED = True
except ImportError as e:
    DIAGNOSTICS_MODULE_ENABLED = False
    print(f"❌ Ошибка загрузки diagnostics_module: {e}")

try:
    from model_evaluation_module import show_model_evaluation
    MODEL_EVALUATION_ENABLED = True
    print("✅ Модуль model_evaluation_module загружен")
except ImportError as e:
    MODEL_EVALUATION_ENABLED = False
    print(f"❌ Ошибка загрузки model_evaluation_module: {e}")

try:
    from advanced_techniques import show_advanced_techniques_interface
    ADVANCED_TECHNIQUES_ENABLED = True
    print("✅ Модуль advanced_techniques загружен")
except ImportError as e:
    ADVANCED_TECHNIQUES_ENABLED = False
    print(f"❌ Ошибка загрузки advanced_techniques: {e}")

try:
    from final_analysis_module import show_final_analysis
    FINAL_ANALYSIS_ENABLED = True
    print("✅ Модуль final_analysis_module загружен")
except ImportError as e:
    FINAL_ANALYSIS_ENABLED = False
    print(f"❌ Ошибка загрузки final_analysis_module: {e}")


warnings.filterwarnings('ignore')

# Настройка страницы
st.set_page_config(
    page_title="🧪 Лабораторный практикум №4",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Заголовок приложения
st.title("🧪 Лабораторный практикум №4")

# Отладочная информация
print("=" * 50)
print("🔄 Запуск приложения...")


# ============================================================
# БОКОВАЯ ПАНЕЛЬ - ЗАГРУЗКА ФАЙЛА
# ============================================================
with st.sidebar:
    st.header("📁 Загрузка данных")
    
    # Если данные уже загружены, показываем информацию о текущем файле
    if 'df' in st.session_state:
        st.info(f"📂 Текущий файл: {st.session_state.get('file_name', 'Неизвестно')}")
        st.info(f"📊 Записей: {len(st.session_state.df):,}")
        
        # Кнопка для загрузки нового файла
        if st.button("🔄 Загрузить другой файл", type="secondary"):
            # Очищаем состояние
            for key in ['df', 'file_name', 'df_features', 'feature_info', 
                       'feature_engineering_completed', 'split_data']:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()
    
    else:
        # Если данных еще нет, показываем загрузчик
        uploaded_file = st.file_uploader(
            "Прикрепите файл с временным рядом",
            type=['csv', 'parquet', 'xlsx', 'xls']
        )
        
        if uploaded_file is not None:
            print(f"📁 Загружен файл: {uploaded_file.name}")
            file_extension = uploaded_file.name.split('.')[-1].lower()
            
            try:
                if file_extension == 'csv':
                    df = pd.read_csv(uploaded_file)
                elif file_extension == 'parquet':
                    df = pd.read_parquet(uploaded_file)
                elif file_extension in ['xlsx', 'xls']:
                    df = pd.read_excel(uploaded_file)
                else:
                    st.error("Неподдерживаемый формат файла")
                    st.stop()
                
                st.success(f"✅ Файл загружен: {uploaded_file.name}")
                st.session_state.df = df
                st.session_state.file_name = uploaded_file.name
                
                # Сбрасываем состояние инжиниринга при загрузке нового файла
                for key in ['df_features', 'feature_info', 'feature_engineering_completed', 'split_data']:
                    if key in st.session_state:
                        del st.session_state[key]
                        print(f"🗑️  Удалено из session_state: {key}")
                
            except Exception as e:
                st.error(f"Ошибка при чтении файла: {str(e)}")
                st.stop()

# ============================================================
# ОСНОВНОЕ СОДЕРЖИМОЕ
# ============================================================
if 'df' in st.session_state:
    df = st.session_state.df
    print(f"📊 Данные в session_state: {len(df)} строк, {len(df.columns)} колонок")
    
    # ============================================================
    # ОБЩАЯ ИНФОРМАЦИЯ О ДАННЫХ (всегда показывается первая)
    # ============================================================
    st.header("📊 Обзор загруженных данных")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Всего записей", f"{len(df):,}")
    
    with col2:
        st.metric("Всего столбцов", len(df.columns))
    
    # Выбор столбца с датой и целевой переменной
    st.markdown("---")
    col_date, col_target = st.columns(2)
    
    with col_date:
        date_candidates = []
        for col in df.columns:
            try:
                pd.to_datetime(df[col].head(100), utc=True)
                date_candidates.append(col)
            except:
                continue
        
        if not date_candidates:
            date_candidates = df.columns.tolist()
        
        date_col = st.selectbox(
            "Выберите столбец с датой",
            options=date_candidates,
            index=0,
            key="date_selector"
        )
    
    with col_target:
        available_columns = [col for col in df.columns if col != date_col]
        
        if not available_columns:
            st.error("Нет доступных столбцов для анализа")
            st.stop()
        
        target_col = st.selectbox(
            "Выберите целевую переменную",
            options=available_columns,
            index=0,
            key="target_selector"
        )
    
    print(f"📅 Выбрана дата: {date_col}")
    print(f"🎯 Выбрана цель: {target_col}")
    
    # Преобразуем дату с обработкой временных зон
    try:
        df[date_col] = pd.to_datetime(df[date_col], utc=True)
        
        if hasattr(df[date_col].dt, 'tz') and df[date_col].dt.tz is not None:
            df[date_col] = df[date_col].dt.tz_convert(None)
        
        with col3:
            start_date = df[date_col].min()
            if hasattr(start_date, 'date'):
                start_date = start_date.date()
            st.metric("Период начала", str(start_date))
        
        with col4:
            end_date = df[date_col].max()
            if hasattr(end_date, 'date'):
                end_date = end_date.date()
            st.metric("Период конца", str(end_date))
            
    except Exception as e:
        st.error(f"Не удалось преобразовать столбец '{date_col}' в дату: {str(e)}")
        st.stop()
    
    with col5:
        missing_total = df.isnull().sum().sum()
        st.metric("Пропуски в переменных", f"{missing_total:,}")
    
    # 2. СТАТИСТИКА ПО ВСЕМ ДАННЫМ
    st.markdown("---")
    st.header("📈 Статистика по всем переменным")
    
    stats_data = []
    for col in df.columns:
        if col == date_col:
            continue
            
        col_stats = {
            'Переменная': col,
            'Тип данных': str(df[col].dtype),
            'Уникальных значений': df[col].nunique(),
            'Пропусков': df[col].isnull().sum(),
            'Процент пропусков': f"{(df[col].isnull().sum() / len(df)) * 100:.2f}%"
        }
        
        if pd.api.types.is_numeric_dtype(df[col]):
            col_stats.update({
                'Среднее': f"{df[col].mean():.4f}",
                'Медиана': f"{df[col].median():.4f}",
                'Стандартное отклонение': f"{df[col].std():.4f}",
                'Минимум': f"{df[col].min():.4f}",
                'Максимум': f"{df[col].max():.4f}",
                'Сумма': f"{df[col].sum():.4f}",
                'Ассиметрия': f"{df[col].skew():.4f}",
                'Эксцесс': f"{df[col].kurtosis():.4f}"
            })
        else:
            for stat in ['Среднее', 'Медиана', 'Стандартное отклонение', 'Минимум', 'Максимум', 'Сумма', 'Ассиметрия', 'Эксцесс']:
                col_stats[stat] = 'N/A'
        
        stats_data.append(col_stats)
    
    stats_df = pd.DataFrame(stats_data)
    st.dataframe(stats_df, width='stretch', height=min(400, len(stats_df) * 35 + 100))
    
    # 3. ВИЗУАЛИЗАЦИЯ ВРЕМЕННОГО РЯДА
    st.markdown("---")
    st.header(f"📊 Визуализация временного ряда: {target_col}")
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df[date_col],
        y=df[target_col],
        mode='lines',
        name=target_col,
        line=dict(width=2, color='blue'),
        connectgaps=True
    ))
    
    fig.update_layout(
        xaxis_title=date_col,
        yaxis_title=target_col,
        hovermode='x unified',
        height=500,
        template='plotly_white',
        showlegend=True,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='LightGrey')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='LightGrey')
    
    st.plotly_chart(fig, width='stretch')
    
    # Проверяем состояние session state
    print("📋 Состояние session state после загрузки:")
    for key in st.session_state.keys():
        print(f"  - {key}: {type(st.session_state[key])}")

    # ============================================================
    # ЭТАП 1: ИНЖИНИРИНГ ПРИЗНАКОВ
    # ============================================================
    if FEATURE_ENGINEERING_ENABLED:
        st.markdown("---")
        st.header("🔧 Этап 1: Инжиниринг признаков")
        
        # Проверяем, выполнен ли уже инжиниринг
        print(f"🔍 Проверка состояния инжиниринга:")
        print(f"  - df_features в session_state: {'df_features' in st.session_state}")
        print(f"  - feature_info в session_state: {'feature_info' in st.session_state}")
        
        # Часть 1: Если инжиниринг уже выполнен - показываем результаты
        if 'df_features' in st.session_state and 'feature_info' in st.session_state:
            print("🎯 Инжиниринг уже выполнен, показываем результаты")
            st.success("✅ Инжиниринг признаков выполнен!")
            
            feature_info = st.session_state.feature_info
            df_features = st.session_state.df_features
            
            # ОБЩАЯ ИНФОРМАЦИЯ О ПРИЗНАКАХ - показываем всегда
            st.subheader("📊 Общая информация о созданных признаках")
            
            info_col1, info_col2, info_col3, info_col4 = st.columns(4)
            
            with info_col1:
                st.metric("Исходных признаков", len(feature_info.get('original_features', [])))
            
            with info_col2:
                st.metric("Созданных признаков", len(feature_info.get('created_features', [])))
            
            with info_col3:
                st.metric("Всего признаков", feature_info.get('total_features', 0))
            
            with info_col4:
                st.metric("Записей", len(df_features))
            
            # Табы для детализации
            st.markdown("---")
            tab1, tab2, tab3 = st.tabs(["🗂️ Категории признаков", "🔍 Анализ признаков", "👀 Просмотр данных"])
            
            with tab1:
                # Статистика по категориям признаков
                if 'feature_categories' in feature_info:
                    category_stats = []
                    for category, features in feature_info['feature_categories'].items():
                        existing_features = [f for f in features if f in df_features.columns]
                        if existing_features:
                            category_stats.append({
                                'Категория': category,
                                'Количество признаков': len(existing_features),
                                'Примеры': ', '.join(existing_features[:3]) + ('...' if len(existing_features) > 3 else '')
                            })
                    
                    if category_stats:
                        st.dataframe(pd.DataFrame(category_stats), width='stretch')
            
            with tab2:
                # Детальный анализ признаков
                _display_feature_engineering_results(
                    df_features, 
                    feature_info,
                    date_col,
                    target_col
                )
            
            with tab3:
                # Просмотр данных с признаками
                # Отображаем только числовые столбцы для избежания ошибок с объектными типами
                display_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
                if display_cols:
                    st.dataframe(df_features[display_cols].head(20), width='stretch', height=500)
                else:
                    st.warning("⚠️ Нет числовых признаков для отображения")
                
                st.subheader("📊 Статистика данных с признаками")
                numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
                if numeric_cols:
                    st.dataframe(df_features[numeric_cols].describe(), width='stretch')
            
            # Кнопка для повторного запуска инжиниринга
            st.markdown("---")
            if st.button("🔄 Запустить инжиниринг признаков заново", type="secondary"):
                print("🔄 Пользователь нажал 'Заново'")
                del st.session_state.df_features
                del st.session_state.feature_info
                if 'feature_engineering_completed' in st.session_state:
                    del st.session_state.feature_engineering_completed
                st.rerun()
        
        # Часть 2: Если инжиниринг еще не выполнен - показываем интерфейс
        else:
            print("🛠️ Инжиниринг еще не выполнен, показываем интерфейс")
            
            st.info("ℹ️ В этом этапе будут созданы дополнительные признаки для улучшения качества моделей временных рядов.")
            
            # Показываем настройки
            col1, col2 = st.columns(2)
            with col1:
                apply_transformations = st.checkbox("Применить трансформации к целевой переменной", value=True)
                st.caption("Логарифм (если y > 0) и преобразование Бокса-Кокса")
            
            with col2:
                include_fourier = st.checkbox("Добавить Фурье-признаки", value=True)
                st.caption("Сезонные компоненты (недельная и месячная)")
            
            # Информация о том, какие признаки будут созданы
            with st.expander("📋 Какие признаки будут созданы?", expanded=True):
                st.markdown("""
                ### 📊 Будут созданы следующие типы признаков:
                
                1. **Лаги целевой переменной** - значения на предыдущих временных шагах (1, 2, 3, 7, 14, 30 дней)
                2. **Скользящие статистики** - среднее, стандартное отклонение, минимум, максимум, медиана за окна (7, 14, 30 дней)
                3. **Экспоненциальное сглаживание** - сглаженные значения с разными коэффициентами (0.3, 0.5, 0.7)
                4. **Временные признаки** - день недели, месяц, год, квартал, день месяца
                5. **Цикличные признаки** - синус и косинус для месяца и дня недели
                6. **Фурье-компоненты** - сезонные паттерны (только если выбрана опция)
                7. **Трансформации** - логарифм и преобразование Бокса-Кокса (только если выбрана опция)
                """)
            
            # Кнопка для создания признаков
            st.markdown("---")
            if st.button("🚀 Создать признаки", type="primary", use_container_width=True):
                print("🚀 Пользователь нажал 'Создать признаки'")
                with st.spinner("Создание признаков..."):
                    try:
                        print("🛠️ Вызов create_time_series_features...")
                        # Создаем признаки
                        df_features, feature_info = create_time_series_features(
                            df, 
                            date_col, 
                            target_col,
                            apply_transformations=apply_transformations,
                            include_fourier=include_fourier
                        )
                        
                        print(f"✅ Признаки созданы успешно!")
                        print(f"   - Размер df_features: {df_features.shape}")
                        print(f"   - Создано признаков: {len(feature_info['created_features'])}")
                        
                        # Сохраняем в session state
                        st.session_state.df_features = df_features
                        st.session_state.feature_info = feature_info
                        
                        st.success(f"✅ Создано {len(feature_info['created_features'])} признаков!")
                        
                        # Используем rerun для сохранения состояния
                        print("🔄 Запуск rerun...")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Ошибка при создании признаков: {str(e)}")
                        print(f"❌ Ошибка: {str(e)}")
    else:
        st.markdown("---")
        st.warning("""
        ⚠️ Модуль инжиниринга признаков не загружен. 
        Убедитесь, что файл feature_engineering.py находится в той же папке.
        """)

    # ============================================================
    # ЭТАП 2: ВАЛИДАЦИЯ И РАЗБИЕНИЕ ДАННЫХ
    # ============================================================
    # Показываем этап 2 только если инжиниринг признаков был выполнен
    if 'df_features' in st.session_state:
        st.markdown("---")
        st.header("📊 Этап 2: Валидация и разбиение данных")
        print("📊 Отображаем этап 2 (валидация)")
        
        if VALIDATION_MODULE_ENABLED:
            # Просто вызываем функцию - она сама обработает логику
            show_validation_interface(df, date_col, target_col)
        else:
            st.warning("""
            ⚠️ Модуль валидации не загружен. 
            Убедитесь, что файл validation_module.py находится в той же папке.
            """)
    else:
        # Показываем сообщение, что нужно сначала выполнить инжиниринг
        st.markdown("---")
        st.header("📊 Этап 2: Валидация и разбиение данных")
        st.info("ℹ️ Для доступа к этому этапу сначала выполните инжиниринг признаков в Этапе 1")


    # ============================================================
    # ЭТАП 3: ПОДБОР ГИПЕРПАРАМЕТРОВ И МОДЕЛИРОВАНИЕ
    # ============================================================
    st.markdown("---")
    st.header("🤖 Этап 3: Подбор гиперпараметров и моделирование")

    if 'split_data' in st.session_state:
        # Этап 2 выполнен, показываем интерфейс
        if MODELING_MODULE_ENABLED:
            show_modeling_interface()
        else:
            st.warning("""
            ⚠️ Модуль моделирования не загружен. 
            Убедитесь, что файл modeling_module.py находится в той же папке.
            """)
            st.info("""
            ### 📋 Требования Этапа 3:
            1. **GridSearchCV с TimeSeriesSplit** для линейных моделей
            2. **Optuna** для градиентного бустинга
            3. **AutoGluon** для полной автоматизации
            """)
    else:
        # Этап 2 не выполнен, показываем информационное сообщение
        st.info("ℹ️ Для доступа к этому этапу сначала выполните Этап 2: Валидация и разбиение данных")
        
        # Показываем, что будет в этапе 3
        with st.expander("📋 Что будет в Этапе 3?", expanded=False):
            st.markdown("""
            ### Этап 3 включает:
            
            1. **GridSearchCV с TimeSeriesSplit для линейных моделей**:
            - Ridge, Lasso, ElasticNet
            - Автоматический подбор гиперпараметров
            - Визуализация результатов
            
            2. **Optuna для градиентного бустинга**:
            - LightGBM с оптимизацией гиперпараметров
            - n_trials настраивается пользователем
            - Визуализация истории оптимизации
            - Анализ важности признаков
            
            3. **Сравнение всех методов**:
            - Единая таблица сравнения
            - Визуализации метрик
            - Определение лучшей модели
            
            4. **Финальная оценка**:
            - Тестирование лучшей модели на тестовой выборке
            - Визуализация предсказаний
            - Детальные метрики качества
            """)

    # ============================================================
    # ЭТАП 4: СТРАТЕГИИ ПРОГНОЗИРОВАНИЯ
    # ============================================================
    st.markdown("---")
    st.header("🔮 Этап 4: Стратегии прогнозирования")

    # Показываем только если выполнены Этапы 1-3
    if all(key in st.session_state for key in ['df_features', 'split_data', 'modeling_results']):
        if FORECASTING_MODULE_ENABLED:
            show_forecasting_strategies_interface()
        else:
            st.warning("""
            ⚠️ Модуль стратегий прогнозирования не загружен. 
            Убедитесь, что файл forecasting_strategies.py находится в той же папке.
            """)
    else:
        st.info("ℹ️ Для доступа к этому этапу сначала выполните Этапы 1-3")

    
    # ============================================================
    # ЭТАП 5: ПОСТРОЕНИЕ МОДЕЛЕЙ
    # ============================================================
    st.markdown("---")
    st.header("🤖 Этап 5: Построение моделей")

    # Проверяем выполнены ли предыдущие этапы
    if all(key in st.session_state for key in ['df_features', 'feature_info', 'split_data']):
        if ADVANCED_MODELING_ENABLED:
            show_advanced_modeling_interface()
        else:
            st.warning("""
            ⚠️ Модуль расширенного моделирования не загружен. 
            Убедитесь, что файл advanced_modeling.py находится в той же папке.
            """)
    else:
        st.info("ℹ️ Для доступа к этому этапу сначала выполните Этапы 1-4")

    # ============================================================
    # ЭТАП 6: ДИАГНОСТИКА МОДЕЛЕЙ
    # ============================================================
    st.markdown("---")
    st.header("🔍 Этап 6: Диагностика моделей")

    # Проверяем выполнены ли предыдущие этапы (нужен хотя бы Этап 5)
    if 'model_comparison_results' in st.session_state:
        try:
            from diagnostics_module import show_model_diagnostics_interface
            DIAGNOSTICS_MODULE_ENABLED = True
        except ImportError as e:
            DIAGNOSTICS_MODULE_ENABLED = False
            print(f"❌ Ошибка загрузки diagnostics_module: {e}")
        
        if DIAGNOSTICS_MODULE_ENABLED:
            show_model_diagnostics_interface()
        else:
            st.warning("""
            ⚠️ Модуль диагностики моделей не загружен. 
            Убедитесь, что файл diagnostics_module.py находится в той же папке.
            """)
            
            # Показываем, что будет в этапе 6
            with st.expander("📋 Что будет в Этапе 6?", expanded=False):
                st.markdown("""
                ### Этап 6 включает:
                
                1. **Анализ остатков моделей**:
                - ACF/PACF анализ автокорреляции
                - Тесты на стационарность (ADF/KPSS)
                - Проверка на нормальность распределения
                - QQ-plot для сравнения с нормальным распределением
                
                2. **Анализ важности признаков**:
                - Встроенная важность для деревьев и ансамблей
                - SHAP анализ для интерпретируемости (если установлен)
                - Частичные зависимости (PDP)
                
                3. **Анализ ошибок**:
                - Визуализация факт vs прогноз
                - Паттерны ошибок по времени
                - Скользящие статистики ошибок
                
                4. **Доверительные интервалы**:
                - Расчет интервалов на основе остатков
                - Оценка покрытия истинных значений
                - Визуализация с интервалами
                
                5. **AutoGluon анализ**:
                - Лидерборд моделей
                - Сравнение разных моделей
                - Детальная статистика
                
                6. **Выводы и рекомендации**:
                - Автоматические выводы на основе диагностики
                - Конкретные рекомендации по улучшению
                - Оценка готовности модели к production
                """)
    else:
        st.info("ℹ️ Для доступа к этому этапу сначала выполните Этап 5: Построение моделей")

    
    # ============================================================
    # ЭТАП 7: ОЦЕНКА КАЧЕСТВА МОДЕЛЕЙ
    # ============================================================
    st.markdown("---")
    st.header("📊 Этап 7: Оценка качества моделей")

    # Проверяем условия для доступа к Этапу 7
    # Нужны: данные разбиения и хотя бы один из наборов результатов моделей
    required_for_stage7 = (
        'split_data' in st.session_state and 
        (
            'modeling_results' in st.session_state or 
            'forecast_results' in st.session_state or 
            'integrated_results' in st.session_state or
            'model_comparison_results' in st.session_state or
            'advanced_modeling_data' in st.session_state
        )
    )
    
    if required_for_stage7:
        if MODEL_EVALUATION_ENABLED:
            show_model_evaluation()
        else:
            st.warning("""
            ⚠️ Модуль оценки качества моделей не загружен. 
            Убедитесь, что файл model_evaluation_module.py находится в той же папке.
            """)
            
            # Показываем, что будет в этапе 7
            with st.expander("📋 Что будет в Этапе 7?", expanded=False):
                st.markdown("""
                ### Этап 7 включает:
                
                1. **Расширенные метрики качества**:
                - MAE (Средняя абсолютная ошибка)
                - RMSE (Среднеквадратичная ошибка)
                - MAPE (Средняя абсолютная процентная ошибка)
                - MASE (Масштабированная средняя абсолютная ошибка)
                - RMSSE (Масштабированная среднеквадратичная ошибка)
                
                2. **Статистическое сравнение моделей**:
                - Тест Дибольда-Мариано для сравнения прогнозов
                - Матрица p-значений статистической значимости
                - Определение лучшей модели с учетом статистических различий
                
                3. **Ранжирование моделей**:
                - Основная метрика: MASE (масштабированная)
                - Вторичная метрика: MAE
                - Учет p-value теста DM при ранжировании
                - Автоматическое разрешение ничьих
                
                4. **Визуализация и анализ**:
                - Сводная таблица с метриками и рангами
                - Графики сравнения моделей по разным метрикам
                - Тепловая карта качества моделей
                - Сравнение прогнозов с фактическими значениями
                - Анализ распределения ошибок
                
                5. **Интерпретация и выводы**:
                - Определение лучшей модели для продакшена
                - Анализ преимуществ выбранной модели
                - Рекомендации по использованию
                - Статистически обоснованный выбор модели
                """)
    else:
        st.info("ℹ️ Для доступа к этому этапу сначала выполните моделирование в Этапах 3-6")

    # ============================================================
    # ЭТАП 8: ПРОДВИНУТЫЕ ТЕХНИКИ (добавить в основной код)
    # ============================================================

    st.markdown("---")
    st.header("🚀 Этап 8: Продвинутые техники")

    # Проверяем условия для доступа к Этапу 8
    # Нужны данные из предыдущих этапов: признаки, разбиение и результаты оценки
    required_for_stage8 = (
        'df_features' in st.session_state and 
        'feature_info' in st.session_state and 
        'split_data' in st.session_state and
        (
            'evaluation_results' in st.session_state or  # Результаты оценки из этапа 7
            'integrated_results' in st.session_state or  # Результаты интеграции из этапа 5
            'modeling_results' in st.session_state or    # Результаты моделирования из этапа 3
            'diagnostics_results' in st.session_state    # Результаты диагностики из этапа 6
        )
    )

    if required_for_stage8:
        if ADVANCED_TECHNIQUES_ENABLED:
            show_advanced_techniques_interface()
        else:
            st.warning("""
            ⚠️ Модуль продвинутых техник не загружен. 
            Убедитесь, что файл advanced_techniques.py находится в той же папке.
            """)
            
            # Показываем, что будет в этапе 8
            with st.expander("📋 Что будет в Этапе 8?", expanded=False):
                st.markdown("""
                ### Этап 8 включает продвинутые техники:
                
                1. **Ансамблирование**:
                - Взвешенное усреднение прогнозов (по MASE, MAE, RMSE)
                - Stacking с линейной мета-моделью
                - AutoGluon WeightedEnsemble (если доступен)
                
                2. **Обработка выбросов**:
                - Isolation Forest для фильтрации выбросов
                - RobustScaler вместо StandardScaler (устойчивое масштабирование)
                - Winsorization (ограничение 5%/95% перцентилями)
                
                3. **Сегментация временных рядов**:
                - Кластеризация рядов (KMeans по признакам)
                - Сезонная сегментация (зима/весна/лето/осень)
                - Сегментация по режимам (высокий/низкий уровень)
                - Обучение отдельных моделей для каждого сегмента
                
                4. **Сравнение и анализ**:
                - Визуализация результатов ансамблирования
                - Анализ влияния обработки выбросов
                - Статистика сегментов
                - Рекомендации для продакшена
                """)
    else:
        st.info("ℹ️ Для доступа к этому этапу сначала выполните предыдущие этапы (особенно Этапы 3-7 с результатами моделирования)")

    # ============================================================
    # ЭТАП 9: ИТОГОВЫЙ АНАЛИЗ И РЕКОМЕНДАЦИИ
    # ============================================================

    st.markdown("---")
    st.header("🏆 Этап 9: Итоговый анализ и рекомендации")

    # Проверяем условия для доступа к Этапу 9
    # Нужны данные из предыдущих этапов, особенно результаты оценки и моделирования
    required_for_stage9 = (
        'df_features' in st.session_state and 
        'feature_info' in st.session_state and 
        'split_data' in st.session_state and
        (
            'evaluation_results' in st.session_state or  # Результаты оценки из этапа 7
            'integrated_results' in st.session_state or  # Результаты интеграции из этапа 5
            'modeling_results' in st.session_state or    # Результаты моделирования из этапа 3
            'diagnostics_results' in st.session_state or # Результаты диагностики из этапа 6
            'advanced_techniques_data' in st.session_state or  # Результаты продвинутых техник из этапа 8
            'forecast_results' in st.session_state       # Результаты прогнозирования из этапа 4
        )
    )

    if required_for_stage9:
        if FINAL_ANALYSIS_ENABLED:
            show_final_analysis()
        else:
            st.warning("""
            ⚠️ Модуль итогового анализа не загружен. 
            Убедитесь, что файл final_analysis_module.py находится в той же папке.
            """)
            
            # Показываем, что будет в этапе 9
            with st.expander("📋 Что будет в Этапе 9?", expanded=False):
                st.markdown("""
                ### Этап 9 включает итоговый анализ и рекомендации:
                
                1. **Ранжирование моделей** по качеству и надежности
                2. **Сравнение AutoGluon vs кастомных моделей** по 4 критериям
                3. **Анализ feature importance** топ-3 моделей
                4. **Визуализация прогнозов** на горизонтах 1, 7, 30 дней
                5. **Диагностика остатков** лучшей модели
                6. **AutoGluon insights** (если использовался)
                7. **Рекомендации по продакшену** и шаблон переобучения
                """)
    else:
        st.info("ℹ️ Для доступа к этому этапу сначала выполните предыдущие этапы (особенно Этапы 3-8 с результатами моделирования)")   

else:
    st.info("👈 Пожалуйста, загрузите файл с временным рядом через боковую панель")

# ============================================================
# ФУТЕР
# ============================================================
st.markdown("---")
st.caption("🧪 Лабораторный практикум №4 | Анализ временных рядов и инжиниринг признаков")

print("=" * 50)
print("🏁 Приложение завершило выполнение\n")