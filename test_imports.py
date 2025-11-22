"""
Тестовый скрипт для проверки импортов после реорганизации
"""

import sys
import os

# Добавляем корневую директорию в путь
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Тестирование всех импортов"""
    errors = []
    
    # Тест импортов из analysis
    try:
        from analysis.ts_analysis import calculate_acf_pacf, test_stationarity
        print("✓ analysis.ts_analysis")
    except Exception as e:
        errors.append(f"analysis.ts_analysis: {e}")
    
    try:
        from analysis.acf_pacf_analysis import comprehensive_acf_pacf_analysis
        print("✓ analysis.acf_pacf_analysis")
    except Exception as e:
        errors.append(f"analysis.acf_pacf_analysis: {e}")
    
    try:
        from analysis.decomposition_analysis import comprehensive_decomposition_analysis
        print("✓ analysis.decomposition_analysis")
    except Exception as e:
        errors.append(f"analysis.decomposition_analysis: {e}")
    
    try:
        from analysis.stationarity_analysis import comprehensive_stationarity_test
        print("✓ analysis.stationarity_analysis")
    except Exception as e:
        errors.append(f"analysis.stationarity_analysis: {e}")
    
    try:
        from analysis.statistical_analysis import calculate_descriptive_statistics
        print("✓ analysis.statistical_analysis")
    except Exception as e:
        errors.append(f"analysis.statistical_analysis: {e}")
    
    # Тест импортов из preprocessing
    try:
        from preprocessing.data_preprocessing import preprocess_pipeline
        print("✓ preprocessing.data_preprocessing")
    except Exception as e:
        errors.append(f"preprocessing.data_preprocessing: {e}")
    
    # Тест импортов из features
    try:
        from features.feature_engineering import create_all_features
        print("✓ features.feature_engineering")
    except Exception as e:
        errors.append(f"features.feature_engineering: {e}")
    
    # Тест импортов из transformations
    try:
        from transformations.time_series_transformations import find_optimal_transformation_chain
        print("✓ transformations.time_series_transformations")
    except Exception as e:
        errors.append(f"transformations.time_series_transformations: {e}")
    
    # Тест импортов из forecasting
    try:
        from forecasting.forecasting_strategies import compare_strategies
        print("✓ forecasting.forecasting_strategies")
    except Exception as e:
        errors.append(f"forecasting.forecasting_strategies: {e}")
    
    try:
        from forecasting.exponential_smoothing_analysis import analyze_exponential_smoothing
        print("✓ forecasting.exponential_smoothing_analysis")
    except Exception as e:
        errors.append(f"forecasting.exponential_smoothing_analysis: {e}")
    
    try:
        from forecasting.time_series_cv import rolling_window_cv
        print("✓ forecasting.time_series_cv")
    except Exception as e:
        errors.append(f"forecasting.time_series_cv: {e}")
    
    # Тест импортов из utils
    try:
        from utils.report_generator import generate_html_report
        print("✓ utils.report_generator")
    except Exception as e:
        errors.append(f"utils.report_generator: {e}")
    
    # Вывод результатов
    print("\n" + "="*60)
    if errors:
        print("ОШИБКИ ИМПОРТОВ:")
        for error in errors:
            print(f"  ✗ {error}")
        return False
    else:
        print("ВСЕ ИМПОРТЫ УСПЕШНЫ!")
        return True

if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)

