"""
Модули для прогнозирования временных рядов
"""

from .forecasting_strategies import (
    ForecastingStrategy,
    RecursiveStrategy,
    DirectStrategy,
    HybridStrategy,
    calculate_metrics,
    calculate_error_accumulation,
    compare_strategies,
    create_comparison_report,
    create_stepwise_comparison,
    visualize_comparison
)

from .exponential_smoothing_analysis import (
    naive_forecast,
    calculate_metrics as es_calculate_metrics,
    fit_exponential_smoothing_model,
    forecast_with_intervals,
    ljung_box_test,
    shapiro_wilk_test,
    analyze_exponential_smoothing,
    visualize_exponential_smoothing,
    create_exponential_smoothing_report
)

from .time_series_cv import (
    rolling_window_cv,
    expanding_window_cv,
    time_series_split_cv,
    compare_cv_schemes,
    visualize_cv_results,
    create_cv_comparison_report,
    visualize_cv_comparison
)

__all__ = [
    # forecasting_strategies
    'ForecastingStrategy',
    'RecursiveStrategy',
    'DirectStrategy',
    'HybridStrategy',
    'calculate_metrics',
    'calculate_error_accumulation',
    'compare_strategies',
    'create_comparison_report',
    'create_stepwise_comparison',
    'visualize_comparison',
    # exponential_smoothing_analysis
    'naive_forecast',
    'es_calculate_metrics',
    'fit_exponential_smoothing_model',
    'forecast_with_intervals',
    'ljung_box_test',
    'shapiro_wilk_test',
    'analyze_exponential_smoothing',
    'visualize_exponential_smoothing',
    'create_exponential_smoothing_report',
    # time_series_cv
    'rolling_window_cv',
    'expanding_window_cv',
    'time_series_split_cv',
    'compare_cv_schemes',
    'visualize_cv_results',
    'create_cv_comparison_report',
    'visualize_cv_comparison'
]

