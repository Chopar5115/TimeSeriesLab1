"""
Модули для анализа временных рядов
"""

from .ts_analysis import (
    calculate_rolling_stats,
    perform_decomposition,
    calculate_acf_pacf,
    test_stationarity,
    calculate_correlations,
    detect_outliers,
    calculate_trend,
    calculate_seasonality_strength,
    calculate_trend_strength
)

from .acf_pacf_analysis import (
    calculate_acf_pacf_detailed,
    identify_significant_lags,
    interpret_acf_pattern,
    interpret_pacf_pattern,
    suggest_arima_parameters,
    create_acf_pacf_plot,
    comprehensive_acf_pacf_analysis
)

from .decomposition_analysis import (
    perform_decomposition as decomp_perform_decomposition,
    analyze_trend,
    analyze_seasonality,
    analyze_residuals,
    create_decomposition_plot,
    create_seasonal_pattern_plot,
    create_residuals_analysis_plot,
    comprehensive_decomposition_analysis,
    find_optimal_seasonal_period,
    analyze_residuals_comprehensive,
    compare_decomposition_models,
    create_comprehensive_residuals_plot
)

from .stationarity_analysis import (
    calculate_rolling_statistics,
    visual_trend_analysis,
    perform_adf_test,
    perform_kpss_test,
    apply_differencing,
    comprehensive_stationarity_test,
    create_stationarity_visualization,
    create_differencing_comparison,
    get_stationarity_recommendation
)

from .statistical_analysis import (
    calculate_descriptive_statistics,
    create_time_series_plots,
    create_histograms,
    create_boxplots,
    create_correlation_heatmap,
    analyze_multicollinearity,
    detect_remaining_outliers,
    create_scatter_matrix,
    create_qq_plots,
    perform_normality_tests
)

__all__ = [
    # ts_analysis
    'calculate_rolling_stats',
    'perform_decomposition',
    'calculate_acf_pacf',
    'test_stationarity',
    'calculate_correlations',
    'detect_outliers',
    'calculate_trend',
    'calculate_seasonality_strength',
    'calculate_trend_strength',
    # acf_pacf_analysis
    'calculate_acf_pacf_detailed',
    'identify_significant_lags',
    'interpret_acf_pattern',
    'interpret_pacf_pattern',
    'suggest_arima_parameters',
    'create_acf_pacf_plot',
    'comprehensive_acf_pacf_analysis',
    # decomposition_analysis
    'decomp_perform_decomposition',
    'analyze_trend',
    'analyze_seasonality',
    'analyze_residuals',
    'create_decomposition_plot',
    'create_seasonal_pattern_plot',
    'create_residuals_analysis_plot',
    'comprehensive_decomposition_analysis',
    'find_optimal_seasonal_period',
    'analyze_residuals_comprehensive',
    'compare_decomposition_models',
    'create_comprehensive_residuals_plot',
    # stationarity_analysis
    'calculate_rolling_statistics',
    'visual_trend_analysis',
    'perform_adf_test',
    'perform_kpss_test',
    'apply_differencing',
    'comprehensive_stationarity_test',
    'create_stationarity_visualization',
    'create_differencing_comparison',
    'get_stationarity_recommendation',
    # statistical_analysis
    'calculate_descriptive_statistics',
    'create_time_series_plots',
    'create_histograms',
    'create_boxplots',
    'create_correlation_heatmap',
    'analyze_multicollinearity',
    'detect_remaining_outliers',
    'create_scatter_matrix',
    'create_qq_plots',
    'perform_normality_tests'
]

