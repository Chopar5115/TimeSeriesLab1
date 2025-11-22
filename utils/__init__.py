"""
Утилиты для работы с временными рядами
"""

from .report_generator import (
    generate_html_report,
    generate_chart1_js,
    generate_chart2_js,
    generate_chart3_js,
    generate_stationarity_html,
    generate_correlation_html,
    generate_correlation_chart_js
)

__all__ = [
    'generate_html_report',
    'generate_chart1_js',
    'generate_chart2_js',
    'generate_chart3_js',
    'generate_stationarity_html',
    'generate_correlation_html',
    'generate_correlation_chart_js'
]

