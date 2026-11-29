"""Графична визуализация на резултатите от ML експерименти."""

from __future__ import annotations

from math import isfinite

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QPointF,
    QRectF,
    Qt,
)

from PySide6.QtGui import (
    QColor,
    QPainter,
    QPalette,
    QPen,
)

from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QStackedWidget,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ml_experiment_lab.evaluation import ModelEvaluationResult

from ml_experiment_lab.training import get_available_algorithms

from ml_experiment_lab.ui.widgets.preprocessing_report_widget import (
    PreprocessingReportWidget,
)

from ml_experiment_lab.ui.workers.training_worker import (
    TrainingResult,
)


TASK_NAMES = {
    "classification": "Класификация",
    "regression": "Регресия",
}


CLASSIFICATION_METRICS = (
    (
        "accuracy",
        "Accuracy",
        "Дял на правилно класифицираните наблюдения.",
    ),
    (
        "precision_weighted",
        "Precision (weighted)",
        "Претеглена прецизност според броя наблюдения "
        "във всеки действителен клас.",
    ),
    (
        "recall_weighted",
        "Recall (weighted)",
        "Претеглен дял на правилно разпознатите "
        "наблюдения от действителните класове.",
    ),
    (
        "f1_weighted",
        "F1 Score (weighted)",
        "Претеглена хармонична средна стойност "
        "на Precision и Recall по класове.",
    ),
)


REGRESSION_METRICS = (
    (
        "mae",
        "MAE",
        "Средна абсолютна грешка в мерните единици "
        "на целевата променлива. По-ниска е по-добра.",
    ),
    (
        "mse",
        "MSE",
        "Средна квадратична грешка. "
        "По-силно наказва големите отклонения.",
    ),
    (
        "rmse",
        "RMSE",
        "Корен от средната квадратична грешка, "
        "в мерните единици на целевата променлива.",
    ),
    (
        "r2",
        "R²",
        "Коефициент на детерминация. "
        "Стойност 1 означава идеални прогнози. "
        "Възможни са и отрицателни стойности.",
    ),
)


def format_result_value(value: object) -> str:
    """Форматира числови и категориални резултати."""

    if value is None:
        return "Неприложимо"

    if isinstance(value, float):

        if not isfinite(value):
            return "Невалидна стойност"

        return format(value, ".12g")

    return str(value)


class PredictionsTableModel(QAbstractTableModel):
    """Модел за визуализиране на тестовите прогнози."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self._evaluation: ModelEvaluationResult | None = None

    def set_evaluation(
        self,
        evaluation: ModelEvaluationResult | None,
    ) -> None:
        """Зарежда или изчиства резултатите."""

        self.beginResetModel()

        self._evaluation = evaluation

        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:

        if parent.isValid() or self._evaluation is None:
            return 0

        return len(self._evaluation.y_true)

    def columnCount(self, parent=QModelIndex()) -> int:

        if parent.isValid():
            return 0

        return 4

    def headerData(
        self,
        section,
        orientation,
        role=Qt.ItemDataRole.DisplayRole,
    ):

        if role != Qt.ItemDataRole.DisplayRole:
            return None

        if orientation == Qt.Orientation.Vertical:
            return section + 1

        is_classification = (
            self._evaluation is not None
            and self._evaluation.task_type == "classification"
        )

        headers = (
            "№",
            "Действителна стойност",
            "Прогнозирана стойност",
            "Резултат" if is_classification else "Абсолютна грешка",
        )

        if 0 <= section < len(headers):
            return headers[section]

        return None

    def data(
        self,
        index,
        role=Qt.ItemDataRole.DisplayRole,
    ):

        evaluation = self._evaluation

        if not index.isValid() or evaluation is None:
            return None

        if role not in (
            Qt.ItemDataRole.DisplayRole,
            Qt.ItemDataRole.ToolTipRole,
        ):
            return None

        row = index.row()
        column = index.column()

        if not 0 <= row < len(evaluation.y_true):
            return None

        actual = evaluation.y_true[row]
        predicted = evaluation.y_pred[row]

        if column == 0:
            value = row + 1

        elif column == 1:
            value = actual

        elif column == 2:
            value = predicted

        elif column == 3:

            if evaluation.task_type == "classification":

                value = (
                    "Правилна"
                    if actual == predicted
                    else "Грешна"
                )

            else:
                value = abs(
                    float(actual) - float(predicted)
                )

        else:
            return None

        return format_result_value(value)


class RegressionPlotWidget(QWidget):
    """Графика на действителни и прогнозирани стойности."""

    MAX_PLOT_POINTS = 4000

    def __init__(self, parent=None):
        super().__init__(parent)

        self._points: tuple[tuple[float, float], ...] = ()

        self._minimum = 0.0
        self._maximum = 0.0

        self._total_point_count = 0

        self.setMinimumSize(340, 320)

        self.setAccessibleName(
            "Графика на действителни и прогнозирани стойности"
        )

    @property
    def plotted_point_count(self) -> int:
        """Брой визуализирани точки."""

        return len(self._points)

    @property
    def total_point_count(self) -> int:
        """Общ брой тестови прогнози."""

        return self._total_point_count

    def set_values(
        self,
        actual_values: tuple[float, ...],
        predicted_values: tuple[float, ...],
    ) -> None:
        """Зарежда стойностите за визуализация."""

        if len(actual_values) != len(predicted_values):
            raise ValueError(
                "Броят на действителните и прогнозирани "
                "стойности трябва да съвпада."
            )

        count = len(actual_values)

        self._total_point_count = count

        if count == 0:

            self._points = ()
            self._minimum = 0.0
            self._maximum = 0.0

            self.update()

            return

        # Диапазонът се определя от всички прогнози.
        self._minimum = min(
            min(actual_values),
            min(predicted_values),
        )

        self._maximum = max(
            max(actual_values),
            max(predicted_values),
        )

        if count <= self.MAX_PLOT_POINTS:

            indices = range(count)

        else:

            indices = (
                index * (count - 1)
                // (self.MAX_PLOT_POINTS - 1)
                for index in range(self.MAX_PLOT_POINTS)
            )

        self._points = tuple(
            (
                float(actual_values[index]),
                float(predicted_values[index]),
            )
            for index in indices
        )

        self.update()

    def _normalized_position(
        self,
        value: float,
    ) -> float:
        """Преобразува стойност в позиция между 0 и 1."""

        if self._minimum == self._maximum:
            return 0.5

        scale = max(
            abs(self._minimum),
            abs(self._maximum),
        )

        if scale == 0:
            return 0.5

        minimum = self._minimum / scale
        maximum = self._maximum / scale

        if minimum == maximum:
            return 0.5

        return (
            (value / scale - minimum)
            / (maximum - minimum)
        )

    def _get_plot_colors(self):
        """Избира контрастни цветове според активната тема."""

        palette = self.palette()

        background_color = palette.color(
            QPalette.ColorRole.Base
        )

        is_dark_theme = (
            background_color.lightness() < 128
        )

        if is_dark_theme:

            return {
                "background": background_color,
                "text": QColor("#E8EDF4"),
                "grid": QColor("#49515D"),
                "border": QColor("#8994A3"),
                "point": QColor("#48A9F8"),
                "point_border": QColor("#A5D8FF"),
                "diagonal": QColor("#FFB547"),
            }

        return {
            "background": background_color,
            "text": QColor("#243041"),
            "grid": QColor("#D5DCE5"),
            "border": QColor("#8491A3"),
            "point": QColor("#1677CC"),
            "point_border": QColor("#075394"),
            "diagonal": QColor("#B86A08"),
        }

    def _get_tick_value(
        self,
        fraction: float,
    ) -> float:
        """Връща числова стойност за деление на осите."""

        return (
            self._minimum * (1.0 - fraction)
            + self._maximum * fraction
        )

    def _draw_legend(
        self,
        painter: QPainter,
        colors: dict,
        y: float,
    ) -> None:
        """Изчертава легендата под графиката."""

        font_metrics = painter.fontMetrics()

        point_label = "Прогнози"
        diagonal_label = "Идеална прогноза"

        point_label_width = (
            font_metrics.horizontalAdvance(point_label)
        )

        diagonal_label_width = (
            font_metrics.horizontalAdvance(diagonal_label)
        )

        total_width = (
            20
            + point_label_width
            + 28
            + 38
            + diagonal_label_width
        )

        start_x = (
            self.width() - total_width
        ) / 2

        # Синя точка.
        painter.setPen(
            QPen(colors["point_border"], 1.0)
        )

        painter.setBrush(colors["point"])

        painter.drawEllipse(
            QPointF(start_x + 5, y),
            5.0,
            5.0,
        )

        painter.setPen(colors["text"])

        text_baseline = (
            y + font_metrics.ascent() / 2 - 1
        )

        painter.drawText(
            QPointF(start_x + 20, text_baseline),
            point_label,
        )

        # Прекъсната оранжева линия.
        line_x = (
            start_x
            + 20
            + point_label_width
            + 28
        )

        diagonal_pen = QPen(
            colors["diagonal"],
            2.2,
        )

        diagonal_pen.setStyle(
            Qt.PenStyle.DashLine
        )

        painter.setPen(diagonal_pen)

        painter.drawLine(
            QPointF(line_x, y),
            QPointF(line_x + 28, y),
        )

        painter.setPen(colors["text"])

        painter.drawText(
            QPointF(line_x + 38, text_baseline),
            diagonal_label,
        )

    def paintEvent(self, event) -> None:
        """Изчертава подобрената регресионна графика."""

        painter = QPainter(self)

        try:

            painter.setRenderHint(
                QPainter.RenderHint.Antialiasing,
                True,
            )

            painter.setRenderHint(
                QPainter.RenderHint.TextAntialiasing,
                True,
            )

            colors = self._get_plot_colors()

            # Фон, съобразен с активната тема.
            painter.fillRect(
                self.rect(),
                colors["background"],
            )

            painter.setPen(colors["text"])

            if not self._points:

                painter.drawText(
                    self.rect(),
                    Qt.AlignmentFlag.AlignCenter,
                    "Няма налични прогнози.",
                )

                return

            font_metrics = painter.fontMetrics()

            font_height = font_metrics.height()

            # Пет деления при различни стойности.
            # Едно деление при постоянна стойност.
            tick_fractions = (
                (0.5,)
                if self._minimum == self._maximum
                else (0.0, 0.25, 0.5, 0.75, 1.0)
            )

            tick_labels = [
                format(
                    self._get_tick_value(fraction),
                    ".6g",
                )
                for fraction in tick_fractions
            ]

            max_label_width = max(
                font_metrics.horizontalAdvance(label)
                for label in tick_labels
            )

            # Динамични отстояния за осите и легендата.
            left_margin = max(
                85.0,
                max_label_width + font_height + 28,
            )

            right_margin = max(
                20.0,
                max_label_width / 2 + 10,
            )

            top_margin = max(
                20.0,
                font_height / 2 + 10,
            )

            bottom_margin = (
                font_height * 3 + 40
            )

            available_width = (
                self.width()
                - left_margin
                - right_margin
            )

            available_height = (
                self.height()
                - top_margin
                - bottom_margin
            )

            # Квадратна координатна система:
            # еднакъв мащаб по X и Y.
            side = min(
                available_width,
                available_height,
            )

            if side <= 0:
                return

            # При малък прозорец намаляваме броя деления,
            # за да не се застъпват числовите етикети.
            if (
                len(tick_fractions) == 5
                and side / 4 < max_label_width + 10
            ):
                tick_fractions = (0.0, 0.5, 1.0)

                tick_labels = [
                    format(
                        self._get_tick_value(fraction),
                        ".6g",
                    )
                    for fraction in tick_fractions
                ]

            plot_x = (
                left_margin
                + (available_width - side) / 2
            )

            plot_y = (
                top_margin
                + (available_height - side) / 2
            )

            plot_rect = QRectF(
                plot_x,
                plot_y,
                side,
                side,
            )

            # Координатна мрежа.
            grid_pen = QPen(
                colors["grid"],
                1.0,
            )

            for fraction, label in zip(
                tick_fractions,
                tick_labels,
            ):

                x = (
                    plot_rect.left()
                    + fraction * side
                )

                y = (
                    plot_rect.bottom()
                    - fraction * side
                )

                painter.setPen(grid_pen)

                painter.drawLine(
                    QPointF(x, plot_rect.top()),
                    QPointF(x, plot_rect.bottom()),
                )

                painter.drawLine(
                    QPointF(plot_rect.left(), y),
                    QPointF(plot_rect.right(), y),
                )

                # Числови означения.
                label_width = (
                    font_metrics.horizontalAdvance(label)
                )

                painter.setPen(colors["text"])

                painter.drawText(
                    QPointF(
                        x - label_width / 2,
                        plot_rect.bottom()
                        + font_metrics.ascent()
                        + 10,
                    ),
                    label,
                )

                painter.drawText(
                    QPointF(
                        plot_rect.left() - label_width - 12,
                        y + font_metrics.ascent() / 2,
                    ),
                    label,
                )

            # Рамка на координатната система.
            painter.setPen(
                QPen(colors["border"], 1.2)
            )

            painter.setBrush(
                Qt.BrushStyle.NoBrush
            )

            painter.drawRect(plot_rect)

            # Контрастен диагонал на идеалните прогнози.
            diagonal_pen = QPen(
                colors["diagonal"],
                2.2,
            )

            diagonal_pen.setStyle(
                Qt.PenStyle.DashLine
            )

            painter.setPen(diagonal_pen)

            painter.drawLine(
                plot_rect.bottomLeft(),
                plot_rect.topRight(),
            )

            # Точки на действителните прогнози.
            painter.setPen(
                QPen(colors["point_border"], 0.9)
            )

            painter.setBrush(
                colors["point"]
            )

            # При голям брой прогнози използваме
            # по-малки точки за по-добра четливост.
            point_radius = (
                5.0
                if len(self._points) <= 100
                else 3.5
                if len(self._points) <= 1000
                else 2.5
            )

            for actual, predicted in self._points:

                x = (
                    plot_rect.left()
                    + self._normalized_position(actual)
                    * side
                )

                y = (
                    plot_rect.bottom()
                    - self._normalized_position(predicted)
                    * side
                )

                painter.drawEllipse(
                    QPointF(x, y),
                    point_radius,
                    point_radius,
                )

            # Заглавие на хоризонталната ос.
            painter.setPen(colors["text"])

            x_axis_label = "Действителна стойност"

            x_axis_rect = QRectF(
                plot_rect.left(),
                plot_rect.bottom() + font_height + 16,
                side,
                font_height + 8,
            )

            painter.drawText(
                x_axis_rect,
                Qt.AlignmentFlag.AlignCenter,
                x_axis_label,
            )

            # Заглавие на вертикалната ос.
            y_axis_label = "Прогнозирана стойност"

            y_axis_x = (
                plot_rect.left()
                - max_label_width
                - font_height
                - 18
            )

            painter.save()

            painter.translate(
                y_axis_x,
                plot_rect.center().y(),
            )

            painter.rotate(-90)

            painter.drawText(
                QRectF(
                    -side / 2,
                    -font_height / 2,
                    side,
                    font_height,
                ),
                Qt.AlignmentFlag.AlignCenter,
                y_axis_label,
            )

            painter.restore()

            # Легенда под хоризонталната ос.
            legend_y = (
                plot_rect.bottom()
                + font_height * 2
                + 34
            )

            self._draw_legend(
                painter,
                colors,
                legend_y,
            )

        finally:

            painter.end()


class TrainingResultsWidget(QWidget):
    """Представя резултатите от успешно обучен ML модел."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self._result: TrainingResult | None = None

        self._build_ui()

        self.clear_result()

    @property
    def result(self) -> TrainingResult | None:
        """Връща текущия резултат."""

        return self._result

    @property
    def has_result(self) -> bool:
        """Проверява наличието на резултат."""

        return self._result is not None

    @staticmethod
    def _create_label(text="") -> QLabel:

        label = QLabel(text)

        label.setWordWrap(True)

        label.setTextFormat(
            Qt.TextFormat.PlainText
        )

        return label

    @staticmethod
    def _configure_table(table) -> None:

        table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        table.setAlternatingRowColors(True)

        table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )

        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )

        table.horizontalHeader().setStretchLastSection(True)

        table.horizontalHeader().setDefaultSectionSize(180)

    def _create_table(
        self,
        headers: tuple[str, ...],
    ) -> QTableWidget:

        table = QTableWidget(0, len(headers))

        table.setHorizontalHeaderLabels(
            list(headers)
        )

        self._configure_table(table)

        table.verticalHeader().hide()

        return table

    @staticmethod
    def _create_item(value) -> QTableWidgetItem:

        text = format_result_value(value)

        item = QTableWidgetItem(text)

        item.setToolTip(text)

        item.setFlags(
            item.flags()
            & ~Qt.ItemFlag.ItemIsEditable
        )

        return item

    def _fill_table(
        self,
        table,
        rows,
    ) -> None:

        rows = tuple(rows)

        table.clearContents()

        table.setRowCount(len(rows))

        for row_index, row in enumerate(rows):

            for column_index, value in enumerate(row):

                table.setItem(
                    row_index,
                    column_index,
                    self._create_item(value),
                )

    def _build_ui(self) -> None:

        layout = QVBoxLayout(self)

        layout.setContentsMargins(0, 0, 0, 0)

        layout.setSpacing(10)

        title = QLabel(
            "Резултати от ML експеримента"
        )

        title.setObjectName("pageTitle")

        layout.addWidget(title)

        self._stack = QStackedWidget()

        layout.addWidget(self._stack, 1)

        self._empty_label = self._create_label(
            "Все още няма резултати от обучение.\n\n"
            "Стартирайте успешно ML експеримент, "
            "за да разгледате неговите метрики и прогнози."
        )

        self._empty_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self._stack.addWidget(
            self._empty_label
        )

        self._tabs = QTabWidget()

        self._tabs.setUsesScrollButtons(True)

        self._tabs.addTab(
            self._build_summary_tab(),
            "Обобщение",
        )

        self._tabs.addTab(
            self._build_metrics_tab(),
            "Метрики",
        )

        self._tabs.addTab(
            self._build_visualization_tab(),
            "Визуализация",
        )

        self._tabs.addTab(
            self._build_predictions_tab(),
            "Прогнози",
        )

        self._preprocessing_report_widget = (
            PreprocessingReportWidget()
        )

        self._tabs.addTab(
            self._preprocessing_report_widget,
            "Preprocessing",
        )

        self._stack.addWidget(
            self._tabs
        )

    def _build_summary_tab(self) -> QWidget:

        page = QWidget()

        layout = QVBoxLayout(page)

        description = self._create_label(
            "Информация за действително изпълнения "
            "експеримент и използваната конфигурация."
        )

        layout.addWidget(description)

        self._summary_table = self._create_table(
            (
                "Показател",
                "Стойност",
            )
        )

        self._summary_table.setColumnWidth(0, 330)

        layout.addWidget(
            self._summary_table,
            1,
        )

        return page

    def _build_metrics_tab(self) -> QWidget:

        page = QWidget()

        layout = QVBoxLayout(page)

        self._metrics_description_label = (
            self._create_label()
        )

        layout.addWidget(
            self._metrics_description_label
        )

        self._metrics_table = self._create_table(
            (
                "Метрика",
                "Стойност",
                "Интерпретация",
            )
        )

        self._metrics_table.setColumnWidth(0, 180)
        self._metrics_table.setColumnWidth(1, 120)

        self._metrics_table.setWordWrap(True)

        layout.addWidget(
            self._metrics_table,
            1,
        )

        note = self._create_label(
            "Метриките са изчислени върху тестовата извадка. "
            "Високата точност върху малък набор от данни "
            "не гарантира надеждни прогнози при нови данни."
        )

        layout.addWidget(note)

        return page

    def _build_visualization_tab(self) -> QWidget:

        self._visualization_stack = QStackedWidget()

        # Визуализация за класификация.
        self._classification_page = QWidget()

        classification_layout = QVBoxLayout(
            self._classification_page
        )

        description = self._create_label(
            "Confusion Matrix: редовете представляват "
            "действителните класове, а колоните — "
            "прогнозираните класове."
        )

        classification_layout.addWidget(description)

        self._confusion_summary_label = (
            self._create_label()
        )

        classification_layout.addWidget(
            self._confusion_summary_label
        )

        self._confusion_matrix_table = QTableWidget()

        self._configure_table(
            self._confusion_matrix_table
        )

        self._confusion_matrix_table.horizontalHeader().setStretchLastSection(
            False
        )

        self._confusion_matrix_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectItems
        )

        classification_layout.addWidget(
            self._confusion_matrix_table,
            1,
        )

        self._visualization_stack.addWidget(
            self._classification_page
        )

        # Визуализация за регресия.
        self._regression_page = QWidget()

        regression_layout = QVBoxLayout(
            self._regression_page
        )

        regression_description = self._create_label(
            "Actual vs Predicted: хоризонталната ос "
            "представлява действителните стойности, "
            "а вертикалната — прогнозите."
        )

        regression_layout.addWidget(
            regression_description
        )

        self._regression_plot = RegressionPlotWidget()

        regression_layout.addWidget(
            self._regression_plot,
            1,
        )

        self._regression_summary_label = (
            self._create_label()
        )

        regression_layout.addWidget(
            self._regression_summary_label
        )

        regression_layout.addWidget(
            self._create_label(
                "Оранжевият прекъснат диагонал представлява "
                "идеална прогноза: y_pred = y_true. "
                "Точките над линията са надценени прогнози, "
                "а точките под нея — подценени."
            )
        )

        self._visualization_stack.addWidget(
            self._regression_page
        )

        return self._visualization_stack

    def _build_predictions_tab(self) -> QWidget:

        page = QWidget()

        layout = QVBoxLayout(page)

        self._predictions_count_label = (
            self._create_label()
        )

        layout.addWidget(
            self._predictions_count_label
        )

        self._predictions_model = (
            PredictionsTableModel(self)
        )

        self._predictions_table = QTableView()

        self._predictions_table.setModel(
            self._predictions_model
        )

        self._configure_table(
            self._predictions_table
        )

        self._predictions_table.verticalHeader().hide()

        self._predictions_table.setColumnWidth(0, 70)

        layout.addWidget(
            self._predictions_table,
            1,
        )

        layout.addWidget(
            self._create_label(
                "Номерацията показва реда в тестовата "
                "извадка, а не оригиналния номер в CSV файла."
            )
        )

        return page

    def set_result(
        self,
        result: TrainingResult,
    ) -> None:
        """Зарежда резултат от успешно обучение."""

        if not isinstance(result, TrainingResult):
            raise TypeError(
                "Очаква се валиден TrainingResult."
            )

        self._result = result

        self._populate_summary()

        self._populate_metrics()

        self._populate_visualization()

        self._populate_predictions()

        self._preprocessing_report_widget.set_report(
            result.preprocessing_report
        )

        self._tabs.setCurrentIndex(1)

        self._stack.setCurrentWidget(
            self._tabs
        )

    def clear_result(self) -> None:
        """Изчиства всички резултати и графики."""

        self._result = None

        self._summary_table.setRowCount(0)

        self._metrics_table.setRowCount(0)

        self._metrics_description_label.clear()

        self._clear_confusion_matrix()

        self._regression_plot.set_values((), ())

        self._regression_summary_label.clear()

        self._predictions_count_label.clear()

        self._predictions_model.set_evaluation(None)

        self._preprocessing_report_widget.clear_report()

        self._visualization_stack.setCurrentWidget(
            self._classification_page
        )

        self._tabs.setTabText(
            2,
            "Визуализация",
        )

        self._tabs.setCurrentIndex(0)

        self._stack.setCurrentWidget(
            self._empty_label
        )

    def _populate_summary(self) -> None:

        result = self._result

        if result is None:
            return

        request = result.request
        experiment = result.experiment
        report = result.preprocessing_report

        task_name = TASK_NAMES.get(
            request.task_type,
            request.task_type,
        )

        algorithm_name = dict(
            get_available_algorithms(
                request.task_type
            )
        ).get(
            request.algorithm,
            request.algorithm,
        )

        rows = [
            ("Файл", request.dataset.path.name),
            ("Тип задача", task_name),
            ("Алгоритъм", algorithm_name),
            ("Целева колона", request.target_column),
            (
                "Входни колони",
                ", ".join(request.feature_columns),
            ),
            (
                "Оригинални наблюдения",
                report.original_row_count,
            ),
            (
                "Изключени наблюдения",
                report.excluded_row_count,
            ),
            (
                "Тренировъчни наблюдения",
                experiment.training_row_count,
            ),
            (
                "Тестови наблюдения",
                experiment.test_row_count,
            ),
            (
                "Заявена тестова извадка",
                f"{request.test_size * 100:.2f}%",
            ),
            (
                "Действителна тестова извадка",
                f"{report.actual_test_size * 100:.2f}%",
            ),
            (
                "Оригинални входни характеристики",
                report.input_feature_count,
            ),
            (
                "Крайни характеристики",
                experiment.feature_count,
            ),
            ("Random State", request.random_state),
            (
                "Предварителна обработка и обучение",
                f"{result.training_seconds:.3f} s",
            ),
            (
                "Оценяване",
                f"{result.evaluation_seconds:.3f} s",
            ),
            (
                "Генериране на отчет",
                f"{result.report_seconds:.3f} s",
            ),
            (
                "Общо време",
                f"{result.total_seconds:.3f} s",
            ),
        ]

        if request.dataset.sheet_name is not None:

            rows.insert(
                1,
                (
                    "Работен лист",
                    request.dataset.sheet_name,
                ),
            )

        self._fill_table(
            self._summary_table,
            rows,
        )

    def _populate_metrics(self) -> None:

        result = self._result

        if result is None:
            return

        evaluation = result.evaluation

        is_classification = (
            evaluation.task_type == "classification"
        )

        if is_classification:

            definitions = CLASSIFICATION_METRICS

            self._metrics_description_label.setText(
                "Метрики за класификация. "
                "По-високите стойности обикновено "
                "означават по-добро представяне. "
                "Precision, Recall и F1 са претеглени "
                "според броя наблюдения във всеки клас."
            )

        else:

            definitions = REGRESSION_METRICS

            self._metrics_description_label.setText(
                "Метрики за регресия. "
                "По-ниски стойности на MAE, MSE и RMSE "
                "означават по-малки грешки. "
                "По-висока стойност на R² обикновено "
                "означава по-добро представяне."
            )

        rows = []

        for key, name, description in definitions:

            value = evaluation.metrics.get(key)

            if value is None:

                formatted_value = "Неприложимо"

            elif not isfinite(value):

                formatted_value = "Невалидна стойност"

            elif is_classification:

                formatted_value = f"{value * 100:.2f}%"

            else:

                formatted_value = format_result_value(
                    value
                )

            rows.append(
                (
                    name,
                    formatted_value,
                    description,
                )
            )

        self._fill_table(
            self._metrics_table,
            rows,
        )

        self._metrics_table.resizeRowsToContents()

    def _clear_confusion_matrix(self) -> None:

        self._confusion_matrix_table.clear()

        self._confusion_matrix_table.setRowCount(0)

        self._confusion_matrix_table.setColumnCount(0)

        self._confusion_summary_label.clear()

    def _populate_visualization(self) -> None:

        result = self._result

        if result is None:
            return

        evaluation = result.evaluation

        self._clear_confusion_matrix()

        self._regression_plot.set_values((), ())

        self._regression_summary_label.clear()

        if evaluation.task_type == "classification":

            self._populate_confusion_matrix(
                evaluation
            )

            self._visualization_stack.setCurrentWidget(
                self._classification_page
            )

            self._tabs.setTabText(
                2,
                "Confusion Matrix",
            )

        else:

            self._populate_regression_plot(
                evaluation
            )

            self._visualization_stack.setCurrentWidget(
                self._regression_page
            )

            self._tabs.setTabText(
                2,
                "Графика",
            )

    def _populate_confusion_matrix(
        self,
        evaluation: ModelEvaluationResult,
    ) -> None:

        matrix = evaluation.confusion_matrix
        labels = evaluation.class_labels

        if matrix is None:

            self._confusion_summary_label.setText(
                "Няма налична матрица на объркванията."
            )

            return

        table = self._confusion_matrix_table

        table.setRowCount(len(labels))

        table.setColumnCount(len(labels))

        table.setVerticalHeaderLabels(
            list(labels)
        )

        table.setHorizontalHeaderLabels(
            list(labels)
        )

        total = 0
        correct = 0

        for row_index, row in enumerate(matrix):

            for column_index, value in enumerate(row):

                item = self._create_item(value)

                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                total += value

                if row_index == column_index:

                    correct += value

                    font = item.font()

                    font.setBold(True)

                    item.setFont(font)

                    item.setBackground(
                        table.palette().brush(
                            QPalette.ColorRole.AlternateBase
                        )
                    )

                table.setItem(
                    row_index,
                    column_index,
                    item,
                )

        self._confusion_summary_label.setText(
            f"Правилни прогнози: {correct}\n"
            f"Грешни прогнози: {total - correct}\n"
            f"Общо тестови прогнози: {total}"
        )

    def _populate_regression_plot(
        self,
        evaluation: ModelEvaluationResult,
    ) -> None:

        actual = tuple(
            float(value)
            for value in evaluation.y_true
        )

        predicted = tuple(
            float(value)
            for value in evaluation.y_pred
        )

        self._regression_plot.set_values(
            actual,
            predicted,
        )

        plotted = (
            self._regression_plot.plotted_point_count
        )

        total = (
            self._regression_plot.total_point_count
        )

        self._regression_summary_label.setText(
            f"Визуализирани точки: {plotted} от {total}"
        )

    def _populate_predictions(self) -> None:

        result = self._result

        if result is None:
            return

        evaluation = result.evaluation

        self._predictions_model.set_evaluation(
            evaluation
        )

        self._predictions_count_label.setText(
            "Брой тестови прогнози: "
            f"{len(evaluation.y_pred)}"
        )