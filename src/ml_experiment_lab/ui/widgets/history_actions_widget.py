"""Преглед и изтриване на исторически ML експерименти."""

from __future__ import annotations

from math import isfinite

from PySide6.QtCore import Qt, Signal, Slot

from PySide6.QtGui import QPalette

from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ml_experiment_lab.experiment_history import (
    ExperimentHistoryError,
    ExperimentRecord,
)

from ml_experiment_lab.ui.widgets.experiment_history_widget import (
    ExperimentHistoryWidget,
    get_algorithm_name,
)

from ml_experiment_lab.ui.widgets.preprocessing_report_widget import (
    PreprocessingReportWidget,
)

from ml_experiment_lab.ui.widgets.training_results_widget import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS,
    PredictionsTableModel,
    RegressionPlotWidget,
    format_result_value,
)


class HistoricalResultsDialog(QDialog):
    """Показва резултатите от предишен ML експеримент.

    Не изисква оригиналния набор от данни или
    обучения scikit-learn модел.
    """

    def __init__(
        self,
        record: ExperimentRecord,
        summary_text: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        if not isinstance(record, ExperimentRecord):
            raise TypeError(
                "Очаква се валиден ExperimentRecord."
            )

        self._record = record

        self._evaluation = record.evaluation

        self.setWindowTitle(
            f"Исторически експеримент — {get_algorithm_name(record)}"
        )

        self.resize(1100, 720)

        self.setMinimumSize(650, 500)

        self._build_ui(summary_text)

    @property
    def record(self) -> ExperimentRecord:
        """Връща разглеждания исторически запис."""

        return self._record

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

        header = table.horizontalHeader()

        header.setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )

        header.setDefaultSectionSize(180)

        header.setStretchLastSection(True)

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

    def _build_ui(self, summary_text: str) -> None:

        layout = QVBoxLayout(self)

        layout.setSpacing(12)

        title = QLabel(
            "Резултати от исторически експеримент"
        )

        title.setObjectName("pageTitle")

        layout.addWidget(title)

        layout.addWidget(
            self._create_label(
                f"Алгоритъм: {get_algorithm_name(self._record)}\n"
                f"Файл: {self._record.dataset_name}\n"
                f"ID: {self._record.experiment_id}"
            )
        )

        layout.addWidget(
            self._create_label(
                "Показват се съхранените резултати "
                "от предишно обучение. "
                "Моделът не се обучава повторно."
            )
        )

        self._tabs = QTabWidget()

        self._tabs.setUsesScrollButtons(True)

        self._tabs.addTab(
            self._build_summary_tab(summary_text),
            "Обобщение",
        )

        self._tabs.addTab(
            self._build_metrics_tab(),
            "Метрики",
        )

        if self._record.task_type == "classification":

            self._tabs.addTab(
                self._build_confusion_matrix_tab(),
                "Confusion Matrix",
            )

        else:

            self._tabs.addTab(
                self._build_regression_tab(),
                "Графика",
            )

        self._tabs.addTab(
            self._build_predictions_tab(),
            "Прогнози",
        )

        self._preprocessing_report_widget = (
            PreprocessingReportWidget()
        )

        self._preprocessing_report_widget.set_report(
            self._record.preprocessing_report
        )

        self._tabs.addTab(
            self._preprocessing_report_widget,
            "Preprocessing",
        )

        # По подразбиране показваме метриките.
        self._tabs.setCurrentIndex(1)

        layout.addWidget(self._tabs, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Close
        )

        buttons.button(
            QDialogButtonBox.StandardButton.Close
        ).setText("Затвори")

        buttons.rejected.connect(self.reject)

        layout.addWidget(buttons)

    def _build_summary_tab(
        self,
        summary_text: str,
    ) -> QWidget:

        self._summary_text = QPlainTextEdit()

        self._summary_text.setReadOnly(True)

        self._summary_text.setPlainText(
            summary_text
        )

        return self._summary_text

    def _build_metrics_tab(self) -> QWidget:

        page = QWidget()

        layout = QVBoxLayout(page)

        layout.addWidget(
            self._create_label(
                "Метриките са изчислени при първоначалното "
                "оценяване върху тестовата извадка."
            )
        )

        self._metrics_table = QTableWidget(0, 3)

        self._metrics_table.setHorizontalHeaderLabels(
            [
                "Метрика",
                "Стойност",
                "Интерпретация",
            ]
        )

        self._configure_table(
            self._metrics_table
        )

        self._metrics_table.verticalHeader().hide()

        self._metrics_table.setColumnWidth(0, 180)

        self._metrics_table.setColumnWidth(1, 120)

        self._metrics_table.setWordWrap(True)

        is_classification = (
            self._record.task_type == "classification"
        )

        definitions = (
            CLASSIFICATION_METRICS
            if is_classification
            else REGRESSION_METRICS
        )

        metrics = self._record.metric_values

        self._metrics_table.setRowCount(
            len(definitions)
        )

        for row, (key, name, description) in enumerate(
            definitions
        ):

            value = metrics.get(key)

            if value is None:

                formatted_value = "Неприложимо"

            elif not isfinite(value):

                formatted_value = "Невалидна стойност"

            elif is_classification:

                formatted_value = (
                    f"{value * 100:.2f}%"
                )

            else:

                formatted_value = (
                    format_result_value(value)
                )

            values = (
                name,
                formatted_value,
                description,
            )

            for column, cell_value in enumerate(values):

                self._metrics_table.setItem(
                    row,
                    column,
                    self._create_item(cell_value),
                )

        self._metrics_table.resizeRowsToContents()

        layout.addWidget(
            self._metrics_table,
            1,
        )

        return page

    def _build_confusion_matrix_tab(self) -> QWidget:

        page = QWidget()

        layout = QVBoxLayout(page)

        layout.addWidget(
            self._create_label(
                "Редовете представляват действителните "
                "класове, а колоните — прогнозите."
            )
        )

        self._confusion_summary_label = (
            self._create_label()
        )

        layout.addWidget(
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

        layout.addWidget(
            self._confusion_matrix_table,
            1,
        )

        matrix = self._record.confusion_matrix

        labels = self._record.class_labels

        if matrix is None:

            self._confusion_summary_label.setText(
                "Няма налична Confusion Matrix."
            )

            return page

        table = self._confusion_matrix_table

        table.setRowCount(len(labels))

        table.setColumnCount(len(labels))

        table.setHorizontalHeaderLabels(
            list(labels)
        )

        table.setVerticalHeaderLabels(
            list(labels)
        )

        correct = 0

        total = 0

        for row, values in enumerate(matrix):

            for column, value in enumerate(values):

                item = self._create_item(value)

                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                total += value

                if row == column:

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
                    row,
                    column,
                    item,
                )

        self._confusion_summary_label.setText(
            f"Правилни прогнози: {correct}\n"
            f"Грешни прогнози: {total - correct}\n"
            f"Общо тестови прогнози: {total}"
        )

        return page

    def _build_regression_tab(self) -> QWidget:

        page = QWidget()

        layout = QVBoxLayout(page)

        layout.addWidget(
            self._create_label(
                "Actual vs Predicted — действителни "
                "и прогнозирани стойности."
            )
        )

        # Използваме вече подобрената регресионна графика.
        self._regression_plot = RegressionPlotWidget()

        self._regression_plot.set_values(
            tuple(
                float(value)
                for value in self._record.y_true
            ),
            tuple(
                float(value)
                for value in self._record.y_pred
            ),
        )

        layout.addWidget(
            self._regression_plot,
            1,
        )

        self._regression_summary_label = (
            self._create_label(
                "Визуализирани точки: "
                f"{self._regression_plot.plotted_point_count} "
                f"от {self._regression_plot.total_point_count}"
            )
        )

        layout.addWidget(
            self._regression_summary_label
        )

        layout.addWidget(
            self._create_label(
                "Оранжевият диагонал представлява "
                "идеална прогноза."
            )
        )

        return page

    def _build_predictions_tab(self) -> QWidget:

        page = QWidget()

        layout = QVBoxLayout(page)

        layout.addWidget(
            self._create_label(
                "Брой тестови прогнози: "
                f"{len(self._record.y_pred)}"
            )
        )

        self._predictions_model = (
            PredictionsTableModel(self)
        )

        self._predictions_model.set_evaluation(
            self._evaluation
        )

        self._predictions_table = QTableView()

        self._predictions_table.setModel(
            self._predictions_model
        )

        self._configure_table(
            self._predictions_table
        )

        self._predictions_table.verticalHeader().hide()

        self._predictions_table.setColumnWidth(
            0,
            70,
        )

        layout.addWidget(
            self._predictions_table,
            1,
        )

        layout.addWidget(
            self._create_label(
                "Номерацията показва позицията "
                "в тестовата извадка."
            )
        )

        return page


class HistoryActionsWidget(ExperimentHistoryWidget):
    """Разширява историята с преглед и изтриване."""

    history_changed = Signal()

    def _build_ui(self) -> None:
        """Добавя действия към съществуващата история."""

        super()._build_ui()

        actions_layout = QHBoxLayout()

        self._open_record_button = QPushButton(
            "Виж подробните резултати"
        )

        self._open_record_button.setEnabled(False)

        self._open_record_button.setMinimumHeight(34)

        actions_layout.addWidget(
            self._open_record_button,
            1,
        )

        self._delete_record_button = QPushButton(
            "Изтрий експеримента"
        )

        self._delete_record_button.setEnabled(False)

        self._delete_record_button.setMinimumHeight(34)

        actions_layout.addWidget(
            self._delete_record_button
        )

        self.layout().addLayout(actions_layout)

        self._open_record_button.clicked.connect(
            self.open_selected_record
        )

        self._delete_record_button.clicked.connect(
            self.delete_selected_record
        )

        self._history_table.itemDoubleClicked.connect(
            self.open_selected_record
        )

    @Slot()
    def _update_details(self) -> None:
        """Обновява подробностите и достъпните действия."""

        super()._update_details()

        has_selection = (
            self.selected_record is not None
        )

        self._open_record_button.setEnabled(
            has_selection
        )

        self._delete_record_button.setEnabled(
            has_selection
        )

    @Slot()
    def open_selected_record(self) -> None:
        """Отваря подробните исторически резултати."""

        record = self.selected_record

        if record is None:
            return

        dialog = HistoricalResultsDialog(
            record=record,
            summary_text=self._details_text.toPlainText(),
            parent=self,
        )

        try:
            dialog.exec()

        finally:
            dialog.deleteLater()

    @Slot()
    def delete_selected_record(self) -> None:
        """Изтрива избран експеримент след потвърждение."""

        record = self.selected_record

        if record is None:
            return

        answer = QMessageBox.question(
            self,
            "Изтриване на експеримент",
            (
                "Сигурни ли сте, че искате да изтриете "
                "избрания експеримент?\n\n"
                f"Алгоритъм: {get_algorithm_name(record)}\n"
                f"Файл: {record.dataset_name}\n"
                f"ID: {record.experiment_id}\n\n"
                "Това действие не може да бъде отменено."
            ),
            (
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
            ),
            QMessageBox.StandardButton.No,
        )

        if answer != QMessageBox.StandardButton.Yes:
            return

        try:

            self.history.remove(
                record.experiment_id
            )

        except ExperimentHistoryError as exc:

            QMessageBox.warning(
                self,
                "Грешка при изтриване",
                str(exc),
            )

            self.refresh()

            return

        self.refresh()

        self.history_changed.emit()