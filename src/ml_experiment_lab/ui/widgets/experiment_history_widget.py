"""Графична история на успешно завършените ML експерименти."""

from __future__ import annotations

from math import isfinite

from PySide6.QtCore import Qt, Slot

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_experiment_lab.experiment_history import (
    ExperimentHistory,
    ExperimentRecord,
)

from ml_experiment_lab.preprocessing import (
    CATEGORICAL_IMPUTATION_STRATEGIES,
    ENCODING_METHODS,
    NUMERIC_IMPUTATION_STRATEGIES,
    SCALING_METHODS,
)

from ml_experiment_lab.training import get_available_algorithms


TASK_NAMES = {
    "classification": "Класификация",
    "regression": "Регресия",
}


METRIC_NAMES = {
    "accuracy": "Accuracy",
    "precision_weighted": "Precision (weighted)",
    "recall_weighted": "Recall (weighted)",
    "f1_weighted": "F1 Score (weighted)",
    "mae": "MAE",
    "mse": "MSE",
    "rmse": "RMSE",
    "r2": "R²",
}


CLASSIFICATION_METRIC_KEYS = {
    "accuracy",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
}


def format_metric(
    name: str,
    value: float | None,
) -> str:
    """Форматира метрика според нейния тип."""

    if value is None:
        return "Неприложимо"

    if not isfinite(value):
        return "Невалидна стойност"

    if name in CLASSIFICATION_METRIC_KEYS:
        return f"{value * 100:.2f}%"

    return format(value, ".8g")


def get_algorithm_name(record: ExperimentRecord) -> str:
    """Връща потребителското име на алгоритъма."""

    return dict(
        get_available_algorithms(record.task_type)
    ).get(
        record.algorithm,
        record.algorithm,
    )


class ExperimentHistoryWidget(QWidget):
    """Визуализира и филтрира историята на експериментите."""

    HEADERS = (
        "ID",
        "Дата и час",
        "Набор от данни",
        "Тип задача",
        "Алгоритъм",
        "Целева колона",
        "Основна метрика",
        "Обучение",
        "Тестови наблюдения",
        "Характеристики",
    )

    def __init__(
        self,
        history: ExperimentHistory,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        if not isinstance(history, ExperimentHistory):
            raise TypeError(
                "Очаква се валиден ExperimentHistory."
            )

        self._history = history

        self._visible_records: tuple[
            ExperimentRecord, ...
        ] = ()

        self._build_ui()

        self.refresh()

    @property
    def history(self) -> ExperimentHistory:
        """Връща свързаната история."""

        return self._history

    @property
    def visible_records(self) -> tuple[ExperimentRecord, ...]:
        """Връща експериментите след филтриране."""

        return self._visible_records

    @property
    def selected_record(self) -> ExperimentRecord | None:
        """Връща избрания експеримент."""

        selected_rows = (
            self._history_table.selectionModel().selectedRows()
        )

        if not selected_rows:
            return None

        row = selected_rows[0].row()

        if 0 <= row < len(self._visible_records):
            return self._visible_records[row]

        return None

    @staticmethod
    def _create_label(text: str = "") -> QLabel:
        label = QLabel(text)

        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)

        return label

    def _build_ui(self) -> None:
        """Изгражда графичния интерфейс."""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        title = QLabel("История на експериментите")
        title.setObjectName("pageTitle")

        layout.addWidget(title)

        layout.addWidget(
            self._create_label(
                "Разгледайте успешно завършените ML "
                "експерименти и техните резултати."
            )
        )

        # Търсене и филтриране.
        filters_layout = QHBoxLayout()

        self._search_input = QLineEdit()

        self._search_input.setPlaceholderText(
            "Търсене по файл, алгоритъм, Target или ID..."
        )

        self._search_input.setClearButtonEnabled(True)

        self._search_input.setAccessibleName(
            "Търсене в историята"
        )

        filters_layout.addWidget(
            self._search_input,
            1,
        )

        self._task_filter_combo = QComboBox()

        self._task_filter_combo.addItem(
            "Всички задачи",
            "all",
        )

        self._task_filter_combo.addItem(
            "Класификация",
            "classification",
        )

        self._task_filter_combo.addItem(
            "Регресия",
            "regression",
        )

        filters_layout.addWidget(
            self._task_filter_combo
        )

        self._reset_filters_button = QPushButton(
            "Изчисти филтрите"
        )

        filters_layout.addWidget(
            self._reset_filters_button
        )

        layout.addLayout(filters_layout)

        # Брой показани експерименти.
        self._count_label = self._create_label()

        layout.addWidget(self._count_label)

        self._empty_label = self._create_label()

        layout.addWidget(self._empty_label)

        # Основна таблица.
        self._history_table = QTableWidget(
            0,
            len(self.HEADERS),
        )

        self._history_table.setHorizontalHeaderLabels(
            list(self.HEADERS)
        )

        self._history_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self._history_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )

        self._history_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )

        self._history_table.setAlternatingRowColors(True)

        self._history_table.setSortingEnabled(False)

        self._history_table.verticalHeader().hide()

        header = self._history_table.horizontalHeader()

        header.setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )

        header.setDefaultSectionSize(160)
        header.setStretchLastSection(True)

        column_widths = (
            95,
            170,
            190,
            125,
            210,
            170,
            170,
            110,
            145,
            135,
        )

        for index, width in enumerate(column_widths):

            self._history_table.setColumnWidth(
                index,
                width,
            )

        layout.addWidget(
            self._history_table,
            3,
        )

        # Информация за избрания експеримент.
        layout.addWidget(
            QLabel("Информация за избрания експеримент")
        )

        self._details_text = QPlainTextEdit()

        self._details_text.setReadOnly(True)

        self._details_text.setPlaceholderText(
            "Изберете експеримент от таблицата."
        )

        self._details_text.setAccessibleName(
            "Подробности за избрания експеримент"
        )

        layout.addWidget(
            self._details_text,
            2,
        )

        self._search_input.textChanged.connect(
            self.refresh
        )

        self._task_filter_combo.currentIndexChanged.connect(
            self.refresh
        )

        self._reset_filters_button.clicked.connect(
            self.reset_filters
        )

        self._history_table.itemSelectionChanged.connect(
            self._update_details
        )

    @staticmethod
    def _format_date(record: ExperimentRecord) -> str:
        """Показва датата в локалната часова зона."""

        return record.created_at.astimezone().strftime(
            "%d.%m.%Y %H:%M:%S"
        )

    @staticmethod
    def _format_primary_metric(
        record: ExperimentRecord,
    ) -> str:
        """Избира основна метрика за таблицата."""

        metrics = record.metric_values

        if record.task_type == "classification":

            return (
                "Accuracy: "
                + format_metric(
                    "accuracy",
                    metrics.get("accuracy"),
                )
            )

        return (
            "R²: "
            + format_metric(
                "r2",
                metrics.get("r2"),
            )
        )

    def _matches_search(
        self,
        record: ExperimentRecord,
        search_text: str,
    ) -> bool:
        """Проверява дали записът отговаря на търсенето."""

        if not search_text:
            return True

        searchable_text = " ".join(
            (
                record.experiment_id,
                record.dataset_name,
                record.dataset_sheet_name or "",
                record.task_type,
                TASK_NAMES.get(
                    record.task_type,
                    record.task_type,
                ),
                record.algorithm,
                get_algorithm_name(record),
                record.target_column,
                *record.feature_columns,
            )
        ).casefold()

        search_terms = search_text.casefold().split()

        return all(
            term in searchable_text
            for term in search_terms
        )

    @staticmethod
    def _create_item(value: object) -> QTableWidgetItem:
        """Създава клетка само за четене."""

        text = str(value)

        item = QTableWidgetItem(text)

        item.setToolTip(text)

        item.setFlags(
            item.flags()
            & ~Qt.ItemFlag.ItemIsEditable
        )

        return item

    @Slot()
    def refresh(self) -> None:
        """Обновява таблицата според историята и филтрите."""

        selected = self.selected_record

        selected_id = (
            selected.experiment_id
            if selected is not None
            else None
        )

        search_text = self._search_input.text().strip()

        task_filter = (
            self._task_filter_combo.currentData()
        )

        records = tuple(
            record
            for record in self._history.records
            if (
                task_filter == "all"
                or record.task_type == task_filter
            )
            and self._matches_search(
                record,
                search_text,
            )
        )

        self._visible_records = records

        table = self._history_table

        previous_signal_state = table.blockSignals(True)

        try:
            table.clearContents()
            table.setRowCount(0)
            table.setRowCount(len(records))

            selected_row = -1

            for row_index, record in enumerate(records):

                values = (
                    record.experiment_id[:8],
                    self._format_date(record),
                    record.dataset_name,
                    TASK_NAMES.get(
                        record.task_type,
                        record.task_type,
                    ),
                    get_algorithm_name(record),
                    record.target_column,
                    self._format_primary_metric(record),
                    f"{record.training_seconds:.3f} s",
                    record.test_row_count,
                    record.feature_count,
                )

                for column_index, value in enumerate(values):

                    item = self._create_item(value)

                    if column_index == 0:

                        item.setData(
                            Qt.ItemDataRole.UserRole,
                            record.experiment_id,
                        )

                        item.setToolTip(
                            record.experiment_id
                        )

                    table.setItem(
                        row_index,
                        column_index,
                        item,
                    )

                if record.experiment_id == selected_id:
                    selected_row = row_index

            if records:

                if selected_row == -1:
                    selected_row = 0

                table.selectRow(selected_row)

        finally:
            table.blockSignals(previous_signal_state)

        self._count_label.setText(
            f"Показани експерименти: {len(records)} "
            f"от {self._history.count}"
        )

        if self._history.is_empty:

            self._empty_label.setText(
                "Все още няма съхранени експерименти. "
                "Стартирайте обучение от страницата „Модели“."
            )

            self._empty_label.show()

        elif not records:

            self._empty_label.setText(
                "Няма експерименти, които отговарят "
                "на избраните филтри."
            )

            self._empty_label.show()

        else:

            self._empty_label.clear()
            self._empty_label.hide()

        self._update_details()

    @Slot()
    def reset_filters(self) -> None:
        """Възстановява всички експерименти в таблицата."""

        search_state = self._search_input.blockSignals(True)

        task_state = (
            self._task_filter_combo.blockSignals(True)
        )

        try:
            self._search_input.clear()
            self._task_filter_combo.setCurrentIndex(0)

        finally:
            self._search_input.blockSignals(search_state)

            self._task_filter_combo.blockSignals(
                task_state
            )

        self.refresh()

    @Slot()
    def _update_details(self) -> None:
        """Показва информация за избрания запис."""

        record = self.selected_record

        if record is None:
            self._details_text.clear()
            return

        configuration = (
            record.preprocessing_configuration
        )

        details = [
            "ИДЕНТИФИКАЦИЯ",
            f"ID: {record.experiment_id}",
            f"Дата и час: {self._format_date(record)}",
            f"Файл: {record.dataset_name}",
        ]

        if record.dataset_sheet_name is not None:

            details.append(
                f"Работен лист: {record.dataset_sheet_name}"
            )

        details.extend(
            [
                f"Dataset SHA-256: {record.dataset_fingerprint}",
                "",
                "КОНФИГУРАЦИЯ",
                (
                    "Тип задача: "
                    f"{TASK_NAMES.get(record.task_type, record.task_type)}"
                ),
                f"Алгоритъм: {get_algorithm_name(record)}",
                f"Целева колона: {record.target_column}",
                "Входни колони: " + ", ".join(record.feature_columns),
                f"Random State: {record.random_state}",
                f"Заявена тестова извадка: {record.test_size * 100:.2f}%",
                (
                    "Действителна тестова извадка: "
                    f"{record.actual_test_size * 100:.2f}%"
                ),
                "",
                "ПРЕДВАРИТЕЛНА ОБРАБОТКА",
                (
                    "Числово попълване: "
                    + NUMERIC_IMPUTATION_STRATEGIES[
                        configuration.numeric_imputation_strategy
                    ]
                ),
                (
                    "Категориално попълване: "
                    + CATEGORICAL_IMPUTATION_STRATEGIES[
                        configuration.categorical_imputation_strategy
                    ]
                ),
                (
                    "Числова константа: "
                    f"{configuration.numeric_fill_value}"
                ),
                (
                    "Категориална константа: "
                    f"{configuration.categorical_fill_value}"
                ),
                (
                    "Мащабиране: "
                    + SCALING_METHODS[
                        configuration.scaling_method
                    ]
                ),
                (
                    "Кодиране: "
                    + ENCODING_METHODS[
                        configuration.encoding_method
                    ]
                ),
                (
                    "Премахване на празни колони: "
                    + (
                        "Да"
                        if configuration.drop_empty_columns
                        else "Не"
                    )
                ),
                (
                    "Премахване на постоянни характеристики: "
                    + (
                        "Да"
                        if configuration.drop_constant_features
                        else "Не"
                    )
                ),
                "",
                "ДАННИ И ХАРАКТЕРИСТИКИ",
                f"Оригинални наблюдения: {record.original_row_count}",
                f"Изключени наблюдения: {record.excluded_row_count}",
                f"Тренировъчни наблюдения: {record.training_row_count}",
                f"Тестови наблюдения: {record.test_row_count}",
                f"Крайни характеристики: {record.feature_count}",
                f"Диагностични предупреждения: {record.warning_count}",
                "",
                "МЕТРИКИ",
            ]
        )

        for name, value in record.metrics:

            metric_name = METRIC_NAMES.get(name, name)

            details.append(
                f"{metric_name}: {format_metric(name, value)}"
            )

        details.extend(
            [
                "",
                "ВРЕМЕ ЗА ИЗПЪЛНЕНИЕ",
                (
                    "Предварителна обработка и обучение: "
                    f"{record.training_seconds:.3f} s"
                ),
                f"Оценяване: {record.evaluation_seconds:.3f} s",
                f"Генериране на отчет: {record.report_seconds:.3f} s",
                f"Общо време: {record.total_seconds:.3f} s",
            ]
        )

        self._details_text.setPlainText(
            "\n".join(details)
        )