"""Страница за конфигуриране, обучение и оценяване на ML модели."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, Signal, Slot

from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ml_experiment_lab.experiment_history import (
    ExperimentHistory,
    create_experiment_record,
)

from ml_experiment_lab.preprocessing import (
    CATEGORICAL_IMPUTATION_STRATEGIES,
    ENCODING_METHODS,
    NUMERIC_IMPUTATION_STRATEGIES,
    SCALING_METHODS,
    PreprocessingConfiguration,
)

from ml_experiment_lab.training import (
    TaskType,
    get_available_algorithms,
)

from ml_experiment_lab.ui.pages.experiments_page import (
    ExperimentsPage,
)

from ml_experiment_lab.ui.widgets.preprocessing_settings_widget import (
    PreprocessingSettingsWidget,
)

from ml_experiment_lab.ui.widgets.training_results_widget import (
    TrainingResultsWidget,
)

from ml_experiment_lab.ui.workers.training_controller import (
    TrainingController,
)

from ml_experiment_lab.ui.workers.training_worker import (
    TrainingRequest,
    TrainingResult,
)


logger = logging.getLogger(__name__)


TASK_TYPE_NAMES = {
    "classification": "Класификация",
    "regression": "Регресия",
}


class ModelsPage(QWidget):
    """Страница за конфигуриране и обучение на ML модели."""

    history_changed = Signal()

    def __init__(
        self,
        experiments_page: ExperimentsPage | None = None,
        parent: QWidget | None = None,
        *,
        experiment_history: ExperimentHistory | None = None,
    ) -> None:
        super().__init__(parent)

        self._experiments_page = experiments_page

        if experiment_history is not None:
            if not isinstance(
                experiment_history,
                ExperimentHistory,
            ):
                raise TypeError(
                    "Очаква се валиден ExperimentHistory."
                )

            self._experiment_history = experiment_history

        else:
            self._experiment_history = ExperimentHistory()

        self._training_controller = TrainingController(self)

        self._training_result: TrainingResult | None = None

        self._active_request: TrainingRequest | None = None

        self._build_ui()
        self.refresh_experiment_configuration()

    @property
    def experiment_history(self) -> ExperimentHistory:
        """Връща историята на успешно завършените експерименти."""

        return self._experiment_history

    @property
    def selected_task_type(self) -> TaskType:
        """Връща избрания тип ML задача."""

        return self._task_combo.currentData()

    @property
    def selected_algorithm(self) -> str | None:
        """Връща избрания алгоритъм."""

        return self._algorithm_combo.currentData()

    @property
    def test_size(self) -> float:
        """Връща дела на тестовата извадка."""

        return self._test_size_spin.value() / 100

    @property
    def random_state(self) -> int:
        """Връща началната стойност за възпроизводимост."""

        return self._random_state_spin.value()

    @property
    def preprocessing_configuration(
        self,
    ) -> PreprocessingConfiguration | None:
        """Връща настройките за предварителна обработка."""

        return (
            self._preprocessing_settings_widget
            .preprocessing_configuration
        )

    @property
    def is_preprocessing_valid(self) -> bool:
        """Проверява валидността на Preprocessing настройките."""

        return self._preprocessing_settings_widget.is_valid

    @property
    def is_configuration_valid(self) -> bool:
        """Проверява готовността на конфигурацията."""

        return not self._get_configuration_problems()

    @property
    def is_training(self) -> bool:
        """Проверява дали има активно обучение."""

        return self._training_controller.is_running

    @property
    def training_result(self) -> TrainingResult | None:
        """Връща резултата от текущия завършен експеримент."""

        return self._training_result

    @staticmethod
    def _create_label(text: str = "") -> QLabel:
        """Създава текстов етикет с пренасяне на редовете."""

        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)

        return label

    def _build_ui(self) -> None:
        """Изгражда основния графичен интерфейс."""

        page_layout = QVBoxLayout(self)
        page_layout.setSpacing(12)

        title = QLabel("Модели")
        title.setObjectName("pageTitle")

        subtitle = self._create_label(
            "Конфигурирайте, обучете и оценете "
            "модел за машинно обучение."
        )

        page_layout.addWidget(title)
        page_layout.addWidget(subtitle)

        # Основни раздели.
        self._page_tabs = QTabWidget()
        self._page_tabs.setMovable(False)
        self._page_tabs.setTabsClosable(False)
        self._page_tabs.setUsesScrollButtons(True)

        page_layout.addWidget(self._page_tabs, 1)

        self._configuration_tab = (
            self._build_configuration_tab()
        )

        self._page_tabs.addTab(
            self._configuration_tab,
            "Конфигурация и обучение",
        )

        self._training_results_widget = (
            TrainingResultsWidget()
        )

        self._page_tabs.addTab(
            self._training_results_widget,
            "Резултати",
        )

        self._page_tabs.setCurrentWidget(
            self._configuration_tab
        )

        self._connect_signals()
        self._update_algorithms()

    def _build_configuration_tab(self) -> QWidget:
        """Изгражда раздела за настройки и обучение."""

        page = QWidget()

        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)

        self._scroll_area = QScrollArea()
        self._scroll_area.setWidgetResizable(True)

        self._scroll_area.setFrameShape(
            QFrame.Shape.NoFrame
        )

        self._scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self._scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        page_layout.addWidget(self._scroll_area, 1)

        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)

        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(12)

        self._scroll_area.setWidget(content_widget)

        content_layout.addWidget(
            self._build_experiment_group()
        )

        self._model_group = self._build_model_group()
        content_layout.addWidget(self._model_group)

        self._preprocessing_group = (
            self._build_preprocessing_group()
        )

        content_layout.addWidget(
            self._preprocessing_group
        )

        content_layout.addWidget(
            self._build_summary_group()
        )

        content_layout.addWidget(
            self._build_training_group()
        )

        information_label = self._create_label(
            "Предварителната обработка се обучава "
            "единствено върху тренировъчните данни. "
            "Тестовите данни се използват за оценяване "
            "на обучения модел."
        )

        content_layout.addWidget(information_label)
        content_layout.addStretch(1)

        return page

    def _build_experiment_group(self) -> QGroupBox:
        """Изгражда секцията за избрания експеримент."""

        group = QGroupBox(
            "Конфигурация на експеримента"
        )

        layout = QVBoxLayout(group)

        self._configuration_label = self._create_label(
            "Информацията за експеримента ще се показва тук."
        )

        layout.addWidget(self._configuration_label)

        return group

    def _build_model_group(self) -> QGroupBox:
        """Изгражда настройките на ML модела."""

        group = QGroupBox("Настройки на ML модела")

        layout = QFormLayout(group)
        layout.setSpacing(8)

        layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        layout.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )

        # Тип задача.
        self._task_combo = QComboBox()

        for task_id, task_name in TASK_TYPE_NAMES.items():
            self._task_combo.addItem(task_name, task_id)

        self._task_combo.setToolTip(
            "Изберете дали моделът трябва да прогнозира "
            "категория или числова стойност."
        )

        layout.addRow(
            "Тип задача:",
            self._task_combo,
        )

        # Алгоритъм.
        self._algorithm_combo = QComboBox()
        self._algorithm_combo.setMinimumWidth(280)

        self._algorithm_combo.setToolTip(
            "Изберете алгоритъм, подходящ за типа задача."
        )

        layout.addRow(
            "Алгоритъм:",
            self._algorithm_combo,
        )

        # Тестова извадка.
        self._test_size_spin = QDoubleSpinBox()

        self._test_size_spin.setRange(5, 50)
        self._test_size_spin.setDecimals(0)
        self._test_size_spin.setSingleStep(5)
        self._test_size_spin.setValue(20)
        self._test_size_spin.setSuffix(" %")

        self._test_size_spin.setToolTip(
            "Процент от редовете, използван за тестване."
        )

        layout.addRow(
            "Тестова извадка:",
            self._test_size_spin,
        )

        # Random State.
        self._random_state_spin = QSpinBox()

        self._random_state_spin.setRange(
            0,
            2_147_483_647,
        )

        self._random_state_spin.setValue(42)

        self._random_state_spin.setToolTip(
            "Начална стойност за възпроизводимо "
            "разделяне и обучение."
        )

        layout.addRow(
            "Начално състояние (Random State):",
            self._random_state_spin,
        )

        return group

    def _build_preprocessing_group(self) -> QGroupBox:
        """Изгражда секцията за предварителна обработка."""

        group = QGroupBox(
            "Предварителна обработка на данните"
        )

        layout = QVBoxLayout(group)

        self._preprocessing_settings_widget = (
            PreprocessingSettingsWidget()
        )

        layout.addWidget(
            self._preprocessing_settings_widget
        )

        return group

    def _build_summary_group(self) -> QGroupBox:
        """Изгражда обобщението на конфигурацията."""

        group = QGroupBox(
            "Обобщение на конфигурацията"
        )

        layout = QVBoxLayout(group)
        layout.setSpacing(8)

        self._model_summary_label = self._create_label()

        layout.addWidget(self._model_summary_label)

        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)

        layout.addWidget(separator)

        self._preprocessing_summary_label = (
            self._create_label()
        )

        layout.addWidget(
            self._preprocessing_summary_label
        )

        self._configuration_status_label = (
            self._create_label()
        )

        layout.addWidget(
            self._configuration_status_label
        )

        return group

    def _build_training_group(self) -> QGroupBox:
        """Изгражда секцията за стартиране на обучение."""

        group = QGroupBox("Обучение на ML модел")

        layout = QVBoxLayout(group)
        layout.setSpacing(10)

        description = self._create_label(
            "Стартирайте обучение с текущата конфигурация. "
            "След успешно оценяване подробните резултати "
            "ще се отворят автоматично."
        )

        layout.addWidget(description)

        self._train_button = QPushButton(
            "Стартирай обучение"
        )

        self._train_button.setMinimumHeight(38)
        self._train_button.setEnabled(False)

        self._train_button.setAccessibleName(
            "Стартирай обучение на ML модел"
        )

        layout.addWidget(self._train_button)

        # Неопределен индикатор за изпълнение.
        self._training_progress_bar = QProgressBar()

        self._training_progress_bar.setRange(0, 0)
        self._training_progress_bar.setTextVisible(False)

        self._training_progress_bar.setAccessibleName(
            "Индикатор за изпълнение на обучението"
        )

        self._training_progress_bar.hide()

        layout.addWidget(self._training_progress_bar)

        self._training_status_label = self._create_label(
            "Няма стартирано обучение."
        )

        layout.addWidget(self._training_status_label)

        self._training_result_label = self._create_label(
            "Все още няма резултати от обучение."
        )

        self._training_result_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        layout.addWidget(self._training_result_label)

        self._view_results_button = QPushButton(
            "Виж подробните резултати"
        )

        self._view_results_button.setEnabled(False)

        layout.addWidget(self._view_results_button)

        # Информация за историята.
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)

        layout.addWidget(separator)

        self._history_count_label = self._create_label()

        layout.addWidget(self._history_count_label)

        self._history_status_label = self._create_label(
            "Историята се съхранява в текущата сесия."
        )

        layout.addWidget(self._history_status_label)

        self._update_history_count()

        return group

    def _connect_signals(self) -> None:
        """Свързва контролите и работния контролер."""

        self._task_combo.currentIndexChanged.connect(
            self._on_task_type_changed
        )

        self._algorithm_combo.currentIndexChanged.connect(
            self._on_model_settings_changed
        )

        self._test_size_spin.valueChanged.connect(
            self._on_model_settings_changed
        )

        self._random_state_spin.valueChanged.connect(
            self._on_model_settings_changed
        )

        self._preprocessing_settings_widget.configuration_changed.connect(
            self._on_preprocessing_settings_changed
        )

        self._train_button.clicked.connect(
            self.start_training
        )

        self._view_results_button.clicked.connect(
            self.show_training_results
        )

        self._training_controller.started.connect(
            self._on_training_started
        )

        self._training_controller.progress_changed.connect(
            self._on_training_progress
        )

        self._training_controller.succeeded.connect(
            self._on_training_succeeded
        )

        self._training_controller.failed.connect(
            self._on_training_failed
        )

        self._training_controller.finished.connect(
            self._on_training_finished
        )

        self.history_changed.connect(
            self._update_history_count
        )

    def _on_task_type_changed(self, _index: int) -> None:
        """Обновява алгоритмите при смяна на задачата."""

        self._update_algorithms()

    def _on_model_settings_changed(self, *_args) -> None:
        """Обновява обобщението при промяна на настройките."""

        self._update_configuration_summary()

    def _on_preprocessing_settings_changed(self) -> None:
        """Обновява обобщението на Preprocessing."""

        self._update_configuration_summary()

    def _update_algorithms(self) -> None:
        """Зарежда алгоритмите за избрания тип задача."""

        task_type = self.selected_task_type

        previous_signal_state = (
            self._algorithm_combo.blockSignals(True)
        )

        try:
            self._algorithm_combo.clear()

            if task_type in TASK_TYPE_NAMES:
                for algorithm_id, algorithm_name in (
                    get_available_algorithms(task_type)
                ):
                    self._algorithm_combo.addItem(
                        algorithm_name,
                        algorithm_id,
                    )

        finally:
            self._algorithm_combo.blockSignals(
                previous_signal_state
            )

        self._update_configuration_summary()

    def _update_model_summary(self) -> None:
        """Обновява обобщението на ML настройките."""

        task_name = TASK_TYPE_NAMES.get(
            self.selected_task_type,
            "Не е избран",
        )

        algorithm_name = (
            self._algorithm_combo.currentText()
            or "Не е избран"
        )

        test_percentage = self._test_size_spin.value()

        training_percentage = 100 - test_percentage

        details = [
            "Настройки на ML модела:",
            f"Тип задача: {task_name}",
            f"Алгоритъм: {algorithm_name}",
            f"Тренировъчна извадка: {training_percentage:.0f}%",
            f"Тестова извадка: {test_percentage:.0f}%",
            (
                "Начално състояние (Random State): "
                f"{self.random_state}"
            ),
        ]

        self._model_summary_label.setText(
            "\n".join(details)
        )

    def _update_preprocessing_summary(self) -> None:
        """Обновява обобщението за предварителната обработка."""

        configuration = self.preprocessing_configuration

        if configuration is None:
            self._preprocessing_summary_label.setText(
                "Предварителна обработка:\n"
                "Невалидни настройки. "
                "Коригирайте въведените стойности "
                "в секцията за предварителна обработка."
            )

            return

        numeric_strategy = NUMERIC_IMPUTATION_STRATEGIES[
            configuration.numeric_imputation_strategy
        ]

        categorical_strategy = CATEGORICAL_IMPUTATION_STRATEGIES[
            configuration.categorical_imputation_strategy
        ]

        scaling_name = SCALING_METHODS[
            configuration.scaling_method
        ]

        encoding_name = ENCODING_METHODS[
            configuration.encoding_method
        ]

        drop_empty_text = (
            "Да" if configuration.drop_empty_columns else "Не"
        )

        drop_constant_text = (
            "Да" if configuration.drop_constant_features else "Не"
        )

        details = [
            "Предварителна обработка:",
            f"Числово попълване: {numeric_strategy}",
        ]

        if configuration.numeric_imputation_strategy == "constant":
            details.append(
                "Числова константа: "
                f"{configuration.numeric_fill_value}"
            )

        details.append(
            f"Категориално попълване: {categorical_strategy}"
        )

        if configuration.categorical_imputation_strategy == "constant":
            details.append(
                "Категориална константа: "
                f"{configuration.categorical_fill_value}"
            )

        elif not configuration.drop_empty_columns:
            details.append(
                "Резервна категориална константа: "
                f"{configuration.categorical_fill_value}"
            )

        details.extend(
            [
                f"Мащабиране: {scaling_name}",
                f"Категориално кодиране: {encoding_name}",
                (
                    "Премахване на изцяло празни колони: "
                    f"{drop_empty_text}"
                ),
                (
                    "Премахване на постоянни характеристики: "
                    f"{drop_constant_text}"
                ),
                "Автоматично извличане на датни характеристики: Да",
            ]
        )

        self._preprocessing_summary_label.setText(
            "\n".join(details)
        )

    def _get_configuration_problems(self) -> list[str]:
        """Връща проблемите в текущата конфигурация."""

        problems = []

        if self._experiments_page is None:
            problems.append(
                "Страницата за експерименти не е свързана."
            )

        elif self._experiments_page.experiment_configuration is None:
            problems.append(
                "Не е завършена конфигурацията "
                "на експеримента."
            )

        task_type = self.selected_task_type

        if task_type not in TASK_TYPE_NAMES:
            problems.append(
                "Не е избран валиден тип ML задача."
            )

        else:
            available_algorithms = dict(
                get_available_algorithms(task_type)
            )

            if self.selected_algorithm not in available_algorithms:
                problems.append(
                    "Не е избран валиден ML алгоритъм."
                )

        if not self.is_preprocessing_valid:
            problems.append(
                "Настройките за предварителна "
                "обработка са невалидни."
            )

        return problems

    def _update_configuration_status(self) -> None:
        """Обновява състоянието на конфигурацията."""

        problems = self._get_configuration_problems()

        if problems:
            status_lines = [
                "Състояние: Конфигурацията не е готова."
            ]

            status_lines.extend(
                f"• {problem}"
                for problem in problems
            )

            self._configuration_status_label.setText(
                "\n".join(status_lines)
            )

        else:
            self._configuration_status_label.setText(
                "Състояние: Конфигурацията е валидна.\n"
                "Настройките са готови за предаване "
                "към механизма за обучение."
            )

        self._train_button.setEnabled(
            not problems and not self.is_training
        )

        self._view_results_button.setEnabled(
            self._training_result is not None
            and not self.is_training
        )

    def _update_configuration_summary(self) -> None:
        """Обновява всички секции на обобщението."""

        self._update_model_summary()
        self._update_preprocessing_summary()
        self._update_configuration_status()

    @Slot()
    def _update_history_count(self) -> None:
        """Обновява броя на съхранените експерименти."""

        self._history_count_label.setText(
            "Съхранени експерименти в текущата сесия: "
            f"{self._experiment_history.count}"
        )

    def refresh_experiment_configuration(self) -> None:
        """Обновява информацията за избрания експеримент."""

        self._update_history_count()

        if self._experiments_page is None:
            self._configuration_label.setText(
                "Страницата за експерименти не е свързана."
            )

            self._update_configuration_summary()

            return

        configuration = (
            self._experiments_page.experiment_configuration
        )

        if configuration is None:
            self._configuration_label.setText(
                "Няма завършена конфигурация. "
                "Отворете раздел „Експерименти“ и изберете "
                "набор от данни, целева колона "
                "и поне една входна колона."
            )

            self._update_configuration_summary()

            return

        dataset = configuration.dataset

        details = [
            f"Файл: {dataset.path.name}",
            f"Целева колона: {configuration.target_column}",
            (
                "Входни колони: "
                + ", ".join(configuration.feature_columns)
            ),
            (
                "Брой входни характеристики: "
                f"{len(configuration.feature_columns)}"
            ),
        ]

        if dataset.sheet_name is not None:
            details.append(
                f"Работен лист: {dataset.sheet_name}"
            )

        self._configuration_label.setText(
            "\n".join(details)
        )

        self._update_configuration_summary()

    def _create_training_request(self) -> TrainingRequest:
        """Създава независима заявка за обучение."""

        problems = self._get_configuration_problems()

        if problems:
            raise ValueError("\n".join(problems))

        if self._experiments_page is None:
            raise ValueError(
                "Няма свързана страница за експерименти."
            )

        configuration = (
            self._experiments_page.experiment_configuration
        )

        preprocessing_configuration = (
            self.preprocessing_configuration
        )

        algorithm = self.selected_algorithm

        if (
            configuration is None
            or preprocessing_configuration is None
            or algorithm is None
        ):
            raise ValueError(
                "Конфигурацията за обучение е непълна."
            )

        return TrainingRequest(
            dataset=configuration.dataset,
            target_column=configuration.target_column,
            feature_columns=tuple(
                configuration.feature_columns
            ),
            task_type=self.selected_task_type,
            algorithm=algorithm,
            test_size=self.test_size,
            random_state=self.random_state,
            preprocessing_configuration=(
                preprocessing_configuration
            ),
        )

    @staticmethod
    def _format_request(request: TrainingRequest) -> str:
        """Форматира идентификацията на експеримента."""

        task_name = TASK_TYPE_NAMES.get(
            request.task_type,
            request.task_type,
        )

        algorithm_name = dict(
            get_available_algorithms(request.task_type)
        ).get(
            request.algorithm,
            request.algorithm,
        )

        details = [
            f"Файл: {request.dataset.path.name}",
            f"Целева колона: {request.target_column}",
            f"Тип задача: {task_name}",
            f"Алгоритъм: {algorithm_name}",
            f"Тестова извадка: {request.test_size * 100:.0f}%",
            f"Random State: {request.random_state}",
        ]

        if request.dataset.sheet_name is not None:
            details.insert(
                1,
                f"Работен лист: {request.dataset.sheet_name}",
            )

        return "\n".join(details)

    @Slot()
    def show_training_configuration(self) -> None:
        """Показва раздела за конфигурация и обучение."""

        self._page_tabs.setCurrentWidget(
            self._configuration_tab
        )

    @Slot()
    def show_training_results(self) -> None:
        """Показва подробните резултати."""

        if self.is_training:
            return

        if self._training_result is None:
            return

        self._page_tabs.setCurrentWidget(
            self._training_results_widget
        )

    def _clear_training_results(self) -> None:
        """Изчиства текущия резултат, но не и историята."""

        self._training_result = None

        self._training_results_widget.clear_result()

        self._view_results_button.setEnabled(False)

    @Slot()
    def start_training(self) -> None:
        """Стартира обучение от текущата конфигурация."""

        if self.is_training:
            return

        self.show_training_configuration()
        self.refresh_experiment_configuration()

        try:
            request = self._create_training_request()

        except ValueError as exc:
            self._training_status_label.setText(
                f"Обучението не може да стартира:\n{exc}"
            )

            return

        # Изчистваме само текущия визуализиран резултат.
        # Предишните записи остават в историята.
        self._clear_training_results()

        self._active_request = request

        self._training_result_label.setText(
            "Текущ експеримент:\n"
            + self._format_request(request)
        )

        try:
            self._training_controller.start(request)

        except (RuntimeError, TypeError) as exc:
            self._active_request = None

            self._training_status_label.setText(
                f"Обучението не може да стартира: {exc}"
            )

            self._training_result_label.setText(
                "Няма резултати от този експеримент."
            )

            self._update_configuration_summary()

    def _set_training_controls_enabled(
        self,
        enabled: bool,
    ) -> None:
        """Разрешава или забранява промяната на настройките."""

        self._model_group.setEnabled(enabled)
        self._preprocessing_group.setEnabled(enabled)

    @Slot()
    def _on_training_started(self) -> None:
        """Обновява интерфейса при стартиране."""

        self._set_training_controls_enabled(False)

        self._train_button.setEnabled(False)
        self._view_results_button.setEnabled(False)

        self._page_tabs.setTabEnabled(1, False)

        self._train_button.setText(
            "Изпълнява се обучение..."
        )

        self._training_status_label.setText(
            "Стартиране на ML експеримента..."
        )

        self._history_status_label.setText(
            "Нов запис ще бъде добавен "
            "при успешно приключване на експеримента."
        )

        self._training_progress_bar.show()

    @Slot(str)
    def _on_training_progress(self, message: str) -> None:
        """Показва текущия етап на експеримента."""

        self._training_status_label.setText(message)

    def _save_experiment_to_history(
        self,
        result: TrainingResult,
    ) -> bool:
        """Добавя успешно завършения експеримент към историята."""

        try:
            record = create_experiment_record(
                dataset=result.request.dataset,
                experiment=result.experiment,
                evaluation=result.evaluation,
                preprocessing_report=result.preprocessing_report,
                training_seconds=result.training_seconds,
                evaluation_seconds=result.evaluation_seconds,
                report_seconds=result.report_seconds,
                total_seconds=result.total_seconds,
            )

            self._experiment_history.add(record)

        except Exception:
            # Грешката при записване не трябва да унищожава
            # резултата от успешно обучен модел.
            logger.exception(
                "Неуспешно добавяне на експеримента към историята."
            )

            self._history_status_label.setText(
                "Експериментът е успешен, но не беше "
                "добавен към историята. "
                "Проверете диагностичните логове."
            )

            return False

        self._history_status_label.setText(
            "Експериментът е добавен успешно към историята."
        )

        self.history_changed.emit()

        return True

    @Slot(object)
    def _on_training_succeeded(
        self,
        result: TrainingResult,
    ) -> None:
        """Запазва и визуализира успешния резултат."""

        self._training_result = result

        self._training_results_widget.set_result(result)

        # Добавяме независим исторически запис.
        history_saved = self._save_experiment_to_history(
            result
        )

        experiment = result.experiment
        report = result.preprocessing_report

        details = [
            "Резултат от последното успешно обучение:",
            "",
            self._format_request(result.request),
            "",
            f"Оригинални наблюдения: {report.original_row_count}",
            f"Изключени наблюдения: {report.excluded_row_count}",
            f"Тренировъчни наблюдения: {experiment.training_row_count}",
            f"Тестови наблюдения: {experiment.test_row_count}",
            f"Оригинални входни колони: {report.input_feature_count}",
            f"Крайни характеристики: {experiment.feature_count}",
            f"Диагностични предупреждения: {len(report.warnings)}",
            "",
            (
                "Предварителна обработка и обучение: "
                f"{result.training_seconds:.3f} s"
            ),
            (
                "Оценяване: "
                f"{result.evaluation_seconds:.3f} s"
            ),
            (
                "Генериране на отчет: "
                f"{result.report_seconds:.3f} s"
            ),
            (
                "Общо време: "
                f"{result.total_seconds:.3f} s"
            ),
            "",
            (
                "Подробните метрики, прогнози и отчет "
                "са достъпни в раздел „Резултати“."
            ),
        ]

        if history_saved:
            details.append(
                "Експериментът е съхранен в историята."
            )
        else:
            details.append(
                "Експериментът не е съхранен в историята."
            )

        self._training_result_label.setText(
            "\n".join(details)
        )

        status = (
            "Обучението и оценяването приключиха успешно."
        )

        if not history_saved:
            status += (
                "\nПредупреждение: резултатът не беше "
                "добавен към историята."
            )

        self._training_status_label.setText(status)

    @Slot(str)
    def _on_training_failed(self, message: str) -> None:
        """Визуализира грешка от работната нишка."""

        self._clear_training_results()

        self._training_status_label.setText(
            f"Експериментът завърши с грешка:\n{message}"
        )

        details = [
            "Няма резултати от неуспешния експеримент."
        ]

        if self._active_request is not None:
            details.append(
                self._format_request(self._active_request)
            )

        self._training_result_label.setText(
            "\n\n".join(details)
        )

        self._history_status_label.setText(
            "Неуспешният експеримент не е добавен "
            "към историята. Предишните записи са запазени."
        )

    @Slot()
    def _on_training_finished(self) -> None:
        """Възстановява интерфейса след приключване."""

        self._active_request = None

        self._training_progress_bar.hide()

        self._train_button.setText(
            "Стартирай обучение"
        )

        self._set_training_controls_enabled(True)

        self._page_tabs.setTabEnabled(1, True)

        self.refresh_experiment_configuration()

        if self._training_result is not None:
            self.show_training_results()

        else:
            self.show_training_configuration()

    def wait_for_training(
        self,
        timeout_ms: int | None = None,
    ) -> bool:
        """Изчаква нишката при контролирано затваряне."""

        return self._training_controller.wait_for_thread(
            timeout_ms
        )

    def showEvent(self, event) -> None:
        """Обновява експеримента при отваряне на страницата."""

        super().showEvent(event)

        self.refresh_experiment_configuration()

    def closeEvent(self, event) -> None:
        """Не допуска затваряне при активна работна нишка."""

        if self.is_training:
            event.ignore()
            return

        super().closeEvent(event)