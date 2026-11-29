"""Страница за история и сравняване на ML експерименти."""

from __future__ import annotations

from PySide6.QtCore import Signal, Slot

from PySide6.QtWidgets import (
    QLabel,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ml_experiment_lab.experiment_history import (
    ExperimentHistory,
)

from ml_experiment_lab.ui.widgets.history_actions_widget import (
    HistoryActionsWidget,
)


class BenchmarksPage(QWidget):
    """Страница за история и сравнения."""

    history_changed = Signal()

    def __init__(
        self,
        experiment_history: ExperimentHistory | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        if experiment_history is None:
            experiment_history = ExperimentHistory()

        if not isinstance(
            experiment_history,
            ExperimentHistory,
        ):
            raise TypeError(
                "Очаква се валиден ExperimentHistory."
            )

        self._experiment_history = experiment_history

        self._build_ui()

    @property
    def experiment_history(self) -> ExperimentHistory:
        """Връща споделената история."""

        return self._experiment_history

    def _build_ui(self) -> None:
        """Изгражда интерфейса на страницата."""

        layout = QVBoxLayout(self)

        layout.setSpacing(12)

        title = QLabel("Сравнения")
        title.setObjectName("pageTitle")

        layout.addWidget(title)

        description = QLabel(
            "Разглеждайте историята на ML експериментите "
            "и анализирайте техните резултати."
        )

        description.setWordWrap(True)

        layout.addWidget(description)

        self._tabs = QTabWidget()

        self._tabs.setUsesScrollButtons(True)

        self._history_widget = HistoryActionsWidget(
            self._experiment_history
        )

        self._history_widget.history_changed.connect(
            self.history_changed.emit
        )

        self._tabs.addTab(
            self._history_widget,
            "История",
        )

        # Раздел за бъдещото сравняване.
        self._comparison_page = QWidget()

        comparison_layout = QVBoxLayout(
            self._comparison_page
        )

        comparison_label = QLabel(
            "Сравняването на експерименти "
            "предстои да бъде реализирано."
        )

        comparison_label.setWordWrap(True)

        comparison_layout.addWidget(
            comparison_label
        )

        comparison_layout.addStretch(1)

        comparison_index = self._tabs.addTab(
            self._comparison_page,
            "Сравнение",
        )

        self._tabs.setTabEnabled(
            comparison_index,
            False,
        )

        layout.addWidget(
            self._tabs,
            1,
        )

    @Slot()
    def refresh_history(self) -> None:
        """Обновява графичната история."""

        self._history_widget.refresh()

    def showEvent(self, event) -> None:
        """Обновява историята при отваряне."""

        super().showEvent(event)

        self.refresh_history()