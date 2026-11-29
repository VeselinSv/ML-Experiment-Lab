"""Главен прозорец на приложението."""

from PySide6.QtCore import QCoreApplication, Slot

from PySide6.QtWidgets import (
    QHBoxLayout,
    QMainWindow,
    QStackedWidget,
    QWidget,
)

from ml_experiment_lab.config import (
    APP_NAME,
    WINDOW_MIN_HEIGHT,
    WINDOW_MIN_WIDTH,
)

from ml_experiment_lab.experiment_history import (
    ExperimentHistory,
)

from ml_experiment_lab.ui.pages.benchmarks_page import BenchmarksPage
from ml_experiment_lab.ui.pages.dashboard_page import DashboardPage
from ml_experiment_lab.ui.pages.datasets_page import DatasetsPage
from ml_experiment_lab.ui.pages.experiments_page import ExperimentsPage
from ml_experiment_lab.ui.pages.models_page import ModelsPage
from ml_experiment_lab.ui.pages.settings_page import SettingsPage

from ml_experiment_lab.ui.widgets.sidebar import Sidebar


class MainWindow(QMainWindow):
    """Главен прозорец на ML Experiment Lab."""

    def __init__(self) -> None:
        super().__init__()

        self.setWindowTitle(
            f"{APP_NAME} — Платформа за машинно обучение"
        )

        self.setMinimumSize(
            WINDOW_MIN_WIDTH,
            WINDOW_MIN_HEIGHT,
        )

        # Единна история за всички страници.
        self.experiment_history = ExperimentHistory()

        self.dashboard_page = DashboardPage()

        self.datasets_page = DatasetsPage()

        self.experiments_page = ExperimentsPage(
            datasets_page=self.datasets_page
        )

        self.models_page = ModelsPage(
            experiments_page=self.experiments_page,
            experiment_history=self.experiment_history,
        )

        self.benchmarks_page = BenchmarksPage(
            experiment_history=self.experiment_history
        )

        self.settings_page = SettingsPage()

        # Обновяване след добавяне на експеримент.
        self.models_page.history_changed.connect(
            self.benchmarks_page.refresh_history
        )

        # Обновяване след изтриване на експеримент.
        self.benchmarks_page.history_changed.connect(
            self.models_page.refresh_experiment_configuration
        )

        self.page_stack = QStackedWidget()

        self.page_stack.addWidget(
            self.dashboard_page
        )

        self.page_stack.addWidget(
            self.datasets_page
        )

        self.page_stack.addWidget(
            self.experiments_page
        )

        self.page_stack.addWidget(
            self.models_page
        )

        self.page_stack.addWidget(
            self.benchmarks_page
        )

        self.page_stack.addWidget(
            self.settings_page
        )

        sidebar = Sidebar(
            on_dashboard=self.show_dashboard,
            on_datasets=self.show_datasets,
            on_experiments=self.show_experiments,
            on_models=self.show_models,
            on_benchmarks=self.show_benchmarks,
            on_settings=self.show_settings,
        )

        central_widget = QWidget()

        main_layout = QHBoxLayout(
            central_widget
        )

        main_layout.addWidget(sidebar)

        main_layout.addWidget(self.page_stack)

        self.setCentralWidget(
            central_widget
        )

        application = QCoreApplication.instance()

        if application is not None:

            application.aboutToQuit.connect(
                self._wait_for_training_on_quit
            )

    def show_dashboard(self) -> None:
        """Показва началното табло."""

        self.page_stack.setCurrentWidget(
            self.dashboard_page
        )

    def show_datasets(self) -> None:
        """Показва наборите от данни."""

        self.page_stack.setCurrentWidget(
            self.datasets_page
        )

    def show_experiments(self) -> None:
        """Показва конфигурацията на експериментите."""

        self.page_stack.setCurrentWidget(
            self.experiments_page
        )

    def show_models(self) -> None:
        """Показва страницата за обучение."""

        self.page_stack.setCurrentWidget(
            self.models_page
        )

    def show_benchmarks(self) -> None:
        """Показва историята и сравненията."""

        self.benchmarks_page.refresh_history()

        self.page_stack.setCurrentWidget(
            self.benchmarks_page
        )

    def show_settings(self) -> None:
        """Показва настройките."""

        self.page_stack.setCurrentWidget(
            self.settings_page
        )

    @Slot()
    def _wait_for_training_on_quit(self) -> None:
        """Осигурява приключване на работната нишка."""

        if self.models_page.is_training:

            self.models_page.wait_for_training()

    def closeEvent(self, event) -> None:
        """Предотвратява затваряне при активно обучение."""

        if self.models_page.is_training:

            event.ignore()

            self.show_models()

            self.statusBar().showMessage(
                "В момента се изпълнява ML експеримент. "
                "Изчакайте обучението да приключи, "
                "преди да затворите приложението.",
                8000,
            )

            return

        super().closeEvent(event)