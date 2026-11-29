"""Финални интеграционни тестове на резултатите в ModelsPage."""

import os
import threading
import unittest

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer, Qt

from PySide6.QtWidgets import (
    QApplication,
    QStackedWidget,
    QWidget,
)

from ml_experiment_lab.datasets import LoadedDataset

from ml_experiment_lab.preprocessing import (
    PreprocessingConfiguration,
)

from ml_experiment_lab.training import (
    train_experiment_model,
)

from ml_experiment_lab.ui.pages.experiments_page import (
    ExperimentConfiguration,
)

from ml_experiment_lab.ui.pages.models_page import (
    ModelsPage,
)

from ml_experiment_lab.ui.widgets.training_results_widget import (
    TrainingResultsWidget,
    format_result_value,
)

from ml_experiment_lab.ui.workers.training_worker import (
    TrainingResult,
)


WORKER_MODULE = (
    "ml_experiment_lab.ui.workers.training_worker"
)


class FakeExperimentsPage:
    """Замества страницата за конфигуриране на експерименти."""

    def __init__(self, configuration=None):
        self.configuration = configuration

    @property
    def experiment_configuration(self):
        return self.configuration


class ModelsPageResultsTests(unittest.TestCase):
    """Проверява интеграцията между обучение и визуализация."""

    @classmethod
    def setUpClass(cls):
        """Създава QApplication за графичните тестове."""

        cls.app = QApplication.instance()

        if cls.app is None:
            cls.app = QApplication([])

        cls.previous_quit_setting = (
            cls.app.quitOnLastWindowClosed()
        )

        cls.app.setQuitOnLastWindowClosed(False)

    @classmethod
    def tearDownClass(cls):
        """Възстановява настройките на приложението."""

        cls.app.setQuitOnLastWindowClosed(
            cls.previous_quit_setting
        )

    def setUp(self):
        """Създава тестови данни и графични компоненти."""

        self.dataset = LoadedDataset(
            path=Path("models_results_integration.csv"),
            columns=(
                "Value",
                "City",
                "Country",
                "Notes",
                "ClassificationTarget",
                "RegressionTarget",
            ),
            rows=tuple(
                (
                    str(index * 10),
                    "Варна" if index % 2 == 0 else "София",
                    "България",
                    "",
                    "Да" if index % 2 == 0 else "Не",
                    str(index * 100),
                )
                for index in range(1, 41)
            ),
        )

        self.configuration = ExperimentConfiguration(
            dataset=self.dataset,
            target_column="ClassificationTarget",
            feature_columns=(
                "Value",
                "City",
                "Country",
                "Notes",
            ),
        )

        self.preprocessing_configuration = (
            PreprocessingConfiguration(
                numeric_imputation_strategy="median",
                categorical_imputation_strategy="most_frequent",
                scaling_method="robust",
                encoding_method="ordinal",
                drop_empty_columns=True,
                drop_constant_features=True,
            )
        )

        self.experiments_page = FakeExperimentsPage(
            self.configuration
        )

        self.page = ModelsPage(
            experiments_page=self.experiments_page
        )

        self.results = self.page._training_results_widget

        self.settings = (
            self.page._preprocessing_settings_widget
        )

        # Контейнер за симулиране на навигация.
        self.stack = QStackedWidget()

        self.other_page = QWidget()

        self.stack.addWidget(self.other_page)
        self.stack.addWidget(self.page)

        self.stack.setCurrentWidget(self.page)

        self._configure_classification()

    def tearDown(self):
        """Освобождава ресурсите след всеки тест."""

        if self.page.is_training:
            self.page.wait_for_training()
            self.app.processEvents()

        self.stack.close()

        self.stack.deleteLater()

        self.app.processEvents()

    def _select_combo_value(self, combo, value):
        """Избира настройка чрез нейния идентификатор."""

        index = combo.findData(value)

        self.assertGreaterEqual(
            index,
            0,
            f"Липсва настройка: {value}",
        )

        combo.setCurrentIndex(index)

    def _configure_classification(self):
        """Настройва експеримент за класификация."""

        self.experiments_page.configuration = (
            self.configuration
        )

        self.page.refresh_experiment_configuration()

        self._select_combo_value(
            self.page._task_combo,
            "classification",
        )

        self._select_combo_value(
            self.page._algorithm_combo,
            "decision_tree",
        )

        self.page._test_size_spin.setValue(20)

        self.page._random_state_spin.setValue(42)

        self.settings.set_configuration(
            self.preprocessing_configuration
        )

    def _configure_regression(self):
        """Настройва експеримент за регресия."""

        self.experiments_page.configuration = replace(
            self.configuration,
            target_column="RegressionTarget",
        )

        self.page.refresh_experiment_configuration()

        self._select_combo_value(
            self.page._task_combo,
            "regression",
        )

        self._select_combo_value(
            self.page._algorithm_combo,
            "linear_regression",
        )

        self.page._test_size_spin.setValue(25)

        self.page._random_state_spin.setValue(123)

        self.settings.set_configuration(
            self.preprocessing_configuration
        )

    def _wait_until_finished(self, timeout_ms=15000):
        """Изчаква приключване чрез Qt event loop."""

        if not self.page.is_training:
            return

        controller = self.page._training_controller

        loop = QEventLoop()

        timer = QTimer()

        timer.setSingleShot(True)

        timer.timeout.connect(loop.quit)

        controller.finished.connect(loop.quit)

        try:
            timer.start(timeout_ms)

            loop.exec()

        finally:
            timer.stop()

            controller.finished.disconnect(loop.quit)

        self.assertFalse(
            self.page.is_training,
            "Обучението не приключи навреме.",
        )

    def _start_and_wait(self):
        """Стартира обучение чрез реалния графичен бутон."""

        self.assertTrue(
            self.page._train_button.isEnabled()
        )

        self.page._train_button.click()

        self._wait_until_finished()

    @staticmethod
    def _table_rows(table):
        """Връща съдържанието на QTableWidget."""

        return [
            tuple(
                table.item(row, column).text()
                for column in range(table.columnCount())
            )
            for row in range(table.rowCount())
        ]

    def _get_displayed_metrics(self):
        """Връща показаните метрики като речник."""

        return {
            row[0]: row[1]
            for row in self._table_rows(
                self.results._metrics_table
            )
        }

    def _get_displayed_summary(self):
        """Връща показаното обобщение на експеримента."""

        return dict(
            self._table_rows(
                self.results._summary_table
            )
        )

    def _assert_empty_results(self):
        """Проверява липсата на стари резултати."""

        self.assertIsNone(
            self.page.training_result
        )

        self.assertIsNone(
            self.results.result
        )

        self.assertFalse(
            self.results.has_result
        )

        self.assertIs(
            self.results._stack.currentWidget(),
            self.results._empty_label,
        )

        self.assertEqual(
            self.results._summary_table.rowCount(),
            0,
        )

        self.assertEqual(
            self.results._metrics_table.rowCount(),
            0,
        )

        self.assertEqual(
            self.results._confusion_matrix_table.rowCount(),
            0,
        )

        self.assertEqual(
            self.results._confusion_matrix_table.columnCount(),
            0,
        )

        self.assertEqual(
            self.results._predictions_model.rowCount(),
            0,
        )

        self.assertEqual(
            self.results._regression_plot.plotted_point_count,
            0,
        )

        self.assertEqual(
            self.results._regression_plot.total_point_count,
            0,
        )

        self.assertFalse(
            self.results._preprocessing_report_widget.has_report
        )

        self.assertFalse(
            self.page._view_results_button.isEnabled()
        )

    def _assert_successful_result(self):
        """Проверява успешно завършен експеримент."""

        result = self.page.training_result

        self.assertIsInstance(
            result,
            TrainingResult,
        )

        self.assertFalse(
            self.page.is_training
        )

        self.assertTrue(
            self.results.has_result
        )

        self.assertIs(
            self.results.result,
            result,
        )

        self.assertIs(
            self.results._preprocessing_report_widget.report,
            result.preprocessing_report,
        )

        self.assertTrue(
            self.page._view_results_button.isEnabled()
        )

        self.assertTrue(
            self.page._page_tabs.isTabEnabled(1)
        )

        self.assertIs(
            self.page._page_tabs.currentWidget(),
            self.results,
        )

        self.assertEqual(
            self.results._tabs.currentIndex(),
            1,
        )

        self.assertEqual(
            self.results._predictions_model.rowCount(),
            result.experiment.test_row_count,
        )

        self.assertIn(
            "приключиха успешно",
            self.page._training_status_label.text(),
        )

        return result

    def test_initial_results_state(self):
        """Проверява началното състояние без резултати."""

        self.assertIsInstance(
            self.results,
            TrainingResultsWidget,
        )

        self.assertEqual(
            self.page._page_tabs.count(),
            2,
        )

        self.assertEqual(
            self.page._page_tabs.tabText(0),
            "Конфигурация и обучение",
        )

        self.assertEqual(
            self.page._page_tabs.tabText(1),
            "Резултати",
        )

        self.assertIs(
            self.page._page_tabs.widget(1),
            self.results,
        )

        self.assertIs(
            self.page._page_tabs.currentWidget(),
            self.page._configuration_tab,
        )

        self.assertTrue(
            self.page._page_tabs.isTabEnabled(1)
        )

        self._assert_empty_results()

        # Ръчно отваряне на празния раздел.
        self.page._page_tabs.setCurrentIndex(1)

        self.assertIn(
            "Все още няма резултати от обучение",
            self.results._empty_label.text(),
        )

    def test_classification_results_are_displayed(self):
        """Проверява автоматичното показване на класификация."""

        self._start_and_wait()

        result = self._assert_successful_result()

        self.assertEqual(
            result.experiment.task_type,
            "classification",
        )

        self.assertEqual(
            result.experiment.algorithm,
            "decision_tree",
        )

        evaluation = result.evaluation

        expected_metrics = {
            "Accuracy": (
                f"{evaluation.metrics['accuracy'] * 100:.2f}%"
            ),
            "Precision (weighted)": (
                f"{evaluation.metrics['precision_weighted'] * 100:.2f}%"
            ),
            "Recall (weighted)": (
                f"{evaluation.metrics['recall_weighted'] * 100:.2f}%"
            ),
            "F1 Score (weighted)": (
                f"{evaluation.metrics['f1_weighted'] * 100:.2f}%"
            ),
        }

        self.assertEqual(
            self._get_displayed_metrics(),
            expected_metrics,
        )

        self.assertEqual(
            self.results._tabs.tabText(2),
            "Confusion Matrix",
        )

        self.assertIs(
            self.results._visualization_stack.currentWidget(),
            self.results._classification_page,
        )

        matrix = evaluation.confusion_matrix

        self.assertIsNotNone(matrix)

        expected_matrix = [
            tuple(str(value) for value in row)
            for row in matrix
        ]

        self.assertEqual(
            self._table_rows(
                self.results._confusion_matrix_table
            ),
            expected_matrix,
        )

        self.assertEqual(
            result.experiment.training_row_count,
            32,
        )

        self.assertEqual(
            result.experiment.test_row_count,
            8,
        )

        self.assertEqual(
            result.preprocessing_report.final_feature_count,
            2,
        )

    def test_switch_from_classification_to_regression(self):
        """Проверява подмяната на класификация с регресия."""

        self._start_and_wait()

        first_result = self._assert_successful_result()

        self.page.show_training_configuration()

        self._configure_regression()

        self._start_and_wait()

        result = self._assert_successful_result()

        self.assertIsNot(
            result,
            first_result,
        )

        self.assertEqual(
            result.experiment.task_type,
            "regression",
        )

        self.assertEqual(
            result.experiment.algorithm,
            "linear_regression",
        )

        metrics = result.evaluation.metrics

        expected_metrics = {
            "MAE": format_result_value(metrics["mae"]),
            "MSE": format_result_value(metrics["mse"]),
            "RMSE": format_result_value(metrics["rmse"]),
            "R²": format_result_value(metrics["r2"]),
        }

        self.assertEqual(
            self._get_displayed_metrics(),
            expected_metrics,
        )

        self.assertAlmostEqual(
            metrics["mae"],
            0.0,
            places=8,
        )

        self.assertAlmostEqual(
            metrics["r2"],
            1.0,
            places=8,
        )

        self.assertEqual(
            self.results._tabs.tabText(2),
            "Графика",
        )

        self.assertIs(
            self.results._visualization_stack.currentWidget(),
            self.results._regression_page,
        )

        self.assertEqual(
            self.results._confusion_matrix_table.rowCount(),
            0,
        )

        self.assertEqual(
            self.results._regression_plot.plotted_point_count,
            10,
        )

        self.assertEqual(
            self.results._regression_plot._points,
            tuple(
                zip(
                    result.evaluation.y_true,
                    result.evaluation.y_pred,
                )
            ),
        )

        model = self.results._predictions_model

        self.assertEqual(
            model.headerData(
                3,
                Qt.Orientation.Horizontal,
            ),
            "Абсолютна грешка",
        )

        # Проверяваме абсолютната грешка на всяка прогноза.
        for index, (actual, predicted) in enumerate(
            zip(
                result.evaluation.y_true,
                result.evaluation.y_pred,
            )
        ):

            expected_error = format_result_value(
                abs(float(actual) - float(predicted))
            )

            self.assertEqual(
                model.data(model.index(index, 3)),
                expected_error,
            )

    def test_view_results_button(self):
        """Проверява бутона за отваряне на подробните резултати."""

        self.assertFalse(
            self.page._view_results_button.isEnabled()
        )

        self.page.show_training_results()

        self.assertIs(
            self.page._page_tabs.currentWidget(),
            self.page._configuration_tab,
        )

        self._start_and_wait()

        result = self._assert_successful_result()

        self.page.show_training_configuration()

        self.assertIs(
            self.page._page_tabs.currentWidget(),
            self.page._configuration_tab,
        )

        self.page._view_results_button.click()

        self.assertIs(
            self.page._page_tabs.currentWidget(),
            self.results,
        )

        self.assertIs(
            self.results.result,
            result,
        )

    def test_results_are_preserved_during_navigation(self):
        """Проверява запазването на резултатите при навигация."""

        self.stack.resize(1200, 800)

        self.stack.show()

        self.app.processEvents()

        self._start_and_wait()

        result = self._assert_successful_result()

        original_metrics = self._get_displayed_metrics()

        original_summary = self._get_displayed_summary()

        # Потребителят разглежда прогнозите.
        self.results._tabs.setCurrentIndex(3)

        # Преминава към друга страница.
        self.stack.setCurrentWidget(self.other_page)

        self.app.processEvents()

        # Връща се в ModelsPage.
        self.stack.setCurrentWidget(self.page)

        self.app.processEvents()

        self.assertIs(
            self.stack.currentWidget(),
            self.page,
        )

        self.assertIs(
            self.page._page_tabs.currentWidget(),
            self.results,
        )

        self.assertEqual(
            self.results._tabs.currentIndex(),
            3,
        )

        self.assertIs(
            self.page.training_result,
            result,
        )

        self.assertIs(
            self.results.result,
            result,
        )

        self.assertEqual(
            self._get_displayed_metrics(),
            original_metrics,
        )

        self.assertEqual(
            self._get_displayed_summary(),
            original_summary,
        )

        self.assertEqual(
            self.page.preprocessing_configuration,
            self.preprocessing_configuration,
        )

    def test_result_is_independent_of_current_configuration(self):
        """Проверява независимостта на завършения експеримент."""

        self._start_and_wait()

        result = self._assert_successful_result()

        original_summary = self._get_displayed_summary()

        original_metrics = self._get_displayed_metrics()

        self.page.show_training_configuration()

        # Променяме настройките, без да обучаваме нов модел.
        self._configure_regression()

        self.page._random_state_spin.setValue(999)

        self.settings.reset_to_defaults()

        self.assertEqual(
            self.page.selected_task_type,
            "regression",
        )

        self.assertEqual(
            self.page.random_state,
            999,
        )

        # Отваряме резултатите от предишното обучение.
        self.page.show_training_results()

        self.assertIs(
            self.results.result,
            result,
        )

        self.assertEqual(
            self.results.result.request.task_type,
            "classification",
        )

        self.assertEqual(
            self.results.result.request.random_state,
            42,
        )

        self.assertEqual(
            self.results.result.request.target_column,
            "ClassificationTarget",
        )

        self.assertEqual(
            self._get_displayed_metrics(),
            original_metrics,
        )

        self.assertEqual(
            self._get_displayed_summary(),
            original_summary,
        )

        self.assertEqual(
            self.results._preprocessing_report_widget
            .report.configuration,
            self.preprocessing_configuration,
        )

    def test_new_training_clears_previous_results(self):
        """Проверява изчистването при започване на обучение."""

        self._start_and_wait()

        first_result = self._assert_successful_result()

        self.page.show_training_configuration()

        self._configure_regression()

        release_worker = threading.Event()

        def delayed_training(*args, **kwargs):

            if not release_worker.wait(timeout=15):
                raise RuntimeError(
                    "Тестовото обучение не беше освободено."
                )

            return train_experiment_model(
                *args,
                **kwargs,
            )

        with patch(
            f"{WORKER_MODULE}.train_experiment_model",
            side_effect=delayed_training,
        ) as training_mock:

            try:
                self.page._train_button.click()

                self.assertTrue(
                    self.page.is_training
                )

                self._assert_empty_results()

                self.assertFalse(
                    self.page._page_tabs.isTabEnabled(1)
                )

                self.assertIs(
                    self.page._page_tabs.currentWidget(),
                    self.page._configuration_tab,
                )

                # Не допускаме отваряне на остарели резултати.
                self.page.show_training_results()

                self.assertIs(
                    self.page._page_tabs.currentWidget(),
                    self.page._configuration_tab,
                )

            finally:
                release_worker.set()

                self._wait_until_finished()

        training_mock.assert_called_once()

        second_result = self._assert_successful_result()

        self.assertIsNot(
            second_result,
            first_result,
        )

        self.assertEqual(
            second_result.experiment.task_type,
            "regression",
        )

        self.assertTrue(
            self.page._page_tabs.isTabEnabled(1)
        )

    def test_failed_training_clears_results_and_allows_recovery(self):
        """Проверява грешка след предходно успешно обучение."""

        self._start_and_wait()

        self._assert_successful_result()

        self.page.show_training_configuration()

        # Оставяме категориалния Target, но избираме регресия.
        self._select_combo_value(
            self.page._task_combo,
            "regression",
        )

        self._select_combo_value(
            self.page._algorithm_combo,
            "linear_regression",
        )

        self._start_and_wait()

        self._assert_empty_results()

        self.assertFalse(
            self.page.is_training
        )

        self.assertTrue(
            self.page._page_tabs.isTabEnabled(1)
        )

        self.assertIs(
            self.page._page_tabs.currentWidget(),
            self.page._configuration_tab,
        )

        self.assertIn(
            "Експериментът завърши с грешка",
            self.page._training_status_label.text(),
        )

        self.assertTrue(
            self.page._model_group.isEnabled()
        )

        self.assertTrue(
            self.page._preprocessing_group.isEnabled()
        )

        # Ръчно отваряне на празния раздел.
        self.page._page_tabs.setCurrentIndex(1)

        self._assert_empty_results()

        # Възстановяваме валидна конфигурация.
        self.page.show_training_configuration()

        self._configure_classification()

        self._start_and_wait()

        recovered_result = self._assert_successful_result()

        self.assertEqual(
            recovered_result.experiment.task_type,
            "classification",
        )

    def test_invalid_configuration_preserves_last_result(self):
        """Не изтрива резултат при невалидна нова заявка."""

        self._start_and_wait()

        result = self._assert_successful_result()

        original_metrics = self._get_displayed_metrics()

        original_summary = self._get_displayed_summary()

        self.page.show_training_configuration()

        self._select_combo_value(
            self.settings.numeric_imputation_combo,
            "constant",
        )

        self.settings.numeric_fill_input.setText("abc")

        self.assertFalse(
            self.page.is_configuration_valid
        )

        self.assertFalse(
            self.page._train_button.isEnabled()
        )

        with patch.object(
            self.page._training_controller,
            "start",
        ) as controller_start:

            self.page.start_training()

            controller_start.assert_not_called()

        self.assertFalse(
            self.page.is_training
        )

        self.assertIs(
            self.page.training_result,
            result,
        )

        self.assertIs(
            self.results.result,
            result,
        )

        self.assertTrue(
            self.page._view_results_button.isEnabled()
        )

        self.assertIn(
            "Обучението не може да стартира",
            self.page._training_status_label.text(),
        )

        self.page._view_results_button.click()

        self.assertIs(
            self.page._page_tabs.currentWidget(),
            self.results,
        )

        self.assertEqual(
            self._get_displayed_metrics(),
            original_metrics,
        )

        self.assertEqual(
            self._get_displayed_summary(),
            original_summary,
        )

        self.assertIs(
            self.results._preprocessing_report_widget.report,
            result.preprocessing_report,
        )


if __name__ == "__main__":
    unittest.main()