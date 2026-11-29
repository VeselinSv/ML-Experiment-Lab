"""Интеграционни тестове за обучение на ML модели през GUI."""

import os
import threading
import unittest

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from ml_experiment_lab.datasets import LoadedDataset

from ml_experiment_lab.preprocessing import (
    PreprocessingConfiguration,
)

from ml_experiment_lab.training import (
    train_experiment_model,
)

from ml_experiment_lab.ui.main_window import MainWindow

from ml_experiment_lab.ui.pages.experiments_page import (
    ExperimentConfiguration,
)

from ml_experiment_lab.ui.pages.models_page import (
    ModelsPage,
)

from ml_experiment_lab.ui.workers.training_worker import (
    TrainingRequest,
    TrainingResult,
)


WORKER_MODULE = (
    "ml_experiment_lab.ui.workers.training_worker"
)


class FakeExperimentsPage:
    """Замества страницата за експерименти при тестовете."""

    def __init__(self, configuration=None):
        self.configuration = configuration

    @property
    def experiment_configuration(self):
        return self.configuration


class ModelsPageTrainingTests(unittest.TestCase):
    """Проверява обучението на модели през графичния интерфейс."""

    @classmethod
    def setUpClass(cls):
        """Създава QApplication за всички тестове."""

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
        """Създава тестов набор и конфигурация."""

        self.dataset = LoadedDataset(
            path=Path("gui_training_test.csv"),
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
                numeric_imputation_strategy="constant",
                numeric_fill_value=10.5,
                categorical_imputation_strategy="most_frequent",
                categorical_fill_value="Неизвестен",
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

        self.settings = (
            self.page._preprocessing_settings_widget
        )

    def tearDown(self):
        """Освобождава ресурсите след всеки тест."""

        if self.page.is_training:
            self.page.wait_for_training()
            self.app.processEvents()

        self.page.close()
        self.page.deleteLater()

        self.app.processEvents()

    def _select_combo_value(self, combo, value):
        """Избира елемент чрез неговия идентификатор."""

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

        self.settings.set_configuration(
            self.preprocessing_configuration
        )

    def _wait_until_finished(
        self,
        page=None,
        timeout_ms=15000,
    ):
        """Изчаква приключването чрез Qt event loop."""

        if page is None:
            page = self.page

        if not page.is_training:
            return

        loop = QEventLoop()

        timer = QTimer()
        timer.setSingleShot(True)

        timer.timeout.connect(loop.quit)

        controller = page._training_controller

        controller.finished.connect(loop.quit)

        try:
            timer.start(timeout_ms)
            loop.exec()

        finally:
            timer.stop()

            controller.finished.disconnect(loop.quit)

        self.assertFalse(
            page.is_training,
            "Обучението не приключи навреме.",
        )

    @contextmanager
    def _hold_training(self, page=None):
        """Задържа работната нишка за проверка на интерфейса."""

        if page is None:
            page = self.page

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
                yield training_mock

            finally:

                release_worker.set()

                if page.is_training:
                    self._wait_until_finished(page)

    def _assert_idle_controls(self):
        """Проверява контролите след приключване."""

        self.assertFalse(
            self.page.is_training
        )

        self.assertTrue(
            self.page._model_group.isEnabled()
        )

        self.assertTrue(
            self.page._preprocessing_group.isEnabled()
        )

        self.assertTrue(
            self.page._training_progress_bar.isHidden()
        )

        self.assertEqual(
            self.page._train_button.text(),
            "Стартирай обучение",
        )

        self.assertEqual(
            self.page._train_button.isEnabled(),
            self.page.is_configuration_valid,
        )

    def _assert_successful_training(self):
        """Проверява състоянието след успешно обучение."""

        self._assert_idle_controls()

        result = self.page.training_result

        self.assertIsInstance(
            result,
            TrainingResult,
        )

        self.assertIn(
            "приключиха успешно",
            self.page._training_status_label.text(),
        )

        self.assertIn(
            "Резултат от последното успешно обучение",
            self.page._training_result_label.text(),
        )

        self.assertIsNone(
            self.page._active_request
        )

        return result

    def test_initial_training_state(self):
        """Проверява началното състояние на страницата."""

        self.assertFalse(
            self.page.is_training
        )

        self.assertIsNone(
            self.page.training_result
        )

        self.assertIsNone(
            self.page._active_request
        )

        self.assertTrue(
            self.page.is_configuration_valid
        )

        self.assertTrue(
            self.page._train_button.isEnabled()
        )

        self.assertIn(
            "Няма стартирано обучение",
            self.page._training_status_label.text(),
        )

        self.assertIn(
            "Все още няма резултати",
            self.page._training_result_label.text(),
        )

        self._assert_idle_controls()

    def test_missing_experiment_disables_training(self):
        """Не допуска обучение без избран експеримент."""

        self.experiments_page.configuration = None

        self.page.refresh_experiment_configuration()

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

            self.page._train_button.click()

            # Проверяваме и директното извикване.
            self.page.start_training()

            controller_start.assert_not_called()

        self.assertFalse(
            self.page.is_training
        )

        self.assertIsNone(
            self.page.training_result
        )

        self.assertIn(
            "Обучението не може да стартира",
            self.page._training_status_label.text(),
        )

        # Възстановяваме валиден експеримент.
        self.experiments_page.configuration = (
            self.configuration
        )

        self.page.refresh_experiment_configuration()

        self.assertTrue(
            self.page._train_button.isEnabled()
        )

    def test_invalid_preprocessing_disables_training(self):
        """Не допуска обучение с невалидни настройки."""

        self._select_combo_value(
            self.settings.numeric_imputation_combo,
            "constant",
        )

        self.settings.numeric_fill_input.setText(
            "abc"
        )

        self.assertFalse(
            self.page.is_preprocessing_valid
        )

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

        # Поправяме числовата константа.
        self.settings.numeric_fill_input.setText(
            "10,5"
        )

        self.assertTrue(
            self.page._train_button.isEnabled()
        )

        # Проверяваме и категориалната константа.
        self.settings.categorical_fill_input.setText(
            ""
        )

        self.assertFalse(
            self.page._train_button.isEnabled()
        )

        self.settings.categorical_fill_input.setText(
            "Неизвестен"
        )

        self.assertTrue(
            self.page.is_configuration_valid
        )

        self.assertTrue(
            self.page._train_button.isEnabled()
        )

    def test_training_request_contains_gui_settings(self):
        """Проверява създаването на TrainingRequest."""

        self._configure_classification()

        self.page._test_size_spin.setValue(25)

        self.page._random_state_spin.setValue(123)

        request = self.page._create_training_request()

        self.assertIsInstance(
            request,
            TrainingRequest,
        )

        self.assertIs(
            request.dataset,
            self.dataset,
        )

        self.assertEqual(
            request.target_column,
            "ClassificationTarget",
        )

        self.assertEqual(
            request.feature_columns,
            self.configuration.feature_columns,
        )

        self.assertEqual(
            request.task_type,
            "classification",
        )

        self.assertEqual(
            request.algorithm,
            "decision_tree",
        )

        self.assertAlmostEqual(
            request.test_size,
            0.25,
        )

        self.assertEqual(
            request.random_state,
            123,
        )

        self.assertEqual(
            request.preprocessing_configuration,
            self.preprocessing_configuration,
        )

        # Промяната на контролите не трябва да
        # променя вече създадената заявка.
        self.page._random_state_spin.setValue(999)

        self.settings.reset_to_defaults()

        self.assertEqual(
            request.random_state,
            123,
        )

        self.assertEqual(
            request.preprocessing_configuration,
            self.preprocessing_configuration,
        )

    def test_successful_classification(self):
        """Проверява реално обучение за класификация."""

        self._configure_classification()

        self.page._train_button.click()

        self._wait_until_finished()

        result = self._assert_successful_training()

        self.assertEqual(
            result.experiment.task_type,
            "classification",
        )

        self.assertEqual(
            result.experiment.algorithm,
            "decision_tree",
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
            result.experiment.feature_count,
            2,
        )

        self.assertEqual(
            set(result.evaluation.metrics),
            {
                "accuracy",
                "precision_weighted",
                "recall_weighted",
                "f1_weighted",
            },
        )

        accuracy = result.evaluation.metrics["accuracy"]

        self.assertGreaterEqual(accuracy, 0.0)

        self.assertLessEqual(accuracy, 1.0)

        self.assertIsNotNone(
            result.evaluation.confusion_matrix
        )

        self.assertEqual(
            len(result.evaluation.y_pred),
            8,
        )

        self.assertEqual(
            result.preprocessing_report.removed_empty_columns,
            ("Notes",),
        )

        self.assertIn(
            "Country",
            result.preprocessing_report.removed_constant_features,
        )

        summary = (
            self.page._training_result_label.text()
        )

        self.assertIn(
            "Оригинални наблюдения: 40",
            summary,
        )

        self.assertIn(
            "Тренировъчни наблюдения: 32",
            summary,
        )

        self.assertIn(
            "Тестови наблюдения: 8",
            summary,
        )

        self.assertIn(
            "Крайни характеристики: 2",
            summary,
        )

    def test_successful_regression(self):
        """Проверява реално обучение за регресия."""

        self._configure_regression()

        self.page._test_size_spin.setValue(25)

        self.page._random_state_spin.setValue(123)

        self.page._train_button.click()

        self._wait_until_finished()

        result = self._assert_successful_training()

        self.assertEqual(
            result.experiment.task_type,
            "regression",
        )

        self.assertEqual(
            result.experiment.algorithm,
            "linear_regression",
        )

        self.assertEqual(
            result.experiment.training_row_count,
            30,
        )

        self.assertEqual(
            result.experiment.test_row_count,
            10,
        )

        self.assertEqual(
            result.experiment.random_state,
            123,
        )

        metrics = result.evaluation.metrics

        self.assertEqual(
            set(metrics),
            {"mae", "mse", "rmse", "r2"},
        )

        self.assertAlmostEqual(
            metrics["mae"],
            0.0,
            places=8,
        )

        self.assertAlmostEqual(
            metrics["rmse"],
            0.0,
            places=8,
        )

        self.assertAlmostEqual(
            metrics["r2"],
            1.0,
            places=8,
        )

        self.assertIsNone(
            result.evaluation.confusion_matrix
        )

        self.assertEqual(
            len(result.evaluation.y_pred),
            10,
        )

        self.assertEqual(
            result.preprocessing_report.configuration,
            self.preprocessing_configuration,
        )

    def test_training_locks_controls(self):
        """Проверява заключването и двойното стартиране."""

        self._configure_classification()

        with self._hold_training() as training_mock:

            self.page._train_button.click()

            self.assertTrue(
                self.page.is_training
            )

            self.assertFalse(
                self.page._train_button.isEnabled()
            )

            self.assertFalse(
                self.page._model_group.isEnabled()
            )

            self.assertFalse(
                self.page._preprocessing_group.isEnabled()
            )

            self.assertFalse(
                self.page._training_progress_bar.isHidden()
            )

            self.assertEqual(
                self.page._training_progress_bar.minimum(),
                0,
            )

            self.assertEqual(
                self.page._training_progress_bar.maximum(),
                0,
            )

            self.assertEqual(
                self.page._train_button.text(),
                "Изпълнява се обучение...",
            )

            original_request = self.page._active_request

            self.assertIsNotNone(
                original_request
            )

            # Опит за повторно стартиране.
            self.page._train_button.click()

            self.page.start_training()

            self.assertIs(
                self.page._active_request,
                original_request,
            )

            # Симулираме промяна на експеримента
            # от друга страница.
            self.experiments_page.configuration = replace(
                self.configuration,
                target_column="RegressionTarget",
            )

            self.page.refresh_experiment_configuration()

            self.assertFalse(
                self.page._train_button.isEnabled()
            )

        training_mock.assert_called_once()

        result = self._assert_successful_training()

        # Резултатът трябва да принадлежи на
        # първоначалния експеримент.
        self.assertIs(
            result.request,
            original_request,
        )

        self.assertEqual(
            result.request.target_column,
            "ClassificationTarget",
        )

        self.assertIn(
            "Целева колона: ClassificationTarget",
            self.page._training_result_label.text(),
        )

    def test_training_failure_and_recovery(self):
        """Проверява грешка и възстановяване след нея."""

        self._configure_classification()

        # Оставяме категориалната целева колона,
        # но избираме регресия.
        self._select_combo_value(
            self.page._task_combo,
            "regression",
        )

        self._select_combo_value(
            self.page._algorithm_combo,
            "linear_regression",
        )

        self.page._train_button.click()

        self._wait_until_finished()

        self._assert_idle_controls()

        self.assertIsNone(
            self.page.training_result
        )

        self.assertIn(
            "Експериментът завърши с грешка",
            self.page._training_status_label.text(),
        )

        self.assertIn(
            "целевата колона",
            self.page._training_status_label.text(),
        )

        self.assertIn(
            "Няма резултати от неуспешния експеримент",
            self.page._training_result_label.text(),
        )

        # След грешката стартираме валиден експеримент.
        self._configure_classification()

        self.page._train_button.click()

        self._wait_until_finished()

        self._assert_successful_training()

    def test_new_training_replaces_previous_result(self):
        """Проверява замяната на старите резултати."""

        self._configure_classification()

        self.page._train_button.click()

        self._wait_until_finished()

        first_result = self._assert_successful_training()

        self._select_combo_value(
            self.page._algorithm_combo,
            "logistic_regression",
        )

        self.page._random_state_spin.setValue(123)

        with self._hold_training():

            self.page._train_button.click()

            self.assertTrue(
                self.page.is_training
            )

            self.assertIsNone(
                self.page.training_result
            )

            self.assertIn(
                "Текущ експеримент",
                self.page._training_result_label.text(),
            )

        second_result = self._assert_successful_training()

        self.assertIsNot(
            second_result,
            first_result,
        )

        self.assertEqual(
            first_result.experiment.algorithm,
            "decision_tree",
        )

        self.assertEqual(
            second_result.experiment.algorithm,
            "logistic_regression",
        )

        self.assertEqual(
            second_result.experiment.random_state,
            123,
        )

        self.assertIn(
            "Алгоритъм: Logistic Regression",
            self.page._training_result_label.text(),
        )

    def test_main_window_navigation_and_safe_close(self):
        """Проверява навигацията и безопасното затваряне."""

        window = MainWindow()

        page = window.models_page

        try:

            # Подаваме тестовия експеримент към
            # действителната страница в MainWindow.
            page._experiments_page = FakeExperimentsPage(
                self.configuration
            )

            window.show()

            window.show_models()

            page.refresh_experiment_configuration()

            self._select_combo_value(
                page._algorithm_combo,
                "decision_tree",
            )

            page._preprocessing_settings_widget.set_configuration(
                self.preprocessing_configuration
            )

            self.app.processEvents()

            with self._hold_training(page):

                page._train_button.click()

                self.assertTrue(
                    page.is_training
                )

                # Навигацията трябва да работи.
                window.show_dashboard()

                self.assertIs(
                    window.page_stack.currentWidget(),
                    window.dashboard_page,
                )

                window.show_datasets()

                self.assertIs(
                    window.page_stack.currentWidget(),
                    window.datasets_page,
                )

                # Затварянето трябва да бъде отказано.
                self.assertFalse(
                    window.close()
                )

                self.assertTrue(
                    window.isVisible()
                )

                self.assertTrue(
                    page.is_training
                )

                # При опит за затваряне приложението
                # трябва да върне потребителя в ModelsPage.
                self.assertIs(
                    window.page_stack.currentWidget(),
                    page,
                )

                self.assertIn(
                    "В момента се изпълнява ML експеримент",
                    window.statusBar().currentMessage(),
                )

            self.assertFalse(
                page.is_training
            )

            self.assertIsInstance(
                page.training_result,
                TrainingResult,
            )

            # След приключване прозорецът може
            # да бъде затворен нормално.
            self.assertTrue(
                window.close()
            )

        finally:

            if page.is_training:
                page.wait_for_training()
                self.app.processEvents()

            window.close()

            window.deleteLater()

            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()