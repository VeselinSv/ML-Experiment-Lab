"""Интеграционни тестове за автоматичната история на експериментите."""

import os
import unittest

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from ml_experiment_lab.datasets import LoadedDataset

from ml_experiment_lab.experiment_history import (
    ExperimentHistory,
    ExperimentHistoryError,
    ExperimentRecord,
    calculate_dataset_fingerprint,
)

from ml_experiment_lab.preprocessing import (
    PreprocessingConfiguration,
)

from ml_experiment_lab.ui.pages.experiments_page import (
    ExperimentConfiguration,
)

from ml_experiment_lab.ui.pages.models_page import ModelsPage

from ml_experiment_lab.ui.workers.training_worker import (
    TrainingResult,
)


MODELS_MODULE = (
    "ml_experiment_lab.ui.pages.models_page"
)


class FakeExperimentsPage:
    """Замества страницата за конфигуриране на експерименти."""

    def __init__(self, configuration=None):
        self.configuration = configuration

    @property
    def experiment_configuration(self):
        return self.configuration


class ModelsPageHistoryTests(unittest.TestCase):
    """Проверява автоматичното добавяне към историята."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance()

        if cls.app is None:
            cls.app = QApplication([])

        cls.previous_quit_setting = (
            cls.app.quitOnLastWindowClosed()
        )

        cls.app.setQuitOnLastWindowClosed(False)

    @classmethod
    def tearDownClass(cls):
        cls.app.setQuitOnLastWindowClosed(
            cls.previous_quit_setting
        )

    def setUp(self):
        """Създава тестови данни и графична страница."""

        self.dataset = LoadedDataset(
            path=Path("history_integration.csv"),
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
                scaling_method="robust",
                encoding_method="ordinal",
                drop_empty_columns=True,
                drop_constant_features=True,
            )
        )

        self.experiments_page = FakeExperimentsPage(
            self.configuration
        )

        self.history = ExperimentHistory()

        self.page = ModelsPage(
            experiments_page=self.experiments_page,
            experiment_history=self.history,
        )

        self.settings = (
            self.page._preprocessing_settings_widget
        )

        self.history_events = []

        self.page.history_changed.connect(
            self._record_history_event
        )

        self._configure_classification()

    def tearDown(self):
        """Освобождава графичните ресурси."""

        if self.page.is_training:
            self.page.wait_for_training()
            self.app.processEvents()

        self.page.close()
        self.page.deleteLater()

        self.app.processEvents()

    def _record_history_event(self):
        """Записва броя на експериментите след промяна."""

        self.history_events.append(
            self.history.count
        )

    def _select_combo_value(self, combo, value):
        index = combo.findData(value)

        self.assertGreaterEqual(
            index,
            0,
            f"Липсва настройка: {value}",
        )

        combo.setCurrentIndex(index)

    def _configure_classification(self):
        """Настройва валиден класификационен експеримент."""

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

    def _wait_until_finished(self, timeout_ms=15000):
        """Изчаква приключването чрез Qt event loop."""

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
        """Стартира обучение през графичния бутон."""

        self.page.show_training_configuration()

        self.assertTrue(
            self.page._train_button.isEnabled()
        )

        self.page._train_button.click()

        self._wait_until_finished()

    def _assert_history_count(self, expected_count):
        """Проверява историята и графичния брояч."""

        self.assertEqual(
            self.history.count,
            expected_count,
        )

        self.assertEqual(
            self.page._history_count_label.text(),
            (
                "Съхранени експерименти в текущата сесия: "
                f"{expected_count}"
            ),
        )

    def test_initial_history_state(self):
        """Проверява началното състояние и споделената история."""

        self.assertIs(
            self.page.experiment_history,
            self.history,
        )

        self.assertTrue(
            self.history.is_empty
        )

        self._assert_history_count(0)

        self.assertEqual(
            self.history_events,
            [],
        )

        # Без подадена история страницата създава собствена.
        separate_page = ModelsPage()

        try:
            self.assertIsInstance(
                separate_page.experiment_history,
                ExperimentHistory,
            )

            self.assertIsNot(
                separate_page.experiment_history,
                self.history,
            )

            self.assertTrue(
                separate_page.experiment_history.is_empty
            )

        finally:
            separate_page.close()
            separate_page.deleteLater()
            self.app.processEvents()

    def test_successful_training_creates_record(self):
        """Проверява автоматичното записване след успех."""

        self._start_and_wait()

        result = self.page.training_result

        self.assertIsInstance(
            result,
            TrainingResult,
        )

        self._assert_history_count(1)

        record = self.history.records[0]

        self.assertIsInstance(
            record,
            ExperimentRecord,
        )

        self.assertEqual(
            record.dataset_name,
            self.dataset.path.name,
        )

        self.assertEqual(
            record.dataset_fingerprint,
            calculate_dataset_fingerprint(self.dataset),
        )

        self.assertEqual(
            record.algorithm,
            result.experiment.algorithm,
        )

        self.assertEqual(
            record.target_column,
            result.request.target_column,
        )

        self.assertEqual(
            record.feature_columns,
            result.request.feature_columns,
        )

        self.assertEqual(
            record.preprocessing_configuration,
            self.preprocessing_configuration,
        )

        self.assertEqual(
            record.metric_values,
            result.evaluation.metrics,
        )

        self.assertEqual(
            record.evaluation,
            result.evaluation,
        )

        self.assertEqual(
            record.preprocessing_report,
            result.preprocessing_report,
        )

        self.assertEqual(
            record.training_seconds,
            result.training_seconds,
        )

        self.assertEqual(
            record.total_seconds,
            result.total_seconds,
        )

        self.assertEqual(
            self.history_events,
            [1],
        )

        self.assertIn(
            "добавен успешно към историята",
            self.page._history_status_label.text(),
        )

    def test_multiple_experiments_are_preserved(self):
        """Проверява натрупването на успешни експерименти."""

        self._start_and_wait()

        first_record = self.history.records[0]

        self._select_combo_value(
            self.page._algorithm_combo,
            "logistic_regression",
        )

        self._start_and_wait()

        self._assert_history_count(2)

        second_record = self.history.records[0]

        self.assertEqual(
            first_record.algorithm,
            "decision_tree",
        )

        self.assertEqual(
            second_record.algorithm,
            "logistic_regression",
        )

        self.assertNotEqual(
            first_record.experiment_id,
            second_record.experiment_id,
        )

        self.assertIs(
            self.history.records[1],
            first_record,
        )

        self.assertTrue(
            first_record.is_comparable_to(second_record)
        )

        # Повторно обучение със същите настройки
        # също трябва да създаде отделен запис.
        self._start_and_wait()

        self._assert_history_count(3)

        self.assertEqual(
            len({
                record.experiment_id
                for record in self.history.records
            }),
            3,
        )

        self.assertEqual(
            self.history_events,
            [1, 2, 3],
        )

    def test_failed_training_preserves_history(self):
        """Неуспешно обучение не променя историята."""

        self._start_and_wait()

        original_records = self.history.records

        # Категориалната целева колона е несъвместима
        # с линейната регресия.
        self._select_combo_value(
            self.page._task_combo,
            "regression",
        )

        self._select_combo_value(
            self.page._algorithm_combo,
            "linear_regression",
        )

        self._start_and_wait()

        self.assertIsNone(
            self.page.training_result
        )

        self.assertEqual(
            self.history.records,
            original_records,
        )

        self._assert_history_count(1)

        self.assertEqual(
            self.history_events,
            [1],
        )

        self.assertIn(
            "Неуспешният експеримент не е добавен",
            self.page._history_status_label.text(),
        )

        # Възстановяване след грешката.
        self._configure_classification()

        self._start_and_wait()

        self._assert_history_count(2)

        self.assertEqual(
            self.history_events,
            [1, 2],
        )

    def test_invalid_configuration_does_not_create_record(self):
        """Невалидна заявка не създава исторически запис."""

        self._start_and_wait()

        original_records = self.history.records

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

        self._assert_history_count(1)

        self.assertEqual(
            self.history.records,
            original_records,
        )

        self.assertEqual(
            self.history_events,
            [1],
        )

    def test_history_uses_actual_experiment_configuration(self):
        """Записът използва данните от стартиралия експеримент."""

        self.page._train_button.click()

        self.assertTrue(
            self.page.is_training
        )

        # Симулираме промяна от друга страница
        # преди GUI да получи резултата.
        self.experiments_page.configuration = replace(
            self.configuration,
            target_column="RegressionTarget",
        )

        self.page.refresh_experiment_configuration()

        self._wait_until_finished()

        self._assert_history_count(1)

        record = self.history.records[0]

        self.assertEqual(
            record.target_column,
            "ClassificationTarget",
        )

        self.assertEqual(
            record.task_type,
            "classification",
        )

        self.assertEqual(
            record.random_state,
            42,
        )

        # Променяме настройките след приключване.
        self.page._random_state_spin.setValue(999)

        self.settings.reset_to_defaults()

        self.assertEqual(
            record.random_state,
            42,
        )

        self.assertEqual(
            record.preprocessing_configuration,
            self.preprocessing_configuration,
        )

        self.assertIs(
            self.history.records[0],
            record,
        )

    def test_history_error_preserves_training_result(self):
        """Грешка при записа не унищожава успешния резултат."""

        self._start_and_wait()

        original_records = self.history.records

        with patch(
            f"{MODELS_MODULE}.create_experiment_record",
            side_effect=ExperimentHistoryError(
                "Тестова грешка при създаване на запис."
            ),
        ):

            with self.assertLogs(
                MODELS_MODULE,
                level="ERROR",
            ):

                self._start_and_wait()

        self.assertFalse(
            self.page.is_training
        )

        self.assertIsInstance(
            self.page.training_result,
            TrainingResult,
        )

        self.assertTrue(
            self.page._training_results_widget.has_result
        )

        self.assertEqual(
            self.history.records,
            original_records,
        )

        self._assert_history_count(1)

        self.assertEqual(
            self.history_events,
            [1],
        )

        self.assertIn(
            "не беше добавен към историята",
            self.page._history_status_label.text(),
        )

        self.assertIn(
            "приключиха успешно",
            self.page._training_status_label.text(),
        )

        # След грешката историята отново може
        # да приема успешни експерименти.
        self._start_and_wait()

        self._assert_history_count(2)

        self.assertEqual(
            self.history_events,
            [1, 2],
        )


if __name__ == "__main__":
    unittest.main()