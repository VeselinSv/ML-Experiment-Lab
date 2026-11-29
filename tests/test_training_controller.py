"""Интеграционни тестове за управлението на работната нишка."""

import os
import threading
import unittest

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

from ml_experiment_lab.ui.workers.training_controller import (
    TrainingController,
)

from ml_experiment_lab.ui.workers.training_worker import (
    TrainingRequest,
    TrainingResult,
)


WORKER_MODULE = (
    "ml_experiment_lab.ui.workers.training_worker"
)


class TrainingControllerTests(unittest.TestCase):
    """Проверява асинхронното изпълнение на ML експерименти."""

    @classmethod
    def setUpClass(cls):
        """Създава QApplication за Qt event loop."""

        cls.app = QApplication.instance()

        if cls.app is None:
            cls.app = QApplication([])

    def setUp(self):
        """Създава контролер и синтетичен набор от данни."""

        self.controller = TrainingController()

        self.events = []

        self.signal_thread_ids = []

        self.main_thread_id = threading.get_ident()

        self.dataset = LoadedDataset(
            path=Path("training_controller_test.csv"),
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

        self.configuration = PreprocessingConfiguration(
            scaling_method="robust",
            encoding_method="ordinal",
            drop_empty_columns=True,
            drop_constant_features=True,
        )

        self.request = TrainingRequest(
            dataset=self.dataset,
            target_column="ClassificationTarget",
            feature_columns=(
                "Value",
                "City",
                "Country",
                "Notes",
            ),
            task_type="classification",
            algorithm="decision_tree",
            test_size=0.2,
            random_state=42,
            preprocessing_configuration=self.configuration,
        )

        self.controller.started.connect(
            lambda: self._record_event("started")
        )

        self.controller.progress_changed.connect(
            lambda message: self._record_event(
                "progress",
                message,
            )
        )

        self.controller.succeeded.connect(
            lambda result: self._record_event(
                "success",
                result,
            )
        )

        self.controller.failed.connect(
            lambda message: self._record_event(
                "error",
                message,
            )
        )

        self.controller.finished.connect(
            lambda: self._record_event("finished")
        )

    def tearDown(self):
        """Освобождава контролера след всеки тест."""

        # Не допускаме унищожаване на QThread,
        # докато все още се изпълнява.
        if self.controller.is_running:

            self.controller.wait_for_thread()

            self.app.processEvents()

        self.controller.deleteLater()

        self.app.processEvents()

    def _record_event(
        self,
        event_type,
        value=None,
    ):
        """Записва сигнал и нишката, в която е получен."""

        self.events.append(
            (event_type, value)
        )

        self.signal_thread_ids.append(
            threading.get_ident()
        )

    def _wait_until_finished(
        self,
        timeout_ms=15000,
    ):
        """Изчаква асинхронното приключване чрез Qt event loop."""

        if not self.controller.is_running:
            return

        loop = QEventLoop()

        timer = QTimer()

        timer.setSingleShot(True)

        timer.timeout.connect(loop.quit)

        self.controller.finished.connect(
            loop.quit
        )

        try:
            timer.start(timeout_ms)

            loop.exec()

        finally:
            timer.stop()

            self.controller.finished.disconnect(
                loop.quit
            )

        self.assertFalse(
            self.controller.is_running,
            "Експериментът не приключи в разрешеното време.",
        )

    def _event_types(self):
        """Връща типовете на получените сигнали."""

        return [
            event_type
            for event_type, _ in self.events
        ]

    def _get_result(self):
        """Връща резултата от успешно обучение."""

        results = [
            value
            for event_type, value in self.events
            if event_type == "success"
        ]

        self.assertEqual(
            len(results),
            1,
        )

        self.assertIsInstance(
            results[0],
            TrainingResult,
        )

        return results[0]

    def _assert_successful_execution(self):
        """Проверява последователността на успешния експеримент."""

        self.assertEqual(
            self._event_types(),
            [
                "started",
                "progress",
                "progress",
                "progress",
                "success",
                "finished",
            ],
        )

        self.assertFalse(
            self.controller.is_running
        )

        self.assertIsNone(
            self.controller._thread
        )

        self.assertIsNone(
            self.controller._worker
        )

    def test_initial_state(self):
        """Проверява състоянието преди първия експеримент."""

        self.assertFalse(
            self.controller.is_running
        )

        self.assertIsNone(
            self.controller._thread
        )

        self.assertIsNone(
            self.controller._worker
        )

        self.assertEqual(
            self.events,
            [],
        )

        self.assertTrue(
            self.controller.wait_for_thread()
        )

    def test_invalid_request(self):
        """Проверява отхвърлянето на невалидни заявки."""

        for request in (
            None,
            {},
            "invalid",
            123,
        ):

            with self.subTest(request=request):

                with self.assertRaises(TypeError):

                    self.controller.start(
                        request
                    )

                self.assertFalse(
                    self.controller.is_running
                )

                self.assertIsNone(
                    self.controller._thread
                )

                self.assertIsNone(
                    self.controller._worker
                )

        self.assertEqual(
            self.events,
            [],
        )

    def test_asynchronous_classification(self):
        """Проверява асинхронна класификация."""

        self.controller.start(
            self.request
        )

        self.assertTrue(
            self.controller.is_running
        )

        self.assertEqual(
            self._event_types(),
            ["started"],
        )

        self._wait_until_finished()

        self._assert_successful_execution()

        result = self._get_result()

        self.assertIs(
            result.request,
            self.request,
        )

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

        self.assertIn(
            "accuracy",
            result.evaluation.metrics,
        )

        self.assertIn(
            "f1_weighted",
            result.evaluation.metrics,
        )

        self.assertEqual(
            result.preprocessing_report.configuration,
            self.configuration,
        )

        self.assertEqual(
            result.preprocessing_report.removed_empty_columns,
            ("Notes",),
        )

    def test_regression_runs_in_separate_thread(self):
        """Проверява регресия и действителната работна нишка."""

        worker_thread_ids = []

        request = replace(
            self.request,
            target_column="RegressionTarget",
            task_type="regression",
            algorithm="linear_regression",
            test_size=0.25,
            random_state=123,
        )

        def tracked_training(*args, **kwargs):

            worker_thread_ids.append(
                threading.get_ident()
            )

            return train_experiment_model(
                *args,
                **kwargs,
            )

        with patch(
            f"{WORKER_MODULE}.train_experiment_model",
            side_effect=tracked_training,
        ):

            self.controller.start(request)

            self._wait_until_finished()

        self._assert_successful_execution()

        self.assertEqual(
            len(worker_thread_ids),
            1,
        )

        # Обучението трябва да се изпълнява извън
        # основната GUI нишка.
        self.assertNotEqual(
            worker_thread_ids[0],
            self.main_thread_id,
        )

        # Всички сигнали на контролера трябва
        # да бъдат получени в основната нишка.
        self.assertTrue(
            all(
                thread_id == self.main_thread_id
                for thread_id in self.signal_thread_ids
            )
        )

        result = self._get_result()

        self.assertEqual(
            result.experiment.task_type,
            "regression",
        )

        self.assertEqual(
            result.experiment.training_row_count,
            30,
        )

        self.assertEqual(
            result.experiment.test_row_count,
            10,
        )

        self.assertAlmostEqual(
            result.evaluation.metrics["mae"],
            0.0,
            places=8,
        )

        self.assertAlmostEqual(
            result.evaluation.metrics["r2"],
            1.0,
            places=8,
        )

    def test_duplicate_start_is_rejected(self):
        """Не допуска втори експеримент по време на обучение."""

        self.controller.start(
            self.request
        )

        self.assertTrue(
            self.controller.is_running
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Вече се изпълнява ML експеримент",
        ):

            self.controller.start(
                self.request
            )

        self._wait_until_finished()

        self._assert_successful_execution()

        self.assertEqual(
            self._event_types().count("started"),
            1,
        )

        self.assertEqual(
            self._event_types().count("success"),
            1,
        )

    def test_failure_and_recovery(self):
        """Проверява грешка и успешно повторно стартиране."""

        invalid_request = replace(
            self.request,
            algorithm="linear_regression",
        )

        self.controller.start(
            invalid_request
        )

        self._wait_until_finished()

        self.assertEqual(
            self._event_types(),
            [
                "started",
                "progress",
                "error",
                "finished",
            ],
        )

        error_message = next(
            value
            for event_type, value in self.events
            if event_type == "error"
        )

        self.assertIn(
            "linear_regression",
            error_message,
        )

        self.assertFalse(
            self.controller.is_running
        )

        self.assertIsNone(
            self.controller._thread
        )

        self.assertIsNone(
            self.controller._worker
        )

        # Изчистваме записаните събития и стартираме
        # нов експеримент с валидна конфигурация.
        self.events.clear()

        self.signal_thread_ids.clear()

        self.controller.start(
            self.request
        )

        self._wait_until_finished()

        self._assert_successful_execution()

        self._get_result()

    def test_multiple_sequential_experiments(self):
        """Проверява последователното обучение на няколко модела."""

        for random_state in (
            42,
            123,
            1000,
        ):

            with self.subTest(
                random_state=random_state
            ):

                self.events.clear()

                self.signal_thread_ids.clear()

                request = replace(
                    self.request,
                    random_state=random_state,
                )

                self.controller.start(
                    request
                )

                self._wait_until_finished()

                self._assert_successful_execution()

                result = self._get_result()

                self.assertEqual(
                    result.experiment.random_state,
                    random_state,
                )

                self.assertIs(
                    result.request,
                    request,
                )

    def test_gui_event_loop_remains_responsive(self):
        """Проверява дали GUI event loop работи по време на обучение."""

        release_worker = threading.Event()

        gui_timer_calls = []

        def delayed_training(*args, **kwargs):

            # Работната нишка изчаква сигнал,
            # който трябва да бъде получен от GUI.
            if not release_worker.wait(timeout=5):

                raise RuntimeError(
                    "GUI event loop не отговори навреме."
                )

            return train_experiment_model(
                *args,
                **kwargs,
            )

        def on_gui_timer():

            gui_timer_calls.append(
                threading.get_ident()
            )

            release_worker.set()

        timer = QTimer()

        timer.setSingleShot(True)

        timer.timeout.connect(
            on_gui_timer
        )

        with patch(
            f"{WORKER_MODULE}.train_experiment_model",
            side_effect=delayed_training,
        ):

            try:
                self.controller.start(
                    self.request
                )

                timer.start(0)

                self._wait_until_finished()

            finally:
                timer.stop()

                release_worker.set()

                # Гарантираме приключването на работната
                # нишка и при неуспешна проверка.
                if self.controller.is_running:

                    self.controller.wait_for_thread()

                    self.app.processEvents()

        self._assert_successful_execution()

        self.assertEqual(
            len(gui_timer_calls),
            1,
        )

        self.assertEqual(
            gui_timer_calls[0],
            self.main_thread_id,
        )

        self._get_result()


if __name__ == "__main__":
    unittest.main()