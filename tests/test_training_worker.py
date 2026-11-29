"""Тестове за работния компонент за обучение на ML модели."""

import unittest

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

from ml_experiment_lab.datasets import LoadedDataset

from ml_experiment_lab.evaluation import ModelEvaluationError

from ml_experiment_lab.preprocessing import (
    PreprocessingConfiguration,
)

from ml_experiment_lab.preprocessing_report import (
    PreprocessingReportError,
)

from ml_experiment_lab.ui.workers.training_worker import (
    TrainingRequest,
    TrainingResult,
    TrainingWorker,
)


WORKER_MODULE = (
    "ml_experiment_lab.ui.workers.training_worker"
)


class TrainingWorkerTests(unittest.TestCase):
    """Проверява изпълнението и сигналите на TrainingWorker."""

    def setUp(self):
        """Създава синтетични данни за тестовите експерименти."""

        self.dataset = LoadedDataset(
            path=Path("training_worker_test.csv"),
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
                for index in range(1, 31)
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

    def _run_worker(self, request):
        """Изпълнява компонента и записва сигналите."""

        worker = TrainingWorker(request)

        events = []

        worker.progress_changed.connect(
            lambda message: events.append(
                ("progress", message)
            )
        )

        worker.succeeded.connect(
            lambda result: events.append(
                ("success", result)
            )
        )

        worker.failed.connect(
            lambda message: events.append(
                ("error", message)
            )
        )

        worker.finished.connect(
            lambda: events.append(
                ("finished", None)
            )
        )

        worker.run()

        return events

    def _assert_failed(self, events, stage):
        """Проверява коректното приключване при грешка."""

        event_types = [
            event_type
            for event_type, _ in events
        ]

        self.assertNotIn(
            "success",
            event_types,
        )

        self.assertEqual(
            event_types.count("error"),
            1,
        )

        self.assertEqual(
            event_types.count("finished"),
            1,
        )

        self.assertEqual(
            event_types[-2:],
            ["error", "finished"],
        )

        error_message = next(
            value
            for event_type, value in events
            if event_type == "error"
        )

        self.assertIn(
            stage,
            error_message,
        )

        return error_message

    def test_training_request_is_immutable(self):
        """Проверява неизменяемостта на заявката."""

        with self.assertRaises(FrozenInstanceError):
            self.request.random_state = 123

        worker = TrainingWorker(self.request)

        self.assertIs(
            worker.request,
            self.request,
        )

        self.assertEqual(
            worker.request.preprocessing_configuration,
            self.configuration,
        )

        with self.assertRaises(TypeError):
            TrainingWorker(None)

    def test_successful_classification(self):
        """Проверява успешно обучение за класификация."""

        events = self._run_worker(
            self.request
        )

        self.assertEqual(
            [event_type for event_type, _ in events],
            [
                "progress",
                "progress",
                "progress",
                "success",
                "finished",
            ],
        )

        result = events[3][1]

        self.assertIsInstance(
            result,
            TrainingResult,
        )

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
            24,
        )

        self.assertEqual(
            result.experiment.test_row_count,
            6,
        )

        self.assertEqual(
            result.experiment.preprocessing_configuration,
            self.configuration,
        )

        self.assertEqual(
            result.evaluation.task_type,
            "classification",
        )

        self.assertIn(
            "accuracy",
            result.evaluation.metrics,
        )

        self.assertIn(
            "f1_weighted",
            result.evaluation.metrics,
        )

        self.assertIsNotNone(
            result.evaluation.confusion_matrix
        )

        self.assertEqual(
            len(result.evaluation.y_pred),
            6,
        )

        report = result.preprocessing_report

        self.assertEqual(
            report.configuration,
            self.configuration,
        )

        self.assertEqual(
            report.original_row_count,
            30,
        )

        self.assertEqual(
            report.removed_empty_columns,
            ("Notes",),
        )

        self.assertIn(
            "Country",
            report.removed_constant_features,
        )

        self.assertEqual(
            report.final_feature_count,
            2,
        )

        self.assertEqual(
            result.experiment.feature_count,
            2,
        )

    def test_successful_regression(self):
        """Проверява успешно обучение за регресия."""

        request = replace(
            self.request,
            target_column="RegressionTarget",
            task_type="regression",
            algorithm="linear_regression",
            test_size=0.3,
            random_state=123,
        )

        events = self._run_worker(request)

        self.assertEqual(
            [event_type for event_type, _ in events],
            [
                "progress",
                "progress",
                "progress",
                "success",
                "finished",
            ],
        )

        result = events[3][1]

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
            21,
        )

        self.assertEqual(
            result.experiment.test_row_count,
            9,
        )

        self.assertEqual(
            result.experiment.random_state,
            123,
        )

        self.assertEqual(
            set(result.evaluation.metrics),
            {"mae", "mse", "rmse", "r2"},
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

        self.assertIsNone(
            result.evaluation.confusion_matrix
        )

        self.assertEqual(
            result.preprocessing_report.configuration,
            self.configuration,
        )

        durations = (
            result.training_seconds,
            result.evaluation_seconds,
            result.report_seconds,
            result.total_seconds,
        )

        for duration in durations:
            self.assertGreaterEqual(
                duration,
                0.0,
            )

        self.assertGreaterEqual(
            result.total_seconds,
            (
                result.training_seconds
                + result.evaluation_seconds
                + result.report_seconds
            ),
        )

    def test_training_error(self):
        """Проверява грешка при несъвместим алгоритъм."""

        invalid_request = replace(
            self.request,
            algorithm="linear_regression",
        )

        events = self._run_worker(
            invalid_request
        )

        error = self._assert_failed(
            events,
            "Предварителна обработка и обучение",
        )

        self.assertIn(
            "linear_regression",
            error,
        )

        self.assertEqual(
            [event_type for event_type, _ in events],
            [
                "progress",
                "error",
                "finished",
            ],
        )

    def test_evaluation_error(self):
        """Проверява грешка на етап оценяване."""

        with (
            patch(
                f"{WORKER_MODULE}.evaluate_trained_experiment",
                side_effect=ModelEvaluationError(
                    "Тестова грешка при оценяване."
                ),
            ),
            patch(
                f"{WORKER_MODULE}.build_preprocessing_report"
            ) as report_builder,
        ):
            events = self._run_worker(
                self.request
            )

            report_builder.assert_not_called()

        error = self._assert_failed(
            events,
            "Оценяване на модела",
        )

        self.assertIn(
            "Тестова грешка при оценяване",
            error,
        )

        self.assertEqual(
            [event_type for event_type, _ in events],
            [
                "progress",
                "progress",
                "error",
                "finished",
            ],
        )

    def test_preprocessing_report_error(self):
        """Проверява грешка при създаване на отчета."""

        with patch(
            f"{WORKER_MODULE}.build_preprocessing_report",
            side_effect=PreprocessingReportError(
                "Тестова грешка при отчета."
            ),
        ):
            events = self._run_worker(
                self.request
            )

        error = self._assert_failed(
            events,
            "Генериране на отчет",
        )

        self.assertIn(
            "Тестова грешка при отчета",
            error,
        )

        self.assertEqual(
            [event_type for event_type, _ in events],
            [
                "progress",
                "progress",
                "progress",
                "error",
                "finished",
            ],
        )

    def test_unexpected_error(self):
        """Проверява обработката на неочаквана грешка."""

        with patch(
            f"{WORKER_MODULE}.train_experiment_model",
            side_effect=RuntimeError(
                "Неочаквана тестова грешка"
            ),
        ):
            with self.assertLogs(
                WORKER_MODULE,
                level="ERROR",
            ) as captured_logs:

                events = self._run_worker(
                    self.request
                )

        error = self._assert_failed(
            events,
            "Предварителна обработка и обучение",
        )

        self.assertIn(
            "Възникна неочаквана грешка",
            error,
        )

        self.assertTrue(
            any(
                "Неочаквана тестова грешка" in message
                for message in captured_logs.output
            )
        )


if __name__ == "__main__":
    unittest.main()