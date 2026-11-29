"""Автоматизирани тестове за историята на ML експериментите."""

import unittest

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from pathlib import Path
from uuid import UUID

from ml_experiment_lab.datasets import LoadedDataset

from ml_experiment_lab.evaluation import (
    evaluate_trained_experiment,
)

from ml_experiment_lab.experiment_history import (
    ExperimentHistory,
    ExperimentHistoryError,
    ExperimentRecord,
    calculate_dataset_fingerprint,
    create_experiment_record,
)

from ml_experiment_lab.preprocessing import (
    PreprocessingConfiguration,
)

from ml_experiment_lab.preprocessing_report import (
    build_preprocessing_report,
)

from ml_experiment_lab.training import (
    train_experiment_model,
)


class ExperimentHistoryTests(unittest.TestCase):
    """Проверява записването и управлението на експерименти."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = LoadedDataset(
            path=Path("experiment_history.csv"),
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

        cls.feature_columns = (
            "Value",
            "City",
            "Country",
            "Notes",
        )

        cls.configuration = PreprocessingConfiguration(
            scaling_method="robust",
            encoding_method="ordinal",
            drop_empty_columns=True,
            drop_constant_features=True,
        )

        # Първи класификационен експеримент.
        cls.classification_experiment = train_experiment_model(
            dataset=cls.dataset,
            target_column="ClassificationTarget",
            feature_columns=cls.feature_columns,
            task_type="classification",
            algorithm="decision_tree",
            test_size=0.2,
            random_state=42,
            preprocessing_configuration=cls.configuration,
        )

        cls.classification_evaluation = (
            evaluate_trained_experiment(
                cls.classification_experiment
            )
        )

        cls.classification_report = build_preprocessing_report(
            cls.classification_experiment
        )

        # Втори експеримент с различен алгоритъм
        # и различна предварителна обработка.
        alternative_configuration = replace(
            cls.configuration,
            scaling_method="standard",
            encoding_method="onehot",
        )

        cls.alternative_experiment = train_experiment_model(
            dataset=cls.dataset,
            target_column="ClassificationTarget",
            feature_columns=cls.feature_columns,
            task_type="classification",
            algorithm="logistic_regression",
            test_size=0.2,
            random_state=42,
            preprocessing_configuration=(
                alternative_configuration
            ),
        )

        cls.alternative_evaluation = evaluate_trained_experiment(
            cls.alternative_experiment
        )

        cls.alternative_report = build_preprocessing_report(
            cls.alternative_experiment
        )

        # Регресионен експеримент.
        cls.regression_experiment = train_experiment_model(
            dataset=cls.dataset,
            target_column="RegressionTarget",
            feature_columns=cls.feature_columns,
            task_type="regression",
            algorithm="linear_regression",
            test_size=0.25,
            random_state=123,
            preprocessing_configuration=cls.configuration,
        )

        cls.regression_evaluation = evaluate_trained_experiment(
            cls.regression_experiment
        )

        cls.regression_report = build_preprocessing_report(
            cls.regression_experiment
        )

    def setUp(self):
        self.history = ExperimentHistory()

    def _create_record(
        self,
        kind="classification",
        **overrides,
    ):
        """Създава запис от реално обучен модел."""

        experiments = {
            "classification": (
                self.classification_experiment,
                self.classification_evaluation,
                self.classification_report,
            ),
            "alternative": (
                self.alternative_experiment,
                self.alternative_evaluation,
                self.alternative_report,
            ),
            "regression": (
                self.regression_experiment,
                self.regression_evaluation,
                self.regression_report,
            ),
        }

        experiment, evaluation, report = experiments[kind]

        arguments = {
            "dataset": self.dataset,
            "experiment": experiment,
            "evaluation": evaluation,
            "preprocessing_report": report,
            "training_seconds": 1.0,
            "evaluation_seconds": 0.2,
            "report_seconds": 0.1,
            "total_seconds": 1.4,
        }

        arguments.update(overrides)

        return create_experiment_record(**arguments)

    def test_dataset_fingerprint_is_stable(self):
        """Проверява независимостта от името на файла."""

        fingerprint = calculate_dataset_fingerprint(
            self.dataset
        )

        renamed_dataset = replace(
            self.dataset,
            path=Path("different_folder/renamed.csv"),
        )

        self.assertEqual(len(fingerprint), 64)

        self.assertEqual(
            fingerprint,
            calculate_dataset_fingerprint(renamed_dataset),
        )

        self.assertEqual(
            fingerprint,
            calculate_dataset_fingerprint(self.dataset),
        )

        self.assertTrue(
            all(character in "0123456789abcdef"
                for character in fingerprint)
        )

    def test_dataset_fingerprint_detects_changes(self):
        """Проверява промени в данните, колоните и реда."""

        original = calculate_dataset_fingerprint(
            self.dataset
        )

        first_row = list(self.dataset.rows[0])
        first_row[0] = "999"

        changed_values = replace(
            self.dataset,
            rows=(
                tuple(first_row),
                *self.dataset.rows[1:],
            ),
        )

        changed_order = replace(
            self.dataset,
            rows=tuple(reversed(self.dataset.rows)),
        )

        changed_columns = replace(
            self.dataset,
            columns=(
                "DifferentValue",
                *self.dataset.columns[1:],
            ),
        )

        for dataset in (
            changed_values,
            changed_order,
            changed_columns,
        ):
            with self.subTest(dataset=dataset.path):

                self.assertNotEqual(
                    original,
                    calculate_dataset_fingerprint(dataset),
                )

    def test_classification_record(self):
        """Проверява данните в класификационния запис."""

        record = self._create_record()

        self.assertIsInstance(record, ExperimentRecord)

        self.assertEqual(
            str(UUID(record.experiment_id)),
            record.experiment_id,
        )

        self.assertEqual(
            record.created_at.utcoffset(),
            timedelta(0),
        )

        self.assertEqual(
            record.dataset_name,
            "experiment_history.csv",
        )

        self.assertIsNone(record.dataset_sheet_name)

        self.assertEqual(
            record.task_type,
            "classification",
        )

        self.assertEqual(
            record.algorithm,
            "decision_tree",
        )

        self.assertEqual(
            record.target_column,
            "ClassificationTarget",
        )

        self.assertEqual(
            record.feature_columns,
            self.feature_columns,
        )

        self.assertEqual(record.original_row_count, 40)
        self.assertEqual(record.excluded_row_count, 0)
        self.assertEqual(record.valid_row_count, 40)
        self.assertEqual(record.training_row_count, 32)
        self.assertEqual(record.test_row_count, 8)
        self.assertEqual(record.feature_count, 2)
        self.assertEqual(record.random_state, 42)

        self.assertAlmostEqual(record.test_size, 0.2)
        self.assertAlmostEqual(record.actual_test_size, 0.2)

        self.assertEqual(
            record.preprocessing_configuration,
            self.configuration,
        )

        self.assertEqual(
            record.metric_values,
            self.classification_evaluation.metrics,
        )

        self.assertEqual(
            record.y_true,
            self.classification_evaluation.y_true,
        )

        self.assertEqual(
            record.y_pred,
            self.classification_evaluation.y_pred,
        )

        self.assertEqual(
            record.confusion_matrix,
            self.classification_evaluation.confusion_matrix,
        )

        self.assertEqual(
            record.preprocessing_report,
            self.classification_report,
        )

        self.assertEqual(
            record.warning_count,
            len(self.classification_report.warnings),
        )

        self.assertEqual(record.training_seconds, 1.0)
        self.assertEqual(record.evaluation_seconds, 0.2)
        self.assertEqual(record.report_seconds, 0.1)
        self.assertEqual(record.total_seconds, 1.4)

    def test_record_is_immutable(self):
        """Проверява независимостта на историческия запис."""

        evaluation = replace(
            self.classification_evaluation,
            metrics=dict(
                self.classification_evaluation.metrics
            ),
        )

        record = self._create_record(
            evaluation=evaluation
        )

        original_accuracy = record.metric_values["accuracy"]

        with self.assertRaises(FrozenInstanceError):
            record.algorithm = "random_forest"

        # Промяната на оригиналния речник не трябва
        # да променя историческия запис.
        evaluation.metrics["accuracy"] = -1.0

        self.assertEqual(
            record.metric_values["accuracy"],
            original_accuracy,
        )

        # Промяната на върнато копие също не трябва
        # да засяга записа.
        copied_metrics = record.metric_values
        copied_metrics["accuracy"] = -2.0

        self.assertEqual(
            record.metric_values["accuracy"],
            original_accuracy,
        )

        restored_evaluation = record.evaluation

        restored_evaluation.metrics["accuracy"] = -3.0

        self.assertEqual(
            record.metric_values["accuracy"],
            original_accuracy,
        )

    def test_regression_record(self):
        """Проверява съхранението на регресионни резултати."""

        record = self._create_record("regression")

        self.assertEqual(
            record.task_type,
            "regression",
        )

        self.assertEqual(
            record.algorithm,
            "linear_regression",
        )

        self.assertEqual(record.training_row_count, 30)
        self.assertEqual(record.test_row_count, 10)

        self.assertEqual(
            set(record.metric_values),
            {"mae", "mse", "rmse", "r2"},
        )

        self.assertAlmostEqual(
            record.metric_values["mae"],
            0.0,
            places=8,
        )

        self.assertAlmostEqual(
            record.metric_values["r2"],
            1.0,
            places=8,
        )

        self.assertIsNone(record.confusion_matrix)

        self.assertEqual(
            record.evaluation,
            self.regression_evaluation,
        )

        self.assertEqual(len(record.y_pred), 10)

        # Неприложимите метрики също се запазват.
        modified_metrics = dict(
            self.regression_evaluation.metrics
        )

        modified_metrics["r2"] = None

        modified_evaluation = replace(
            self.regression_evaluation,
            metrics=modified_metrics,
        )

        modified_record = self._create_record(
            "regression",
            evaluation=modified_evaluation,
        )

        self.assertIsNone(
            modified_record.metric_values["r2"]
        )

    def test_comparable_experiments(self):
        """Проверява съпоставими алгоритми и настройки."""

        first = self._create_record("classification")
        second = self._create_record("alternative")

        self.assertNotEqual(
            first.experiment_id,
            second.experiment_id,
        )

        self.assertNotEqual(
            first.algorithm,
            second.algorithm,
        )

        self.assertNotEqual(
            first.preprocessing_configuration,
            second.preprocessing_configuration,
        )

        self.assertTrue(
            first.is_comparable_to(second)
        )

        self.assertTrue(
            second.is_comparable_to(first)
        )

        self.assertEqual(
            first.y_true,
            second.y_true,
        )

        self.assertEqual(
            first.comparison_key,
            second.comparison_key,
        )

        self.history.add(first)
        self.history.add(second)

        regression = self._create_record("regression")

        self.history.add(regression)

        self.assertEqual(
            self.history.get_comparable_records(
                first.experiment_id
            ),
            (second,),
        )

    def test_incompatible_experiments(self):
        """Проверява различни условия за експериментите."""

        original = self._create_record()

        modified_records = (
            self._create_record("regression"),
            replace(original, random_state=999),
            replace(original, test_size=0.3),
            replace(original, target_column="OtherTarget"),
            replace(original, feature_columns=("Value",)),
            replace(original, dataset_fingerprint="different"),
            replace(original, training_row_count=30),
            replace(original, test_row_count=10),
        )

        for record in modified_records:
            with self.subTest(record=record.experiment_id):

                self.assertFalse(
                    original.is_comparable_to(record)
                )

        self.assertFalse(
            original.is_comparable_to(None)
        )

    def test_initial_empty_history(self):
        """Проверява началното състояние."""

        self.assertTrue(self.history.is_empty)

        self.assertEqual(self.history.count, 0)

        self.assertEqual(self.history.records, ())

    def test_add_records_and_order(self):
        """Проверява добавянето и реда на експериментите."""

        first = self._create_record()
        second = self._create_record("alternative")
        third = self._create_record("regression")

        self.history.add(first)
        self.history.add(second)
        self.history.add(third)

        self.assertFalse(self.history.is_empty)

        self.assertEqual(self.history.count, 3)

        self.assertEqual(
            self.history.records,
            (third, second, first),
        )

        self.assertIsInstance(
            self.history.records,
            tuple,
        )

    def test_duplicate_and_invalid_records(self):
        """Не допуска дублирани и невалидни записи."""

        record = self._create_record()

        self.history.add(record)

        with self.assertRaises(ExperimentHistoryError):
            self.history.add(record)

        for invalid in (None, {}, "invalid", 123):

            with self.subTest(record=invalid):

                with self.assertRaises(TypeError):
                    self.history.add(invalid)

        self.assertEqual(self.history.count, 1)

        self.assertIs(
            self.history.get(record.experiment_id),
            record,
        )

        # Проверяваме несъвместими резултати.
        with self.assertRaises(ExperimentHistoryError):

            self._create_record(
                evaluation=self.regression_evaluation
            )

        # Проверяваме невалидни времена.
        for duration in (-1.0, float("nan"), float("inf")):

            with self.subTest(duration=duration):

                with self.assertRaises(ExperimentHistoryError):

                    self._create_record(
                        training_seconds=duration
                    )

    def test_get_and_remove_record(self):
        """Проверява намирането и премахването на записи."""

        first = self._create_record()
        second = self._create_record("alternative")

        self.history.add(first)
        self.history.add(second)

        self.assertIs(
            self.history.get(first.experiment_id),
            first,
        )

        removed = self.history.remove(
            first.experiment_id
        )

        self.assertIs(removed, first)

        self.assertEqual(self.history.count, 1)

        self.assertEqual(
            self.history.records,
            (second,),
        )

        with self.assertRaises(ExperimentHistoryError):
            self.history.get(first.experiment_id)

        with self.assertRaises(ExperimentHistoryError):
            self.history.remove(first.experiment_id)

        with self.assertRaises(ExperimentHistoryError):
            self.history.get_comparable_records(
                first.experiment_id
            )

    def test_clear_history_and_reuse(self):
        """Проверява изчистване и повторно използване."""

        self.history.add(self._create_record())

        self.history.add(
            self._create_record("regression")
        )

        self.assertEqual(self.history.count, 2)

        self.history.clear()

        self.assertTrue(self.history.is_empty)
        self.assertEqual(self.history.count, 0)
        self.assertEqual(self.history.records, ())

        # Повторното изчистване е безопасно.
        self.history.clear()

        record = self._create_record("alternative")

        self.history.add(record)

        self.assertEqual(self.history.count, 1)

        self.assertEqual(
            self.history.records,
            (record,),
        )


if __name__ == "__main__":
    unittest.main()