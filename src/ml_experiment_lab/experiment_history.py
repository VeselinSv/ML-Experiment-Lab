"""Структури и управление на историята на ML експериментите."""

from __future__ import annotations

import hashlib
import json

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from uuid import uuid4

from ml_experiment_lab.datasets import LoadedDataset

from ml_experiment_lab.evaluation import ModelEvaluationResult

from ml_experiment_lab.preprocessing import PreprocessingConfiguration

from ml_experiment_lab.preprocessing_report import PreprocessingReport

from ml_experiment_lab.training import TaskType, TrainedExperiment


class ExperimentHistoryError(ValueError):
    """Грешка при управление на историята на експериментите."""


def calculate_dataset_fingerprint(
    dataset: LoadedDataset,
) -> str:
    """Създава SHA-256 идентификатор на съдържанието на данните.

    Идентификаторът зависи от:
        - имената и реда на колоните;
        - стойностите в наблюденията;
        - реда на наблюденията.

    Името и местоположението на файла не участват.
    """

    digest = hashlib.sha256()

    def update_digest(values: tuple[str, ...]) -> None:
        serialized = json.dumps(
            values,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        digest.update(serialized.encode("utf-8"))
        digest.update(b"\n")

    update_digest(dataset.columns)

    for row in dataset.rows:
        update_digest(row)

    return digest.hexdigest()


@dataclass(frozen=True)
class ExperimentRecord:
    """Неизменяем запис за успешно изпълнен ML експеримент."""

    experiment_id: str

    created_at: datetime

    dataset_name: str

    dataset_sheet_name: str | None

    dataset_fingerprint: str

    task_type: TaskType

    algorithm: str

    target_column: str

    feature_columns: tuple[str, ...]

    test_size: float

    random_state: int

    preprocessing_configuration: PreprocessingConfiguration

    original_row_count: int

    excluded_row_count: int

    training_row_count: int

    test_row_count: int

    feature_count: int

    metrics: tuple[tuple[str, float | None], ...]

    y_true: tuple[str | float, ...]

    y_pred: tuple[str | float, ...]

    class_labels: tuple[str, ...]

    confusion_matrix: tuple[tuple[int, ...], ...] | None

    preprocessing_report: PreprocessingReport

    training_seconds: float

    evaluation_seconds: float

    report_seconds: float

    total_seconds: float

    @property
    def metric_values(self) -> dict[str, float | None]:
        """Връща независимо копие на метриките."""

        return dict(self.metrics)

    @property
    def evaluation(self) -> ModelEvaluationResult:
        """Възстановява резултата от оценяването."""

        return ModelEvaluationResult(
            task_type=self.task_type,
            metrics=self.metric_values,
            y_true=self.y_true,
            y_pred=self.y_pred,
            class_labels=self.class_labels,
            confusion_matrix=self.confusion_matrix,
        )

    @property
    def valid_row_count(self) -> int:
        """Връща броя използвани наблюдения."""

        return self.training_row_count + self.test_row_count

    @property
    def actual_test_size(self) -> float:
        """Връща действителния дял на тестовата извадка."""

        if self.valid_row_count == 0:
            return 0.0

        return self.test_row_count / self.valid_row_count

    @property
    def warning_count(self) -> int:
        """Връща броя диагностични предупреждения."""

        return len(self.preprocessing_report.warnings)

    @property
    def comparison_key(self) -> tuple:
        """Връща ключ за предварителна проверка на съпоставимостта.

        Алгоритъмът и настройките за предварителна обработка
        умишлено не участват в ключа.
        """

        return (
            self.dataset_fingerprint,
            self.task_type,
            self.target_column,
            self.feature_columns,
            self.test_size,
            self.random_state,
            self.training_row_count,
            self.test_row_count,
        )

    def is_comparable_to(
        self,
        other: ExperimentRecord,
    ) -> bool:
        """Проверява съпоставимостта на два експеримента."""

        if not isinstance(other, ExperimentRecord):
            return False

        return self.comparison_key == other.comparison_key


def create_experiment_record(
    *,
    dataset: LoadedDataset,
    experiment: TrainedExperiment,
    evaluation: ModelEvaluationResult,
    preprocessing_report: PreprocessingReport,
    training_seconds: float,
    evaluation_seconds: float,
    report_seconds: float,
    total_seconds: float,
) -> ExperimentRecord:
    """Създава запис от успешно завършен ML експеримент.

    Не извършва повторно обучение, оценяване или трансформация.
    """

    if evaluation.task_type != experiment.task_type:
        raise ExperimentHistoryError(
            "Типът на оценяването не съвпада "
            "с типа на обучения модел."
        )

    if (
        preprocessing_report.target_column
        != experiment.target_column
    ):
        raise ExperimentHistoryError(
            "Целевата колона в отчета не съвпада "
            "с целевата колона на експеримента."
        )

    if (
        preprocessing_report.configuration
        != experiment.preprocessing_configuration
    ):
        raise ExperimentHistoryError(
            "Конфигурацията в отчета не съвпада "
            "с конфигурацията на експеримента."
        )

    if (
        len(evaluation.y_true) != experiment.test_row_count
        or len(evaluation.y_pred) != experiment.test_row_count
    ):
        raise ExperimentHistoryError(
            "Броят на прогнозите не съвпада "
            "с размера на тестовата извадка."
        )

    if (
        preprocessing_report.original_row_count
        != dataset.row_count
        or preprocessing_report.training_row_count
        != experiment.training_row_count
        or preprocessing_report.test_row_count
        != experiment.test_row_count
        or preprocessing_report.final_feature_count
        != experiment.feature_count
    ):
        raise ExperimentHistoryError(
            "Размерността на данните в отчета "
            "не съвпада с експеримента."
        )

    durations = (
        training_seconds,
        evaluation_seconds,
        report_seconds,
        total_seconds,
    )

    if any(
        not isfinite(duration) or duration < 0
        for duration in durations
    ):
        raise ExperimentHistoryError(
            "Продължителността трябва да бъде "
            "крайна неотрицателна стойност."
        )

    # Съхраняваме отделно копие на метриките.
    # Оригиналният речник може да бъде променен,
    # но това не трябва да променя историческия запис.
    metrics = tuple(
        (name, None if value is None else float(value))
        for name, value in evaluation.metrics.items()
    )

    confusion_matrix = evaluation.confusion_matrix

    if confusion_matrix is not None:
        confusion_matrix = tuple(
            tuple(int(value) for value in row)
            for row in confusion_matrix
        )

    return ExperimentRecord(
        experiment_id=str(uuid4()),
        created_at=datetime.now(timezone.utc),
        dataset_name=dataset.path.name,
        dataset_sheet_name=dataset.sheet_name,
        dataset_fingerprint=calculate_dataset_fingerprint(
            dataset
        ),
        task_type=experiment.task_type,
        algorithm=experiment.algorithm,
        target_column=experiment.target_column,
        feature_columns=tuple(experiment.feature_columns),
        test_size=experiment.data_split.test_size,
        random_state=experiment.random_state,
        preprocessing_configuration=(
            experiment.preprocessing_configuration
        ),
        original_row_count=(
            preprocessing_report.original_row_count
        ),
        excluded_row_count=(
            preprocessing_report.excluded_row_count
        ),
        training_row_count=experiment.training_row_count,
        test_row_count=experiment.test_row_count,
        feature_count=experiment.feature_count,
        metrics=metrics,
        y_true=tuple(evaluation.y_true),
        y_pred=tuple(evaluation.y_pred),
        class_labels=tuple(evaluation.class_labels),
        confusion_matrix=confusion_matrix,
        preprocessing_report=preprocessing_report,
        training_seconds=float(training_seconds),
        evaluation_seconds=float(evaluation_seconds),
        report_seconds=float(report_seconds),
        total_seconds=float(total_seconds),
    )


class ExperimentHistory:
    """Управлява историята на успешно завършени експерименти."""

    def __init__(self) -> None:
        self._records: dict[str, ExperimentRecord] = {}

    @property
    def records(self) -> tuple[ExperimentRecord, ...]:
        """Връща записите в обратен ред на добавяне."""

        return tuple(
            reversed(self._records.values())
        )

    @property
    def count(self) -> int:
        """Връща броя съхранени експерименти."""

        return len(self._records)

    @property
    def is_empty(self) -> bool:
        """Проверява дали историята е празна."""

        return not self._records

    def add(
        self,
        record: ExperimentRecord,
    ) -> None:
        """Добавя нов експеримент към историята."""

        if not isinstance(record, ExperimentRecord):
            raise TypeError(
                "Очаква се валиден ExperimentRecord."
            )

        if record.experiment_id in self._records:
            raise ExperimentHistoryError(
                "Вече съществува експеримент "
                "с този идентификатор."
            )

        self._records[record.experiment_id] = record

    def get(
        self,
        experiment_id: str,
    ) -> ExperimentRecord:
        """Намира експеримент по идентификатор."""

        if experiment_id not in self._records:
            raise ExperimentHistoryError(
                f"Експериментът „{experiment_id}“ не е намерен."
            )

        return self._records[experiment_id]

    def remove(
        self,
        experiment_id: str,
    ) -> ExperimentRecord:
        """Премахва експеримент от историята."""

        record = self.get(experiment_id)

        del self._records[experiment_id]

        return record

    def clear(self) -> None:
        """Изчиства цялата история."""

        self._records.clear()

    def get_comparable_records(
        self,
        experiment_id: str,
    ) -> tuple[ExperimentRecord, ...]:
        """Връща останалите съпоставими експерименти."""

        reference = self.get(experiment_id)

        return tuple(
            record
            for record in self.records
            if record.experiment_id != experiment_id
            and reference.is_comparable_to(record)
        )