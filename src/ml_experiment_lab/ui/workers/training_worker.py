"""Работен компонент за обучение и оценяване на ML модели."""

from __future__ import annotations

import logging

from dataclasses import dataclass, field
from time import perf_counter

from PySide6.QtCore import QObject, Signal, Slot

from ml_experiment_lab.datasets import LoadedDataset

from ml_experiment_lab.evaluation import (
    ModelEvaluationResult,
    evaluate_trained_experiment,
)

from ml_experiment_lab.preprocessing import (
    PreprocessingConfiguration,
)

from ml_experiment_lab.preprocessing_report import (
    PreprocessingReport,
    build_preprocessing_report,
)

from ml_experiment_lab.training import (
    TaskType,
    TrainedExperiment,
    train_experiment_model,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingRequest:
    """Съдържа настройките за стартиране на обучение."""

    dataset: LoadedDataset

    target_column: str

    feature_columns: tuple[str, ...]

    task_type: TaskType

    algorithm: str

    test_size: float = 0.2

    random_state: int = 42

    preprocessing_configuration: PreprocessingConfiguration = field(
        default_factory=PreprocessingConfiguration
    )


@dataclass(frozen=True)
class TrainingResult:
    """Съдържа резултатите от успешно изпълнен експеримент."""

    request: TrainingRequest

    experiment: TrainedExperiment

    evaluation: ModelEvaluationResult

    preprocessing_report: PreprocessingReport

    training_seconds: float

    evaluation_seconds: float

    report_seconds: float

    total_seconds: float


class TrainingWorker(QObject):
    """Изпълнява обучение, оценяване и генериране на отчет.

    Компонентът е предназначен за изпълнение
    в отделна работна нишка.

    Не създава и не променя графични контроли.
    Комуникира с интерфейса чрез Qt сигнали.
    """

    progress_changed = Signal(str)

    succeeded = Signal(object)

    failed = Signal(str)

    finished = Signal()

    def __init__(
        self,
        request: TrainingRequest,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)

        if not isinstance(request, TrainingRequest):
            raise TypeError(
                "Очаква се валиден TrainingRequest."
            )

        self._request = request

    @property
    def request(self) -> TrainingRequest:
        """Връща конфигурацията на обучението."""

        return self._request

    @Slot()
    def run(self) -> None:
        """Изпълнява всички етапи на ML експеримента."""

        total_started_at = perf_counter()

        stage = "Предварителна обработка и обучение"

        try:
            # Етап 1: предварителна обработка и обучение.
            self.progress_changed.emit(
                "Извършва се предварителна обработка "
                "и обучение на модела..."
            )

            training_started_at = perf_counter()

            experiment = train_experiment_model(
                dataset=self._request.dataset,
                target_column=self._request.target_column,
                feature_columns=self._request.feature_columns,
                task_type=self._request.task_type,
                algorithm=self._request.algorithm,
                test_size=self._request.test_size,
                random_state=self._request.random_state,
                preprocessing_configuration=(
                    self._request.preprocessing_configuration
                ),
            )

            training_seconds = (
                perf_counter() - training_started_at
            )

            # Етап 2: оценяване на обучения модел.
            stage = "Оценяване на модела"

            self.progress_changed.emit(
                "Изчисляват се метриките за оценяване..."
            )

            evaluation_started_at = perf_counter()

            evaluation = evaluate_trained_experiment(
                experiment
            )

            evaluation_seconds = (
                perf_counter() - evaluation_started_at
            )

            # Етап 3: генериране на Preprocessing Report.
            stage = "Генериране на отчет"

            self.progress_changed.emit(
                "Генерира се отчет за "
                "предварителната обработка..."
            )

            report_started_at = perf_counter()

            preprocessing_report = build_preprocessing_report(
                experiment
            )

            report_seconds = (
                perf_counter() - report_started_at
            )

            total_seconds = (
                perf_counter() - total_started_at
            )

            # Обединяваме резултатите от всички етапи.
            result = TrainingResult(
                request=self._request,
                experiment=experiment,
                evaluation=evaluation,
                preprocessing_report=preprocessing_report,
                training_seconds=training_seconds,
                evaluation_seconds=evaluation_seconds,
                report_seconds=report_seconds,
                total_seconds=total_seconds,
            )

        except ValueError as exc:
            # Очаквани грешки от backend логиката:
            # невалидни данни, настройки, обучение,
            # оценяване или генериране на отчет.

            self.failed.emit(
                f"{stage}: {exc}"
            )

        except Exception:
            # Неочакваните грешки се записват в логовете.
            # Потребителят получава разбираемо съобщение.

            logger.exception(
                "Неочаквана грешка при изпълнение "
                "на ML експеримент. Етап: %s",
                stage,
            )

            self.failed.emit(
                f"{stage}: Възникна неочаквана грешка. "
                "Проверете диагностичните логове."
            )

        else:
            # Успешно изпълнение на всички етапи.

            self.succeeded.emit(result)

        finally:
            # Сигналът се изпраща независимо дали
            # експериментът е успешен или не.

            self.finished.emit()