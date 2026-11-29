"""Управление на работната нишка за обучение на ML модели."""

from __future__ import annotations

from PySide6.QtCore import (
    QObject,
    QThread,
    Qt,
    Signal,
    Slot,
)

from ml_experiment_lab.ui.workers.training_worker import (
    TrainingRequest,
    TrainingResult,
    TrainingWorker,
)


class TrainingController(QObject):
    """Управлява асинхронното изпълнение на ML експерименти.

    Контролерът:
        - създава отделна работна нишка;
        - стартира TrainingWorker;
        - предава сигналите към основната нишка;
        - предотвратява паралелни експерименти;
        - освобождава ресурсите след приключване.

    Трябва да бъде създаден и използван от GUI нишката.
    """

    started = Signal()

    progress_changed = Signal(str)

    succeeded = Signal(object)

    failed = Signal(str)

    finished = Signal()

    def __init__(
        self,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)

        self._thread: QThread | None = None

        self._worker: TrainingWorker | None = None

    @property
    def is_running(self) -> bool:
        """Проверява дали има активен експеримент.

        Връща True и докато приключва освобождаването
        на ресурсите на работната нишка.
        """

        return self._thread is not None

    def start(
        self,
        request: TrainingRequest,
    ) -> None:
        """Стартира нов ML експеримент в отделна нишка."""

        if self.is_running:
            raise RuntimeError(
                "Вече се изпълнява ML експеримент."
            )

        if not isinstance(request, TrainingRequest):
            raise TypeError(
                "Очаква се валиден TrainingRequest."
            )

        # Създаваме нова работна нишка.
        thread = QThread(self)

        thread.setObjectName(
            "MLTrainingThread"
        )

        # Worker няма родител, защото трябва да бъде
        # преместен в отделна работна нишка.
        worker = TrainingWorker(request)

        worker.moveToThread(thread)

        # Запазваме референции към двата обекта.
        self._thread = thread

        self._worker = worker

        # При стартиране на нишката изпълняваме
        # основния метод на TrainingWorker.
        thread.started.connect(
            worker.run,
            Qt.ConnectionType.QueuedConnection,
        )

        # Предаваме сигналите към контролера
        # в основната GUI нишка.
        worker.progress_changed.connect(
            self._on_worker_progress,
            Qt.ConnectionType.QueuedConnection,
        )

        worker.succeeded.connect(
            self._on_worker_succeeded,
            Qt.ConnectionType.QueuedConnection,
        )

        worker.failed.connect(
            self._on_worker_failed,
            Qt.ConnectionType.QueuedConnection,
        )

        # QThread.quit() е thread-safe.
        # Директната връзка позволява нишката
        # да приключи независимо от GUI event loop.
        worker.finished.connect(
            thread.quit,
            Qt.ConnectionType.DirectConnection,
        )

        # Освобождаваме работния обект след
        # приключването на нишката.
        thread.finished.connect(
            worker.deleteLater
        )

        # Финалното освобождаване на ресурсите
        # се извършва в основната нишка.
        thread.finished.connect(
            self._on_thread_finished,
            Qt.ConnectionType.QueuedConnection,
        )

        thread.start()

        self.started.emit()

    @Slot(str)
    def _on_worker_progress(
        self,
        message: str,
    ) -> None:
        """Предава информация за текущия етап."""

        self.progress_changed.emit(
            message
        )

    @Slot(object)
    def _on_worker_succeeded(
        self,
        result: TrainingResult,
    ) -> None:
        """Предава резултата от успешно обучение."""

        self.succeeded.emit(
            result
        )

    @Slot(str)
    def _on_worker_failed(
        self,
        message: str,
    ) -> None:
        """Предава съобщението за възникнала грешка."""

        self.failed.emit(
            message
        )

    @Slot()
    def _on_thread_finished(self) -> None:
        """Освобождава ресурсите на приключилата нишка."""

        thread = self._thread

        if thread is None:
            return

        # Синхронизираме окончателното приключване
        # на нишката, след като вече е изпратила finished.
        thread.wait()

        self._worker = None

        self._thread = None

        thread.deleteLater()

        # Едва след освобождаването на ресурсите
        # позволяваме стартиране на нов експеримент.
        self.finished.emit()

    def wait_for_thread(
        self,
        timeout_ms: int | None = None,
    ) -> bool:
        """Изчаква приключването на работната нишка.

        Предназначен за контролирано затваряне
        на приложението и автоматизирани тестове.

        Не трябва да се използва за нормалното
        изпълнение на обучението от GUI нишката.

        При успешно приключване връща True.
        При изтекло време за изчакване връща False.

        Окончателното освобождаване на ресурсите
        се извършва чрез Qt event loop.
        """

        thread = self._thread

        if thread is None:
            return True

        if timeout_ms is None:
            return thread.wait()

        if timeout_ms < 0:
            raise ValueError(
                "Времето за изчакване не може "
                "да бъде отрицателно."
            )

        return thread.wait(timeout_ms)