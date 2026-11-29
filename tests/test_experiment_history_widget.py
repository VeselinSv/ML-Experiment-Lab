"""Тестове за графичната история на ML експериментите."""

import os
import unittest

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer, Qt

from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView,
)

from ml_experiment_lab.datasets import LoadedDataset

from ml_experiment_lab.evaluation import (
    evaluate_trained_experiment,
)

from ml_experiment_lab.experiment_history import (
    ExperimentHistory,
    create_experiment_record,
)

from ml_experiment_lab.preprocessing import (
    PreprocessingConfiguration,
)

from ml_experiment_lab.preprocessing_report import (
    build_preprocessing_report,
)

from ml_experiment_lab.training import train_experiment_model

from ml_experiment_lab.ui.main_window import MainWindow

from ml_experiment_lab.ui.pages.experiments_page import (
    ExperimentConfiguration,
)

from ml_experiment_lab.ui.widgets.experiment_history_widget import (
    ExperimentHistoryWidget,
    format_metric,
)


class ExperimentHistoryWidgetTests(unittest.TestCase):
    """Проверява таблицата, филтрите и графичната интеграция."""

    @classmethod
    def setUpClass(cls):

        cls.app = QApplication.instance()

        if cls.app is None:
            cls.app = QApplication([])

        cls.previous_quit_setting = (
            cls.app.quitOnLastWindowClosed()
        )

        cls.app.setQuitOnLastWindowClosed(False)

        cls.dataset = LoadedDataset(
            path=Path("customers.csv"),
            columns=(
                "Value",
                "City",
                "ClassificationTarget",
                "RegressionTarget",
            ),
            rows=tuple(
                (
                    str(index * 10),
                    "Варна" if index % 2 == 0 else "София",
                    "Да" if index % 2 == 0 else "Не",
                    str(index * 100),
                )
                for index in range(1, 41)
            ),
        )

        cls.configuration = PreprocessingConfiguration(
            scaling_method="robust",
            encoding_method="ordinal",
            drop_empty_columns=True,
            drop_constant_features=True,
        )

        cls.first_record = cls._create_record(
            dataset=cls.dataset,
            task_type="classification",
            algorithm="decision_tree",
            target="ClassificationTarget",
        )

        cls.second_record = cls._create_record(
            dataset=cls.dataset,
            task_type="classification",
            algorithm="logistic_regression",
            target="ClassificationTarget",
        )

        cls.regression_record = cls._create_record(
            dataset=replace(
                cls.dataset,
                path=Path("income.csv"),
            ),
            task_type="regression",
            algorithm="linear_regression",
            target="RegressionTarget",
        )

    @classmethod
    def tearDownClass(cls):

        cls.app.setQuitOnLastWindowClosed(
            cls.previous_quit_setting
        )

    @classmethod
    def _create_record(
        cls,
        dataset,
        task_type,
        algorithm,
        target,
    ):
        """Създава запис от реално обучен модел."""

        experiment = train_experiment_model(
            dataset=dataset,
            target_column=target,
            feature_columns=("Value", "City"),
            task_type=task_type,
            algorithm=algorithm,
            test_size=0.2,
            random_state=42,
            preprocessing_configuration=cls.configuration,
        )

        evaluation = evaluate_trained_experiment(
            experiment
        )

        report = build_preprocessing_report(
            experiment
        )

        return create_experiment_record(
            dataset=dataset,
            experiment=experiment,
            evaluation=evaluation,
            preprocessing_report=report,
            training_seconds=0.5,
            evaluation_seconds=0.1,
            report_seconds=0.1,
            total_seconds=0.8,
        )

    def setUp(self):

        self.history = ExperimentHistory()

        self.widget = ExperimentHistoryWidget(
            self.history
        )

    def tearDown(self):

        self.widget.close()
        self.widget.deleteLater()

        self.app.processEvents()

    def _populate_history(self):
        """Добавя три тестови експеримента."""

        self.history.add(self.first_record)

        self.history.add(self.second_record)

        self.history.add(self.regression_record)

        self.widget.refresh()

    def _select_task(self, task_type):
        """Избира тип задача във филтъра."""

        combo = self.widget._task_filter_combo

        index = combo.findData(task_type)

        self.assertGreaterEqual(index, 0)

        combo.setCurrentIndex(index)

    def _assert_visible_records(self, expected_records):
        """Проверява показаните записи и брояча."""

        self.assertEqual(
            self.widget.visible_records,
            expected_records,
        )

        self.assertEqual(
            self.widget._history_table.rowCount(),
            len(expected_records),
        )

        self.assertEqual(
            self.widget._count_label.text(),
            (
                f"Показани експерименти: {len(expected_records)} "
                f"от {self.history.count}"
            ),
        )

    def test_initial_empty_state(self):
        """Проверява началното състояние без експерименти."""

        self.assertIs(
            self.widget.history,
            self.history,
        )

        self._assert_visible_records(())

        self.assertIsNone(
            self.widget.selected_record
        )

        self.assertIn(
            "Все още няма съхранени експерименти",
            self.widget._empty_label.text(),
        )

        self.assertEqual(
            self.widget._details_text.toPlainText(),
            "",
        )

    def test_records_and_table_values(self):
        """Проверява реда и съдържанието на таблицата."""

        self._populate_history()

        self._assert_visible_records(
            (
                self.regression_record,
                self.second_record,
                self.first_record,
            )
        )

        table = self.widget._history_table

        self.assertEqual(
            table.columnCount(),
            10,
        )

        self.assertEqual(
            table.item(0, 2).text(),
            "income.csv",
        )

        self.assertEqual(
            table.item(0, 3).text(),
            "Регресия",
        )

        self.assertEqual(
            table.item(0, 4).text(),
            "Linear Regression",
        )

        self.assertEqual(
            table.item(0, 5).text(),
            "RegressionTarget",
        )

        self.assertEqual(
            table.item(0, 6).text(),
            (
                "R²: "
                + format_metric(
                    "r2",
                    self.regression_record.metric_values["r2"],
                )
            ),
        )

        self.assertEqual(
            table.item(1, 6).text(),
            (
                "Accuracy: "
                + format_metric(
                    "accuracy",
                    self.second_record.metric_values["accuracy"],
                )
            ),
        )

        self.assertEqual(
            table.item(0, 0).data(
                Qt.ItemDataRole.UserRole
            ),
            self.regression_record.experiment_id,
        )

        self.assertEqual(
            table.item(0, 7).text(),
            "0.500 s",
        )

    def test_task_filter(self):
        """Проверява филтрирането по тип задача."""

        self._populate_history()

        self._select_task("classification")

        self._assert_visible_records(
            (
                self.second_record,
                self.first_record,
            )
        )

        self._select_task("regression")

        self._assert_visible_records(
            (self.regression_record,)
        )

        self._select_task("all")

        self.assertEqual(
            len(self.widget.visible_records),
            3,
        )

    def test_search(self):
        """Проверява търсенето по различни полета."""

        self._populate_history()

        search_cases = (
            (
                "LOGISTIC",
                (self.second_record,),
            ),
            (
                "income.csv",
                (self.regression_record,),
            ),
            (
                "ClassificationTarget",
                (
                    self.second_record,
                    self.first_record,
                ),
            ),
            (
                self.first_record.experiment_id,
                (self.first_record,),
            ),
            (
                "customers decision",
                (self.first_record,),
            ),
            (
                "несъществуващ експеримент",
                (),
            ),
        )

        for search_text, expected in search_cases:

            with self.subTest(search=search_text):

                self.widget._search_input.setText(
                    search_text
                )

                self._assert_visible_records(
                    expected
                )

    def test_combined_filters_and_reset(self):
        """Проверява комбинираното филтриране."""

        self._populate_history()

        self._select_task("classification")

        self.widget._search_input.setText(
            "logistic"
        )

        self._assert_visible_records(
            (self.second_record,)
        )

        self._select_task("regression")

        self._assert_visible_records(())

        self.assertIsNone(
            self.widget.selected_record
        )

        self.assertIn(
            "Няма експерименти",
            self.widget._empty_label.text(),
        )

        self.assertEqual(
            self.widget._details_text.toPlainText(),
            "",
        )

        self.widget._reset_filters_button.click()

        self.assertEqual(
            self.widget._search_input.text(),
            "",
        )

        self.assertEqual(
            self.widget._task_filter_combo.currentData(),
            "all",
        )

        self._assert_visible_records(
            (
                self.regression_record,
                self.second_record,
                self.first_record,
            )
        )

    def test_selected_record_details(self):
        """Проверява подробностите за избран експеримент."""

        self._populate_history()

        self.widget._history_table.selectRow(2)

        record = self.widget.selected_record

        self.assertIs(
            record,
            self.first_record,
        )

        details = (
            self.widget._details_text.toPlainText()
        )

        expected_texts = (
            self.first_record.experiment_id,
            "Файл: customers.csv",
            "Алгоритъм: Decision Tree Classifier",
            "Целева колона: ClassificationTarget",
            "Входни колони: Value, City",
            "Random State: 42",
            "RobustScaler",
            "Ordinal Encoding",
            "Accuracy:",
            "Общо време: 0.800 s",
        )

        for expected in expected_texts:

            self.assertIn(expected, details)

        self.widget._history_table.selectRow(0)

        self.assertIs(
            self.widget.selected_record,
            self.regression_record,
        )

        updated_details = (
            self.widget._details_text.toPlainText()
        )

        self.assertIn(
            "Алгоритъм: Linear Regression",
            updated_details,
        )

        self.assertIn(
            "RMSE:",
            updated_details,
        )

        self.assertNotIn(
            "Accuracy:",
            updated_details,
        )

    def test_refresh_preserves_selection(self):
        """Проверява обновяване и запазване на избора."""

        self._populate_history()

        self.widget._history_table.selectRow(2)

        self.assertIs(
            self.widget.selected_record,
            self.first_record,
        )

        new_record = replace(
            self.second_record,
            experiment_id="new-test-record",
        )

        self.history.add(new_record)

        self.widget.refresh()

        self.assertEqual(
            self.widget._history_table.rowCount(),
            4,
        )

        self.assertIs(
            self.widget.visible_records[0],
            new_record,
        )

        self.assertIs(
            self.widget.selected_record,
            self.first_record,
        )

        # При премахнат избран запис се избира
        # първият останал експеримент.
        self.history.remove(
            self.first_record.experiment_id
        )

        self.widget.refresh()

        self.assertIs(
            self.widget.selected_record,
            new_record,
        )

        self.history.clear()

        self.widget.refresh()

        self._assert_visible_records(())

        self.assertIsNone(
            self.widget.selected_record
        )

    def test_read_only_and_metric_formatting(self):
        """Проверява защитата и форматирането."""

        self._populate_history()

        table = self.widget._history_table

        self.assertEqual(
            table.editTriggers(),
            QAbstractItemView.EditTrigger.NoEditTriggers,
        )

        self.assertTrue(
            self.widget._details_text.isReadOnly()
        )

        for row in range(table.rowCount()):

            for column in range(table.columnCount()):

                self.assertFalse(
                    bool(
                        table.item(row, column).flags()
                        & Qt.ItemFlag.ItemIsEditable
                    )
                )

        self.assertEqual(
            format_metric("accuracy", 0.875),
            "87.50%",
        )

        self.assertEqual(
            format_metric("r2", -0.75),
            "-0.75",
        )

        self.assertEqual(
            format_metric("r2", None),
            "Неприложимо",
        )

        self.assertEqual(
            format_metric("r2", float("nan")),
            "Невалидна стойност",
        )

    def test_main_window_history_integration(self):
        """Проверява общата история и реалното обучение."""

        window = MainWindow()

        page = window.models_page

        benchmarks = window.benchmarks_page

        try:

            self.assertIs(
                page.experiment_history,
                window.experiment_history,
            )

            self.assertIs(
                benchmarks.experiment_history,
                window.experiment_history,
            )

            self.assertIs(
                benchmarks._history_widget.history,
                window.experiment_history,
            )

            configuration = ExperimentConfiguration(
                dataset=self.dataset,
                target_column="ClassificationTarget",
                feature_columns=("Value", "City"),
            )

            page._experiments_page = SimpleNamespace(
                experiment_configuration=configuration
            )

            page.refresh_experiment_configuration()

            page._preprocessing_settings_widget.set_configuration(
                self.configuration
            )

            algorithm_index = (
                page._algorithm_combo.findData("decision_tree")
            )

            page._algorithm_combo.setCurrentIndex(
                algorithm_index
            )

            window.show_models()

            self.assertTrue(
                page._train_button.isEnabled()
            )

            # Изпълняваме действително обучение чрез QThread.
            loop = QEventLoop()

            timer = QTimer()
            timer.setSingleShot(True)
            timer.timeout.connect(loop.quit)

            controller = page._training_controller

            controller.finished.connect(loop.quit)

            try:
                page._train_button.click()

                if page.is_training:
                    timer.start(15000)
                    loop.exec()

            finally:
                timer.stop()
                controller.finished.disconnect(loop.quit)

            self.assertFalse(page.is_training)

            self.assertIsNotNone(page.training_result)

            self.assertEqual(
                window.experiment_history.count,
                1,
            )

            # Таблицата трябва да е обновена чрез сигнала,
            # още преди отварянето на BenchmarksPage.
            self.assertEqual(
                benchmarks._history_widget._history_table.rowCount(),
                1,
            )

            self.assertEqual(
                benchmarks._history_widget.visible_records,
                window.experiment_history.records,
            )

            window.show_benchmarks()

            self.assertIs(
                window.page_stack.currentWidget(),
                benchmarks,
            )

            self.assertEqual(
                benchmarks._history_widget._count_label.text(),
                "Показани експерименти: 1 от 1",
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