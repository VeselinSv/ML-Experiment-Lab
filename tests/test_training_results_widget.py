"""Автоматизирани тестове за визуализиране на ML резултати."""

import os
import unittest

from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QModelIndex, Qt

from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView,
)

from ml_experiment_lab.datasets import LoadedDataset

from ml_experiment_lab.preprocessing import (
    PreprocessingConfiguration,
)

from ml_experiment_lab.ui.workers.training_worker import (
    TrainingRequest,
    TrainingResult,
    TrainingWorker,
)

from ml_experiment_lab.ui.widgets.training_results_widget import (
    TrainingResultsWidget,
    PredictionsTableModel,
    RegressionPlotWidget,
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS,
    format_result_value,
)


class TrainingResultsWidgetTests(unittest.TestCase):
    """Проверява представянето на резултатите от ML експерименти."""

    @classmethod
    def setUpClass(cls):
        """Създава QApplication и обучава тестови модели."""

        cls.app = QApplication.instance()

        if cls.app is None:
            cls.app = QApplication([])

        cls.previous_quit_setting = (
            cls.app.quitOnLastWindowClosed()
        )

        cls.app.setQuitOnLastWindowClosed(False)

        cls.dataset = LoadedDataset(
            path=Path("training_results_test.csv"),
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

        cls.configuration = PreprocessingConfiguration(
            numeric_imputation_strategy="median",
            categorical_imputation_strategy="most_frequent",
            scaling_method="robust",
            encoding_method="ordinal",
            drop_empty_columns=True,
            drop_constant_features=True,
        )

        classification_request = TrainingRequest(
            dataset=cls.dataset,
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
            preprocessing_configuration=cls.configuration,
        )

        regression_request = replace(
            classification_request,
            target_column="RegressionTarget",
            task_type="regression",
            algorithm="linear_regression",
            test_size=0.25,
            random_state=123,
        )

        cls.classification_result = cls._train_model(
            classification_request
        )

        cls.regression_result = cls._train_model(
            regression_request
        )

    @classmethod
    def tearDownClass(cls):
        """Възстановява настройките на QApplication."""

        cls.app.setQuitOnLastWindowClosed(
            cls.previous_quit_setting
        )

    @staticmethod
    def _train_model(request):
        """Обучава реален модел и връща TrainingResult."""

        worker = TrainingWorker(request)

        results = []
        errors = []

        worker.succeeded.connect(results.append)

        worker.failed.connect(errors.append)

        worker.run()

        if errors:
            raise AssertionError(
                "Тестовото обучение завърши с грешка: "
                + "\n".join(errors)
            )

        if len(results) != 1:
            raise AssertionError(
                "Не е получен точно един резултат."
            )

        return results[0]

    def setUp(self):
        """Създава нов графичен компонент за всеки тест."""

        self.widget = TrainingResultsWidget()

    def tearDown(self):
        """Освобождава графичните ресурси."""

        self.widget.close()

        self.widget.deleteLater()

        self.app.processEvents()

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

    @staticmethod
    def _model_rows(model):
        """Връща съдържанието на QAbstractTableModel."""

        return [
            tuple(
                model.data(
                    model.index(row, column),
                    Qt.ItemDataRole.DisplayRole,
                )
                for column in range(model.columnCount())
            )
            for row in range(model.rowCount())
        ]

    def _load_classification(self):
        """Зарежда резултат от класификация."""

        self.widget.set_result(
            self.classification_result
        )

        return self.classification_result

    def _load_regression(self):
        """Зарежда резултат от регресия."""

        self.widget.set_result(
            self.regression_result
        )

        return self.regression_result

    def _assert_empty_state(self):
        """Проверява дали всички резултати са изчистени."""

        self.assertIsNone(
            self.widget.result
        )

        self.assertFalse(
            self.widget.has_result
        )

        self.assertIs(
            self.widget._stack.currentWidget(),
            self.widget._empty_label,
        )

        self.assertEqual(
            self.widget._summary_table.rowCount(),
            0,
        )

        self.assertEqual(
            self.widget._metrics_table.rowCount(),
            0,
        )

        self.assertEqual(
            self.widget._confusion_matrix_table.rowCount(),
            0,
        )

        self.assertEqual(
            self.widget._confusion_matrix_table.columnCount(),
            0,
        )

        self.assertEqual(
            self.widget._predictions_model.rowCount(),
            0,
        )

        self.assertEqual(
            self.widget._regression_plot.plotted_point_count,
            0,
        )

        self.assertEqual(
            self.widget._regression_plot.total_point_count,
            0,
        )

        self.assertFalse(
            self.widget._preprocessing_report_widget.has_report
        )

    def test_initial_empty_state(self):
        """Проверява началното състояние без резултати."""

        self._assert_empty_state()

        self.assertIn(
            "Все още няма резултати от обучение",
            self.widget._empty_label.text(),
        )

        self.assertEqual(
            self.widget._tabs.count(),
            5,
        )

        expected_tabs = [
            "Обобщение",
            "Метрики",
            "Визуализация",
            "Прогнози",
            "Preprocessing",
        ]

        actual_tabs = [
            self.widget._tabs.tabText(index)
            for index in range(self.widget._tabs.count())
        ]

        self.assertEqual(
            actual_tabs,
            expected_tabs,
        )

    def test_invalid_result_is_rejected(self):
        """Проверява отхвърлянето на невалидни резултати."""

        result = self._load_classification()

        for invalid_result in (
            None,
            {},
            "invalid",
            123,
        ):

            with self.subTest(result=invalid_result):

                with self.assertRaises(TypeError):

                    self.widget.set_result(
                        invalid_result
                    )

                self.assertIs(
                    self.widget.result,
                    result,
                )

                self.assertTrue(
                    self.widget.has_result
                )

    def test_experiment_summary(self):
        """Проверява обобщението на експеримента."""

        result = self._load_classification()

        summary = dict(
            self._table_rows(
                self.widget._summary_table
            )
        )

        expected_values = {
            "Файл": "training_results_test.csv",
            "Тип задача": "Класификация",
            "Алгоритъм": "Decision Tree Classifier",
            "Целева колона": "ClassificationTarget",
            "Входни колони": "Value, City, Country, Notes",
            "Оригинални наблюдения": "40",
            "Изключени наблюдения": "0",
            "Тренировъчни наблюдения": "32",
            "Тестови наблюдения": "8",
            "Заявена тестова извадка": "20.00%",
            "Действителна тестова извадка": "20.00%",
            "Оригинални входни характеристики": "4",
            "Крайни характеристики": "2",
            "Random State": "42",
            "Предварителна обработка и обучение": (
                f"{result.training_seconds:.3f} s"
            ),
            "Оценяване": (
                f"{result.evaluation_seconds:.3f} s"
            ),
            "Генериране на отчет": (
                f"{result.report_seconds:.3f} s"
            ),
            "Общо време": (
                f"{result.total_seconds:.3f} s"
            ),
        }

        self.assertEqual(
            summary,
            expected_values,
        )

        self.assertIs(
            self.widget.result,
            result,
        )

        self.assertTrue(
            self.widget.has_result
        )

        self.assertIs(
            self.widget._stack.currentWidget(),
            self.widget._tabs,
        )

        # След зареждане се отваря разделът Метрики.
        self.assertEqual(
            self.widget._tabs.currentIndex(),
            1,
        )

    def test_classification_metrics(self):
        """Проверява класификационните метрики."""

        result = self._load_classification()

        evaluation = result.evaluation

        actual_rows = self._table_rows(
            self.widget._metrics_table
        )

        expected_rows = [
            (
                name,
                f"{evaluation.metrics[key] * 100:.2f}%",
                description,
            )
            for key, name, description
            in CLASSIFICATION_METRICS
        ]

        self.assertEqual(
            actual_rows,
            expected_rows,
        )

        self.assertEqual(
            len(actual_rows),
            4,
        )

        self.assertIn(
            "Метрики за класификация",
            self.widget._metrics_description_label.text(),
        )

        self.assertEqual(
            [row[0] for row in actual_rows],
            [
                "Accuracy",
                "Precision (weighted)",
                "Recall (weighted)",
                "F1 Score (weighted)",
            ],
        )

    def test_regression_metrics(self):
        """Проверява регресионните метрики."""

        result = self._load_regression()

        evaluation = result.evaluation

        actual_rows = self._table_rows(
            self.widget._metrics_table
        )

        expected_rows = [
            (
                name,
                format_result_value(
                    evaluation.metrics[key]
                ),
                description,
            )
            for key, name, description
            in REGRESSION_METRICS
        ]

        self.assertEqual(
            actual_rows,
            expected_rows,
        )

        self.assertEqual(
            len(actual_rows),
            4,
        )

        self.assertEqual(
            [row[0] for row in actual_rows],
            [
                "MAE",
                "MSE",
                "RMSE",
                "R²",
            ],
        )

        self.assertAlmostEqual(
            evaluation.metrics["mae"],
            0.0,
            places=8,
        )

        self.assertAlmostEqual(
            evaluation.metrics["r2"],
            1.0,
            places=8,
        )

        self.assertIn(
            "Метрики за регресия",
            self.widget._metrics_description_label.text(),
        )

    def test_special_metric_values(self):
        """Проверява отрицателно R² и неприложими метрики."""

        original_result = self.regression_result

        special_values = (
            (-0.75, "-0.75"),
            (None, "Неприложимо"),
            (float("nan"), "Невалидна стойност"),
            (float("inf"), "Невалидна стойност"),
        )

        for value, expected_text in special_values:

            with self.subTest(value=value):

                modified_metrics = dict(
                    original_result.evaluation.metrics
                )

                modified_metrics["r2"] = value

                modified_evaluation = replace(
                    original_result.evaluation,
                    metrics=modified_metrics,
                )

                modified_result = replace(
                    original_result,
                    evaluation=modified_evaluation,
                )

                self.widget.set_result(
                    modified_result
                )

                metrics = {
                    row[0]: row[1]
                    for row in self._table_rows(
                        self.widget._metrics_table
                    )
                }

                self.assertEqual(
                    metrics["R²"],
                    expected_text,
                )

        # Оригиналният резултат не трябва да се променя.
        self.assertAlmostEqual(
            original_result.evaluation.metrics["r2"],
            1.0,
            places=8,
        )

        self.assertEqual(
            format_result_value(None),
            "Неприложимо",
        )

        self.assertEqual(
            format_result_value(0.0),
            "0",
        )

        self.assertEqual(
            format_result_value("Варна"),
            "Варна",
        )

    def test_confusion_matrix(self):
        """Проверява Confusion Matrix и имената на класовете."""

        result = self._load_classification()

        evaluation = result.evaluation

        labels = evaluation.class_labels

        matrix = evaluation.confusion_matrix

        table = self.widget._confusion_matrix_table

        self.assertIsNotNone(matrix)

        self.assertIs(
            self.widget._visualization_stack.currentWidget(),
            self.widget._classification_page,
        )

        self.assertEqual(
            self.widget._tabs.tabText(2),
            "Confusion Matrix",
        )

        self.assertEqual(
            table.rowCount(),
            len(labels),
        )

        self.assertEqual(
            table.columnCount(),
            len(labels),
        )

        actual_horizontal_labels = [
            table.horizontalHeaderItem(index).text()
            for index in range(table.columnCount())
        ]

        actual_vertical_labels = [
            table.verticalHeaderItem(index).text()
            for index in range(table.rowCount())
        ]

        self.assertEqual(
            actual_horizontal_labels,
            list(labels),
        )

        self.assertEqual(
            actual_vertical_labels,
            list(labels),
        )

        for row_index, row in enumerate(matrix):

            for column_index, expected_value in enumerate(row):

                item = table.item(
                    row_index,
                    column_index,
                )

                self.assertEqual(
                    item.text(),
                    str(expected_value),
                )

                if row_index == column_index:

                    self.assertTrue(
                        item.font().bold()
                    )

        total = sum(
            sum(row)
            for row in matrix
        )

        correct = sum(
            matrix[index][index]
            for index in range(len(labels))
        )

        summary = (
            self.widget._confusion_summary_label.text()
        )

        self.assertIn(
            f"Правилни прогнози: {correct}",
            summary,
        )

        self.assertIn(
            f"Грешни прогнози: {total - correct}",
            summary,
        )

        self.assertIn(
            f"Общо тестови прогнози: {total}",
            summary,
        )

        self.assertEqual(
            total,
            result.experiment.test_row_count,
        )

        self.assertAlmostEqual(
            correct / total,
            evaluation.metrics["accuracy"],
        )

    def test_regression_plot_data(self):
        """Проверява зареждането на регресионната графика."""

        result = self._load_regression()

        evaluation = result.evaluation

        plot = self.widget._regression_plot

        self.assertIs(
            self.widget._visualization_stack.currentWidget(),
            self.widget._regression_page,
        )

        self.assertEqual(
            self.widget._tabs.tabText(2),
            "Графика",
        )

        expected_count = len(
            evaluation.y_true
        )

        self.assertEqual(
            plot.total_point_count,
            expected_count,
        )

        self.assertEqual(
            plot.plotted_point_count,
            expected_count,
        )

        expected_points = tuple(
            zip(
                evaluation.y_true,
                evaluation.y_pred,
            )
        )

        self.assertEqual(
            plot._points,
            expected_points,
        )

        self.assertIn(
            f"Визуализирани точки: {expected_count} от {expected_count}",
            self.widget._regression_summary_label.text(),
        )

        self.assertEqual(
            self.widget._confusion_matrix_table.rowCount(),
            0,
        )

    def test_regression_plot_edge_cases(self):
        """Проверява празни и постоянни стойности."""

        plot = self.widget._regression_plot

        plot.set_values(
            (5.0, 5.0, 5.0),
            (5.0, 5.0, 5.0),
        )

        self.assertEqual(
            plot.plotted_point_count,
            3,
        )

        self.assertEqual(
            plot._minimum,
            5.0,
        )

        self.assertEqual(
            plot._maximum,
            5.0,
        )

        self.assertEqual(
            plot._normalized_position(5.0),
            0.5,
        )

        # Проверяваме и отрицателни стойности.
        plot.set_values(
            (-10.0, 0.0, 10.0),
            (-8.0, 0.0, 8.0),
        )

        self.assertAlmostEqual(
            plot._normalized_position(-10.0),
            0.0,
        )

        self.assertAlmostEqual(
            plot._normalized_position(0.0),
            0.5,
        )

        self.assertAlmostEqual(
            plot._normalized_position(10.0),
            1.0,
        )

        # Различен брой стойности трябва да бъде отхвърлен.
        with self.assertRaises(ValueError):

            plot.set_values(
                (1.0, 2.0),
                (1.0,),
            )

        # Изчистване на графиката.
        plot.set_values((), ())

        self.assertEqual(
            plot.plotted_point_count,
            0,
        )

        self.assertEqual(
            plot.total_point_count,
            0,
        )

    def test_large_regression_plot(self):
        """Проверява ограничението на визуализираните точки."""

        plot = self.widget._regression_plot

        count = 10_000

        actual = tuple(
            float(index)
            for index in range(count)
        )

        predicted = tuple(
            float(index) + 0.5
            for index in range(count)
        )

        plot.set_values(
            actual,
            predicted,
        )

        self.assertEqual(
            plot.total_point_count,
            count,
        )

        self.assertEqual(
            plot.plotted_point_count,
            RegressionPlotWidget.MAX_PLOT_POINTS,
        )

        self.assertEqual(
            plot.plotted_point_count,
            4000,
        )

        self.assertEqual(
            plot._points[0],
            (actual[0], predicted[0]),
        )

        self.assertEqual(
            plot._points[-1],
            (actual[-1], predicted[-1]),
        )

        self.assertEqual(
            plot._minimum,
            0.0,
        )

        self.assertEqual(
            plot._maximum,
            9999.5,
        )

    def test_regression_plot_rendering(self):
        """Проверява базовото изчертаване на графиката."""

        self._load_regression()

        self.widget.resize(
            1200,
            800,
        )

        self.widget._tabs.setCurrentIndex(2)

        self.widget.show()

        self.app.processEvents()

        plot = self.widget._regression_plot

        pixmap = plot.grab()

        self.assertFalse(
            pixmap.isNull()
        )

        self.assertGreater(
            pixmap.width(),
            0,
        )

        self.assertGreater(
            pixmap.height(),
            0,
        )

    def test_classification_predictions(self):
        """Проверява таблицата с класификационни прогнози."""

        result = self._load_classification()

        model = self.widget._predictions_model

        evaluation = result.evaluation

        self.assertIsInstance(
            model,
            PredictionsTableModel,
        )

        self.assertEqual(
            model.rowCount(),
            len(evaluation.y_true),
        )

        self.assertEqual(
            model.columnCount(),
            4,
        )

        expected_rows = [
            (
                str(index + 1),
                str(actual),
                str(predicted),
                "Правилна" if actual == predicted else "Грешна",
            )
            for index, (actual, predicted) in enumerate(
                zip(
                    evaluation.y_true,
                    evaluation.y_pred,
                )
            )
        ]

        self.assertEqual(
            self._model_rows(model),
            expected_rows,
        )

        self.assertEqual(
            model.headerData(
                3,
                Qt.Orientation.Horizontal,
            ),
            "Резултат",
        )

        # Синтетични прогнози с правилен и грешен резултат.
        test_evaluation = replace(
            evaluation,
            y_true=("Да", "Не"),
            y_pred=("Да", "Да"),
        )

        separate_model = PredictionsTableModel()

        separate_model.set_evaluation(
            test_evaluation
        )

        self.assertEqual(
            self._model_rows(separate_model),
            [
                ("1", "Да", "Да", "Правилна"),
                ("2", "Не", "Да", "Грешна"),
            ],
        )

    def test_regression_predictions(self):
        """Проверява действителните стойности и грешките."""

        result = self._load_regression()

        model = self.widget._predictions_model

        evaluation = result.evaluation

        expected_rows = [
            (
                str(index + 1),
                format_result_value(actual),
                format_result_value(predicted),
                format_result_value(
                    abs(float(actual) - float(predicted))
                ),
            )
            for index, (actual, predicted) in enumerate(
                zip(
                    evaluation.y_true,
                    evaluation.y_pred,
                )
            )
        ]

        self.assertEqual(
            self._model_rows(model),
            expected_rows,
        )

        self.assertEqual(
            model.headerData(
                3,
                Qt.Orientation.Horizontal,
            ),
            "Абсолютна грешка",
        )

        self.assertEqual(
            model.rowCount(),
            result.experiment.test_row_count,
        )

        self.assertIsNone(
            model.data(QModelIndex())
        )

        # Проверка с предварително известни грешки.
        test_evaluation = replace(
            evaluation,
            y_true=(100.0, 200.0, -50.0),
            y_pred=(90.0, 220.0, -30.0),
        )

        separate_model = PredictionsTableModel()

        separate_model.set_evaluation(
            test_evaluation
        )

        self.assertEqual(
            self._model_rows(separate_model),
            [
                ("1", "100", "90", "10"),
                ("2", "200", "220", "20"),
                ("3", "-50", "-30", "20"),
            ],
        )

    def test_preprocessing_report_integration(self):
        """Проверява интегрирания Preprocessing Report."""

        result = self._load_classification()

        report_widget = (
            self.widget._preprocessing_report_widget
        )

        self.assertTrue(
            report_widget.has_report
        )

        self.assertIs(
            report_widget.report,
            result.preprocessing_report,
        )

        self.assertIs(
            self.widget._tabs.widget(4),
            report_widget,
        )

        self.assertEqual(
            report_widget.report.configuration,
            self.configuration,
        )

        self.assertEqual(
            report_widget.report.removed_empty_columns,
            ("Notes",),
        )

        self.assertIn(
            "Country",
            report_widget.report.removed_constant_features,
        )

        self.assertEqual(
            report_widget.report.final_feature_count,
            2,
        )

    def test_read_only_results(self):
        """Проверява защитата на резултатите от редактиране."""

        self._load_classification()

        tables = (
            self.widget._summary_table,
            self.widget._metrics_table,
            self.widget._confusion_matrix_table,
        )

        for table in tables:

            self.assertEqual(
                table.editTriggers(),
                QAbstractItemView.EditTrigger.NoEditTriggers,
            )

            for row in range(table.rowCount()):

                for column in range(table.columnCount()):

                    item = table.item(
                        row,
                        column,
                    )

                    self.assertIsNotNone(item)

                    self.assertFalse(
                        bool(
                            item.flags()
                            & Qt.ItemFlag.ItemIsEditable
                        )
                    )

        self.assertEqual(
            self.widget._predictions_table.editTriggers(),
            QAbstractItemView.EditTrigger.NoEditTriggers,
        )

        model = self.widget._predictions_model

        for row in range(model.rowCount()):

            for column in range(model.columnCount()):

                index = model.index(
                    row,
                    column,
                )

                self.assertFalse(
                    bool(
                        model.flags(index)
                        & Qt.ItemFlag.ItemIsEditable
                    )
                )

                self.assertFalse(
                    model.setData(
                        index,
                        "Променена стойност",
                        Qt.ItemDataRole.EditRole,
                    )
                )

    def test_result_lifecycle(self):
        """Проверява подмяна, изчистване и повторно зареждане."""

        classification = self._load_classification()

        self.assertGreater(
            self.widget._confusion_matrix_table.rowCount(),
            0,
        )

        self.assertEqual(
            self.widget._regression_plot.plotted_point_count,
            0,
        )

        # Подменяме класификацията с регресия.
        regression = self._load_regression()

        self.assertIs(
            self.widget.result,
            regression,
        )

        self.assertIsNot(
            self.widget.result,
            classification,
        )

        self.assertEqual(
            self.widget._confusion_matrix_table.rowCount(),
            0,
        )

        self.assertGreater(
            self.widget._regression_plot.plotted_point_count,
            0,
        )

        self.assertIs(
            self.widget._preprocessing_report_widget.report,
            regression.preprocessing_report,
        )

        metric_names = [
            row[0]
            for row in self._table_rows(
                self.widget._metrics_table
            )
        ]

        self.assertNotIn(
            "Accuracy",
            metric_names,
        )

        self.assertIn(
            "RMSE",
            metric_names,
        )

        # Връщаме се към класификация.
        self.widget.set_result(
            classification
        )

        self.assertGreater(
            self.widget._confusion_matrix_table.rowCount(),
            0,
        )

        self.assertEqual(
            self.widget._regression_plot.plotted_point_count,
            0,
        )

        # Изчистваме всички резултати.
        self.widget.clear_result()

        self._assert_empty_state()

        self.assertEqual(
            self.widget._metrics_description_label.text(),
            "",
        )

        self.assertEqual(
            self.widget._confusion_summary_label.text(),
            "",
        )

        self.assertEqual(
            self.widget._regression_summary_label.text(),
            "",
        )

        self.assertEqual(
            self.widget._predictions_count_label.text(),
            "",
        )

        # Повторното изчистване не трябва да причинява грешка.
        self.widget.clear_result()

        self._assert_empty_state()

        # Зареждаме нов резултат след изчистване.
        self.widget.set_result(
            regression
        )

        self.assertTrue(
            self.widget.has_result
        )

        self.assertIs(
            self.widget.result,
            regression,
        )

        self.assertEqual(
            self.widget._tabs.currentIndex(),
            1,
        )

        self.assertEqual(
            self.widget._predictions_model.rowCount(),
            regression.experiment.test_row_count,
        )


if __name__ == "__main__":
    unittest.main()