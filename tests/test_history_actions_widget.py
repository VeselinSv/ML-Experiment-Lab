"""Тестове за преглед и изтриване на исторически експерименти."""

import os
import unittest

from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt

from PySide6.QtWidgets import (
    QApplication,
    QMessageBox,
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

from ml_experiment_lab.preprocessing_report import (
    build_preprocessing_report,
)

from ml_experiment_lab.training import (
    train_experiment_model,
)

from ml_experiment_lab.ui.main_window import MainWindow

from ml_experiment_lab.ui.widgets.history_actions_widget import (
    HistoricalResultsDialog,
    HistoryActionsWidget,
)

from ml_experiment_lab.ui.widgets.training_results_widget import (
    format_result_value,
)


MODULE = (
    "ml_experiment_lab.ui.widgets.history_actions_widget"
)


class HistoryActionsWidgetTests(unittest.TestCase):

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
            path=Path("historical_results.csv"),
            columns=(
                "Value",
                "City",
                "ClassTarget",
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

        cls.classification_record = cls._create_record(
            "classification",
            "decision_tree",
            "ClassTarget",
        )

        cls.regression_record = cls._create_record(
            "regression",
            "linear_regression",
            "RegressionTarget",
        )

    @classmethod
    def tearDownClass(cls):

        cls.app.setQuitOnLastWindowClosed(
            cls.previous_quit_setting
        )

    @classmethod
    def _create_record(
        cls,
        task_type,
        algorithm,
        target,
    ):

        experiment = train_experiment_model(
            dataset=cls.dataset,
            target_column=target,
            feature_columns=("Value", "City"),
            task_type=task_type,
            algorithm=algorithm,
            test_size=0.2,
            random_state=42,
        )

        evaluation = evaluate_trained_experiment(
            experiment
        )

        report = build_preprocessing_report(
            experiment
        )

        return create_experiment_record(
            dataset=cls.dataset,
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

        self.widget = HistoryActionsWidget(
            self.history
        )

        self.history_events = []

        self.widget.history_changed.connect(
            lambda: self.history_events.append(
                self.history.count
            )
        )

    def tearDown(self):

        self.widget.close()

        self.widget.deleteLater()

        self.app.processEvents()

    def _populate_history(self):

        self.history.add(
            self.classification_record
        )

        self.history.add(
            self.regression_record
        )

        self.widget.refresh()

    def test_empty_history_disables_actions(self):

        self.assertIsNone(
            self.widget.selected_record
        )

        self.assertFalse(
            self.widget._open_record_button.isEnabled()
        )

        self.assertFalse(
            self.widget._delete_record_button.isEnabled()
        )

        with (
            patch(
                f"{MODULE}.HistoricalResultsDialog"
            ) as dialog,
            patch(
                f"{MODULE}.QMessageBox.question"
            ) as question,
        ):

            self.widget.open_selected_record()

            self.widget.delete_selected_record()

            dialog.assert_not_called()

            question.assert_not_called()

        self.assertEqual(
            self.history.count,
            0,
        )

    def test_open_selected_record(self):

        self._populate_history()

        self.widget._history_table.selectRow(1)

        self.assertIs(
            self.widget.selected_record,
            self.classification_record,
        )

        self.assertTrue(
            self.widget._open_record_button.isEnabled()
        )

        summary = (
            self.widget._details_text.toPlainText()
        )

        with patch(
            f"{MODULE}.HistoricalResultsDialog"
        ) as dialog_class:

            self.widget._open_record_button.click()

            dialog_class.assert_called_once_with(
                record=self.classification_record,
                summary_text=summary,
                parent=self.widget,
            )

            dialog_class.return_value.exec.assert_called_once()

        self.assertEqual(
            self.history.count,
            2,
        )

        self.assertEqual(
            self.history_events,
            [],
        )

    def test_classification_dialog(self):

        record = self.classification_record

        dialog = HistoricalResultsDialog(
            record,
            "Тестово обобщение",
        )

        try:

            self.assertIs(dialog.record, record)

            self.assertEqual(
                dialog._tabs.count(),
                5,
            )

            self.assertEqual(
                dialog._tabs.currentIndex(),
                1,
            )

            self.assertEqual(
                dialog._tabs.tabText(2),
                "Confusion Matrix",
            )

            self.assertEqual(
                dialog._summary_text.toPlainText(),
                "Тестово обобщение",
            )

            metrics_table = dialog._metrics_table

            self.assertEqual(
                metrics_table.rowCount(),
                4,
            )

            self.assertEqual(
                metrics_table.item(0, 0).text(),
                "Accuracy",
            )

            self.assertEqual(
                metrics_table.item(0, 1).text(),
                f"{record.metric_values['accuracy'] * 100:.2f}%",
            )

            matrix = record.confusion_matrix

            table = dialog._confusion_matrix_table

            self.assertEqual(
                table.rowCount(),
                len(record.class_labels),
            )

            self.assertEqual(
                table.columnCount(),
                len(record.class_labels),
            )

            for row, values in enumerate(matrix):

                for column, value in enumerate(values):

                    self.assertEqual(
                        table.item(row, column).text(),
                        str(value),
                    )

            self.assertEqual(
                dialog._predictions_model.rowCount(),
                record.test_row_count,
            )

            self.assertIs(
                dialog._preprocessing_report_widget.report,
                record.preprocessing_report,
            )

            self.assertTrue(
                dialog._summary_text.isReadOnly()
            )

            self.assertEqual(
                metrics_table.editTriggers(),
                QAbstractItemView.EditTrigger.NoEditTriggers,
            )

        finally:

            dialog.close()

            dialog.deleteLater()

            self.app.processEvents()

    def test_regression_dialog(self):

        record = self.regression_record

        dialog = HistoricalResultsDialog(
            record,
            "Регресионен експеримент",
        )

        try:

            self.assertEqual(
                dialog._tabs.tabText(2),
                "Графика",
            )

            table = dialog._metrics_table

            displayed_metrics = {
                table.item(row, 0).text():
                table.item(row, 1).text()
                for row in range(table.rowCount())
            }

            self.assertEqual(
                displayed_metrics,
                {
                    "MAE": format_result_value(
                        record.metric_values["mae"]
                    ),
                    "MSE": format_result_value(
                        record.metric_values["mse"]
                    ),
                    "RMSE": format_result_value(
                        record.metric_values["rmse"]
                    ),
                    "R²": format_result_value(
                        record.metric_values["r2"]
                    ),
                },
            )

            self.assertEqual(
                dialog._regression_plot.plotted_point_count,
                record.test_row_count,
            )

            self.assertEqual(
                dialog._regression_plot._points,
                tuple(
                    zip(
                        record.y_true,
                        record.y_pred,
                    )
                ),
            )

            model = dialog._predictions_model

            self.assertEqual(
                model.headerData(
                    3,
                    Qt.Orientation.Horizontal,
                ),
                "Абсолютна грешка",
            )

            self.assertIs(
                dialog._preprocessing_report_widget.report,
                record.preprocessing_report,
            )

        finally:

            dialog.close()

            dialog.deleteLater()

            self.app.processEvents()

    def test_cancel_deletion_preserves_history(self):

        self._populate_history()

        original_records = self.history.records

        with patch(
            f"{MODULE}.QMessageBox.question",
            return_value=QMessageBox.StandardButton.No,
        ):

            self.widget._delete_record_button.click()

        self.assertEqual(
            self.history.records,
            original_records,
        )

        self.assertEqual(
            self.history_events,
            [],
        )

        self.assertEqual(
            self.widget._history_table.rowCount(),
            2,
        )

    def test_confirmed_deletion(self):

        self._populate_history()

        self.assertIs(
            self.widget.selected_record,
            self.regression_record,
        )

        with patch(
            f"{MODULE}.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):

            self.widget._delete_record_button.click()

        self.assertEqual(
            self.history.records,
            (self.classification_record,),
        )

        self.assertEqual(
            self.history_events,
            [1],
        )

        self.assertEqual(
            self.widget._history_table.rowCount(),
            1,
        )

        self.assertIs(
            self.widget.selected_record,
            self.classification_record,
        )

        # Изтриваме и последния останал запис.
        with patch(
            f"{MODULE}.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):

            self.widget._delete_record_button.click()

        self.assertTrue(
            self.history.is_empty
        )

        self.assertEqual(
            self.history_events,
            [1, 0],
        )

        self.assertFalse(
            self.widget._open_record_button.isEnabled()
        )

        self.assertFalse(
            self.widget._delete_record_button.isEnabled()
        )

        self.assertIsNone(
            self.widget.selected_record
        )

    def test_filters_update_available_actions(self):

        self._populate_history()

        self.widget._search_input.setText(
            "Несъществуващ експеримент"
        )

        self.assertIsNone(
            self.widget.selected_record
        )

        self.assertFalse(
            self.widget._open_record_button.isEnabled()
        )

        self.assertFalse(
            self.widget._delete_record_button.isEnabled()
        )

        self.widget.reset_filters()

        self.assertIsNotNone(
            self.widget.selected_record
        )

        self.assertTrue(
            self.widget._open_record_button.isEnabled()
        )

        self.assertTrue(
            self.widget._delete_record_button.isEnabled()
        )

        self.assertEqual(
            self.history.count,
            2,
        )

    def test_main_window_updates_count_after_deletion(self):

        window = MainWindow()

        try:

            history = window.experiment_history

            history.add(
                self.classification_record
            )

            history.add(
                self.regression_record
            )

            window.models_page.refresh_experiment_configuration()

            window.benchmarks_page.refresh_history()

            self.assertEqual(
                window.models_page._history_count_label.text(),
                "Съхранени експерименти в текущата сесия: 2",
            )

            widget = (
                window.benchmarks_page._history_widget
            )

            with patch(
                f"{MODULE}.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Yes,
            ):

                widget._delete_record_button.click()

            self.assertEqual(
                history.count,
                1,
            )

            self.assertEqual(
                widget._history_table.rowCount(),
                1,
            )

            self.assertEqual(
                window.models_page._history_count_label.text(),
                "Съхранени експерименти в текущата сесия: 1",
            )

        finally:

            window.close()

            window.deleteLater()

            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()