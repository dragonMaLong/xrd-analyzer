import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtWidgets

from xrd_analyzer.ui import import_dialog


def test_folder_browse_and_filtered_queue_keep_full_filenames(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    old_dir = tmp_path / "one"
    new_dir = tmp_path / "two"
    old_dir.mkdir()
    new_dir.mkdir()
    existing = old_dir / "existing.RAW"
    long_name = new_dir / ("长文件名-测试-" * 12 + ".RAW")
    project = new_dir / "saved.xrdproj"
    for file in (existing, long_name, project, new_dir / "ignored.pdf"):
        file.touch()

    dialog = import_dialog.XRDFileImportDialog(initial_dir=old_dir, existing_paths=[str(existing)])
    try:
        dialog.search_edit.setText("old filter")
        with patch.object(import_dialog.sys, "platform", "win32"), patch.object(
            import_dialog, "choose_import_files", return_value=import_dialog.ImportSelection(new_dir)
        ):
            dialog._browse_directory()
        assert dialog.current_directory == new_dir
        assert dialog.search_edit.text() == ""
        assert dialog.available_table.rowCount() == 2
        assert dialog.selected_paths() == [str(existing)]
        dialog.show()
        app.processEvents()
        assert dialog.available_table.columnWidth(0) >= dialog.available_table.fontMetrics().horizontalAdvance(long_name.name)

        dialog.search_edit.setText(".raw")
        dialog.all_right_button.click()
        assert dialog.selected_paths() == [str(existing), str(long_name)]
        dialog._remove_from_selected([existing])
        assert dialog.available_table.rowCount() == 0  # different folder
        with patch.object(import_dialog.sys, "platform", "win32"), patch.object(
            import_dialog, "choose_import_files", return_value=import_dialog.ImportSelection(new_dir, (long_name, project))
        ):
            dialog._browse_directory()
        assert dialog.selected_paths() == [str(long_name), str(project)]
        assert dialog.result() != dialog.Accepted
        dialog.import_button.click()
        assert dialog.result() == dialog.Accepted
    finally:
        dialog.close()
