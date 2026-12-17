import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtWidgets import QApplication, QPushButton

from xrd_analyzer.io.project_file import load_project, save_project
from xrd_analyzer.ui.app_window import XRDApp


def test_batch_peak_selection_is_independent_and_saved_per_sample(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(XRDApp, "_auto_check_for_updates", lambda self: None)
    window = XRDApp()
    try:
        for name in ("source", "target"):
            path = tmp_path / f"{name}.txt"
            x = np.linspace(22.0, 52.0, 301)
            np.savetxt(path, np.c_[x, np.exp(-((x - 38) ** 2))], header=name, comments="")
            window.samples.append(window._load_sample_from_path(path))
        window.refresh_sample_table()
        window.sample_table.selectRow(0)
        window._apply_analysis_state({"angle_min": 30., "angle_max": 49.})
        window._save_current_analysis_state()
        peaks = window._default_peak_states(3)
        for peak, center, checked in zip(peaks, [33.5, 41., 46.5], [True, False, True]):
            peak.update(value=center, checked=checked)
        window._apply_peak_states(peaks)

        source, target = window.samples
        for sample in window.samples:
            sample.project_dirty = False
            sample.result_is_current = True
        revision = target.project_revision
        apply = next(b for b in window.findChildren(QPushButton) if b.text() == "应用全部")
        apply.click()
        apply.click()
        assert not source.project_dirty and source.result_is_current
        assert target.project_dirty and not target.result_is_current
        assert target.project_revision == revision + 1

        path = tmp_path / "batch.xrdproj"
        save_project(path, [window._sample_to_project_record(target)])
        saved = load_project(path)["samples"][0]
        assert saved["peak_states"] == peaks
        assert saved["analysis_state"] == {"angle_min": 30., "angle_max": 49.}

        window.sample_table.selectRow(1)
        params = window._collect_fit_params()
        assert params["active_peak_indices"] == [0, 2]
        assert params["mu_centers"] == [33.5, 46.5]
        window.peak_check_vars[1].setChecked(True)
        assert not source.peak_states[1]["checked"]

        # Reusing three existing controls for a different scan must use its
        # angular bounds before assigning its saved peak positions.
        path = tmp_path / "high-angle.txt"
        np.savetxt(path, np.c_[x + 50., np.ones_like(x)], header="high", comments="")
        high = window._load_sample_from_path(path)
        high.peak_states = [dict(peak, value=peak["value"] + 50.) for peak in peaks]
        high.analysis_state = {"angle_min": 80., "angle_max": 99.}
        window.samples.append(high)
        window.refresh_sample_table()
        window.sample_table.selectRow(2)
        assert window._collect_fit_params()["mu_centers"] == [83.5, 96.5]
        window.sample_table.selectRow(0)
        assert window._collect_fit_params()["mu_centers"] == [33.5, 46.5]
    finally:
        for sample in window.samples:
            sample.project_dirty = False
        window.close()
        app.processEvents()
