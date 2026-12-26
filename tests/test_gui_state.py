from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest


#: Qt aborts if the single QApplication is garbage collected between windows.
_APPLICATION = None


def _window():
    """Build an offscreen main window, skipping when Qt is unavailable."""

    global _APPLICATION
    from qtpy.QtWidgets import QApplication

    from geodaten.gui.app import DownloadWindow

    _APPLICATION = QApplication.instance() or QApplication([])
    return DownloadWindow()


@pytest.fixture
def gui(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    state = tmp_path / "config" / "geodaten.json"
    monkeypatch.setenv("GEODATEN_STATE", str(state))
    try:
        import qtpy.QtWidgets  # noqa: F401
    except (ImportError, RuntimeError) as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Qt GUI runtime is unavailable: {exc}")
    return state


def test_state_path_prefers_the_user_config_directory(monkeypatch, tmp_path: Path) -> None:
    from geodaten.gui.app import state_path

    monkeypatch.delenv("GEODATEN_STATE", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert state_path() == tmp_path / "geodaten" / "geodaten.json"
    monkeypatch.delenv("XDG_CONFIG_HOME")
    # Never the working directory: the file holds credentials in the clear.
    assert state_path() == Path.home() / ".config" / "geodaten" / "geodaten.json"
    monkeypatch.setenv("GEODATEN_STATE", str(tmp_path / "elsewhere.json"))
    assert state_path() == tmp_path / "elsewhere.json"


def test_merit_credentials_are_masked_and_never_saved(gui: Path) -> None:
    from qtpy.QtWidgets import QLineEdit

    window = _window()
    try:
        window.comboBox_datasetGroup.setCurrentText("Terrain")
        window.datasetCombo.setCurrentIndex(window.datasetCombo.findData("merit_hydro"))
        window.variable_inputs["dem"].setChecked(True)
        window.lineEdit_longitudeExtent.setText("85, 87")
        window.lineEdit_latitudeExtent.setText("26, 28")
        for field in window.credential_inputs.values():
            assert field.echoMode() == QLineEdit.Password
            field.setText("fixture-credential")
        assert window._request().credentials["dem_password"] == "fixture-credential"
        window.save_state()
        assert "fixture-credential" not in gui.read_text()
        assert "merit_hydro" not in json.loads(gui.read_text())["credentials"]
    finally:
        window.close()


def test_nex_global_fallback_is_an_explicit_unchecked_option(gui: Path) -> None:
    from qtpy.QtWidgets import QCheckBox

    from geodaten.downloader.nex_gddp_cmip6 import NexGddpProvider
    from geodaten.gui.app import ProviderOptionsDialog

    window = _window()
    dialog = ProviderOptionsDialog(NexGddpProvider.spec, {}, window)
    try:
        check = dialog._controls["allow_full_download"]
        assert isinstance(check, QCheckBox) and not check.isChecked()
        assert "allow_full_download" not in dialog._read()
        check.setChecked(True)
        assert dialog._read()["allow_full_download"] is True
    finally:
        dialog.close()
        window.close()


def test_inputs_including_credentials_survive_a_restart(gui: Path) -> None:
    window = _window()
    try:
        window.comboBox_datasetGroup.setCurrentText("Climate")
        index = window.datasetCombo.findData("era5_land")
        window.datasetCombo.setCurrentIndex(index)
        window.variable_inputs["t2m"].setChecked(True)
        window.credential_inputs["cds_api_key"].setText("secret-token")
        window.provider_options["era5_land"] = {"hours": (0, 12)}
        window.lineEdit_longitudeExtent.setText("-10, 20")
        window.lineEdit_latitudeExtent.setText("40, 60")
        window.outputEdit.setText("/tmp/geodaten")
        window.overwriteCheck.setChecked(True)
        window.checkBox_earliest.setChecked(False)
        window.dateEdit_startDate.setDate(window.dateEdit_startDate.date().addYears(-3))
        expected_start = window.dateEdit_startDate.date().toString("yyyy-MM-dd")
        assert window.save_state() == gui
    finally:
        window.close()

    restored = _window()
    try:
        assert restored.comboBox_datasetGroup.currentText() == "Climate"
        assert restored.datasetCombo.currentData() == "era5_land"
        assert restored.variable_inputs["t2m"].isChecked()
        assert restored.credential_inputs["cds_api_key"].text() == "secret-token"
        assert restored.provider_options["era5_land"] == {"hours": [0, 12]}
        assert restored.lineEdit_longitudeExtent.text() == "-10, 20"
        assert restored.lineEdit_latitudeExtent.text() == "40, 60"
        assert restored.outputEdit.text() == "/tmp/geodaten"
        assert restored.overwriteCheck.isChecked()
        assert not restored.partialCheck.isChecked()
        assert not restored.checkBox_earliest.isChecked()
        assert restored.dateEdit_startDate.date().toString("yyyy-MM-dd") == expected_start
        assert restored.checkBox_latest.isChecked()
        assert restored._request().credentials == {"cds_api_key": "secret-token"}
    finally:
        restored.close()


def test_the_saved_file_is_not_readable_by_anyone_else(gui: Path) -> None:
    window = _window()
    try:
        window.credential_inputs and None
        window.save_state()
    finally:
        window.close()
    assert stat.S_IMODE(gui.stat().st_mode) == 0o600
    assert "credentials" in json.loads(gui.read_text(encoding="utf-8"))


def test_a_pre_existing_loose_file_is_tightened_on_the_next_save(gui: Path) -> None:
    gui.parent.mkdir(parents=True, exist_ok=True)
    gui.write_text("{}", encoding="utf-8")
    gui.chmod(0o644)
    window = _window()
    try:
        window.save_state()
    finally:
        window.close()
    assert stat.S_IMODE(gui.stat().st_mode) == 0o600


def test_per_dataset_selections_do_not_bleed_between_datasets(gui: Path) -> None:
    window = _window()
    try:
        window.comboBox_datasetGroup.setCurrentText("Terrain")
        window.variable_inputs["elevation"].setChecked(True)
        window.comboBox_datasetGroup.setCurrentText("Climate")
        window.datasetCombo.setCurrentIndex(window.datasetCombo.findData("era5_land"))
        window.credential_inputs["cds_api_key"].setText("other")
        window.save_state()
    finally:
        window.close()

    restored = _window()
    try:
        restored.comboBox_datasetGroup.setCurrentText("Terrain")
        assert restored.variable_inputs["elevation"].isChecked()
        assert restored.credential_inputs == {}
    finally:
        restored.close()


@pytest.mark.parametrize("content", ["not json at all", "[]", '{"group": 12, "variables": 7}'])
def test_an_unusable_state_file_never_blocks_the_gui(gui: Path, content: str) -> None:
    gui.parent.mkdir(parents=True, exist_ok=True)
    gui.write_text(content, encoding="utf-8")
    window = _window()
    try:
        # Falls back to the ordinary first-run defaults instead of raising.
        assert window.datasetCombo.currentData() is not None
        assert window.variable_inputs
    finally:
        window.close()


def test_an_unwritable_location_is_reported_without_raising(gui: Path, monkeypatch) -> None:
    import geodaten.gui.app as app_module

    monkeypatch.setattr(app_module, "state_path", lambda: gui.parent / "x" / "y.json")
    window = _window()
    try:
        monkeypatch.setattr(
            app_module.os, "open", lambda *a, **k: (_ for _ in ()).throw(OSError("denied"))
        )
        assert window.save_state() is None
        assert "Could not save" in window.logEdit.toPlainText()
    finally:
        window.close()


def test_dynamic_variables_load_filter_and_refresh_after_options(gui: Path, monkeypatch) -> None:
    from qtpy.QtTest import QTest
    from geodaten.common.models import VariableSpec
    from geodaten.downloader.registry import get_provider
    from geodaten.gui.app import ProviderOptionsDialog

    provider = get_provider("cmip6_esgf")
    calls = []

    def variables(options):
        calls.append(dict(options))
        if options.get("table") == "Amon":
            return (VariableSpec("ta", "Air temperature"), VariableSpec("zg", "Geopotential height"))
        return tuple(VariableSpec(f"field{i}", f"Field {i}") for i in range(40))

    monkeypatch.setattr(provider, "available_variables", variables)
    window = _window()

    def wait_for(name):
        for _ in range(200):
            if name in window.variable_inputs:
                return
            QTest.qWait(10)
        pytest.fail(f"Variable discovery did not populate {name}")

    try:
        window.comboBox_datasetGroup.setCurrentText("Climate")
        window.datasetCombo.setCurrentIndex(window.datasetCombo.findData("cmip6_esgf"))
        wait_for("field39")
        assert len(window.variable_inputs) == 40
        assert window.variableScrollArea.maximumHeight() == 320
        assert window.variableScrollArea.minimumHeight() == 260
        window.variable_inputs["field39"].setChecked(True)
        window.variableFilter.setText("field39")
        assert not window.variable_inputs["field39"].isHidden()
        assert window.variable_inputs["field0"].isHidden()
        assert window.variable_inputs["field39"].isChecked()
        window.variable_inputs["field39"].setChecked(True)
        assert window._request().variables == ("field39",)

        def accept_new_table(dialog):
            dialog._values = {"table": "Amon"}
            return ProviderOptionsDialog.Accepted

        monkeypatch.setattr(ProviderOptionsDialog, "exec", accept_new_table)
        window._edit_options()
        wait_for("zg")
        assert set(window.variable_inputs) == {"ta", "zg"}
        assert window.variable_inputs["ta"].text() == "Air temperature (ta)"
        window.variableFilter.setText("geopotential")
        assert not window.variable_inputs["zg"].isHidden()
        assert window.variable_inputs["ta"].isHidden()
        assert calls[-1] == {"table": "Amon"}
        # A late response from a previous query cannot replace the current list.
        window._variables_loaded("cmip6_esgf", {}, (VariableSpec("old", "Old"),), "")
        assert set(window.variable_inputs) == {"ta", "zg"}
    finally:
        window.close()


def test_full_variable_names_wrap_and_keep_vertical_scrolling(gui: Path, monkeypatch) -> None:
    from qtpy.QtTest import QTest
    from geodaten.common.models import VariableSpec
    from geodaten.downloader.registry import get_provider

    title = "Daily Maximum Near-Surface Relative Humidity"
    variables = tuple(VariableSpec(f"field{i}", title) for i in range(60))
    monkeypatch.setattr(get_provider("cmip6_esgf"), "available_variables", lambda _opts: variables)
    window = _window()
    try:
        window.show()
        window.comboBox_datasetGroup.setCurrentText("Climate")
        window.datasetCombo.setCurrentIndex(window.datasetCombo.findData("cmip6_esgf"))
        for _ in range(200):
            QTest.qWait(10)
            if "field59" in window.variable_inputs:
                break
        QTest.qWait(10)
        box = window.variable_inputs["field0"]
        assert "\n" in box.text()
        assert " ".join(box.text().split()) == f"{title} (field0)"
        assert box.height() >= box.minimumSizeHint().height()
        assert box.width() >= box.minimumSizeHint().width()
        assert window.variableScrollArea.height() >= 260
        assert window.variableScrollArea.verticalScrollBar().maximum() > 0
    finally:
        window.close()


def test_experiments_are_checkboxes_and_restore_old_scalar_state(gui: Path) -> None:
    from geodaten.downloader.registry import get_provider
    from geodaten.gui.app import ProviderOptionsDialog

    window = _window()
    dialog = ProviderOptionsDialog(get_provider("cmip6_esgf").spec, {"experiment": "ssp245"}, window)
    try:
        boxes = {value: box for box, value in dialog._controls["experiment"]}
        assert set(boxes) == {"historical", "ssp126", "ssp245", "ssp370", "ssp585"}
        assert boxes["ssp245"].isChecked()
        assert not boxes["historical"].isChecked()
        boxes["historical"].setChecked(True)
        assert dialog._read()["experiment"] == ("historical", "ssp245")
    finally:
        dialog.close()
        window.close()


def test_accepting_unchanged_options_does_not_reload_variables(gui: Path, monkeypatch) -> None:
    from geodaten.gui.app import ProviderOptionsDialog
    window = _window()
    try:
        window.comboBox_datasetGroup.setCurrentText("Climate")
        before = window.variable_inputs["t2m"]
        window.variable_inputs["t2m"].setChecked(True)
        monkeypatch.setattr(ProviderOptionsDialog, "exec", lambda _self: ProviderOptionsDialog.Accepted)
        window._edit_options()
        assert window.variable_inputs["t2m"] is before
        assert before.isChecked()
    finally:
        window.close()


def test_repeated_option_changes_only_query_the_latest_pending_selection(gui: Path, monkeypatch) -> None:
    from threading import Event
    from qtpy.QtTest import QTest
    from geodaten.common.models import VariableSpec
    from geodaten.downloader.registry import get_provider
    from geodaten.gui.app import ProviderOptionsDialog

    started, release = Event(), Event()
    calls = []

    def variables(options):
        calls.append(dict(options))
        if len(calls) == 1:
            started.set()
            release.wait(5)
        return (VariableSpec("tas", "Temperature"),)

    provider = get_provider("cmip6_esgf")
    monkeypatch.setattr(provider, "available_variables", variables)
    monkeypatch.setattr(provider, "cached_variables", lambda _opts: None)
    window = _window()
    try:
        window.comboBox_datasetGroup.setCurrentText("Climate")
        window.datasetCombo.setCurrentIndex(window.datasetCombo.findData("cmip6_esgf"))
        assert started.wait(1)
        for table in ("Amon", "Lmon"):
            def accept(dialog, value=table):
                dialog._values = {"table": value}
                return ProviderOptionsDialog.Accepted
            monkeypatch.setattr(ProviderOptionsDialog, "exec", accept)
            window._edit_options()
        release.set()
        for _ in range(200):
            QTest.qWait(10)
            if len(calls) == 2 and window._variable_worker is None:
                break
        assert calls == [{}, {"table": "Lmon"}]
        assert "tas" in window.variable_inputs
    finally:
        release.set()
        window.close()


def test_esgf_populates_locally_and_handles_unknown_tables_without_network(gui: Path, monkeypatch) -> None:
    import requests
    from geodaten.downloader.registry import get_provider
    from geodaten.gui.app import ProviderOptionsDialog

    monkeypatch.setattr(requests.Session, "request", lambda *_args, **_kwargs: pytest.fail("Unexpected network request"))
    provider = get_provider("cmip6_esgf")
    monkeypatch.setattr(provider, "_module", lambda: pytest.fail("Variable display must not import/query ESGF"))
    window = _window()
    try:
        window.comboBox_datasetGroup.setCurrentText("Climate")
        window.datasetCombo.setCurrentIndex(window.datasetCombo.findData("cmip6_esgf"))
        assert "clt" in window.variable_inputs
        assert window._variable_worker is None
        assert "Plan/Download" in window.variableNote.text()
        assert not window.variableNote.isHidden()
        window.variable_inputs["clt"].setChecked(True)

        for options in (
            {"model": "EC-Earth3", "member": "r2i1p1f1", "experiment": ("historical", "ssp245")},
            {"table": "Amon"}, {"table": "unknown"}, {"table": "Lmon"},
        ):
            previous = tuple(window.variable_inputs.values())
            def accept(dialog, values=options):
                dialog._values = values
                return ProviderOptionsDialog.Accepted
            monkeypatch.setattr(ProviderOptionsDialog, "exec", accept)
            window._edit_options()
            assert all(box.isHidden() for box in previous)
            assert window._variable_worker is None
            if options.get("table") == "unknown":
                assert not window.variable_inputs
                assert "Unknown bundled CMIP6 table" in window.logEdit.toPlainText()
            elif options.get("table") == "Lmon":
                assert "mrro" in window.variable_inputs
            else:
                assert window.variable_inputs["clt"].isChecked()
    finally:
        window.close()


def test_esgf_model_dropdown_searches_and_preserves_custom_saved_models(gui: Path) -> None:
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QComboBox, QCompleter
    from geodaten.downloader.registry import get_provider
    from geodaten.gui.app import ProviderOptionsDialog

    window = _window()
    spec = get_provider("cmip6_esgf").spec
    dialog = ProviderOptionsDialog(spec, {"model": "Future-Model"}, window)
    try:
        combo = dialog._controls["model"]
        assert isinstance(combo, QComboBox) and combo.isEditable()
        assert combo.count() > 100
        assert combo.currentText() == "Future-Model"
        assert dialog._read()["model"] == "Future-Model"
        completer = combo.completer()
        assert completer.completionMode() == QCompleter.PopupCompletion
        assert completer.filterMode() == Qt.MatchContains
        assert completer.caseSensitivity() == Qt.CaseInsensitive
        completer.setCompletionPrefix("earth")
        matches = [completer.completionModel().index(row, 0).data() for row in range(completer.completionCount())]
        assert "EC-Earth3" in matches
        combo.setCurrentIndex(combo.findData("EC-Earth3"))
        assert dialog._read()["model"] == "EC-Earth3"
        window.provider_options[spec.id] = {"model": "Future-Model"}
        window.save_state()
    finally:
        dialog.close()
        window.close()
    restored = _window()
    try:
        assert restored.provider_options[spec.id]["model"] == "Future-Model"
    finally:
        restored.close()
