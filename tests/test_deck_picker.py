"""Optional GUI check with Anki Desktop's aqt and PyQt6 on the import path."""

from unittest.mock import Mock

import pytest


def test_pick_pin_override_and_send(monkeypatch, col, german):
    pytest.importorskip("aqt")
    from aqt.qt import QApplication, QEvent, QMainWindow, Qt, QTimer
    from PyQt6.QtTest import QTest
    from anki_ai_assistant.ui import chat_dock
    from anki_ai_assistant.core.context import NotesContext

    app = QApplication.instance() or QApplication([])
    mw = QMainWindow()
    mw.col = col
    monkeypatch.setattr(chat_dock, "_preload", lambda: None)
    monkeypatch.setattr(chat_dock.ChatDock, "_config", lambda self: {})
    dock = chat_dock.ChatDock(mw, "test")
    dock.runner = Mock(busy=False)
    dock.show()
    mw.show()
    app.processEvents()

    def pick():
        picker = dock.input.findChild(chat_dock.DeckPicker)
        QTest.keyClicks(picker.search, "GER")
        QTest.keyClick(picker.search, Qt.Key.Key_Down)
        QTest.keyClick(picker.search, Qt.Key.Key_Return)
        if picker.isVisible():
            picker.reject()

    try:
        QTest.keyClicks(dock.input, "user@example.org ")
        QTimer.singleShot(0, pick)
        QTest.keyClicks(dock.input, "@")
        assert dock.input.toPlainText() == "user@example.org "
        assert dock.decks.once[0].name == "German::Nouns"
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

        def add_second():
            picker = dock.input.findChild(chat_dock.DeckPicker)
            picker.search.setText("Default")
            QTest.keyClick(picker.search, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
            picker.search.setText("Nouns")
            picker.apply_button.click()

        QTimer.singleShot(0, add_second)
        dock.deck_button.click()
        assert [d.name for d in dock.decks.active] == ["German::Nouns", "Default"]
        dock.pin.click()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

        def override():
            picker = dock.input.findChild(chat_dock.DeckPicker)
            picker.search.setText("Default")
            QTest.keyClick(picker.search, Qt.Key.Key_Return)
            if picker.isVisible():
                picker.reject()

        QTimer.singleShot(0, override)
        dock.deck_button.click()
        dock.set_context(NotesContext((german["hund"],), "browser"))
        dock.send()
        task = dock.runner.submit.call_args.args[0]
        assert "Default" in task and str(german["hund"]) in task
        assert [d.name for d in dock.decks.active] == ["German::Nouns", "Default"]
        assert dock._submitted_deck_ids == {col.decks.id_for_name("Default")}
        dock.input.setPlainText("Compare these decks")
        dock.send()
        task = dock.runner.submit.call_args.args[0]
        assert task.index("German::Nouns") < task.index("Default")
        assert len(dock._submitted_deck_ids) == 2
        assert len(dock.decks.pinned) == 2
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

        def remove_one():
            picker = dock.input.findChild(chat_dock.DeckPicker)
            picker.search.setText("Nouns")
            results = picker.results
            QTest.mouseClick(results.viewport(), Qt.MouseButton.LeftButton,
                             pos=results.visualItemRect(results.currentItem()).center())
            picker.apply_button.click()

        QTimer.singleShot(0, remove_one)
        dock.deck_button.click()
        assert [d.name for d in dock.decks.active] == ["Default"]
        dock.clear_deck.click()
        assert len(dock.decks.active) == 2
        dock.new_dialog()
        assert not dock.decks.active
    finally:
        chat_dock.gui_hooks.profile_will_close.remove(dock._close_profile)
        mw.close()
