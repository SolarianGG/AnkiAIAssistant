"""Local deck search shared by the chat's @ shortcut and deck button."""

from aqt.qt import (QDialog, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit,
                    QPoint, QPushButton, Qt, QVBoxLayout, pyqtSignal)

from ..core.context import DeckRef


class DeckButton(QPushButton):
    """Keep the last component of a long deck path visible in a narrow dock."""

    def show_name(self, name: str):
        self._name = name
        text = self.fontMetrics().elidedText(name, Qt.TextElideMode.ElideLeft, max(0, self.width() - 42))
        self.setText("@  " + text.replace("&", "&&"))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.show_name(self._name)


class ChatInput(QPlainTextEdit):
    pick_deck = pyqtSignal()

    def keyPressEvent(self, event):
        if event.text() == "@":
            cursor = self.textCursor()
            if not cursor.hasSelection() and (
                cursor.atBlockStart() or cursor.document().characterAt(cursor.position() - 1).isspace()
            ):
                self.pick_deck.emit()
                return
        super().keyPressEvent(event)


class DeckPicker(QDialog):
    def __init__(self, editor: ChatInput, decks: list[DeckRef], active: tuple[DeckRef, ...]):
        super().__init__(editor, Qt.WindowType.Popup)
        self.decks = decks
        available = {deck.id: deck for deck in decks}
        self.checked = {d.id: available[d.id] for d in active if d.id in available}
        self.edited = False
        layout = QVBoxLayout(self)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Search decks…  Shift+Enter to toggle")
        layout.addWidget(self.search)
        self.results = QListWidget(self)
        self.results.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.results.setTextElideMode(Qt.TextElideMode.ElideLeft)
        layout.addWidget(self.results)
        self.search.textChanged.connect(self.filter_decks)
        self.results.itemClicked.connect(self.toggle)
        self.apply_button = QPushButton(self)
        self.apply_button.setAutoDefault(False)
        self.apply_button.clicked.connect(self.accept)
        layout.addWidget(self.apply_button)
        self.update_count()
        self.filter_decks("")
        self.search.setFocus()

        screen = editor.screen().availableGeometry()
        self.resize(min(screen.width(), max(280, editor.width())), min(280, screen.height()))
        anchor = editor.mapToGlobal(QPoint(0, 0))
        self.move(max(screen.left(), min(anchor.x(), screen.right() - self.width() + 1)),
                  max(screen.top(), anchor.y() - self.height()))

    @property
    def choice(self) -> tuple[DeckRef, ...]:
        return tuple(self.checked.values())

    def update_count(self):
        self.apply_button.setText(f"Apply ({len(self.checked)})" if self.checked else "Clear selection")
        self.apply_button.setEnabled(bool(self.checked) or self.edited)

    def filter_decks(self, query: str):
        words = query.casefold().split()
        self.results.clear()
        for deck in self.decks:
            if all(word in deck.name.casefold() for word in words):
                item = QListWidgetItem("  " * deck.name.count("::") + deck.name)
                item.setToolTip(deck.name)
                item.setData(Qt.ItemDataRole.UserRole, deck)
                # Handle the whole row as one click, including the checkbox itself.
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if deck.id in self.checked else Qt.CheckState.Unchecked)
                self.results.addItem(item)
        if self.results.count():
            self.results.setCurrentRow(0)
        else:
            item = QListWidgetItem("No matching decks")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.results.addItem(item)

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            row = self.results.currentRow() + (1 if key == Qt.Key.Key_Down else -1)
            self.results.setCurrentRow(max(0, min(row, self.results.count() - 1)))
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            item = self.results.currentItem()
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.toggle(item)
            elif self.edited:
                self.accept()
            elif item and (deck := item.data(Qt.ItemDataRole.UserRole)):
                # Keep the original quick single-deck shortcut.
                self.checked = {deck.id: deck}
                self.accept()
        else:
            super().keyPressEvent(event)

    def toggle(self, item):
        if item and (deck := item.data(Qt.ItemDataRole.UserRole)):
            self.edited = True
            if deck.id in self.checked:
                del self.checked[deck.id]
                item.setCheckState(Qt.CheckState.Unchecked)
            else:
                self.checked[deck.id] = deck
                item.setCheckState(Qt.CheckState.Checked)
            self.update_count()
