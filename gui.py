import sys

try:
    from PySide6.QtWidgets import QApplication
except ModuleNotFoundError as error:
    if error.name != "PySide6":
        raise
    raise SystemExit("Install the desktop dependencies with 'uv sync --extra gui'.") from None

from src.gui.window import HotelWindow


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("City Hotel")
    app.setStyle("Fusion")
    window = HotelWindow()
    window.show()
    sys.exit(app.exec())
