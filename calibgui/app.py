"""Application entry point: GUI, or a worker when called with --worker."""
from __future__ import annotations

import sys


def main() -> None:
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        from calibgui.workers import run_worker
        sys.exit(run_worker(sys.argv[2], sys.argv[3]))

    from PySide6.QtWidgets import QApplication
    from calibgui import theme
    from calibgui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setOrganizationName("PTVLab")
    app.setApplicationName("CalibGUI")
    app.setStyle("Fusion")
    app.setStyleSheet(theme.QSS)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
