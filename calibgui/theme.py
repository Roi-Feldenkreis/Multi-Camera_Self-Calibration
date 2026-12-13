"""Palette and Qt stylesheet. One place for every colour and size."""

INK = "#16222B"        # primary text
SLATE = "#5B6B77"      # secondary text
PAPER = "#EEF2F5"      # window background
PANEL = "#FFFFFF"      # cards, inputs
LINE = "#D3DCE3"       # borders
WATER = "#0E6E8C"      # primary action / selection (tank water)
WATER_DARK = "#0A5269"
WATER_TINT = "#E2F0F4"
LED = "#E8A317"        # detection marker, warnings (the LED)
PASS = "#2F8F5B"
FAIL = "#C0392B"
LOG_BG = "#101B22"
LOG_FG = "#D6E2E8"

LEVEL_COLOR = {"error": FAIL, "warning": LED, "info": SLATE, "ok": PASS}
LEVEL_MARK = {"error": "\u2716", "warning": "\u25B2", "info": "\u2022", "ok": "\u2714"}

QSS = f"""
* {{ font-family: "Segoe UI", "Noto Sans", "DejaVu Sans", sans-serif; font-size: 10pt; color: {INK}; }}
QMainWindow, QWidget#root {{ background: {PAPER}; }}
QWidget#header {{ background: {WATER_DARK}; }}
QWidget#header QLabel {{ color: #FFFFFF; }}
QLabel#appTitle {{ font-size: 13pt; font-weight: 600; }}
QLabel#appSub {{ color: #B9D6DF; font-size: 9pt; }}
QLabel#h2 {{ font-size: 11pt; font-weight: 600; }}
QLabel#muted, QLabel#help {{ color: {SLATE}; }}
QLabel#help {{ font-size: 8.5pt; }}

QTabWidget::pane {{ border: none; background: {PAPER}; }}
QTabBar::tab {{ background: transparent; color: {SLATE}; padding: 9px 20px; margin-right: 2px;
                border-bottom: 3px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {WATER_DARK}; border-bottom: 3px solid {WATER}; }}
QTabBar::tab:hover {{ color: {INK}; }}

QGroupBox {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 6px; margin-top: 14px; padding: 12px 10px 10px 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; top: 0px; padding: 0 4px; color: {WATER_DARK}; font-weight: 600; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 6px; }}

QLineEdit, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {PANEL}; border: 1px solid {LINE}; border-radius: 4px; padding: 4px 6px;
    selection-background-color: {WATER}; selection-color: white; }}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {{ border: 1px solid {WATER}; }}
QLineEdit[invalid="true"] {{ border: 1px solid {FAIL}; background: #FDF1EF; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {LINE}; selection-background-color: {WATER_TINT}; selection-color: {INK}; }}

QPushButton {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 4px; padding: 6px 14px; }}
QPushButton:hover {{ border-color: {WATER}; }}
QPushButton:pressed {{ background: {WATER_TINT}; }}
QPushButton:disabled {{ color: #9AA7B0; background: #E6EBEF; border-color: #DCE3E8; }}
QPushButton#primary {{ background: {WATER}; color: white; border: 1px solid {WATER}; font-weight: 600; padding: 7px 18px; }}
QPushButton#primary:hover {{ background: {WATER_DARK}; }}
QPushButton#primary:disabled {{ background: #9DBFCA; border-color: #9DBFCA; color: #EAF2F5; }}
QPushButton#danger {{ color: {FAIL}; border-color: #E3B6B0; }}
QPushButton#danger:hover {{ border-color: {FAIL}; }}
QPushButton#seg {{ border-radius: 0; padding: 5px 16px; }}
QPushButton#seg:checked {{ background: {WATER_TINT}; border-color: {WATER}; color: {WATER_DARK}; }}

QTableWidget, QListWidget {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 4px; gridline-color: #E7ECF0;
    selection-background-color: {WATER_TINT}; selection-color: {INK}; alternate-background-color: #F7F9FB; }}
QHeaderView::section {{ background: #F1F5F8; border: none; border-bottom: 1px solid {LINE}; padding: 5px 8px; font-weight: 600; color: {SLATE}; }}
QTableWidget::item {{ padding: 3px 6px; }}

QPlainTextEdit#log {{ background: {LOG_BG}; color: {LOG_FG}; border: 1px solid {LOG_BG}; border-radius: 6px;
    font-family: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace; font-size: 9pt; }}
QPlainTextEdit#rawcfg {{ font-family: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace; font-size: 10pt; }}

QProgressBar {{ background: #DDE5EA; border: none; border-radius: 3px; height: 6px; text-align: center; }}
QProgressBar::chunk {{ background: {WATER}; border-radius: 3px; }}
QScrollArea {{ border: none; background: transparent; }}
QSplitter::handle {{ background: {PAPER}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; }}
QSlider::groove:horizontal {{ height: 4px; background: #D3DCE3; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {WATER}; width: 14px; margin: -6px 0; border-radius: 7px; }}
QGraphicsView {{ background: #0C151B; border: 1px solid {LINE}; border-radius: 6px; }}
QToolTip {{ background: {INK}; color: white; border: none; padding: 4px 6px; }}
"""

