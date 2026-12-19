import sys
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow

class TelemetryWindow(QMainWindow):
    """Defines main window for the telemetry application."""
    def __init__(self):
        """Main window and central widget."""
        super().__init__()
        self.setWindowTitle("TPG Ground Station")
        self.resize(1000, 700)
        self.setCentralWidget(
            QLabel("TPG LSU - Telemetry Window")
        )

def main():
    """Initialize and launch the UI application."""
    app = QApplication(sys.argv)
    win = TelemetryWindow()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()