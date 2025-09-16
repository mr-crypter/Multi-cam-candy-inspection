from pathlib import Path
from typing import Iterable
import csv


class CSVExporter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write_rows(self, rows: Iterable[list]) -> None:
        with self.path.open('w', newline='') as f:
            writer = csv.writer(f)
            for row in rows:
                writer.writerow(row)
