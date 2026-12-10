"""Console logger and CSV metrics writer."""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path

LOGGER_NAME = "cvlytics"


def get_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


class CSVLogger:
    """Append one row per call. The header comes from the keys of the first row."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fields: list[str] | None = None

    def log(self, row: dict[str, float | int]) -> None:
        first = self.fields is None
        if first:
            self.fields = list(row)
        with self.path.open("w" if first else "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fields, extrasaction="ignore")
            if first:
                writer.writeheader()
            writer.writerow(row)
