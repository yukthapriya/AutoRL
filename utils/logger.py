"""
Utility: Logger
Rich-colored logging for all agent components.
"""

import os
import logging
from datetime import datetime

try:
    from rich.logging import RichHandler
    from rich.console import Console
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


def AgentLogger(name: str) -> logging.Logger:
    """Create a named logger with rich formatting."""
    logger = logging.getLogger(name)
    
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    if RICH_AVAILABLE:
        handler = RichHandler(
            rich_tracebacks=True,
            markup=True,
            show_path=False,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
    else:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(f"[%(asctime)s] [{name}] %(levelname)s: %(message)s")
        )

    logger.addHandler(handler)

    # Also write to file
    os.makedirs("logs", exist_ok=True)
    today = datetime.now().strftime("%Y%m%d")
    file_handler = logging.FileHandler(f"logs/roboagent_{today}.log")
    file_handler.setFormatter(
        logging.Formatter(f"[%(asctime)s] [{name}] %(levelname)s: %(message)s")
    )
    logger.addHandler(file_handler)

    return logger
