import logging
import json
from pythonjsonlogger import jsonlogger

def get_logger(name: str = "rag_core") -> logging.Logger:
    """Configure a JSON logger.

    The logger outputs one‑line JSON records to ``stdout`` which works well with
    container logging pipelines.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = jsonlogger.JsonFormatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s %(filename)s %(lineno)d"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
