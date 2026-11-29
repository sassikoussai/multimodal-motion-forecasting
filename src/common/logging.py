# src/common/logging.py
"""Simple JSON‑structured logger used throughout the pipeline.

Le logger produit des lignes JSON sur la sortie standard, facilitant le parsing
par les systèmes d’observabilité.  Il est très léger et ne dépend d’aucune
bibliothèque externe.
"""

import json
import sys
import datetime as _dt

def get_logger(name: str):
    """Retourne un logger minimal qui écrit au format JSON.

    Args:
        name: Nom du module ou de la fonction appelante.
    Returns:
        Callable avec les méthodes ``info`` / ``warning`` / ``error``.
    """
    def _log(level: str, msg: str, **extra):
        record = {
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "level": level,
            "name": name,
            "message": msg,
        }
        if extra:
            record.update(extra)
        print(json.dumps(record), file=sys.stdout)
    class _Logger:
        def info(self, msg, **kw):
            _log("INFO", msg, **kw)
        def warning(self, msg, *args, **kw):
            if args:
                msg = msg % args
            _log("WARNING", msg, **kw)
        def error(self, msg, **kw):
            _log("ERROR", msg, **kw)
    return _Logger()
