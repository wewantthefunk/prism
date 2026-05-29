import os

from django.apps import AppConfig


class CheckerConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "checker"

    def ready(self) -> None:
        import sys

        if "runserver" in sys.argv and os.environ.get("RUN_MAIN") != "true":
            return

        if os.environ.get("PRISM_PRELOAD_MODEL", "true").lower() in {"1", "true", "yes"}:
            from prism.detector import preload_detectors

            preload_detectors()
