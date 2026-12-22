from django.apps import AppConfig


class TunisovereignCoreConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "backend.tunisovereign_core"

    def ready(self):
        from . import signals  # noqa: F401
