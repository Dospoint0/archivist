"""Process startup settings for optional inference dependencies."""

import os


def disable_onnx_telemetry() -> None:
    """Disable ONNX Runtime telemetry before a dependency imports it.

    Leave this process setting in place: restoring it after import would create
    a race with another thread importing or initializing an inference backend.
    This cannot undo side effects from a host application's earlier imports.
    """
    if os.environ.get("ORT_DISABLE_TELEMETRY") != "1":
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
