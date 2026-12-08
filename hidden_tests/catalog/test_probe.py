"""CAT-2: exercise hardware probing against injected library modules only."""

import json
import subprocess
import sys
import textwrap

import pytest

from .conftest import equal


PROBE_SCRIPT = textwrap.dedent('''
    import json
    import socket
    import subprocess
    import sys
    from types import ModuleType, SimpleNamespace

    case = sys.argv[1]

    def forbidden(*args, **kwargs):
        raise AssertionError(f"unexpected shell or network use: {args!r}, {kwargs!r}")

    subprocess.Popen = forbidden
    socket.create_connection = forbidden
    socket.socket.connect = forbidden
    psutil = ModuleType("psutil")

    def ram():
        if case == "ram_error":
            raise OSError("synthetic RAM read failure")
        return SimpleNamespace(total=8_123_456_789)

    psutil.virtual_memory = ram
    psutil.cpu_count = lambda logical=True: None if case == "cpu_unknown" else 16
    sys.modules["psutil"] = psutil

    nvml = ModuleType("pynvml")
    class NVMLError(Exception):
        pass

    def init():
        if case == "denied":
            raise NVMLError("synthetic NVML permission denied")

    def name(handle):
        if case == "unusable_device":
            raise NVMLError("synthetic device record unavailable")
        return (f"Synthetic GPU {handle}").encode()

    peak_free = [3_000_000_000, 2_000_000_000]
    nvml.NVMLError = NVMLError
    nvml.nvmlInit = init
    nvml.nvmlShutdown = lambda: None
    nvml.nvmlSystemGetDriverVersion = lambda: b"555.42"
    nvml.nvmlDeviceGetCount = lambda: 0 if case == "absent" else 2
    nvml.nvmlDeviceGetHandleByIndex = lambda index: index
    nvml.nvmlDeviceGetUUID = lambda handle: (b"GPU-z", b"GPU-a")[handle]
    nvml.nvmlDeviceGetName = name
    nvml.nvmlDeviceGetMemoryInfo = lambda handle: SimpleNamespace(
        total=4_000_000_000, free=peak_free[handle],
    )
    nvml.nvmlDeviceGetCudaComputeCapability = lambda handle: (8, 6 + handle)
    sys.modules["pynvml"] = None if case == "missing" else nvml

    from archivist import catalog as cat
    try:
        first = cat.probe_hardware()
        result = first.model_dump(mode="json")
        result["typed_snapshot"] = isinstance(first, cat.HardwareInfo) and all(
            isinstance(gpu, cat.NvidiaDevice) for gpu in first.gpus
        )
        if case == "visible":
            peak_free[1] = 1_234_567_890
            second = cat.probe_hardware()
            result["subsequent_free"] = {gpu.uuid: gpu.free_vram_bytes for gpu in second.gpus}
            result["first_free_after_second"] = {gpu.uuid: gpu.free_vram_bytes for gpu in first.gpus}
    except Exception as error:
        result = {"error": type(error).__name__, "detail": str(error)}
    print(json.dumps(result))
''')


def fake_probe(case):
    result = subprocess.run(
        [sys.executable, "-c", PROBE_SCRIPT, case], capture_output=True, text=True, check=False,
    )
    equal(case, (0, ""), (result.returncode, result.stderr))
    try:
        return json.loads(result.stdout)
    except ValueError:
        equal(case, "one JSON probe report", result.stdout)


def test_visible_snapshot_is_typed_sorted_and_fresh():
    data = fake_probe("visible")
    context = ("visible", data)
    equal(context, True, data.get("typed_snapshot"))
    equal(context, ("visible", "555.42", 8_123_456_789, 16), tuple(
        data.get(key) for key in ("nvidia_status", "driver_version", "total_ram_bytes", "logical_cpus")
    ))
    equal(context, [
        ("GPU-a", "Synthetic GPU 1", 4_000_000_000, 2_000_000_000, [8, 7]),
        ("GPU-z", "Synthetic GPU 0", 4_000_000_000, 3_000_000_000, [8, 6]),
    ], [tuple(row.get(key) for key in (
        "uuid", "name", "total_vram_bytes", "free_vram_bytes", "compute_capability",
    )) for row in data.get("gpus", [])])
    equal(context, {"GPU-a": 1_234_567_890, "GPU-z": 3_000_000_000}, data.get("subsequent_free"))
    equal(context, {"GPU-a": 2_000_000_000, "GPU-z": 3_000_000_000}, data.get("first_free_after_second"))


@pytest.mark.parametrize("case,status,empty", [
    ("absent", "no_device", True),
    ("missing", "unavailable", True),
    ("denied", "unavailable", True),
    ("unusable_device", "unavailable", True),
    ("cpu_unknown", "visible", False),
])
def test_probe_distinguishes_absence_from_failed_inspection(case, status, empty):
    data = fake_probe(case)
    context = (case, data)
    equal(context, (status, empty), (data.get("nvidia_status"), data.get("gpus") == []))
    equal(context, 8_123_456_789, data.get("total_ram_bytes"))
    diagnostic = (data.get("nvidia_detail") or "").lower()
    if case == "absent":
        equal(context, True, "not supported yet" in diagnostic)
    elif status == "unavailable":
        equal(context, (True, False), (bool(diagnostic.strip()), "not supported yet" in diagnostic))
    else:
        equal(context, True, "logical_cpus" in data and data["logical_cpus"] is None)


def test_ram_failure_is_a_typed_operational_failure():
    data = fake_probe("ram_error")
    equal(("ram_error", data), "ProbeError", data.get("error"))
    equal(("ram_error", data), True, bool(data.get("detail", "").strip()))
