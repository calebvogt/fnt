"""What this machine can run: its memory, its GPU, and so the biggest model that will answer at a usable speed.

A model has to fit in the memory it runs from: on Apple Silicon that is most of the unified memory; on a PC it is
the NVIDIA card's free memory when the whole model fits there, else ordinary RAM on the CPU, which is several times
slower, so a CPU-only machine is steered to small models.
"""

import os
import platform
import subprocess
import time
from dataclasses import dataclass


@dataclass
class Hardware:
    system: str            # "Darwin", "Windows", "Linux"
    cpu: str
    ram_gb: float
    gpu: str               # "" when none usable
    vram_gb: float         # free GPU memory now (unified memory on Apple Silicon)
    apple_silicon: bool

    def describe(self):
        gpu = f"{self.gpu}, {self.vram_gb:.0f} GB free" if self.gpu else "no usable GPU"
        return f"{self.cpu} · {self.ram_gb:.0f} GB RAM · {gpu}"

    def model_budget_gb(self):
        """Roughly how large a model (its download size) runs well here."""
        if self.apple_silicon:
            return self.ram_gb * 0.6          # leave room for macOS and the apps
        if self.gpu and self.vram_gb >= 4:
            return self.vram_gb * 0.85
        return min(self.ram_gb * 0.4, 3.0)    # CPU only: fits more, but past ~3 GB it is too slow to talk to


_HEAT = {"at": 0.0, "hot": False}
HOT_GPU_C = 90            # an NVIDIA card's limit when it doesn't report its own slowdown temperature
HOT_MARGIN_C = 5          # stop this far below the temperature where the card starts slowing itself down
_LIMIT = {}               # the card's own limit, read once


def nvidia_limit(report):
    """The temperature (°C) to stop at, from `nvidia-smi -q -d TEMPERATURE`: a few degrees below the card's own
    "GPU Slowdown Temp" (85 °C is normal load for some cards, e.g. a GTX 1060 that slows down at 99 °C); HOT_GPU_C
    when it isn't reported."""
    import re
    found = [float(m) for m in re.findall(r"GPU Slowdown Temp\s*:\s*([0-9.]+)\s*C", report or "")]
    return min(found) - HOT_MARGIN_C if found else HOT_GPU_C


def too_hot(every=5.0):
    """True when the machine reports it is running hot: macOS's thermal state "serious" or "critical" (it is already
    slowing itself down), or an NVIDIA card within a few degrees of the temperature where it slows itself down. Checked at most every few seconds. Computers protect
    themselves from damage; this is so FNT-AI stops adding to the load instead of carrying on."""
    now = time.monotonic()
    if now - _HEAT["at"] < every:
        return _HEAT["hot"]
    hot = False
    if platform.system() == "Darwin":
        try:
            from Foundation import NSProcessInfo
            hot = NSProcessInfo.processInfo().thermalState() >= 2
        except Exception:  # noqa: BLE001 — no pyobjc: no reading
            hot = False
    else:
        out = _run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"])
        if out and "limit" not in _LIMIT:
            _LIMIT["limit"] = nvidia_limit(_run(["nvidia-smi", "-q", "-d", "TEMPERATURE"]))
        try:
            hot = bool(out) and max(float(t) for t in out.split()) >= _LIMIT.get("limit", HOT_GPU_C)
        except ValueError:
            hot = False
    _HEAT.update(at=now, hot=hot)
    return hot


def _run(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def detect():
    system = platform.system()
    cpu, ram, gpu, vram, apple = platform.processor() or platform.machine(), 0.0, "", 0.0, False
    if system == "Darwin":
        cpu = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu
        try:
            ram = int(_run(["sysctl", "-n", "hw.memsize"])) / 2**30
        except ValueError:
            pass
        apple = platform.machine() == "arm64"
        if apple:
            gpu, vram = cpu, ram
    else:
        if system == "Windows":
            import ctypes

            class MEM(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ave", ctypes.c_ulonglong)]
            m = MEM()
            m.len = ctypes.sizeof(MEM)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            ram = m.total / 2**30
            cpu = _run(["powershell", "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"]) or cpu
        elif hasattr(os, "sysconf"):
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"])
        if out:
            name, total, used = (s.strip() for s in out.splitlines()[0].split(","))
            gpu, vram = name, max(0.0, (float(total) - float(used)) / 1024)
    return Hardware(system, cpu.strip(), round(ram, 1), gpu, round(vram, 1), apple)
