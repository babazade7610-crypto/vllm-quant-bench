"""Cross-platform hardware detection (NVIDIA CUDA, Apple Silicon, CPU) & VRAM polling."""

from __future__ import annotations

import asyncio
import contextlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from vllm_quant_bench.config import HardwareInfo, HardwareRecommendation, VramSampleSummary


def _parse_float(value: str) -> float | None:
    """Parse numeric nvidia-smi CSV field, returning None on '[N/A]' or invalid text."""
    cleaned = value.strip()
    if not cleaned or cleaned.startswith("["):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _query_host_ram_gib() -> float | None:
    """Return total host RAM in GiB across Linux (/proc/meminfo) and macOS (sysctl)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 1)
        except (OSError, ValueError, IndexError):
            pass

    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return round(int(proc.stdout.strip()) / (1024**3), 1)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return None


def _query_cpu_model() -> str | None:
    """Return a concise CPU model string if available on Linux or macOS."""
    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or None


def _query_apple_silicon() -> tuple[str, float | None] | None:
    """Detect Apple Silicon (macOS arm64) chip name and unified RAM in GiB."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    chip = _query_cpu_model() or "Apple Silicon"
    ram_gib = _query_host_ram_gib()
    return chip, ram_gib


def _classify_nvidia_tier(vram_total_mib: float | None) -> str:
    """Map NVIDIA VRAM capacity to a practical serving tier."""
    if vram_total_mib is None:
        return "gpu_6gb"
    if vram_total_mib < 7500:
        return "gpu_6gb"
    if vram_total_mib < 14000:
        return "gpu_8_12gb"
    if vram_total_mib < 32000:
        return "gpu_16_24gb"
    return "gpu_40gb_plus"


def query_hardware_info() -> HardwareInfo:
    """Detect NVIDIA CUDA GPU, Apple Silicon Metal, or CPU-only host metadata."""
    py_ver = sys.version.split()[0]
    plat = platform.platform()
    host_ram = _query_host_ram_gib()
    cpu_model = _query_cpu_model()

    if shutil.which("nvidia-smi") is not None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 4:
                    vram_total = _parse_float(parts[2])
                    return HardwareInfo(
                        accelerator="cuda",
                        gpu_name=parts[0] or None,
                        vram_used_mib=_parse_float(parts[1]),
                        vram_total_mib=vram_total,
                        driver_version=parts[3] or None,
                        cpu_model=cpu_model,
                        host_ram_gib=host_ram,
                        hardware_tier=_classify_nvidia_tier(vram_total),
                        python_version=py_ver,
                        platform=plat,
                    )
        except (OSError, subprocess.SubprocessError):
            pass

    apple = _query_apple_silicon()
    if apple is not None:
        chip, ram_gib = apple
        return HardwareInfo(
            accelerator="mps",
            gpu_name=f"{chip} (Metal Unified)",
            cpu_model=chip,
            host_ram_gib=ram_gib,
            hardware_tier="apple_silicon",
            python_version=py_ver,
            platform=plat,
        )

    return HardwareInfo(
        accelerator="cpu",
        cpu_model=cpu_model,
        host_ram_gib=host_ram,
        hardware_tier="cpu_only",
        python_version=py_ver,
        platform=plat,
    )


def recommend_hardware_tier(hw: HardwareInfo) -> HardwareRecommendation:
    """Return engine, model, concurrency, and context recommendations for a hardware profile."""
    tier = hw.hardware_tier

    if tier == "apple_silicon":
        low_mem = hw.host_ram_gib is not None and hw.host_ram_gib < 20.0
        models = ["qwen2.5:1.5b", "qwen2.5:3b"] if low_mem else ["qwen2.5:3b", "qwen2.5:7b"]
        return HardwareRecommendation(
            tier=tier,
            recommended_engines=["ollama", "llamacpp"],
            recommended_models=models,
            recommended_concurrency=[1, 4],
            recommended_context_len=4096,
            notes=(
                "Apple Silicon uses unified Metal memory; run Ollama or llama.cpp "
                "(vLLM CUDA requires an NVIDIA GPU)."
            ),
        )

    if tier == "gpu_6gb":
        return HardwareRecommendation(
            tier=tier,
            recommended_engines=["vllm", "ollama"],
            recommended_models=[
                "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
                "qwen2.5:1.5b",
                "Qwen/Qwen2.5-3B-Instruct-AWQ",
            ],
            recommended_concurrency=[1, 4, 8],
            recommended_context_len=2048,
            recommended_gpu_mem_util=0.85,
            notes="6 GB VRAM budget: keep max_model_len=2048 and gpu_memory_utilization=0.85.",
        )

    if tier == "gpu_8_12gb":
        return HardwareRecommendation(
            tier=tier,
            recommended_engines=["vllm", "ollama"],
            recommended_models=[
                "Qwen/Qwen2.5-3B-Instruct-AWQ",
                "qwen2.5:3b",
                "qwen2.5:7b",
            ],
            recommended_concurrency=[1, 4, 8],
            recommended_context_len=4096,
            recommended_gpu_mem_util=0.88,
            notes="8-12 GB VRAM fits 3B AWQ comfortably with wide KV cache headroom.",
        )

    if tier == "gpu_16_24gb":
        return HardwareRecommendation(
            tier=tier,
            recommended_engines=["vllm", "ollama"],
            recommended_models=["Qwen/Qwen2.5-7B-Instruct-AWQ", "qwen2.5:7b"],
            recommended_concurrency=[1, 4, 8, 16],
            recommended_context_len=4096,
            recommended_gpu_mem_util=0.90,
            notes="16-24 GB VRAM handles 7B AWQ/GGUF up to high concurrency (C=16).",
        )

    if tier == "gpu_40gb_plus":
        return HardwareRecommendation(
            tier=tier,
            recommended_engines=["vllm", "ollama"],
            recommended_models=["Qwen/Qwen2.5-14B-Instruct-AWQ", "qwen2.5:14b"],
            recommended_concurrency=[1, 8, 16, 32],
            recommended_context_len=8192,
            recommended_gpu_mem_util=0.92,
            notes="40+ GB datacenter VRAM supports 14B+ models and C=32 stress waves.",
        )

    return HardwareRecommendation(
        tier="cpu_only",
        recommended_engines=["ollama", "llamacpp"],
        recommended_models=["qwen2.5:0.5b", "qwen2.5:1.5b"],
        recommended_concurrency=[1, 2],
        recommended_context_len=2048,
        notes=(
            "CPU-only host: use Ollama or llama.cpp with small GGUF models "
            "(vLLM CUDA requires an NVIDIA GPU)."
        ),
    )


def _sample_nvidia_smi_sync() -> tuple[float, float, float | None] | None:
    """Run a single blocking nvidia-smi query returning (used_mib, total_mib, util_pct)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0:
        return None

    text = proc.stdout.strip()
    if not text:
        return None

    first_line = text.splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 3:
        return None

    used = _parse_float(parts[0])
    total = _parse_float(parts[1])
    util = _parse_float(parts[2])
    if used is None or total is None:
        return None
    return used, total, util


async def _sample_nvidia_smi() -> tuple[float, float, float | None] | None:
    """Sample nvidia-smi in a worker thread to avoid subprocess transport teardown warnings."""
    return await asyncio.to_thread(_sample_nvidia_smi_sync)


class VramMonitor:
    """Async context manager that polls GPU memory usage during a benchmark wave."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self._has_nvidia_smi = shutil.which("nvidia-smi") is not None
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._used_samples: list[float] = []
        self._total_mib: float | None = None
        self._util_samples: list[float] = []

    async def __aenter__(self) -> VramMonitor:
        if not self._has_nvidia_smi:
            return self
        initial = await _sample_nvidia_smi()
        if initial is not None:
            used, total, util = initial
            self._used_samples.append(used)
            self._total_mib = total
            if util is not None:
                self._util_samples.append(util)
        self._task = asyncio.create_task(self._poll_loop())
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._stop_event.set()
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            sample = await _sample_nvidia_smi()
            if sample is not None:
                used, total, util = sample
                self._used_samples.append(used)
                self._total_mib = total
                if util is not None:
                    self._util_samples.append(util)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_s)
            except TimeoutError:
                continue

    def summary(self) -> VramSampleSummary | None:
        """Return aggregated VRAM summary or None if no samples were collected."""
        if not self._used_samples or self._total_mib is None:
            return None
        return VramSampleSummary(
            baseline_mib=self._used_samples[0],
            peak_mib=max(self._used_samples),
            total_mib=self._total_mib,
            peak_gpu_util_pct=max(self._util_samples) if self._util_samples else None,
            sample_count=len(self._used_samples),
        )
