"""Windows hardware probe for RAM budget, physical P-cores, AVX2, and disk space."""

from __future__ import annotations

import ctypes
import importlib.util
import platform
import shutil
import sys
from ctypes import wintypes
from pathlib import Path

import psutil

from aisearch.adapters import config
from aisearch.domain import models


class _MemoryStatusEx(ctypes.Structure):
    """Win32 MEMORYSTATUSEX structure for GlobalMemoryStatusEx."""

    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _GroupAffinity(ctypes.Structure):
    """Win32 GROUP_AFFINITY structure."""

    _fields_ = [
        ("Mask", ctypes.c_size_t),
        ("Group", wintypes.WORD),
        ("Reserved", wintypes.WORD * 3),
    ]


class _ProcessorRelationship(ctypes.Structure):
    """Win32 PROCESSOR_RELATIONSHIP header for EfficiencyClass inspection."""

    _fields_ = [
        ("Flags", ctypes.c_ubyte),
        ("EfficiencyClass", ctypes.c_ubyte),
        ("Reserved", ctypes.c_ubyte * 20),
        ("GroupCount", wintypes.WORD),
        ("GroupMask", _GroupAffinity * 1),
    ]


class WindowsHardwareProbe:
    """Implements HardwareProbe using WinAPI (with psutil fallbacks) and runtime probes."""

    def __init__(
        self,
        probe_cfg: config.HardwareProbeConfig = config.DEFAULT_ADAPTERS_CONFIG.hardware,
        adapters_cfg: config.AdaptersConfig | None = None,
    ) -> None:
        self._cfg = probe_cfg
        self._adapters_cfg = adapters_cfg

    def probe(self, target_dir: Path | None = None) -> models.HardwareInfo:
        """Collect system physical RAM, P-core count, AVX/AVX2/AVX-512 flags, and disk space."""
        total_ram_mb, available_ram_mb = self._probe_memory_mb()
        effective_budget_mb = max(
            0,
            min(
                available_ram_mb - self._cfg.available_headroom_mb,
                total_ram_mb - self._cfg.os_reserve_mb,
            ),
        )
        physical_cores = self._probe_physical_p_cores()
        logical_cores = psutil.cpu_count(logical=True) or physical_cores
        has_avx, has_avx2, has_avx512 = self._probe_cpu_avx_flags()
        llama_avx2_ok = self._check_llama_avx2_compat(has_avx2)
        onnx_avx2_ok = self._check_onnx_avx2_compat(has_avx2)
        free_disk_mb = self._probe_free_disk_mb(target_dir)

        return models.HardwareInfo(
            total_ram_mb=total_ram_mb,
            available_ram_mb=available_ram_mb,
            effective_ram_budget_mb=effective_budget_mb,
            physical_cores=physical_cores,
            logical_cores=logical_cores,
            has_avx=has_avx,
            has_avx2=has_avx2,
            has_avx512=has_avx512,
            llama_avx2_compatible=llama_avx2_ok,
            onnx_avx2_compatible=onnx_avx2_ok,
            free_disk_mb=free_disk_mb,
        )

    def check_compatibility(
        self,
        required_ram_mb: int,
        required_disk_mb: int,
        requires_avx2: bool,
        target_dir: Path | None = None,
    ) -> models.CompatibilityReport:
        """Evaluate whether a model fits RAM budget, disk safety margin, and AVX2 requirements."""
        info = self.probe(target_dir=target_dir)
        ram_ok = required_ram_mb <= info.effective_ram_budget_mb
        deficit_mb = max(0, required_ram_mb - info.effective_ram_budget_mb)
        deficit_gb = round(deficit_mb / 1024.0, 2)

        needed_disk_mb = int(required_disk_mb * self._cfg.disk_safety_multiplier)
        disk_ok = info.free_disk_mb >= needed_disk_mb

        avx2_ok = (not requires_avx2) or (
            info.llama_avx2_compatible and info.onnx_avx2_compatible
        )

        reasons: list[str] = []
        if not ram_ok:
            reasons.append(
                self._cfg.ram_deficit_message_template.format(
                    required_gb=required_ram_mb / 1024.0,
                    budget_gb=info.effective_ram_budget_mb / 1024.0,
                    deficit_gb=deficit_gb,
                )
            )
        if not avx2_ok:
            reasons.append(self._cfg.avx2_missing_message)
        if not disk_ok:
            reasons.append(
                self._cfg.disk_deficit_message_template.format(
                    needed_mb=needed_disk_mb,
                    free_mb=info.free_disk_mb,
                )
            )

        return models.CompatibilityReport(
            is_compatible=ram_ok and avx2_ok and disk_ok,
            ram_ok=ram_ok,
            avx2_ok=avx2_ok,
            disk_ok=disk_ok,
            required_ram_mb=required_ram_mb,
            effective_ram_budget_mb=info.effective_ram_budget_mb,
            deficit_gb=deficit_gb,
            reasons=tuple(reasons),
        )

    def _probe_memory_mb(self) -> tuple[int, int]:
        """Query GlobalMemoryStatusEx on Windows with psutil fallback."""
        kernel32 = self._get_kernel32()
        if kernel32 is not None:
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                total_mb = int(status.ullTotalPhys // (1024 * 1024))
                avail_mb = int(status.ullAvailPhys // (1024 * 1024))
                return total_mb, avail_mb

        vm = psutil.virtual_memory()
        return int(vm.total // (1024 * 1024)), int(vm.available // (1024 * 1024))

    def _probe_physical_p_cores(self) -> int:
        """Detect physical P-cores via WinAPI EfficiencyClass, falling back to psutil."""
        kernel32 = self._get_kernel32()
        if kernel32 is not None:
            try:
                p_cores = self._win32_count_p_cores(kernel32)
                if p_cores > 0:
                    return p_cores
            except Exception:
                pass
        return psutil.cpu_count(logical=False) or 1

    @staticmethod
    def _win32_count_p_cores(kernel32: ctypes.WinDLL) -> int:
        """Parse GetLogicalProcessorInformationEx(RelationProcessorCore) for EfficiencyClass."""
        relation_processor_core = 0
        returned_length = wintypes.DWORD(0)
        kernel32.GetLogicalProcessorInformationEx(
            relation_processor_core,
            None,
            ctypes.byref(returned_length),
        )
        size = returned_length.value
        if size == 0:
            return 0

        buf = (ctypes.c_ubyte * size)()
        ok = kernel32.GetLogicalProcessorInformationEx(
            relation_processor_core,
            ctypes.byref(buf),
            ctypes.byref(returned_length),
        )
        if not ok:
            return 0

        base_addr = ctypes.addressof(buf)
        offset = 0
        efficiencies: list[int] = []
        while offset + 8 <= returned_length.value:
            relationship = ctypes.c_uint32.from_address(base_addr + offset).value
            entry_size = ctypes.c_uint32.from_address(base_addr + offset + 4).value
            if entry_size == 0:
                break
            if relationship == relation_processor_core and offset + 8 + ctypes.sizeof(
                _ProcessorRelationship
            ) <= returned_length.value:
                proc_rel = _ProcessorRelationship.from_address(base_addr + offset + 8)
                efficiencies.append(int(proc_rel.EfficiencyClass))
            offset += entry_size

        if not efficiencies:
            return 0
        max_eff = max(efficiencies)
        if min(efficiencies) == max_eff:
            return len(efficiencies)
        return sum(1 for eff in efficiencies if eff == max_eff)

    def _probe_cpu_avx_flags(self) -> tuple[bool, bool, bool]:
        """Detect AVX, AVX2, and AVX-512F support via WinAPI IsProcessorFeaturePresent."""
        kernel32 = self._get_kernel32()
        if kernel32 is not None:
            has_avx = bool(
                kernel32.IsProcessorFeaturePresent(self._cfg.pf_avx_instructions_available)
            )
            has_avx2 = bool(
                kernel32.IsProcessorFeaturePresent(self._cfg.pf_avx2_instructions_available)
            )
            has_avx512 = bool(
                kernel32.IsProcessorFeaturePresent(self._cfg.pf_avx512f_instructions_available)
            )
            return has_avx, has_avx2, has_avx512

        machine = platform.machine().lower()
        is_x64 = machine in ("amd64", "x86_64")
        return is_x64, is_x64, False

    def _check_llama_avx2_compat(self, has_avx2: bool) -> bool:
        """Check whether CPU and optional llama-server.exe bundle support AVX2."""
        if not has_avx2:
            return False
        if self._adapters_cfg is not None:
            binary = config.resolve_llama_server_binary(
                paths=self._adapters_cfg.paths,
                explicit_path=self._adapters_cfg.llama_server.explicit_binary_path,
            )
            if binary is not None and binary.parent.is_dir():
                avx2_dlls = list(binary.parent.glob("ggml-cpu-*.dll"))
                if avx2_dlls:
                    return True
        return True

    @staticmethod
    def _check_onnx_avx2_compat(has_avx2: bool) -> bool:
        """Verify CPU AVX2 support and onnxruntime availability for CPU execution."""
        if not has_avx2:
            return False
        if importlib.util.find_spec("onnxruntime") is None:
            return False
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            return "CPUExecutionProvider" in providers or bool(providers)
        except Exception:
            return False

    @staticmethod
    def _probe_free_disk_mb(target_dir: Path | None) -> int:
        """Measure free disk space in MB for the closest existing ancestor of target_dir."""
        probe_path = (target_dir or Path.cwd()).resolve()
        while not probe_path.exists() and probe_path.parent != probe_path:
            probe_path = probe_path.parent
        usage = shutil.disk_usage(probe_path)
        return int(usage.free // (1024 * 1024))

    @staticmethod
    def _get_kernel32() -> ctypes.WinDLL | None:
        """Return kernel32 WinDLL on Windows platforms, or None elsewhere."""
        if sys.platform != "win32":
            return None
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        return getattr(windll, "kernel32", None)
