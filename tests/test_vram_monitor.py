"""Tests for VRAM monitor (TDD — no GPU required, uses mocks)."""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock

from src.shared.vram_monitor import VRAMMonitor, Snapshot


class TestVRAMMonitorNoGPU:
    """Tests that work without a GPU."""

    def test_init_sets_budget(self):
        monitor = VRAMMonitor(budget_mb=8000)
        assert monitor.budget_mb == 8000

    def test_default_budget(self):
        monitor = VRAMMonitor()
        assert monitor.budget_mb == 7500

    def test_no_gpu_returns_zeros(self):
        monitor = VRAMMonitor()
        monitor._torch = None
        status = monitor.current()
        assert status["allocated_mb"] == 0
        assert status["free_mb"] == 0
        assert status["total_mb"] == 0

    def test_available_without_torch(self):
        monitor = VRAMMonitor()
        monitor._torch = None
        assert monitor.available is False

    def test_headroom_without_gpu(self):
        monitor = VRAMMonitor(budget_mb=7500)
        monitor._torch = None
        assert monitor.headroom() == 7500

    def test_can_load_unknown_model(self):
        monitor = VRAMMonitor()
        monitor._torch = None
        assert monitor.can_load("unknown_model") is True


class TestVRAMMonitorMocked:
    """Tests with mocked GPU."""

    def _make_monitor_with_mock(self, total_mb=8192, allocated_mb=2000, reserved_mb=2500):
        monitor = VRAMMonitor(budget_mb=7500)

        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.memory_allocated.return_value = allocated_mb * (1024**2)
        mock_torch.cuda.memory_reserved.return_value = reserved_mb * (1024**2)

        props = MagicMock()
        props.total_memory = total_mb * (1024**2)
        props.total_mem = total_mb * (1024**2)
        mock_torch.cuda.get_device_properties.return_value = props

        monitor._torch = mock_torch
        return monitor

    def test_available_with_cuda(self):
        monitor = self._make_monitor_with_mock()
        assert monitor.available is True

    def test_current_reports_correct_values(self):
        monitor = self._make_monitor_with_mock(
            total_mb=8192, allocated_mb=2000, reserved_mb=2500
        )
        status = monitor.current()
        assert status["allocated_mb"] == 2000
        assert status["reserved_mb"] == 2500
        assert status["free_mb"] == 8192 - 2500
        assert status["total_mb"] == 8192

    def test_headroom_calculation(self):
        monitor = self._make_monitor_with_mock(reserved_mb=3000)
        assert monitor.headroom() == 7500 - 3000

    def test_headroom_clamps_at_zero(self):
        monitor = self._make_monitor_with_mock(reserved_mb=8000)
        assert monitor.headroom() == 0

    def test_can_load_fits(self):
        monitor = self._make_monitor_with_mock(reserved_mb=2000)
        # headroom = 7500 - 2000 = 5500, chatterbox needs ~4000
        assert monitor.can_load("chatterbox-turbo") is True

    def test_can_load_doesnt_fit(self):
        monitor = self._make_monitor_with_mock(reserved_mb=6000)
        # headroom = 7500 - 6000 = 1500, chatterbox needs ~4000
        assert monitor.can_load("chatterbox-turbo") is False

    def test_snapshot_records(self):
        monitor = self._make_monitor_with_mock()
        snap = monitor.snapshot("test_label")
        assert isinstance(snap, Snapshot)
        assert snap.label == "test_label"
        assert len(monitor.snapshots) == 1

    def test_report_format(self):
        monitor = self._make_monitor_with_mock()
        monitor.snapshot("baseline")
        monitor.snapshot("after_load")
        report = monitor.report()
        assert "VRAM Report" in report
        assert "baseline" in report
        assert "after_load" in report
        assert "CURRENT" in report

    def test_report_no_snapshots(self):
        monitor = self._make_monitor_with_mock()
        assert monitor.report() == "No snapshots recorded."
