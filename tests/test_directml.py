"""Test provider selection without downloading models or requiring a GPU."""
from unittest.mock import Mock

import onnxruntime as ort
import pytest

from rtmlib import RTMPose
from rtmlib.tools.base import RTMLIB_SETTINGS

DML = 'DmlExecutionProvider'
CPU = 'CPUExecutionProvider'


@pytest.fixture
def mock_base_tool_init(monkeypatch):
    """Override the suite's stub so the real constructor selects providers."""
    factory = Mock()
    factory.return_value.get_providers.return_value = [DML, CPU]
    monkeypatch.setattr(ort, 'get_available_providers', lambda: [DML, CPU])
    monkeypatch.setattr(ort, 'InferenceSession', factory)
    return factory


def test_directml_options(mock_base_tool_init):
    model = RTMPose(__file__, device='dml')
    kwargs = mock_base_tool_init.call_args.kwargs
    assert kwargs['providers'] == [DML]
    options = kwargs['sess_options']
    assert not options.enable_mem_pattern
    assert options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    model.session.disable_fallback.assert_called_once_with()


def test_no_directml_build(mock_base_tool_init, monkeypatch):
    monkeypatch.setattr(ort, 'get_available_providers', lambda: [CPU])
    with pytest.raises(RuntimeError, match='onnxruntime-directml'):
        RTMPose(__file__, device='dml')
    mock_base_tool_init.assert_not_called()


def test_directml_init_fell_back_to_cpu(mock_base_tool_init):
    mock_base_tool_init.return_value.get_providers.return_value = [CPU]
    with pytest.raises(RuntimeError, match='initialize DirectML'):
        RTMPose(__file__, device='dml')


@pytest.mark.parametrize('device, provider', [
    ('cpu', CPU),
    ('cuda', 'CUDAExecutionProvider'),
    ('cuda:1', ('CUDAExecutionProvider', {
        'device_id': 1
    })),
    ('rocm', 'ROCMExecutionProvider'),
    ('mps', RTMLIB_SETTINGS['onnxruntime']['mps']),
])
def test_other_providers_unchanged(mock_base_tool_init, device, provider):
    model = RTMPose(__file__, device=device)
    mock_base_tool_init.assert_called_once_with(path_or_bytes=__file__,
                                                providers=[provider])
    model.session.disable_fallback.assert_not_called()
