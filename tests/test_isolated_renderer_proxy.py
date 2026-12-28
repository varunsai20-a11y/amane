from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from PySide6.QtWidgets import QApplication
from amane.avatar.renderers.isolated_proxy import IsolatedRendererProxy, RendererPhase
from amane.avatar.renderers.base import CharacterState

@pytest.fixture
def proxy():
    app = QApplication.instance() or QApplication([])
    widget = IsolatedRendererProxy()
    widget._supervisor = Mock()
    widget.start()
    widget._on_event('ready', {})
    yield widget
    widget.dispose()
    widget.deleteLater()
    app.processEvents()


def test_proxy_dispatches_state_and_reduced_motion(proxy):
    assert proxy.phase == RendererPhase.READY
    proxy.set_state(CharacterState.THINKING)
    proxy.set_reduced_motion(True)
    calls = proxy._supervisor.send.call_args_list
    assert any(call.args == ('state', {'state':'THINKING'}) for call in calls)
    assert any(call.args == ('reduced', {'enabled':True}) for call in calls)


def test_preview_reply_must_match_current_request(proxy):
    result = []
    proxy.animation_capabilities(result.append)
    request_id = proxy._capability_callback[0]
    proxy._on_event('status', {'request_id':'0'*32, 'capabilities':'wrong'})
    assert result == []
    proxy._on_event('status', {'request_id':request_id, 'capabilities':'correct'})
    assert result == ['correct']


def test_proxy_failure_clears_active_model(proxy):
    failures = []
    proxy.failed.connect(failures.append)
    proxy._model_ready = True
    proxy._on_event('failed', {'reason':'heartbeat timed out'})
    assert proxy.phase == RendererPhase.FAILED and not proxy.has_model
    assert failures == ['heartbeat timed out']
