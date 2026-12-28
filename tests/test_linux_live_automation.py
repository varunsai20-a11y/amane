"""Real threaded automation and host inspection, isolated from user data."""
import threading
from amane.agent.models import TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.orchestrator import AgentOrchestrator
from amane.agent.tools import BaseTool, create_default_tool_registry

class ControlledLocalJob(BaseTool):
    name = 'test_controlled_local_job'
    description = 'Wait for an explicitly released local test job.'
    parameters_schema = {'type':'object', 'properties':{}}
    def __init__(self, started, release):
        self.started, self.release = started, release
    def execute(self, arguments):
        self.started.set()
        if not self.release.wait(10): raise RuntimeError('test release timed out')
        return {'status': 'done'}

def test_real_system_command_does_not_interrupt_live_job():
    started, release = threading.Event(), threading.Event()
    registry = create_default_tool_registry()
    registry.register(ControlledLocalJob(started, release))
    agent = AgentOrchestrator(tool_registry=registry)
    plan = TaskPlan(id='isolated-live-job', goal='isolated local test', intent=TaskIntent.CAREER_WORKFLOW,
                    steps=[TaskStep(id='test-step', title='Wait for release', tool_name='test_controlled_local_job')])
    agent._active_plan = plan
    result = []
    thread = threading.Thread(target=lambda: result.append(agent.executor.execute_plan(plan)), daemon=True)
    thread.start()
    try:
        assert started.wait(5) and plan.status == TaskStatus.RUNNING
        output = agent.process_request('What is my CPU and RAM usage?')
        assert output and agent.active_plan is plan and plan.status == TaskStatus.RUNNING
        assert not agent.executor.is_task_cancelled(plan.id)
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert result and result[0].status == TaskStatus.COMPLETED


def test_cancel_running_test_job_does_not_cancel_unrelated_plan():
    started, release = threading.Event(), threading.Event()
    registry = create_default_tool_registry()
    registry.register(ControlledLocalJob(started, release))
    agent = AgentOrchestrator(tool_registry=registry)
    plan = TaskPlan(id='isolated-cancel-job', goal='isolated cancellation test', intent=TaskIntent.CAREER_WORKFLOW,
                    steps=[TaskStep(id='wait', title='Wait for release', tool_name='test_controlled_local_job'),
                           TaskStep(id='second', title='Read system', tool_name='get_system_info', depends_on=['wait'])])
    result = []
    thread = threading.Thread(target=lambda: result.append(agent.executor.execute_plan(plan)), daemon=True)
    thread.start()
    try:
        assert started.wait(5)
        agent.executor.cancel(plan.id)
        assert not agent.executor.is_task_cancelled('unrelated-job')
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert result and result[0].status == TaskStatus.CANCELLED
