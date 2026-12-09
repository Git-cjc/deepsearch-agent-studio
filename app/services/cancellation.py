"""
Cooperative task cancellation primitives.
"""


class TaskCancelledError(Exception):
    """Raised when a task sees a cooperative cancellation flag."""

    def __init__(self, task_id: str):
        super().__init__(f"任务已取消: {task_id}")
        self.task_id = task_id
