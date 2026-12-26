import asyncio
import contextvars
import gc
import threading
import weakref
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import pytest

from asgiref.sync import (
    ThreadSensitiveContext,
    async_to_sync,
    get_current_task,
    sync_to_async,
)


def test_no_task_in_synchronous_code() -> None:
    assert get_current_task() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_sensitive", [True, False])
@pytest.mark.parametrize("explicit_context", [True, False])
async def test_calling_task_identity(
    thread_sensitive: bool, explicit_context: bool
) -> None:
    parent = asyncio.current_task()
    context = contextvars.copy_context() if explicit_context else None
    wrapped = sync_to_async(
        get_current_task, thread_sensitive=thread_sensitive, context=context
    )

    async def child() -> None:
        task = asyncio.current_task()
        assert task is not parent
        assert get_current_task() is task
        assert await wrapped() is task

    assert get_current_task() is parent
    assert await wrapped() is parent
    await asyncio.create_task(child())
    assert await wrapped() is parent


@pytest.mark.parametrize("fail", [True, False])
def test_nested_bridges_restore_task(fail: bool) -> None:
    async def outer() -> None:
        parent = asyncio.current_task()

        async def inner() -> None:
            task = asyncio.current_task()
            assert task is not parent
            assert get_current_task() is task
            assert await sync_to_async(get_current_task)() is task
            if fail:
                raise ValueError("inner failed")

        def synchronous() -> None:
            assert get_current_task() is parent
            if fail:
                with pytest.raises(ValueError, match="inner failed"):
                    async_to_sync(inner)()
            else:
                async_to_sync(inner)()
            assert get_current_task() is parent

        await sync_to_async(synchronous)()
        assert get_current_task() is parent

    assert get_current_task() is None
    async_to_sync(outer)()
    assert get_current_task() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [True, False])
async def test_worker_does_not_retain_task(fail: bool) -> None:
    task = asyncio.current_task()

    def synchronous() -> None:
        assert get_current_task() is task
        if fail:
            raise ValueError("sync failed")

    with ThreadPoolExecutor(max_workers=1) as executor:
        wrapped = sync_to_async(synchronous, thread_sensitive=False, executor=executor)
        if fail:
            with pytest.raises(ValueError, match="sync failed"):
                await wrapped()
        else:
            await wrapped()
        assert await asyncio.wrap_future(executor.submit(get_current_task)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during_setup", [False, True])
async def test_cancelled_call_retains_identity_until_worker_finishes(
    cancel_during_setup: bool,
) -> None:
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    identities: list[asyncio.Task[Any] | None] = []

    def wait_for_cancellation() -> None:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)

    class DelayedExecutor(ThreadPoolExecutor):
        def submit(
            self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
        ) -> Future[Any]:
            def run() -> Any:
                # The job is running and can no longer be cancelled, but
                # sync_to_async hasn't yet installed the task on the worker.
                wait_for_cancellation()
                return fn(*args, **kwargs)

            return super().submit(run)

    def synchronous() -> None:
        if not cancel_during_setup:
            wait_for_cancellation()
        identities.append(get_current_task())

    executor_class = DelayedExecutor if cancel_during_setup else ThreadPoolExecutor
    with executor_class(max_workers=1) as executor:
        wrapped = sync_to_async(synchronous, thread_sensitive=False, executor=executor)
        task = asyncio.create_task(wrapped())
        task_ref = weakref.ref(task)
        try:
            await asyncio.wait_for(started.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            del task
            await asyncio.sleep(0)
            gc.collect()
        finally:
            release.set()
        assert await asyncio.wrap_future(executor.submit(get_current_task)) is None
    assert task_ref() is not None
    assert identities == [task_ref()]


@pytest.mark.asyncio
async def test_worker_traceback_does_not_retain_cancelled_task() -> None:
    """A late read error must not keep the disconnected request alive (#635)."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    error = OSError("read failed")

    def read() -> None:
        loop.call_soon_threadsafe(started.set)
        release.wait(5)
        raise error

    async with ThreadSensitiveContext():
        task = asyncio.create_task(sync_to_async(read)())
        try:
            await asyncio.wait_for(started.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

    # The worker has finished. Keep its traceback, as a logger might.
    assert error.__traceback__ is not None
    task_ref = weakref.ref(task)
    del task
    # The callback that woke us up after "await task" can still hold the task.
    await asyncio.sleep(0)
    gc.collect()
    assert task_ref() is None


@pytest.mark.asyncio
async def test_event_loop_callback_has_no_task() -> None:
    # A loop running inside the sync worker must not report the suspended
    # outer caller's identity in callbacks that are outside any task.
    async def inner() -> None:
        assert get_current_task() is asyncio.current_task()
        loop = asyncio.get_running_loop()
        result: asyncio.Future[asyncio.Task[Any] | None] = loop.create_future()
        loop.call_soon(lambda: result.set_result(get_current_task()))
        assert await result is None

    def synchronous() -> None:
        parent = get_current_task()
        asyncio.run(inner())
        assert get_current_task() is parent

    await sync_to_async(synchronous)()
