"""The detector's keyframe queue: waiting frames, the one in flight, and retries."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Hashable


class KeyframeQueue:
    """Frames wait oldest first, those something waits for before the others; one is in flight at a
    time; a failed one is retried once.

    Time is passed in (seconds, any monotonic clock) so the logic runs without ROS.
    """

    def __init__(self, maxlen: int, retry_delay_s: float, timeout_s: float) -> None:
        self._urgent = deque()
        self._waiting = deque()
        self._maxlen = maxlen
        self._retry_delay_s = retry_delay_s
        self._timeout_s = timeout_s
        self._not_before = {}
        self._retried = set()
        self.in_flight = None
        self._sent_at = 0.0

    def __len__(self) -> int:
        return len(self._urgent) + len(self._waiting)

    @property
    def count(self) -> int:
        """Frames waiting plus the one being segmented."""
        return len(self) + (self.in_flight is not None)

    def push(self, frame: object, *, urgent: bool = False) -> bool:
        """Add a new frame, before those not urgent if it is; returns True when the oldest waiting
        one was dropped for it, one nothing waits for if there is any."""
        full = len(self) >= self._maxlen
        if full:
            self._drop((self._waiting or self._urgent).popleft())
        (self._urgent if urgent else self._waiting).append(frame)
        return full

    def clear(self) -> None:
        self._urgent.clear()
        self._waiting.clear()
        self._not_before.clear()

    def take(self, now: float) -> object | None:
        """Start the first waiting frame once its retry delay is over; None when none is due."""
        for queue in (self._urgent, self._waiting):
            if queue and self._not_before.get(id(queue[0]), 0.0) <= now:
                self.in_flight = queue.popleft()
                self._not_before.pop(id(self.in_flight), None)
                self._sent_at = now
                return self.in_flight
        return None

    def done(self) -> None:
        self.in_flight = None

    def expired(self, now: float) -> object | None:
        """The frame in flight if its answer is overdue, else None."""
        if self.in_flight is not None and now - self._sent_at > self._timeout_s:
            return self.in_flight
        return None

    def requeue(self, frame: object, now: float, *, urgent: bool = False) -> bool:
        """Put a frame back at the front of its kind, to be taken after the retry delay.

        Returns False when the queue is full: the retried frame is the oldest, so it is the one
        dropped.
        """
        if len(self) >= self._maxlen:
            return False
        self._not_before[id(frame)] = now + self._retry_delay_s
        (self._urgent if urgent else self._waiting).appendleft(frame)
        return True

    def retry_once(self, frame: object, key: Hashable, now: float, *, urgent: bool = False) -> str:
        """Requeue a frame that failed, unless its key already had its retry.

        Returns "requeued", "failed_twice" or "full".
        """
        if key in self._retried:
            return "failed_twice"
        if len(self._retried) > 1024:
            self._retried.clear()
        self._retried.add(key)
        return "requeued" if self.requeue(frame, now, urgent=urgent) else "full"

    def _drop(self, frame: object) -> None:
        self._not_before.pop(id(frame), None)
