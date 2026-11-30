"""The keyframe queue's retry delay, full-queue drops and request timeout."""

from canopy_perception.keyframe_queue import KeyframeQueue


def queue(maxlen=3):
    return KeyframeQueue(maxlen, retry_delay_s=5.0, timeout_s=60.0)


def test_retried_frame_waits_out_its_delay():
    q = queue()
    q.push("a")
    q.push("b")
    frame = q.take(0.0)
    q.done()
    assert q.retry_once(frame, "a", 0.0) == "requeued"
    assert q.take(1.0) is None
    assert q.take(5.1) == "a"


def test_retry_of_a_full_queue_drops_the_retried_frame_not_the_newest():
    q = queue(2)
    q.push("a")
    frame = q.take(0.0)
    q.done()
    q.push("b")
    q.push("c")
    assert q.retry_once(frame, "a", 0.0) == "full"
    assert q.take(100.0) == "b"
    q.done()
    assert q.take(100.0) == "c"


def test_push_on_a_full_queue_drops_the_oldest():
    q = queue(2)
    q.push("a")
    q.push("b")
    assert q.push("c") is True
    assert q.take(0.0) == "b"


def test_second_failure_is_not_retried():
    q = queue()
    assert q.retry_once("a", "k", 0.0) == "requeued"
    assert q.retry_once("a", "k", 0.0) == "failed_twice"


def test_unanswered_request_expires_and_can_be_retried():
    q = queue()
    q.push("a")
    frame = q.take(0.0)
    assert q.expired(59.0) is None
    assert q.expired(61.0) == frame
    q.done()
    assert q.count == 0
    assert q.retry_once(frame, "k", 61.0) == "requeued"
    assert q.take(70.0) == "a"


def test_count_covers_the_frame_in_flight_and_clear_empties_the_queue():
    q = queue()
    q.push("a")
    q.push("b")
    q.take(0.0)
    assert q.count == 2
    q.clear()
    assert q.count == 1
    q.done()
    assert q.count == 0
