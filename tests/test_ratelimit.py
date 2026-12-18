from emo.ratelimit import RateLimiter


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_blocks_after_max_calls_within_window():
    clock = Clock()
    rl = RateLimiter(max_calls=3, window_s=60, clock=clock)
    assert [rl.allow("a") for _ in range(4)] == [True, True, True, False]


def test_window_expires():
    clock = Clock()
    rl = RateLimiter(max_calls=1, window_s=60, clock=clock)
    assert rl.allow("a")
    assert not rl.allow("a")
    clock.t = 61
    assert rl.allow("a")


def test_keys_are_independent():
    rl = RateLimiter(max_calls=1, window_s=60, clock=Clock())
    assert rl.allow("a") and rl.allow("b")
    assert not rl.allow("a")


def test_memory_is_bounded_by_max_keys():
    clock = Clock()
    rl = RateLimiter(max_calls=1, window_s=60, clock=clock, max_keys=5)
    for i in range(50):
        rl.allow(f"ip{i}")
    assert rl.tracked_keys() <= 5
