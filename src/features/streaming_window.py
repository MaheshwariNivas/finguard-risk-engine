from collections import deque


class StreamingRiskWindow:
    """Real-time 1-hour sliding window matching SQL engineered_features logic."""

    def __init__(self, window_sec: int = 3600):
        self.window_sec = window_sec
        self.history = deque()  # stores (time_elapsed_sec, amount) strictly before current second
        self.same_sec_buffer = []  # holds transactions at the current second (EXCLUDE GROUP)
        self.current_sec = None
        self.running_sum = 0.0
        self.last_tx_sec = None

    def score_and_update(self, time_elapsed_sec: int, amount: float) -> dict:
        # 1. When clock moves forward, flush previous second's buffer into history
        if self.current_sec is not None and time_elapsed_sec > self.current_sec:
            for item in self.same_sec_buffer:
                self.history.append(item)
                self.running_sum += item[1]
            self.same_sec_buffer.clear()

        self.current_sec = time_elapsed_sec

        # 2. Remove transactions older than 3,600 seconds from the left
        while self.history and (time_elapsed_sec - self.history[0][0]) > self.window_sec:
            _, old_amt = self.history.popleft()
            self.running_sum -= old_amt

        # 3. Compute exact same 5 features as SQL
        tx_count_1h = len(self.history)
        amount_mean_1h = (self.running_sum / tx_count_1h) if tx_count_1h > 0 else 0.0
        amount_diff_1h = amount - amount_mean_1h
        sec_since_last_tx = (
            999999 if self.last_tx_sec is None else (time_elapsed_sec - self.last_tx_sec)
        )
        is_rapid_burst = 1 if (sec_since_last_tx <= 2 and amount > 100.0) else 0

        # 4. Record current transaction for future rows
        self.same_sec_buffer.append((time_elapsed_sec, amount))
        self.last_tx_sec = time_elapsed_sec

        return {
            "tx_count_1h": tx_count_1h,
            "amount_mean_1h": amount_mean_1h,
            "amount_diff_1h": amount_diff_1h,
            "sec_since_last_tx": sec_since_last_tx,
            "is_rapid_burst": is_rapid_burst,
        }

