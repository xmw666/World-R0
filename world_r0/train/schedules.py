"""Training-step schedules (context-λ warmup, EMA momentum)."""


class LambdaLinearWarmupHold:
    def __init__(
        self,
        lambda_value: float = 0.5,
        start_step: int = 15_000,
        end_step: int = 30_000,
        floor: float = 0.0,
    ):
        self.lambda_value = float(lambda_value)
        self.start_step = int(start_step)
        self.end_step = int(end_step)
        self.floor = float(floor)

    def value(self, step: int) -> float:
        if step <= self.start_step:
            return self.floor
        if step >= self.end_step:
            return self.lambda_value
        alpha = (step - self.start_step) / max(self.end_step - self.start_step, 1)
        return self.floor + (self.lambda_value - self.floor) * alpha


def ema_momentum(step: int, start: float, end: float, train_steps: int) -> float:
    if train_steps <= 1:
        return float(end)
    t = min(max(int(step), 0), int(train_steps) - 1) / float(train_steps - 1)
    return float(start) + (float(end) - float(start)) * t
