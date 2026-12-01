from enum import Enum


class Constants36(Enum):
    # Вариант 8, приложение Б. Не смешивать с параметрами интегралов.
    mu = 250
    lambda0 = 2000
    a = 3
    b = 2


# Параметры эксперимента, выбранные по примеру из п. 3.6.
DURATION = 86400.0
TIME_DELTA = 0.002
DELAY = 0.01
DAILY_AMPLITUDE = 0.2
SPIKE_AMPLITUDE = 0.5
SPIKE_START = 43200.0
SPIKE_END = 43800.0
GRADIENT_STEPS = (1e-4, 1e-2)
GRADIENT_TOLERANCE = 1e-6
# Масштабы координат спуска z = (u0 / 0.01, k / 1000).
# Без нормировки изменение затрат по k намного слабее, чем по u0.
OPTIMIZATION_SCALES = (0.01, 1000.0)
OPTIMIZATION_STEP = 10.0
MAX_ITERATIONS = 100
