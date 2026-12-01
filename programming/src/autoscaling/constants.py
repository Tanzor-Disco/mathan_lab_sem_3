from enum import Enum


class Constants351(Enum):
    mu = 250
    _lambda = 2000
    c = 9


class Constants352(Enum):
    mu = Constants351.mu.value
    _lambda = Constants351._lambda.value
    c = Constants351.c.value


class Constants353(Enum):
    mu = Constants351.mu.value
    _lambda = Constants351._lambda.value


class Constants354(Enum):
    mu = Constants351.mu.value
    _lambda = Constants351._lambda.value


class Constants355(Enum):
    _lambda = Constants351._lambda.value
    mu1 = Constants351.mu.value
    mu2 = 300
    a = 3
    b = 2


class Constants36(Enum):
    mu = Constants351.mu.value
    lambda0 = Constants351._lambda.value
    a = Constants355.a.value
    b = Constants355.b.value
