"""Aceleración opcional: usa numba si está instalado (extra [fast]); si no, Python puro."""

try:  # pragma: no cover - depende del entorno
    from numba import njit

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f
