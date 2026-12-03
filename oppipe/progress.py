"""
progress.py  --  progress bars (tqdm).  If tqdm is not installed, the code still
runs, just without bars (install it with:  pip install tqdm).
"""

try:
    from tqdm import tqdm as _tqdm

    def bar(iterable=None, **kw):
        kw.setdefault("dynamic_ncols", True)
        kw.setdefault("mininterval", 0.5)
        return _tqdm(iterable, **kw)

    def note(msg):
        """print() that does not break a running bar."""
        _tqdm.write(msg)

except ImportError:                      # pragma: no cover
    class _NoBar:
        def __init__(self, iterable=None, **kw):
            self.it = iterable

        def __iter__(self):
            return iter(self.it if self.it is not None else [])

        def update(self, n=1):
            pass

        def set_postfix_str(self, s):
            pass

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def bar(iterable=None, **kw):
        return _NoBar(iterable, **kw)

    def note(msg):
        print(msg)
