"""
oppipe/settings.py  --  read op_pipeline/settings.py
====================================================
The settings live in the plain Python file op_pipeline/settings.py.
Another settings file can be used with the environment variable OPPIPE_SETTINGS.
"""

import os
import importlib.util

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_FILE = os.environ.get("OPPIPE_SETTINGS", os.path.join(ROOT, "settings.py"))
ROLES_ALLOWED = ("chain_segment", "sheet", "junction")


def _load(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"settings file not found: {path}")
    spec = importlib.util.spec_from_file_location("op_pipeline_user_settings", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Settings:
    def __init__(self, path=SETTINGS_FILE):
        self.path = path
        self.m = _load(path)
        self._check()

    # ---- helpers ----
    def _get(self, name, default=None):
        if hasattr(self.m, name):
            return getattr(self.m, name)
        if default is None:
            raise KeyError(f"{name} is missing in {self.path}")
        return default

    def path_of(self, value):
        """Resolve a path relative to the op_pipeline folder."""
        value = os.path.expanduser(str(value).strip())
        return os.path.normpath(value if os.path.isabs(value) else os.path.join(ROOT, value))

    def _check(self):
        """Catch typing mistakes early, with a clear message."""
        refs = self._get("REFERENCES")
        if not isinstance(refs, dict) or not refs:
            raise ValueError("REFERENCES must be a dict like {'sheet': {'trajectory': ..., 'frames': ...}}")
        for name, block in refs.items():
            if not isinstance(block, dict) or "trajectory" not in block:
                raise ValueError(f"REFERENCES['{name}'] needs a 'trajectory' entry")
        roles = self._get("CLUSTER_ROLES")
        if not isinstance(roles, dict):
            raise ValueError("CLUSTER_ROLES must be a dict like {'c0': 'chain_segment', ...}")
        bad = set(roles.values()) - set(ROLES_ALLOWED)
        if bad:
            raise ValueError(f"CLUSTER_ROLES: unknown role(s) {sorted(bad)}; use {list(ROLES_ALLOWED)}")
        if self.number_format not in ("fortran", "full"):
            raise ValueError('NUMBER_FORMAT must be "fortran" or "full"')

    # ---- general ----
    @property
    def cr_type(self):
        return int(self._get("CR_TYPE"))

    @property
    def rcut(self):
        return float(self._get("RCUT"))

    @property
    def number_format(self):
        return str(self._get("NUMBER_FORMAT", "fortran")).lower()

    # ---- section 1 ----
    def references(self):
        """[(name, trajectory path, frames), ...] in the order written in settings.py."""
        return [(name, self.path_of(b["trajectory"]), str(b.get("frames", "all")))
                for name, b in self._get("REFERENCES").items()]

    # ---- section 2 ----
    @property
    def init_k(self):
        return int(self._get("INIT_K", 6))

    @property
    def k_final(self):
        v = self._get("K_FINAL", "auto")
        return None if str(v).lower() == "auto" else int(v)

    @property
    def entropy_tol(self):
        return float(self._get("ENTROPY_TOL", 0.001))

    # ---- section 3 ----
    @property
    def model(self):
        return self.path_of(self._get("MODEL"))

    @property
    def cluster_roles(self):
        return {str(k): str(v) for k, v in self._get("CLUSTER_ROLES").items()}

    @property
    def test_frames(self):
        return str(self._get("TEST_FRAMES", "all"))

    @property
    def gas_onset(self):
        return bool(self._get("GAS_ONSET", True))
