"""Ngarkuesi i kodit zyrtar te ESA-s, pa e ndryshuar ate.

Gjate importit perdoret perkohesisht folderi kryesor i projektit,
sepse kodi zyrtar e lexon rovers.txt me nje rruge relative.
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFICIAL_DIR = os.path.join(ROOT, "vendor", "original")
ROVERS_PATH = os.path.join(
    ROOT, "data", "spoc2", "constellations", "rovers.txt"
)

_module = None


def load_official_module():
    """Kthen modulin zyrtar, duke e ngarkuar vetem nje here."""
    global _module

    if _module is None:
        try:
            import pykep
        except ImportError:
            fallback = os.path.join(ROOT, "vendor", "compat_fallback")
            if fallback not in sys.path:
                sys.path.insert(0, fallback)

        import matplotlib
        matplotlib.use("Agg")

        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            spec = importlib.util.spec_from_file_location(
                "constellations_udp_official",
                os.path.join(OFFICIAL_DIR, "constellations_udp.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            os.chdir(cwd)

        _module = mod

    return _module


def official_udp():
    """Kthen instancen e problemit zyrtar."""
    return load_official_module().udp


def official_score(points):
    """Kthen rezultatin zyrtar: -HV * 10000. Kerkohet pygmo."""
    return load_official_module().combine_scores(points)