"""many-ocr: receipts and tickets to text on one CPU core, offline."""
from .engine import Line, Page, Reader

__version__ = "0.3.1.dev0"
__all__ = ["Line", "Page", "Reader", "read"]
_readers = {}


def read(picture, mode="fast"):
    """One call: many_ocr.read("ticket.jpg").text"""
    if mode not in _readers: _readers[mode] = Reader(mode)
    return _readers[mode].read(picture)
