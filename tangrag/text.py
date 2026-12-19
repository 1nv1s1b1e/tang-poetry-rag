"""Shared normalization for search and line lookup."""
import re

try:
    from opencc import OpenCC
    _convert = OpenCC('t2s').convert
except ImportError:
    raise RuntimeError('Install requirements.txt; see README')

def norm(text):
    return re.sub(r'[^\u3400-\u9fffA-Za-z0-9]', '', _convert(text)).lower()
