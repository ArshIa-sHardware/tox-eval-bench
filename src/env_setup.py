"""
Call setup_env() at the top of any script that uses ANARCI.
Adds the pip-installed hmmer binaries to PATH.
"""
import os

HMMER_BIN = "/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin"

def setup_env():
    os.environ['PATH'] = HMMER_BIN + ':' + os.environ.get('PATH', '')
