# install_packages.py
import subprocess
import sys

packages = ["torch", "nltk", "pandas", "numpy", "scikit-learn", "matplotlib"]
subprocess.check_call ([sys.executable, "-m", "pip", "install", *packages])