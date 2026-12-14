"""The models in the tests are small. With many threads they mostly wait for each other."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
