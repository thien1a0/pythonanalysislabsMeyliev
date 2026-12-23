from setuptools import Extension, setup
from Cython.Build import cythonize

setup(
    name="cython_sum",
    ext_modules=cythonize([Extension("cython_sum", ["cython_sum.pyx"])], language_level=3),
)
