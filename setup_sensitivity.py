"""Build the optional arithmetic extension: python setup_sensitivity.py build_ext --inplace."""
from setuptools import Extension, setup
from Cython.Build import cythonize
import numpy as np

extensions = [Extension("GWSamplegen._metric." + name, ["GWSamplegen/_metric/" + name + ".pyx"], include_dirs=[np.get_include()], extra_compile_args=["-O3", "-ffp-contract=off"]) for name in ("_dual", "_jet")]
setup(name="seobnr-sensitivity-arithmetic", ext_modules=cythonize(extensions, compiler_directives={"language_level": 3}))
