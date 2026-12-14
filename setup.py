from setuptools import Extension, find_packages, setup
import numpy


setup(
    name="resample3",
    #version="0.0.0", # Version kept in pyproject.toml
    packages=find_packages(),
    ext_modules=[
        Extension(
            "resample3.resample3C",
            ["resample3dC.c"],
            include_dirs=[numpy.get_include()],
        ),
        Extension(
            "resample3.project3dC",
            ["project3dC.c"],
            include_dirs=[numpy.get_include()],
        ),
        Extension(
            "resample3.slice3dC",
            ["slice3dC.c"],
            include_dirs=[numpy.get_include()],
        ),
        Extension(
            "resample3.compress_labels3dC",
            ["compress_labels3dC.c"],
            include_dirs=[numpy.get_include()],
        ),
        Extension(
            "resample3.isocolorize3dC",
            ["isocolorize3dC.c"],
            include_dirs=[numpy.get_include()],
        ),
    ],
)
