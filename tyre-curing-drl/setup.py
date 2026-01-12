"""Setup script for Tyre Curing DRL package."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="tyre-curing-drl",
    version="0.1.0",
    author="Lume Software Private Limited",
    author_email="contact@lumesoftware.in",
    description="Deep Reinforcement Learning for Tyre Curing Process Optimization",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/lume-software/apollo-tyre-curing-drl",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Manufacturing",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0",
            "black>=23.0",
            "isort>=5.0",
            "flake8>=6.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "tyre-train=scripts.train:main",
            "tyre-eval=scripts.evaluate:main",
            "tyre-demo=scripts.demo:main",
        ],
    },
)
