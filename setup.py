#!/usr/bin/env python3
"""
Setup script for ACI Next v2.

Install with:
    pip install .           # core dependencies only
    pip install -e .        # editable install for development
    pip install ".[dev]"    # include dev tools (lint, test, format)
    pip install ".[wandb]"  # include Weights & Biases tracking
"""
from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

# Read core requirements
requirements_path = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_path.exists():
    requirements = [
        r.strip()
        for r in requirements_path.read_text(encoding="utf-8").splitlines()
        if r.strip() and not r.startswith("#")
    ]

setup(
    name="aci",
    version="1.0.0",
    description="Artificial Cognitive Intelligence - A modular cognitive architecture language model with integrated neural cognitive modules",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="ACI Team",
    author_email="aci@example.com",
    license="MIT",
    url="https://github.com/aci/aci",
    python_requires=">=3.10",
    install_requires=requirements,
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    include_package_data=True,
    zip_safe=False,
    entry_points={
        "console_scripts": [
            "aci-train=aci.cli.train:main",
            "aci-infer=aci.cli.infer:main",
            "aci-download=aci.cli.download:main",
            "aci-export=aci.cli.export:main",
        ],
    },
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=23.0",
            "isort>=5.12",
            "flake8>=6.0",
            "mypy>=1.0",
            "pre-commit>=3.0",
        ],
        "wandb": ["wandb>=0.16"],
        "flash-attn": ["flash-attn>=2.0"],
        "deepspeed": ["deepspeed>=0.10"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
)
