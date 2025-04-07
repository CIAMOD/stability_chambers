from setuptools import setup, find_packages

setup(
    name="alpha_chamber",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "matplotlib",
        "networkx",
        "tqdm",
        "scipy",
        "pypoman",
        "pandas"
    ],
    entry_points={
        "console_scripts": [
            "my_package_cli = my_package.cli:main",
        ],
    },
    author="Sergio Herreros Perez",
    description="A package to explore chamber structures via random alpha matrices",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/yourrepo",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
