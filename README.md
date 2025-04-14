<div align='center'> <h1> MeshPyElastica </h1> </div>

MeshPyElastica is an *open-source* project for simulating Cosserat rods interacting with 3D triangular mesh based environments and objects, and is an extension of [PyElastica](https://github.com/GazzolaLab/PyElastica).

![sand_and_gravel](https://github.com/user-attachments/assets/29e71521-7cf7-492a-8251-fbb1b2986c37)
![stomach](https://github.com/user-attachments/assets/8e1d4c9c-e3be-4449-a7fb-2457796c6a22)

Visit [cosseratrods.org](https://www.cosseratrods.org/) to learn more about Elastica and Cosserat rod theory.

## Installation
1. Clone!

First **create the fork repository and clone** to your local machine.

2. Virtual python workspace: `conda`, `pyenv`, or `venv`.

We recommend using python version above 3.10.0.

```bash
conda create --name mesh-pyelastica
conda activate mesh-pyelastica
conda install python==3.10
```

3. Setup [`poetry`](https://python-poetry.org) and `dependencies`!

```bash
make poetry-download
make install
make pre-commit-install
```

If you are planning to contribute to the examples,
extra dependencies can be installed using `make install_examples_dependencies`.

For plotting videos, ffmpeg has to be installed:
```bash
$ conda install -c conda-forge ffmpeg
```
