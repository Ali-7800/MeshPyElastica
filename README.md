<div align="center">

# MeshPyElastica

**MeshPyElastica** is an **open-source** extension of [PyElastica](https://github.com/GazzolaLab/PyElastica) for simulating **Cosserat rods** interacting with **3D triangular mesh-based environments and rigid bodies**.

</div>

<p align="center">
  <img src="https://github.com/user-attachments/assets/29e71521-7cf7-492a-8251-fbb1b2986c37" width="48%">
  <img src="https://github.com/user-attachments/assets/8e1d4c9c-e3be-4449-a7fb-2457796c6a22" width="48%">
</p>

Learn more about Cosserat rod theory and the Elastica framework at **https://www.cosseratrods.org/**.

# Installation

## Prerequisites

MeshPyElastica uses **uv** for dependency management.

Install **uv** by following the official installation guide:

https://docs.astral.sh/uv/getting-started/installation/

## Rendering the Examples

The provided examples use **SVT** for visualization and rendering:

https://github.com/Ali-7800/SVT

To render the examples, install the following external programs.

### POV-Ray

SVT generates POV-Ray scene files and invokes `povray` to render each frame. Install POV-Ray and ensure it is available on your system `PATH`.

| Platform | Installation |
|----------|--------------|
| Debian / Ubuntu | `sudo apt install povray` |
| macOS | `brew install povray` |
| Windows | Download from https://www.povray.org/download/ |

> Any POV-Ray version **3.6 or newer** is supported.

### FFmpeg

After rendering individual frames, SVT uses FFmpeg to assemble them into a video. Install FFmpeg and ensure it is available on your system `PATH`.

| Platform | Installation |
|----------|--------------|
| Debian / Ubuntu | `sudo apt install ffmpeg` |
| macOS | `brew install ffmpeg` |
| Windows | Download from https://ffmpeg.org/download.html or https://www.gyan.dev/ffmpeg/builds/ and add the `bin` directory to your `PATH`. |

You are also free to modify the examples to use your preferred visualization or rendering software.

# Installation

Clone the repository and install all dependencies:

```bash
git clone https://github.com/Ali-7800/MeshPyElastica.git
cd MeshPyElastica
uv sync --extra render
```

This creates a local `.venv` managed by **uv** and installs MeshPyElastica together with all required dependencies, and SVT for rendering the examples. Leave out `--extra render` to install without SVT. The simulations then work, but the `Scene` classes, such as `SceneRod`, can't be used.

> Install SVT from its repository, as above. The package named `svt` on PyPI is a different project.

Run scripts using:

```bash
uv run python my_script.py
```

# License

**TBD**