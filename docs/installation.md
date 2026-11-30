---
icon: lucide/download
---

# Installation

MeanFlux needs Python 3.11 or newer and PyTorch 2.2 or newer. PyTorch is
its only runtime dependency.

!!! warning "The PyPI release is a placeholder"

    Version 0.0.1 on PyPI reserves the project name and contains no
    functionality. This site documents the development version, so install
    MeanFlux from a clone of the repository as shown below.

## 1. Create a virtual environment

=== "Windows (PowerShell)"

    ```powershell
    git clone https://github.com/navidsharifi/meanflux.git
    cd meanflux
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    ```

=== "Linux and macOS"

    ```bash
    git clone https://github.com/navidsharifi/meanflux.git
    cd meanflux
    python -m venv .venv
    source .venv/bin/activate
    ```

## 2. Install PyTorch

Install PyTorch first, so that you choose the build that matches your
hardware. The [PyTorch selector](https://pytorch.org/get-started/locally/)
lists the command for every platform and CUDA version.

=== "NVIDIA GPU (CUDA 13.2)"

    ```bash
    pip install torch --index-url https://download.pytorch.org/whl/cu132
    ```

=== "CPU only"

    ```bash
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    ```

## 3. Install MeanFlux

```bash
pip install -e .
```

Contributors install the development and documentation tools as well.

```bash
pip install -e ".[dev,docs]"
```

## 4. Check the installation

```bash
python -c "import meanflux, torch; print(meanflux.__version__, torch.cuda.is_available())"
```

The command prints the MeanFlux version, followed by `True` when PyTorch
can see a CUDA device.
