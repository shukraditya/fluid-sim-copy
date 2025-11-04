# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a GPU-accelerated fluid simulation implementation based on the paper "Real-Time Fluid Dynamics for Games" by Jos Stam. The simulation uses CUDA through Numba for high-performance computation and Pygame for real-time visualization.

**Requirements**: A CUDA-capable GPU with CUDA development tools installed. The simulation will not work without GPU support.

## Development Setup

### Environment Setup
```bash
# Create and activate virtual environment
make venv
source ./activate
```

This creates a Python virtual environment in `.venv/` with all dependencies installed and creates a symlink `activate` for easy access.

### Running the Simulation
```bash
fluid-sim
```

This runs the main simulation with interactive mouse controls for adding fluid density and velocity.

## Build System & Commands

The project uses a Makefile for common development tasks:

### Core Development Commands
- `make venv` - Create virtual environment with dependencies
- `make install` - Install package to active Python environment
- `make clean-venv` - Remove virtual environment and artifacts

### Code Quality
- `make lint` - Check code style with flake8 (Google docstring convention)
- `make style` - Auto-format code with yapf (PEP8 style)
- `make check-style` - Test style consistency without modifying files
- `make check-types` - Run static type checking with mypy
- `make show-types` - Open mypy report in browser

### Documentation
- `make docs` - Generate Sphinx HTML documentation with API docs
- `make view-docs` - Generate and open documentation in browser
- `make clean-docs` - Remove generated documentation files

## Code Architecture

### Core Components

**`fluid_sim/fluid.py`** - Main `Fluid` class implementing the simulation engine:
- Manages density and velocity fields as NumPy arrays
- Uses CUDA device arrays for GPU computation (`_prev_density`, `_prev_vel_x`, `_prev_vel_y`)
- Key methods: `step()` (full simulation step), `add_density()`, `add_velocity()`
- Performance bottleneck: GPU↔CPU memory transfers each frame

**`fluid_sim/fluid_utils.py`** - CUDA kernels for fluid dynamics computations:
- `diffuse()` - Spreads fluid values to adjacent cells using Gauss-Seidel relaxation
- `advect()` - Moves fluid based on velocity field using semi-Lagrangian advection
- `project()` - Enforces mass conservation in velocity field
- Helper functions: `IX()` for 2D→1D indexing, `set_bnd()` for boundary conditions

**`fluid_sim/main.py`** - Pygame-based interactive visualization:
- 600x600 pixel simulation grid
- Mouse interaction adds density and velocity
- Real-time rendering with FPS display

### GPU Architecture Pattern

The simulation follows a hybrid CPU/GPU pattern:
1. **Host arrays**: `density`, `vel_x`, `vel_y` (frequently accessed for visualization)
2. **Device arrays**: `_prev_density`, `_prev_vel_x`, `_prev_vel_y` (persistent GPU memory)
3. **Memory transfers**: Copy current state to GPU → compute → copy back to CPU

### Simulation Algorithm

Each `step()` performs:
1. **Velocity step**: Diffusion → projection → advection → projection
2. **Density step**: Diffusion → advection

This implements the stable fluid algorithm from Stam's paper with GPU acceleration.

## Configuration

### Code Style
- **Line length**: 100 characters (flake8, yapf)
- **Style guide**: PEP8 with Google docstring convention
- **Type checking**: mypy with `--ignore-missing-imports`

### Dependencies
- **Core**: numpy, numba (CUDA), pygame
- **Development**: flake8, yapf, sphinx, mypy, lxml

## Performance Notes

- Simulation achieves ~25x speedup over CPU implementation
- Main bottleneck: GPU↔CPU memory transfers for visualization
- Grid size directly impacts performance (currently 600²)
- CUDA kernel parameters: 32×4 threads per block, 100 blocks per grid

## File Structure

```
fluid_sim/
├── __init__.py     # Package metadata
├── main.py         # Pygame visualization and entry point
├── fluid.py        # Main Fluid simulation class
└── fluid_utils.py  # CUDA kernels and utility functions
```

The simulation can be used as either a standalone application (`fluid-sim` command) or imported as a library (`from fluid_sim.fluid import Fluid`).