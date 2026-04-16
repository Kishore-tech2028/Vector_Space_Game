# Linear Algebra Space Game

A modular Python prototype for a 3D space game that demonstrates linear algebra concepts:

- vectors, matrices, translations, rotations, scaling
- camera inverses and Gram-Schmidt orthonormalization
- LU decomposition for linear solves
- projections and perspective rendering
- eigenvalue checks for stability
- chaos-game nebula generation
- SVD-based texture compression demo
- PCA-style feature reduction utilities
- Colley matrix ranking for pilot leaderboards
- positive-definite matrix checks for physics stability
- bot battles with null-space based evasion from enemy navigation vectors

## Requirements

- Python 3.10+
- `numpy`
- `pygame-ce`
- `scipy`

## Run

```bash
python main.py
```

## Optional C++ Engine Backend

The project now supports an optional C++ backend (`cpp_engine`) for simulation and projection hot paths.
The linear algebra/math module in `game/math3d.py` remains Python as requested.

Build the C++ extension:

```bash
pip install -r requirements.txt
pip install setuptools
python setup.py build_ext --inplace
```

Then run normally:

```bash
python main.py
```

If the C++ extension is not built, the game automatically falls back to the original Python implementation.

## Controls

- `W` / `S`: thrust forward/back
- `A` / `D`: yaw left/right
- `Q` / `E`: roll left/right
- `Arrow Up` / `Arrow Down`: pitch up/down
- `Space`: boost
- `F`: fire
- `R`: reset ship
- `Esc`: quit
