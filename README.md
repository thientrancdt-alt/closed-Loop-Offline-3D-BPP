# Closed-Loop Offline 3D Bin Packing

Simulation video: [SIMULATION_OFFLINE_3D_BPP.mp4 (v1.0.0 Release)](https://github.com/thientrancdt-alt/closed-Loop-Offline-3D-BPP/releases/tag/v1.0.0)

## Setup

```bash
pip install -r requirements.txt
```

## CLI

```bash
python closed_loop_3dbpp.py train --out runs/discrete_1ori_s42 --rot 1 --seed 42
python closed_loop_3dbpp.py train --out runs/discrete_2ori_s42 --rot 2 --seed 42
python closed_loop_3dbpp.py train --out runs/discrete_6ori_s42 --rot 6 --seed 42
python closed_loop_3dbpp.py train --out runs/continuous_1ori_s42 --continuous --rot 1 --seed 42
python closed_loop_3dbpp.py train --out runs/continuous_2ori_s42 --continuous --rot 2 --seed 42
python closed_loop_3dbpp.py train --out runs/continuous_6ori_s42 --continuous --rot 6 --seed 42

python closed_loop_3dbpp.py eval --checkpoint runs/discrete_1ori_s42/best.pth
python closed_loop_3dbpp.py eval --checkpoint runs/continuous_1ori_s42/best.pth
python closed_loop_3dbpp.py latency --checkpoint runs/discrete_1ori_s42/best.pth --n 200
python closed_loop_3dbpp.py demo --checkpoint runs/discrete_1ori_s42/best.pth --n 70
```

## Python

```python
from closed_loop_3dbpp import Config, ClosedLoopPacker, FastNumpyPacker, generate_orders, verify_placements

cfg = Config(rot_mode=1, continuous=False, seed=42)
model = ClosedLoopPacker(cfg)
model.eval()

packer = FastNumpyPacker(model)
order = generate_orders(1, 70, cfg.continuous, seed=42)[0]
metrics, placements = packer.pack(order)
violations = verify_placements(placements, order, cfg)
```

## Simulation Video

Download `SIMULATION_OFFLINE_3D_BPP.mp4` (321 MB) from the [v1.0.0 Release](https://github.com/thientrancdt-alt/closed-Loop-Offline-3D-BPP/releases/tag/v1.0.0) ([direct download](https://github.com/thientrancdt-alt/closed-Loop-Offline-3D-BPP/releases/download/v1.0.0/SIMULATION_OFFLINE_3D_BPP.mp4)).
