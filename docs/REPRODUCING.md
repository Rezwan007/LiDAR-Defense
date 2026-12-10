# Reproducing TEMPEST Results
1. Install dependencies: `pip install -r requirements.txt`
2. Prepare KITTI Tracking sequences following `docs/DATA.md` and generate ego-poses via `code/pipeline.py::oxts_to_poses`.
3. Drop `code/evaluate.py` and `code/process.py` into `zhulf0804/PointPillars` to guard against empty-GT frames.
4. Load any multi-seed gate checkpoint (`checkpoints/gate_full_seed{0,1,2}.pt`) via `code/tempest.py::TempestGate` to reproduce `results/test_sweep_final.json` and `results/test_c3_fixed_final.json`.
