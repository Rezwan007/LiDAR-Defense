# KITTI Tracking Data Preparation
KITTI Tracking data is licensed under CC-BY-NC-SA 3.0 and is not redistributed here.
Download `data_tracking_velodyne.zip`, `data_tracking_oxts.zip`, `data_tracking_calib.zip`, and `data_tracking_label_2.zip` from [https://www.cvlibs.net/datasets/kitti/eval_tracking.php](https://www.cvlibs.net/datasets/kitti/eval_tracking.php).

## Sequence-Disjoint Splits
- **Gate Training:** `0004`, `0007`
- **Threshold Calibration:** `0005`, `0010`
- **Held-Out Evaluation (`1,515` consecutive frames):** `0009`, `0011`, `0018`
- **PointPillars Detector Training (`epoch_20.pth`):** `0001`, `0004`, `0005`, `0007`, `0010`
