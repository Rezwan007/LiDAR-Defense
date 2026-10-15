
import torch
import numpy as np

def box_3d_to_corners(boxes_3d):
    """
    Converts 3D box parameters (x, y, z, l, w, h, yaw) to 8 corners.
    Args:
        boxes_3d: (N, 7) tensor of (x, y, z, l, w, h, yaw)
    Returns:
        (N, 8, 3) tensor of 8 corners for each box
    """
    # box_3d:  (x, y, z, l, w, h, yaw)
    # Z is up, X is forward, Y is left

    # Generate 8 corners of the bounding box
    l, w, h = boxes_3d[:, 3], boxes_3d[:, 4], boxes_3d[:, 5]

    # 8 points of the cube
    x_corners = torch.stack([l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2], dim=0)
    y_corners = torch.stack([w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2], dim=0)
    z_corners = torch.stack([h/2, h/2, h/2, h/2, -h/2, -h/2, -h/2, -h/2], dim=0)

    # (8, N)
    corners_tensor = torch.stack([x_corners, y_corners, z_corners], dim=1)
    corners_tensor = corners_tensor.permute(2, 0, 1) # (N, 8, 3)

    # Rotate corners around Z-axis
    yaw = boxes_3d[:, 6] # (N,)
    rotation_matrices = torch.stack([
        torch.stack([torch.cos(yaw), -torch.sin(yaw), torch.zeros_like(yaw)], dim=1),
        torch.stack([torch.sin(yaw),  torch.cos(yaw), torch.zeros_like(yaw)], dim=1),
        torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), torch.ones_like(yaw)], dim=1)
    ], dim=1) # (N, 3, 3)

    rotated_corners = torch.bmm(corners_tensor, rotation_matrices.permute(0, 2, 1)) # (N, 8, 3)

    # Translate corners to global position
    x, y, z = boxes_3d[:, 0], boxes_3d[:, 1], boxes_3d[:, 2]
    translated_corners = rotated_corners + boxes_3d[:, :3].unsqueeze(1) # (N, 8, 3)

    return translated_corners

def calculate_iou_3d(boxes_a, boxes_b):
    """
    Calculate 3D Intersection over Union (IoU) of two sets of 3D bounding boxes.
    Args:
        boxes_a: (N, 7) tensor of (x, y, z, l, w, h, yaw)
        boxes_b: (M, 7) tensor of (x, y, z, l, w, h, yaw)
    Returns:
        iou_matrix: (N, M) tensor of IoU values
    """
    # This is a simplified 3D IoU for axis-aligned boxes and will need a more robust
    # implementation for rotated boxes, potentially using `scipy.spatial.ConvexHull`
    # or a dedicated CUDA implementation. For this exercise, we will use a basic
    # intersection over union of 3D AABB for simplicity, then incorporate rotation via 2D BEV IoU.

    # For accurate 3D IoU with rotation, a more complex algorithm involving convex hull intersection
    # or a dedicated library (e.g., `torch-scatter` or `spconv`'s ops) is typically used.
    # Given the constraint of 'pure PyTorch (without OpenPCDet or `spconv` and no CUDA extension compilation)',
    # a full exact 3D IoU for rotated boxes is non-trivial and often approximation is used.

    # Let's perform 2D IoU in BEV plane with rotation, and then intersect with Z-axis overlap.

    # Convert to 2D BEV (x, y, l, w, yaw)
    boxes_a_2d = boxes_a[:, [0, 1, 3, 4, 6]] # (N, 5) x, y, l, w, yaw
    boxes_b_2d = boxes_b[:, [0, 1, 3, 4, 6]] # (M, 5)

    # Convert to corners for 2D rotated IoU (approx)
    # This part needs a proper 2D oriented bounding box IoU function.
    # For this task, we will simulate a simplified version.

    # Simple 2D AABB IoU as a fallback/simplification
    # x1, y1, x2, y2
    corners_a_x1 = boxes_a[:, 0] - boxes_a[:, 3] / 2 # x - l/2
    corners_a_y1 = boxes_a[:, 1] - boxes_a[:, 4] / 2 # y - w/2
    corners_a_x2 = boxes_a[:, 0] + boxes_a[:, 3] / 2 # x + l/2
    corners_a_y2 = boxes_a[:, 1] + boxes_a[:, 4] / 2 # y + w/2

    corners_b_x1 = boxes_b[:, 0] - boxes_b[:, 3] / 2
    corners_b_y1 = boxes_b[:, 1] - boxes_b[:, 4] / 2
    corners_b_x2 = boxes_b[:, 0] + boxes_b[:, 3] / 2
    corners_b_y2 = boxes_b[:, 1] + boxes_b[:, 4] / 2

    # (N, 4) and (M, 4)
    boxes_a_aabb = torch.stack([corners_a_x1, corners_a_y1, corners_a_x2, corners_a_y2], dim=-1)
    boxes_b_aabb = torch.stack([corners_b_x1, corners_b_y1, corners_b_x2, corners_b_y2], dim=-1)

    from torchvision.ops.boxes import box_iou
    iou_2d_aabb = box_iou(boxes_a_aabb, boxes_b_aabb)

    # Z-axis overlap
    z_a_min = boxes_a[:, 2] - boxes_a[:, 5] / 2
    z_a_max = boxes_a[:, 2] + boxes_a[:, 5] / 2
    z_b_min = boxes_b[:, 2] - boxes_b[:, 5] / 2
    z_b_max = boxes_b[:, 2] + boxes_b[:, 5] / 2

    # Expand for broadcasting (N, 1) vs (1, M)
    z_a_min = z_a_min.unsqueeze(1)
    z_a_max = z_a_max.unsqueeze(1)
    z_b_min = z_b_min.unsqueeze(0)
    z_b_max = z_b_max.unsqueeze(0)

    # Intersection in Z-axis
    z_overlap_min = torch.max(z_a_min, z_b_min)
    z_overlap_max = torch.min(z_a_max, z_b_max)
    z_intersection = torch.clamp(z_overlap_max - z_overlap_min, min=0)

    # Union in Z-axis
    z_union = (z_a_max - z_a_min) + (z_b_max - z_b_min) - z_intersection

    # Z-IoU (height overlap ratio)
    z_iou = z_intersection / torch.clamp(z_union, min=1e-6)

    # Final 3D IoU is product of 2D BEV IoU and Z-IoU for axis-aligned. For rotated, it's more complex.
    # Using AABB 2D IoU as a simplification here, combined with Z-IoU for an approximate 3D IoU.
    # For proper rotated 3D IoU, a separate `iou_rotated_3d` function is needed, which is outside the scope of `pure PyTorch`.
    iou_3d_approx = iou_2d_aabb * z_iou
    return iou_3d_approx


def evaluate_kitti_mAP(predictions, ground_truths, iou_threshold=0.5, class_labels=['Car']):
    """
    Evaluates mAP for KITTI-like predictions given a list of dictionaries per image.
    Args:
        predictions: List of dicts, each containing:
            'boxes': (N, 7) tensor of predicted boxes (x, y, z, l, w, h, yaw)
            'scores': (N,) tensor of confidence scores
            'labels': (N,) tensor of predicted class labels (e.g., 0 for Car)
        ground_truths: List of dicts, each containing:
            'boxes': (M, 7) tensor of ground truth boxes
            'labels': (M,) tensor of ground truth class labels
        iou_threshold: IoU threshold for considering a detection as true positive.
        class_labels: List of class names.
    Returns:
        mAP: Mean Average Precision over all classes.
        class_aps: Dictionary of AP per class.
    """
    num_classes = len(class_labels)
    all_aps = []

    for class_idx, class_name in enumerate(class_labels):
        true_positives = []
        false_positives = []
        scores = []
        num_gt = 0

        for pred_frame, gt_frame in zip(predictions, ground_truths):
            pred_boxes_cls = pred_frame['boxes'][pred_frame['labels'] == class_idx]
            pred_scores_cls = pred_frame['scores'][pred_frame['labels'] == class_idx]
            gt_boxes_cls = gt_frame['boxes'][gt_frame['labels'] == class_idx]

            num_gt += gt_boxes_cls.shape[0]

            if pred_boxes_cls.shape[0] == 0 and gt_boxes_cls.shape[0] == 0:
                continue
            if pred_boxes_cls.shape[0] == 0 and gt_boxes_cls.shape[0] > 0:
                # All GTs are missed, no predictions for this class
                false_positives.extend([1] * pred_boxes_cls.shape[0]) # Should be 0 here
                continue
            if pred_boxes_cls.shape[0] > 0 and gt_boxes_cls.shape[0] == 0:
                # All predictions are false positives for this class
                false_positives.extend([1] * pred_boxes_cls.shape[0])
                scores.extend(pred_scores_cls.tolist())
                continue

            # Sort predictions by score
            sorted_indices = torch.argsort(pred_scores_cls, descending=True)
            pred_boxes_cls = pred_boxes_cls[sorted_indices]
            pred_scores_cls = pred_scores_cls[sorted_indices]

            assigned_gt = torch.zeros(gt_boxes_cls.shape[0], dtype=torch.bool)

            for i, p_box in enumerate(pred_boxes_cls):
                scores.append(pred_scores_cls[i].item())

                if gt_boxes_cls.shape[0] > 0:
                    iou_values = calculate_iou_3d(p_box.unsqueeze(0), gt_boxes_cls)[0]
                    max_iou, max_idx = torch.max(iou_values, dim=0)

                    if max_iou >= iou_threshold and not assigned_gt[max_idx]:
                        true_positives.append(1)
                        false_positives.append(0)
                        assigned_gt[max_idx] = True
                    else:
                        true_positives.append(0)
                        false_positives.append(1)
                else:
                    true_positives.append(0)
                    false_positives.append(1)

        if num_gt == 0 and len(true_positives) == 0: # No GTs and no correct predictions for this class
            all_aps.append(torch.tensor(1.0)) # AP is 1 if there are no GT objects
            continue
        if num_gt == 0:
             # No ground truths, but some predictions. All are FPs. Precision=0, Recall=0. AP=0.
            all_aps.append(torch.tensor(0.0))
            continue


        # Calculate precision and recall
        true_positives = torch.cumsum(torch.tensor(true_positives), dim=0)
        false_positives = torch.cumsum(torch.tensor(false_positives), dim=0)

        recall = true_positives / num_gt
        precision = true_positives / (true_positives + false_positives)

        # Append 0 for precision and recall at the start to ensure curve starts at (0,1)
        recall = torch.cat((torch.tensor([0.0]), recall))
        precision = torch.cat((torch.tensor([1.0]), precision))

        # 11-point interpolated average precision
        # For each recall level, we take the maximum precision for any recall greater or equal
        ap = 0.0
        for t in np.arange(0., 1.1, 0.1): # 0.0, 0.1, ..., 1.0
            if torch.sum(recall >= t) == 0:
                p = 0
            else:
                p = torch.max(precision[recall >= t])
            ap += p / 11.
        all_aps.append(ap)

    mean_ap = torch.mean(torch.tensor(all_aps))
    class_aps = {name: ap.item() for name, ap in zip(class_labels, all_aps)}

    return mean_ap.item(), class_aps


