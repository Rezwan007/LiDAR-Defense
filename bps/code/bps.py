
import torch
import torch.nn as nn
import torch.nn.functional as F
import os # Import the 'os' module here
import tqdm.notebook as tqdm_lib # Import tqdm.notebook as tqdm_lib for progress bars

class PurityScoringGate(nn.Module):
    def __init__(self, input_feature_dim=64, hidden_dim=64, output_dim=1, dropout_prob=0.3):
        super().__init__()
        # This module takes features extracted from a pillar and outputs a purity score.
        # The input features for PSG are typically the original point features within a pillar,
        # augmented with offsets as used in PillarFeatureNet, and potentially other features.
        # For simplicity, we assume an aggregated pillar feature or the first point's augmented features.
        # A typical PSG might involve MLP layers.

        # Given PillarFeatureNet's output is (N_pillars, num_filters[-1]),
        # and its input is (N_pillars, max_points_per_pillar, 10),
        # a simple PSG can be applied to the aggregated pillar features or process individual points.
        # For a first pass, let's assume `input_feature_dim` corresponds to the final aggregated pillar features.
        # In a more complex setup, it could take `max_points_per_pillar * 10` features or use a PointNet-like architecture.

        self.mlp = nn.Sequential(
            nn.Linear(input_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim, hidden_dim // 2), # Corrected input dimension from hidden_dim // 2 to hidden_dim
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Sigmoid() # Output a score between 0 and 1
        )

    def forward(self, pillar_features_aggregated):
        # pillar_features_aggregated: (N_pillars, input_feature_dim)
        # This would typically be the output of PillarFeatureNet, or derived from it.
        return self.mlp(pillar_features_aggregated)

class BPSLoss(nn.Module):
    def __init__(self, weight_bce=1.0, weight_kl=0.1, num_anchors_per_location=2):
        super().__init__()
        self.weight_bce = weight_bce
        self.weight_kl = weight_kl
        self.bce_loss = nn.BCELoss(reduction='mean')

    def forward(self, purity_scores, gt_purity_labels):
        # purity_scores: (N_pillars, 1) - predicted scores from PSG
        # gt_purity_labels: (N_pillars, 1) - ground truth purity labels (0 or 1)

        # Binary Cross-Entropy Loss for purity prediction
        bce = self.bce_loss(purity_scores, gt_purity_labels.float())

        # KL Divergence Loss (optional, for regularization or distribution matching)
        # For this simplified setup, we'll omit KL divergence for now.
        # If needed, it would typically compare the distribution of predicted purity scores
        # with some target distribution (e.g., from clean data).
        kl_loss = torch.tensor(0.0, device=purity_scores.device)

        total_loss = self.weight_bce * bce + self.weight_kl * kl_loss

        return {
            'loss': total_loss,
            'bce_loss': bce,
            'kl_loss': kl_loss
        }

def compute_purity_labels_for_pillars(batch_coords, gt_boxes, point_cloud_range, voxel_size):
    # This function would determine the 'purity' label for each pillar.
    # A pillar is 'pure' if it contains points belonging solely to a single GT object.
    # It's 'impure' if it contains points from multiple GT objects, or from both object and background,
    # or if it's involved in a spoofing attack.
    # This is a complex logic and highly dependent on the definition of 'purity' in the context of attacks.

    # For this exercise, let's use a very simplified heuristic:
    # A pillar is considered 'pure' (label 1) if it contains at least one point
    # that is part of a GT bounding box AND that GT bounding box is not overlapping with other GT boxes.
    # Otherwise, it's 'impure' (label 0).
    # This assumes that `gt_boxes` are already associated with the points.

    # batch_coords: (N_total_pillars, 4) - (batch_idx, z_idx, y_idx, x_idx)
    # gt_boxes: list of tensors, each (N_gt, 7) for a batch item

    all_purity_labels = []
    for batch_item_idx in range(len(gt_boxes)):
        current_gt_boxes = gt_boxes[batch_item_idx] # (N_gt_i, 7)

        # Filter pillar_coords for the current batch item
        # This assumes `batch_coords` contains all pillars for the entire batch.
        pillar_indices_for_batch_item = (batch_coords[:, 0] == batch_item_idx).nonzero(as_tuple=True)[0]
        current_pillars_coords = batch_coords[pillar_indices_for_batch_item, 1:] # (N_pillars_i, 3) (z_idx, y_idx, x_idx)

        # Each pillar is a (x_idx, y_idx) location in the BEV grid.
        # Convert pillar coordinates back to world coordinates for IoU calculation.
        x_min, y_min, z_min, x_max, y_max, z_max = point_cloud_range
        voxel_x_size, voxel_y_size, voxel_z_size = voxel_size

        pillar_centers_x = x_min + (current_pillars_coords[:, 2].float() + 0.5) * voxel_x_size
        pillar_centers_y = y_min + (current_pillars_coords[:, 1].float() + 0.5) * voxel_y_size
        # We need a dummy z-coordinate and size for the pillar box to interact with GT boxes.
        # Let's approximate each pillar as a small box for IoU purposes.
        pillar_dummy_z = z_min + voxel_z_size / 2 # center z of the voxel grid

        pillar_boxes_approx = torch.zeros((current_pillars_coords.shape[0], 7), device=current_gt_boxes.device)
        pillar_boxes_approx[:, 0] = pillar_centers_x # x
        pillar_boxes_approx[:, 1] = pillar_centers_y # y
        pillar_boxes_approx[:, 2] = pillar_dummy_z   # z (center)
        pillar_boxes_approx[:, 3] = voxel_x_size     # length
        pillar_boxes_approx[:, 4] = voxel_y_size     # width
        pillar_boxes_approx[:, 5] = voxel_z_size     # height (full z-range)
        pillar_boxes_approx[:, 6] = 0.0              # yaw (axis-aligned)

        if current_gt_boxes.shape[0] == 0:
            # If no GT boxes, all pillars are considered background/impure for simplicity.
            purity_labels = torch.zeros(current_pillars_coords.shape[0], device=current_gt_boxes.device)
        else:
            # Calculate IoU between approximate pillar boxes and GT boxes
            from metrics import calculate_iou_3d # Reuse the simplified IoU from metrics.py
            # This `calculate_iou_3d` is for 3D boxes. Pillars are 2D, but we make a 3D box approx.
            # This IoU needs to be robust for 2D BEV matching too.
            iou_matrix = calculate_iou_3d(pillar_boxes_approx, current_gt_boxes)

            # A pillar is 'pure' if its IoU with a single GT box exceeds a threshold and it's not overlapped by other GTs.
            # For simplicity, if a pillar overlaps significantly with *any* single GT box, mark it as pure.
            max_iou_per_pillar, _ = torch.max(iou_matrix, dim=1)

            # Threshold for considering a pillar as belonging to a GT object.
            # This is a heuristic and can be tuned.
            purity_threshold = 0.1 # Small overlap is enough to consider it related to an object
            purity_labels = (max_iou_per_pillar > purity_threshold).float()

        all_purity_labels.append(purity_labels.unsqueeze(1)) # (N_pillars_i, 1)

    # Concatenate all purity labels for the batch
    return torch.cat(all_purity_labels, dim=0)


class BPSTrainer:
    def __init__(self, model, pp_model_for_features, optimizer, loss_fn, device, log_dir=None, ckpt_dir=None):
        super().__init__()
        self.model = model.to(device)
        self.pp_model_for_features = pp_model_for_features.to(device).eval() # PointPillars model for feature extraction, fixed
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.log_dir = log_dir
        self.ckpt_dir = ckpt_dir

        if self.ckpt_dir and not os.path.exists(self.ckpt_dir):
            os.makedirs(self.ckpt_dir)
        if self.log_dir and not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

    def train_one_epoch(self, dataloader, epoch_idx, point_cloud_range, voxel_size):
        self.model.train()
        total_loss_epoch = 0
        total_bce_loss_epoch = 0

        pbar = tqdm_lib.tqdm(dataloader, desc=f"PSG Train Epoch {epoch_idx}")

        for batch in pbar:
            self.optimizer.zero_grad()

            # Extract pillar features using the fixed PointPillars model's PillarFeatureNet
            with torch.no_grad(): # Ensure no gradients are computed for the feature extraction part
                pillar_features_aggregated = self.pp_model_for_features.pillar_feature_net(
                    batch["features"].to(self.device),
                    batch["num_points_per_pillar"],
                    batch["coords"].to(self.device)
                )

            purity_scores = self.model(pillar_features_aggregated)

            # Generate ground truth purity labels for pillars
            gt_purity_labels = compute_purity_labels_for_pillars(
                batch_coords=batch["coords"].to(self.device),
                gt_boxes=batch["gt_boxes"],
                point_cloud_range=point_cloud_range,
                voxel_size=voxel_size
            ).to(self.device) # (N_total_pillars, 1)

            loss_dict = self.loss_fn(purity_scores, gt_purity_labels)
            loss = loss_dict['loss']

            loss.backward()
            self.optimizer.step()

            total_loss_epoch += loss.item()
            total_bce_loss_epoch += loss_dict['bce_loss'].item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'bce_loss': f'{loss_dict["bce_loss"].item():.4f}'
            })

        avg_loss = total_loss_epoch / len(dataloader)
        avg_bce_loss = total_bce_loss_epoch / len(dataloader)

        print(f"PSG Train Epoch {epoch_idx} finished. Avg Loss: {avg_loss:.4f}, Avg BCE Loss: {avg_bce_loss:.4f}")
        return {"loss": avg_loss, "bce_loss": avg_bce_loss}

    def validate_one_epoch(self, dataloader, epoch_idx, point_cloud_range, voxel_size):
        self.model.eval()
        total_loss_epoch = 0
        total_bce_loss_epoch = 0

        pbar = tqdm_lib.tqdm(dataloader, desc=f"PSG Val Epoch {epoch_idx}")
        with torch.no_grad():
            for batch in pbar:
                # Extract pillar features using the fixed PointPillars model's PillarFeatureNet
                pillar_features_aggregated = self.pp_model_for_features.pillar_feature_net(
                    batch["features"].to(self.device),
                    batch["num_points_per_pillar"],
                    batch["coords"].to(self.device)
                )
                purity_scores = self.model(pillar_features_aggregated)

                gt_purity_labels = compute_purity_labels_for_pillars(
                    batch_coords=batch["coords"].to(self.device),
                    gt_boxes=batch["gt_boxes"],
                    point_cloud_range=point_cloud_range,
                    voxel_size=voxel_size
                ).to(self.device)

                loss_dict = self.loss_fn(purity_scores, gt_purity_labels)
                loss = loss_dict['loss']

                total_loss_epoch += loss.item()
                total_bce_loss_epoch += loss_dict['bce_loss'].item()

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'bce_loss': f'{loss_dict["bce_loss"].item():.4f}'
                })

        avg_loss = total_loss_epoch / len(dataloader)
        avg_bce_loss = total_bce_loss_epoch / len(dataloader)

        print(f"PSG Val Epoch {epoch_idx} finished. Avg Loss: {avg_loss:.4f}, Avg BCE Loss: {avg_bce_loss:.4f}")
        return {"loss": avg_loss, "bce_loss": avg_bce_loss}

    def save_checkpoint(self, epoch_idx, best_loss=None):
        if self.ckpt_dir is None:
            print("Checkpoint directory not set. Skipping save.")
            return

        checkpoint_path = os.path.join(self.ckpt_dir, f"psg_checkpoint_epoch_{epoch_idx}.pth")
        state = {
            'epoch': epoch_idx,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss_config': self.loss_fn.__dict__,
            'best_loss': best_loss
        }
        torch.save(state, checkpoint_path)
        print(f"PSG Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint not found at {checkpoint_path}")
            return None

        state = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state['model_state_dict'])
        self.optimizer.load_state_dict(state['optimizer_state_dict'])
        print(f"PSG Checkpoint loaded from {checkpoint_path}")
        return state.get('epoch', 0), state.get('best_loss', float('inf'))

