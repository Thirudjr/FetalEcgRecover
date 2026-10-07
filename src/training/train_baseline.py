import os
import sys
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, Subset
from torch.amp import autocast, GradScaler

# Add the 'src' directory to the path so we can import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.dummy_dataset import DummyECGDataset
from data.masking import apply_block_masking
from data.ptbxl_dataset import PTBXLECGDataset
from data.chapman_dataset import ChapmanECGDataset
from models.ecgrecover_unet import ECGrecoverUNet
from training.losses import ecgrecover_loss


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 1 Baseline: ECGrecover Dual-Branch 1D/2D U-Net (Lence et al., KDD '25) "
                     "trained on PTB-XL and/or Chapman for masked ECG reconstruction. "
                     "Independent of the FoundationEncoder transformer (no shared code/weights)."
    )
    parser.add_argument("--dataset", type=str, default="both",
                        choices=["both", "ptbxl", "chapman", "dummy"],
                        help="Dataset to use: 'both' (PTB-XL + Chapman), 'ptbxl', 'chapman', or 'dummy'")
    parser.add_argument("--ptbxl_dir", type=str, default="data/ptbxl", help="Path to PTB-XL dataset directory")
    parser.add_argument("--chapman_dir", type=str, default="data/Chapman", help="Path to Chapman dataset directory")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.05, help="AdamW weight decay")
    parser.add_argument("--base_ch_1d", type=int, default=6, help="Per-lead channel width for the 1D branch")
    parser.add_argument("--base_ch_2d", type=int, default=4, help="Shared channel width for the 2D branch")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability (default 0.2 per ECGrecover)")
    parser.add_argument("--alpha", type=float, default=0.1, help="Pearson loss weight (default 0.1, per ECGrecover Eq. 1)")
    parser.add_argument("--unmasked_weight", type=float, default=0.5, help="Weight for unmasked-region auxiliary MSE")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of dataset samples (debug/fast runs)")
    parser.add_argument("--patch_size", type=int, default=50, help="Masking patch size (50 = 100ms @ 500Hz)")
    parser.add_argument("--mask_ratio", type=float, default=0.6, help="Block masking ratio (default 0.6, matches Phase 1 setup)")
    parser.add_argument("--save_path", type=str, default="checkpoints/ecgrecover_unet_phase1.pth", help="Path to save final checkpoint")
    parser.add_argument("--best_save_path", type=str, default="checkpoints/ecgrecover_unet_best.pth", help="Path to save best checkpoint")
    parser.add_argument("--no_val", action="store_true", help="Disable validation evaluation during training")
    parser.add_argument("--val_samples", type=int, default=64, help="Max validation samples per epoch")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker processes")
    parser.add_argument("--prefetch_factor", type=int, default=2, help="Batches pre-fetched per worker")
    parser.add_argument("--no_amp", action="store_true", help="Disable automatic mixed precision (AMP) training")
    return parser.parse_args()


def train_baseline(args=None):
    if args is None:
        args = parse_args()

    NUM_CHANNELS = 12
    SEQ_LENGTH = 5000
    PATCH_SIZE = args.patch_size
    MASK_RATIO = args.mask_ratio

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    use_amp = (device.type == 'cuda') and not args.no_amp
    scaler = GradScaler('cuda') if use_amp else None
    print(f"  Mixed Precision (AMP): {'Enabled' if use_amp else 'Disabled'}")

    # ---- Data preparation (reuses the existing PTB-XL / Chapman loaders as-is) ----
    train_datasets, val_datasets = [], []

    if args.dataset == "dummy":
        num_samples = args.max_samples or 320
        dataset = DummyECGDataset(num_samples=num_samples, num_channels=NUM_CHANNELS, seq_length=SEQ_LENGTH)
        val_dataset = None if args.no_val else DummyECGDataset(
            num_samples=min(num_samples // 4, 64), num_channels=NUM_CHANNELS, seq_length=SEQ_LENGTH)
    else:
        if args.dataset in ["both", "ptbxl"]:
            if os.path.exists(os.path.join(args.ptbxl_dir, "ptbxl_database.csv")):
                print(f"Loading PTB-XL from '{args.ptbxl_dir}'...")
                ptbxl_train = PTBXLECGDataset(data_dir=args.ptbxl_dir, sampling_rate=500, split="train")
                print(f"Loaded {len(ptbxl_train)} training records from PTB-XL.")
                train_datasets.append(ptbxl_train)
                if not args.no_val:
                    val_datasets.append(PTBXLECGDataset(data_dir=args.ptbxl_dir, sampling_rate=500, split="val"))
            else:
                print(f"Warning: PTB-XL not found at '{args.ptbxl_dir}'.")

        if args.dataset in ["both", "chapman"]:
            if os.path.exists(os.path.join(args.chapman_dir, "RECORDS")):
                print(f"Loading Chapman from '{args.chapman_dir}'...")
                chapman_train = ChapmanECGDataset(data_dir=args.chapman_dir, split="train")
                print(f"Loaded {len(chapman_train)} training records from Chapman.")
                train_datasets.append(chapman_train)
                if not args.no_val:
                    val_datasets.append(ChapmanECGDataset(data_dir=args.chapman_dir, split="val"))
            else:
                print(f"Warning: Chapman not found at '{args.chapman_dir}'.")

        if not train_datasets:
            print("No real datasets found. Falling back to dummy dataset...")
            num_samples = args.max_samples or 320
            dataset = DummyECGDataset(num_samples=num_samples, num_channels=NUM_CHANNELS, seq_length=SEQ_LENGTH)
            val_dataset = None
        elif len(train_datasets) == 1:
            dataset = train_datasets[0]
        else:
            dataset = ConcatDataset(train_datasets)
            print(f"Combined total training records: {len(dataset)} (PTB-XL + Chapman).")

        if args.max_samples is not None and len(dataset) > args.max_samples:
            dataset = Subset(dataset, list(range(args.max_samples)))
            print(f"Subsampled training set to {len(dataset)} records for this run.")

        if not args.no_val and val_datasets:
            val_dataset = val_datasets[0] if len(val_datasets) == 1 else ConcatDataset(val_datasets)
            if args.val_samples is not None and len(val_dataset) > args.val_samples:
                val_dataset = Subset(val_dataset, list(range(args.val_samples)))
        else:
            val_dataset = None

    num_workers = args.num_workers if device.type == 'cuda' else 0
    pin_memory = (device.type == 'cuda')
    prefetch = args.prefetch_factor if num_workers > 0 else None
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=pin_memory, persistent_workers=(num_workers > 0), prefetch_factor=prefetch,
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=pin_memory, persistent_workers=(num_workers > 0), prefetch_factor=prefetch,
    ) if val_dataset is not None else None

    # ---- Model: ECGrecover Dual-Branch U-Net baseline (independent of FoundationEncoder) ----
    print(f"Initializing ECGrecoverUNet baseline (base_ch_1d={args.base_ch_1d}, base_ch_2d={args.base_ch_2d})...")
    model = ECGrecoverUNet(
        in_channels=NUM_CHANNELS,
        base_ch_1d=args.base_ch_1d,
        base_ch_2d=args.base_ch_2d,
        dropout=args.dropout,
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {num_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(dataloader) * args.epochs
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=1e-6)

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    best_val_loss = float('inf')

    print(f"Starting Baseline Training: ECGrecover U-Net ({args.epochs} epochs, mask_ratio={MASK_RATIO}, alpha={args.alpha})")
    for epoch in range(args.epochs):
        model.train()
        total_loss, total_mse, total_pearson = 0.0, 0.0, 0.0

        for original_signals in dataloader:
            original_signals = original_signals.to(device, non_blocking=True)
            masked_signals, mask = apply_block_masking(original_signals, patch_size=PATCH_SIZE, mask_ratio=MASK_RATIO)

            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with autocast('cuda'):
                    reconstructed = model(masked_signals)
                    loss, mse_m, pear_m = ecgrecover_loss(
                        reconstructed, original_signals, mask, alpha=args.alpha,
                        unmasked_weight=args.unmasked_weight,
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scale_before <= scaler.get_scale():
                    scheduler.step()
            else:
                reconstructed = model(masked_signals)
                loss, mse_m, pear_m = ecgrecover_loss(
                    reconstructed, original_signals, mask, alpha=args.alpha,
                    unmasked_weight=args.unmasked_weight,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

            total_loss += loss.item()
            total_mse += mse_m.item()
            total_pearson += pear_m.item()

        n_batches = max(len(dataloader), 1)
        avg_loss = total_loss / n_batches
        avg_mse = total_mse / n_batches
        avg_pearson = total_pearson / n_batches
        current_lr = scheduler.get_last_lr()[0]

        if val_dataloader is not None:
            model.eval()
            total_val_loss = 0.0
            with torch.no_grad():
                for v_signals in val_dataloader:
                    v_signals = v_signals.to(device, non_blocking=True)
                    v_masked, v_mask = apply_block_masking(v_signals, patch_size=PATCH_SIZE, mask_ratio=MASK_RATIO)
                    if use_amp:
                        with autocast('cuda'):
                            v_recon = model(v_masked)
                            v_loss, _, _ = ecgrecover_loss(v_recon, v_signals, v_mask, alpha=args.alpha,
                                                            unmasked_weight=args.unmasked_weight)
                    else:
                        v_recon = model(v_masked)
                        v_loss, _, _ = ecgrecover_loss(v_recon, v_signals, v_mask, alpha=args.alpha,
                                                        unmasked_weight=args.unmasked_weight)
                    total_val_loss += v_loss.item()
            avg_val_loss = total_val_loss / max(len(val_dataloader), 1)
            print(f"Epoch [{epoch+1}/{args.epochs}], Train Loss: {avg_loss:.6f} "
                  f"(MSE: {avg_mse:.6f}, Pearson: {avg_pearson:.6f}), Val Loss: {avg_val_loss:.6f}, LR: {current_lr:.6e}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), args.best_save_path)
                print(f"  -> Saved new best checkpoint to '{args.best_save_path}' (Val Loss: {best_val_loss:.6f})")
        else:
            print(f"Epoch [{epoch+1}/{args.epochs}], Train Loss: {avg_loss:.6f} "
                  f"(MSE: {avg_mse:.6f}, Pearson: {avg_pearson:.6f}), LR: {current_lr:.6e}")

    print("Baseline (ECGrecover U-Net) training completed.")
    torch.save(model.state_dict(), args.save_path)
    print(f"Latest checkpoint saved to '{args.save_path}'")


if __name__ == "__main__":
    train_baseline()
