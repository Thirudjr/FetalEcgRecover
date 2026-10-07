import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1DBlock(nn.Module):
    """Intra-lead (1D) encoder block. Grouped convolution (groups=num_leads) keeps
    each lead's temporal features independent, as in the ECGrecover 1D branch."""

    def __init__(self, in_ch, out_ch, groups, kernel_size=15, stride=2, dropout=0.2):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride,
                      padding=padding, groups=groups),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Conv2DBlock(nn.Module):
    """Inter-lead (2D) encoder block. Convolves jointly over the (lead, time) plane
    to capture spatial relationships between leads, as in the ECGrecover 2D branch."""

    def __init__(self, in_ch, out_ch, kernel_size=(3, 15), stride=(1, 2), dropout=0.2):
        super().__init__()
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DecoderBlock(nn.Module):
    """Upsampling decoder block fusing the bottleneck/previous decoder output with the
    matching-scale 1D-branch skip connection (classic U-Net lateral skip)."""

    def __init__(self, in_ch, skip_ch, out_ch, kernel_size=15, stride=2, dropout=0.2):
        super().__init__()
        padding = kernel_size // 2
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride,
                                      padding=padding, output_padding=1)
        self.fuse = nn.Sequential(
            nn.Conv1d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class ECGrecoverUNet(nn.Module):
    """Baseline model for Phase 1, reproducing the dual-branch 1D/2D U-Net proposed in
    'ECGrecover: A Deep Learning Approach for Electrocardiogram Signal Completion'
    (Lence et al., ACM SIGKDD KDD '25).

    Two parallel encoders read the masked 12-lead ECG:
      - the 1D (intra-lead) branch uses grouped convolutions (groups=in_channels) so
        each lead's temporal morphology is encoded independently;
      - the 2D (inter-lead) branch convolves jointly over the (lead, time) plane to
        capture spatial correlations across leads.
    Their bottleneck features are fused and passed through a U-Net-style decoder with
    lateral skip connections from the 1D branch, producing a reconstructed 12-lead
    signal of the same shape as the input. This is a separate, independent baseline
    architecture; it does not modify or depend on the FoundationEncoder transformer.
    """

    def __init__(self, in_channels=12, base_ch_1d=6, base_ch_2d=4, dropout=0.2):
        super().__init__()
        self.in_channels = in_channels

        # ---- 1D (intra-lead) encoder: per-lead channel width doubles each stage ----
        c1, c2, c3, c4 = (base_ch_1d * in_channels * m for m in (1, 2, 4, 8))
        self.enc1d_1 = Conv1DBlock(in_channels, c1, groups=in_channels, dropout=dropout)
        self.enc1d_2 = Conv1DBlock(c1, c2, groups=in_channels, dropout=dropout)
        self.enc1d_3 = Conv1DBlock(c2, c3, groups=in_channels, dropout=dropout)
        self.enc1d_4 = Conv1DBlock(c3, c4, groups=in_channels, dropout=dropout)

        # ---- 2D (inter-lead) encoder: shared channel width doubles each stage ----
        d1, d2, d3, d4 = (base_ch_2d * m for m in (1, 2, 4, 8))
        self.enc2d_1 = Conv2DBlock(1, d1, dropout=dropout)
        self.enc2d_2 = Conv2DBlock(d1, d2, dropout=dropout)
        self.enc2d_3 = Conv2DBlock(d2, d3, dropout=dropout)
        self.enc2d_4 = Conv2DBlock(d3, d4, dropout=dropout)

        # ---- Bottleneck fusion: concatenate flattened 1D and 2D features ----
        bottleneck_in = c4 + d4 * in_channels
        bottleneck_out = c4
        self.transition = nn.Sequential(
            nn.Conv1d(bottleneck_in, bottleneck_out, kernel_size=3, padding=1),
            nn.BatchNorm1d(bottleneck_out),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # ---- Decoder: 4 upsampling stages with skip connections from the 1D branch ----
        self.dec4 = DecoderBlock(bottleneck_out, skip_ch=c3, out_ch=c3, dropout=dropout)
        self.dec3 = DecoderBlock(c3, skip_ch=c2, out_ch=c2, dropout=dropout)
        self.dec2 = DecoderBlock(c2, skip_ch=c1, out_ch=c1, dropout=dropout)
        self.dec1 = DecoderBlock(c1, skip_ch=in_channels, out_ch=c1 // 2, dropout=dropout)

        self.out_proj = nn.Conv1d(c1 // 2, in_channels, kernel_size=7, padding=3)
        self.out_act = nn.Tanh()

    def forward(self, x):
        """
        Args:
            x: masked 12-lead ECG, shape (B, in_channels, L)
        Returns:
            reconstructed 12-lead ECG, shape (B, in_channels, L)
        """
        target_len = x.shape[-1]

        # 1D branch (intra-lead)
        e1d_1 = self.enc1d_1(x)
        e1d_2 = self.enc1d_2(e1d_1)
        e1d_3 = self.enc1d_3(e1d_2)
        e1d_4 = self.enc1d_4(e1d_3)

        # 2D branch (inter-lead); unsqueeze channel dim: (B, 1, in_channels, L)
        x2d = x.unsqueeze(1)
        e2d_1 = self.enc2d_1(x2d)
        e2d_2 = self.enc2d_2(e2d_1)
        e2d_3 = self.enc2d_3(e2d_2)
        e2d_4 = self.enc2d_4(e2d_3)

        # Flatten 2D branch's lead dimension into the channel dimension so it can be
        # concatenated with the 1D branch along the channel axis: (B, d4*C, L4)
        B = e2d_4.shape[0]
        e2d_4_flat = e2d_4.reshape(B, -1, e2d_4.shape[-1])
        if e2d_4_flat.shape[-1] != e1d_4.shape[-1]:
            e2d_4_flat = F.interpolate(e2d_4_flat, size=e1d_4.shape[-1], mode="linear", align_corners=False)

        bottleneck = torch.cat([e1d_4, e2d_4_flat], dim=1)
        bottleneck = self.transition(bottleneck)

        # Decoder with lateral skip connections from the 1D branch encoder
        d = self.dec4(bottleneck, e1d_3)
        d = self.dec3(d, e1d_2)
        d = self.dec2(d, e1d_1)
        d = self.dec1(d, x)

        out = self.out_proj(d)
        if out.shape[-1] != target_len:
            out = F.interpolate(out, size=target_len, mode="linear", align_corners=False)
        return self.out_act(out)
