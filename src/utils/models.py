import torch
import torch.nn as nn


class ConditionEmbedder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvBlock3DFiLM(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, z_dim: int, use_film: bool = True):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=False)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.use_film = use_film
        if use_film:
            self.film1 = nn.Linear(z_dim, out_ch * 2)
            self.film2 = nn.Linear(z_dim, out_ch * 2)

    @staticmethod
    def _apply_film(x: torch.Tensor, z: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        gamma_beta = layer(z).view(z.size(0), 2, x.size(1), 1, 1, 1)
        gamma = gamma_beta[:, 0]
        beta = gamma_beta[:, 1]
        return x * (1.0 + gamma) + beta

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm1(self.conv1(x))
        if self.use_film:
            if z is None:
                raise ValueError("FiLM block requires condition embedding z")
            x = self._apply_film(x, z, self.film1)
        x = self.act(x)

        x = self.norm2(self.conv2(x))
        if self.use_film:
            x = self._apply_film(x, z, self.film2)
        return self.act(x)


class Down3D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.down = nn.Conv3d(ch, ch, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class Up3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, z_dim: int, use_film: bool = False):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock3DFiLM(out_ch * 2, out_ch, z_dim=z_dim, use_film=use_film)

    @staticmethod
    def _crop_to_match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        depth = min(x.size(2), ref.size(2))
        height = min(x.size(3), ref.size(3))
        width = min(x.size(4), ref.size(4))
        return x[:, :, :depth, :height, :width]

    def forward(self, x: torch.Tensor, skip: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        x = self.up(x)
        x = self._crop_to_match(x, skip)
        skip = self._crop_to_match(skip, x)
        return self.conv(torch.cat([x, skip], dim=1), z=z)


class ImageCondUNetSVF(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        z_dim: int = 64,
        base_ch: int = 16,
        levels: int = 4,
        max_vel: float = 2.0,
        film_in_decoder: bool = False,
    ):
        super().__init__()
        if levels < 2:
            raise ValueError("levels must be >= 2")
        self.max_vel = float(max_vel)

        enc_ch = [base_ch * (2**i) for i in range(levels)]
        self.enc0 = ConvBlock3DFiLM(in_channels, enc_ch[0], z_dim=z_dim, use_film=True)
        self.downs = nn.ModuleList([Down3D(enc_ch[i]) for i in range(levels - 1)])
        self.encs = nn.ModuleList(
            [ConvBlock3DFiLM(enc_ch[i], enc_ch[i + 1], z_dim=z_dim, use_film=True) for i in range(levels - 1)]
        )

        self.bot_down = Down3D(enc_ch[-1])
        self.bot = ConvBlock3DFiLM(enc_ch[-1], enc_ch[-1] * 2, z_dim=z_dim, use_film=True)

        dec_ch = list(reversed(enc_ch))
        self.ups = nn.ModuleList()
        in_ch = enc_ch[-1] * 2
        for ch in dec_ch:
            self.ups.append(Up3D(in_ch, ch, z_dim=z_dim, use_film=film_in_decoder))
            in_ch = ch

        self.out = nn.Conv3d(dec_ch[-1], 3, kernel_size=3, padding=1)

    def forward(self, image: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        skips = []
        x = self.enc0(image, z=z)
        skips.append(x)

        for i in range(1, len(self.encs) + 1):
            x = self.downs[i - 1](x)
            x = self.encs[i - 1](x, z=z)
            skips.append(x)

        x = self.bot_down(x)
        x = self.bot(x, z=z)

        for i, up in enumerate(self.ups):
            up_z = z if up.conv.use_film else None
            x = up(x, skips[-(i + 1)], z=up_z)

        return self.max_vel * torch.tanh(self.out(x))
