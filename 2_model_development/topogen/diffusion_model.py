import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for diffusion timesteps"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class SimpleUNetBlock(nn.Module):
    """Simplified UNet block without GroupNorm issues"""
    def __init__(self, in_channels, out_channels, time_emb_dim=128):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        self.conv1 = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1)
        )
        
        self.conv2 = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )
        
        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x, t):
        residual = self.residual_conv(x)
        
        # First convolution
        x = self.conv1(x)
        
        # Add time embedding
        time_emb = self.time_mlp(t)
        time_emb = time_emb[(..., ) + (None, ) * 2]  # Add spatial dimensions
        x = x + time_emb
        
        # Second convolution
        x = self.conv2(x)
        
        # Add residual
        x = x + residual
        
        return x

class SimpleTopoGenUNet(nn.Module):
    """Simplified UNet for TopoGen diffusion model"""
    
    def __init__(self, 
                 input_channels=3,
                 output_channels=3,
                 base_channels=32,
                 time_emb_dim=128):
        super().__init__()
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        # Simplified architecture
        self.down1 = SimpleUNetBlock(input_channels, base_channels, time_emb_dim)
        self.down2 = SimpleUNetBlock(base_channels, base_channels * 2, time_emb_dim)
        
        self.bottleneck = SimpleUNetBlock(base_channels * 2, base_channels * 4, time_emb_dim)
        
        self.up1 = SimpleUNetBlock(base_channels * 6, base_channels * 2, time_emb_dim)  # 4 + 2 = 6
        self.up2 = SimpleUNetBlock(base_channels * 3, base_channels, time_emb_dim)      # 2 + 1 = 3
        
        # Final convolution
        self.final_conv = nn.Conv2d(base_channels, output_channels, 1)
        
        # Downsample and upsample layers
        self.downsample = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
    def forward(self, x, timestep):
        """Forward pass through simplified UNet"""
        # Time embedding
        t = self.time_mlp(timestep)
        
        # Downsampling path
        d1 = self.down1(x, t)  # [B, 32, H, W]
        d1_down = self.downsample(d1)
        
        d2 = self.down2(d1_down, t)  # [B, 64, H/2, W/2]
        d2_down = self.downsample(d2)
        
        # Bottleneck
        bottleneck = self.bottleneck(d2_down, t)  # [B, 128, H/4, W/4]
        
        # Upsampling path with skip connections
        u1 = self.upsample(bottleneck)
        u1 = torch.cat([u1, d2], dim=1)
        u1 = self.up1(u1, t)  # [B, 64, H/2, W/2]
        
        u2 = self.upsample(u1)
        u2 = torch.cat([u2, d1], dim=1)
        u2 = self.up2(u2, t)  # [B, 32, H, W]
        
        # Final output
        output = self.final_conv(u2)
        
        return output

class SimpleTopoGenDiffusion(nn.Module):
    """Simplified TopoGen: Constrained diffusion model"""
    
    def __init__(self, 
                 image_size=32,
                 in_channels=3,
                 out_channels=3,
                 timesteps=50):
        super().__init__()
        
        self.image_size = image_size
        self.timesteps = timesteps
        
        # UNet model
        self.unet = SimpleTopoGenUNet(
            input_channels=in_channels,
            output_channels=out_channels,
            base_channels=32,
            time_emb_dim=128
        )
        
        # Simple beta schedule
        self.betas = torch.linspace(0.0001, 0.02, timesteps)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        # Register buffers
        self.register_buffer('betas', self.betas)
        self.register_buffer('alphas', self.alphas)
        self.register_buffer('alphas_cumprod', self.alphas_cumprod)
    
    def forward(self, x, t):
        """Forward pass through UNet"""
        return self.unet(x, t)
    
    def q_sample(self, x_start, t, noise=None):
        """Forward diffusion process"""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.alphas_cumprod[t] ** 0.5
        sqrt_one_minus_alphas_cumprod_t = (1 - self.alphas_cumprod[t]) ** 0.5
        
        # Reshape for broadcasting
        sqrt_alphas_cumprod_t = sqrt_alphas_cumprod_t.view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod_t.view(-1, 1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

if __name__ == "__main__":
    # Test the model
    device = torch.device('cpu')
    print(f"Testing on: {device}")
    
    model = SimpleTopoGenDiffusion(
        image_size=32,
        in_channels=3,
        out_channels=3,
        timesteps=10
    ).to(device)
    
    print(f"Simple TopoGen Diffusion Model created successfully")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    batch_size = 2
    x = torch.randn(batch_size, 3, 32, 32).to(device)
    t = torch.randint(0, 10, (batch_size,)).to(device)
    
    with torch.no_grad():
        output = model(x, t)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test diffusion process
    x_noisy = model.q_sample(x, t)
    print(f"Noisy output shape: {x_noisy.shape}")
    
    print("Simple TopoGen model implementation complete ✓")
