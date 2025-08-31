import math
import os

import torch
from functools import partial
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from timm.models.layers import drop_path, to_2tuple, trunc_normal_
from einops import rearrange

class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, ratio=1):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0]) * (ratio ** 2)
        self.patch_shape = (int(img_size[0] // patch_size[0] * ratio), int(img_size[1] // patch_size[1] * ratio))
        self.origin_patch_shape = (int(img_size[0] // patch_size[0]), int(img_size[1] // patch_size[1]))
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=(patch_size[0] // ratio), padding=4 + 2 * (ratio//2-1))

    def forward(self, x, **kwargs):
        B, C, H, W = x.shape
        x = self.proj(x)
        Hp, Wp = x.shape[2], x.shape[3]

        x = x.flatten(2).transpose(1, 2)
        return x, (Hp, Wp)


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)
    
    def extra_repr(self):
        return 'p={}'.format(self.drop_prob)

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(
            self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.,
            proj_drop=0., attn_head_dim=None,):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.dim = dim

        if attn_head_dim is not None:
            head_dim = attn_head_dim
        all_head_dim = head_dim * self.num_heads

        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, all_head_dim * 3, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4) # B, N, 3, H, head_dim -> 3, B, H, N, head_dim
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple) B, H, N, head_dim

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1)) # B, H, N, N

        attn = attn.softmax(dim=-1) # B, H, N, N
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1) # B, H, N, head_dim-> B, N, H, head_dim -> B, N, all_head_dim
        x = self.proj(x)
        x = self.proj_drop(x) # B,N,dim
        return x

class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, 
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, 
                 norm_layer=nn.LayerNorm, attn_head_dim=None
                 ):
        super().__init__()
        
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, attn_head_dim=attn_head_dim
            )

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class ViT(nn.Module):

    def __init__(self,
                 img_size=224, patch_size=16, in_chans=3, num_classes=80, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=None, use_checkpoint=False, 
                 frozen_stages=-1, ratio=1, last_norm=True,
                 patch_padding='pad', freeze_attn=False, freeze_ffn=False,
                 ):
        # Protect mutable default arguments
        super(ViT, self).__init__()
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.frozen_stages = frozen_stages
        self.use_checkpoint = use_checkpoint
        self.patch_padding = patch_padding
        self.freeze_attn = freeze_attn
        self.freeze_ffn = freeze_ffn
        self.depth = depth

        self.patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim, ratio=ratio)
        num_patches = self.patch_embed.num_patches

        # since the pretraining model has class token
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
                )
            for i in range(depth)])

        self.last_norm = norm_layer(embed_dim) if last_norm else nn.Identity()

        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=.02)

        self._freeze_stages()

    def _freeze_stages(self):
        """Freeze parameters."""
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = self.blocks[i]
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

        if self.freeze_attn:
            for i in range(0, self.depth):
                m = self.blocks[i]
                m.attn.eval()
                m.norm1.eval()
                for param in m.attn.parameters():
                    param.requires_grad = False
                for param in m.norm1.parameters():
                    param.requires_grad = False

        if self.freeze_ffn:
            self.pos_embed.requires_grad = False
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False
            for i in range(0, self.depth):
                m = self.blocks[i]
                m.mlp.eval()
                m.norm2.eval()
                for param in m.mlp.parameters():
                    param.requires_grad = False
                for param in m.norm2.parameters():
                    param.requires_grad = False

    def init_weights(self, pretrained=None):
        """Initialize the weights in backbone.
        Args:
            pretrained (str, optional): Path to pre-trained weights.
                Defaults to None.
        """
        # super().init_weights(pretrained, patch_padding=self.patch_padding)

        if pretrained is None:
            def _init_weights(m):
                if isinstance(m, nn.Linear):
                    trunc_normal_(m.weight, std=.02)
                    if isinstance(m, nn.Linear) and m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.constant_(m.bias, 0)
                    nn.init.constant_(m.weight, 1.0)

            self.apply(_init_weights)
        else:
            checkpoint = torch.load(pretrained)
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'module' in checkpoint:
                state_dict = checkpoint['module']
            else:
                state_dict = checkpoint
            # Position interpolate from 14x14 to 16x12
            pos_embed_checkpoint = state_dict['pos_embed'] # shape 1,197,768
            embedding_size = pos_embed_checkpoint.shape[-1] # 768
            H, W = self.patch_embed.patch_shape # 16, 12
            num_patches = self.patch_embed.num_patches # 192
            num_extra_tokens = self.pos_embed.shape[-2] - num_patches # 193-192=1
            # height (== width) for the checkpoint position embedding
            orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5) # 197-1=196 14
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens] # cls token's pos_embed
            # only the position tokens are interpolated
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:] # 1,196,768
            pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2) # 1,196,768->1,14,14,768->1,768,14,14
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=(H, W), mode='bicubic', align_corners=False) #1,768,14,14->1,768,16,12
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2) # 1,192,768
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1) # 1, 193, 768
            state_dict['pos_embed'] = new_pos_embed
            self.load_state_dict(state_dict, strict=False)
            

    def get_num_layers(self):
        return len(self.blocks)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def forward_features(self, x):
        B, C, H, W = x.shape
        x, (Hp, Wp) = self.patch_embed(x)

        if self.pos_embed is not None:
            # fit for multiple GPU training
            # since the first element for pos embed (sin-cos manner) is zero, it will cause no difference
            x = x + self.pos_embed[:, 1:] + self.pos_embed[:, :1]

        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)

        x = self.last_norm(x)

        xp = x.permute(0, 2, 1).reshape(B, -1, Hp, Wp).contiguous()

        return xp

    def forward(self, x):
        x = self.forward_features(x)
        return x

    def train(self, mode=True):
        """Convert the model into training mode."""
        super().train(mode)
        self._freeze_stages()

class ViTPose(nn.Module):
    def __init__(self, cfg, img_size=(256, 256), patch_size=16, embed_dim=768, depth=12, 
                 num_heads=12, ratio=1, use_checkpoint=False, mlp_ratio=4, qkv_bias=True, drop_path_rate=0.1, num_joints=8):
        super(ViTPose, self).__init__()
        self.inplanes=768
        self.cfg = cfg
        self.deconv_with_bias = False
        self.backbone = ViT(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim, depth=depth, 
                 num_heads=num_heads, ratio=ratio, use_checkpoint=use_checkpoint, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop_path_rate=drop_path_rate)
        self.deconv_layers = self._make_deconv_layer(
            2,
            [256,256],
            [4,4],
        )
        self.deconv_layers_seg = self._make_deconv_layer(
            2,
            [256,256],
            [4,4],
        )
        self.final_layer_1 = nn.Conv2d(
            in_channels=256,
            out_channels=num_joints,
            kernel_size=1,
            stride=1,
            padding=0
        )
        
        
    def _make_deconv_layer(self, num_layers, num_filters, num_kernels):
        assert num_layers == len(num_filters), \
            'ERROR: num_deconv_layers is different len(num_deconv_filters)'
        assert num_layers == len(num_kernels), \
            'ERROR: num_deconv_layers is different len(num_deconv_filters)'

        layers = []
        self.inplanes=768
        BN_MOMENTUM = 0.1
        for i in range(num_layers):
            kernel, padding, output_padding = \
                self._get_deconv_cfg(num_kernels[i], i)

            planes = num_filters[i]
            layers.append(
                nn.ConvTranspose2d(
                    in_channels=self.inplanes,
                    out_channels=planes,
                    kernel_size=kernel,
                    stride=2,
                    padding=padding,
                    output_padding=output_padding,
                    bias=self.deconv_with_bias))
            layers.append(nn.BatchNorm2d(planes, momentum=BN_MOMENTUM))
            layers.append(nn.ReLU(inplace=True))
            self.inplanes = planes

        return nn.Sequential(*layers)
    
    def _get_deconv_cfg(self, deconv_kernel, index):
        if deconv_kernel == 4:
            padding = 1
            output_padding = 0
        elif deconv_kernel == 3:
            padding = 1
            output_padding = 1
        elif deconv_kernel == 2:
            padding = 0
            output_padding = 0

        return deconv_kernel, padding, output_padding
    def block_shuffle(self, image, block_size):
        """
        Divide an image into blocks and shuffle their positions.

        Args:
            image (torch.Tensor): Input tensor of shape [B, C, H, W].
            block_size (int): Size of the blocks.

        Returns:
            shuffled_image (torch.Tensor): Shuffled image.
            shuffle_indices (torch.Tensor): Indices to restore the original order.
        """
        B, C, H, W = image.shape
        assert H % block_size == 0 and W % block_size == 0, "Image dimensions must be divisible by block_size"
        
        # Step 1: Divide the image into blocks
        h_blocks = H // block_size
        w_blocks = W // block_size
        blocks = rearrange(image, 'b c (h_blocks bh) (w_blocks bw) -> b (h_blocks w_blocks) c bh bw',
                        h_blocks=h_blocks, w_blocks=w_blocks, bh=block_size, bw=block_size)
        
        # Step 2: Shuffle the blocks
        num_blocks = h_blocks * w_blocks
        shuffle_indices = torch.randperm(num_blocks)  # Random shuffle
        shuffled_blocks = blocks[:, shuffle_indices, :, :, :]
        
        # Step 3: Restore the blocks back to image
        shuffled_image = rearrange(shuffled_blocks, 'b (h_blocks w_blocks) c bh bw -> b c (h_blocks bh) (w_blocks bw)',
                                h_blocks=h_blocks, w_blocks=w_blocks, bh=block_size, bw=block_size)
        
        return shuffled_image, shuffle_indices

    def block_restore(self, feature_map, block_size, shuffle_indices, original_h, original_w):
        """
        Restore the original order of blocks on a downsampled feature map.

        Args:
            feature_map (torch.Tensor): Downsampled feature map of shape [B, C, H', W'].
            block_size (int): Original block size before downsampling.
            shuffle_indices (torch.Tensor): Indices to restore the original order.
            original_h (int): Height of the original image.
            original_w (int): Width of the original image.

        Returns:
            restored_feature_map (torch.Tensor): Feature map with blocks restored to their original order.
        """
        B, C, H, W = feature_map.shape

        # Calculate the corresponding block size on the feature map
        downscale_factor = original_h // H  # Assuming square downscaling
        feature_block_size = block_size // downscale_factor
        
        # Ensure divisibility
        assert H % feature_block_size == 0 and W % feature_block_size == 0, \
            "Feature map dimensions must be divisible by block size on feature map"

        h_blocks = H // feature_block_size
        w_blocks = W // feature_block_size
        
        # Divide the feature map into blocks
        blocks = rearrange(feature_map, 'b c (h_blocks bh) (w_blocks bw) -> b (h_blocks w_blocks) c bh bw',
                        h_blocks=h_blocks, w_blocks=w_blocks, bh=feature_block_size, bw=feature_block_size)
        
        # Reverse the shuffle
        reverse_indices = torch.argsort(shuffle_indices)  # Find the reverse mapping
        restored_blocks = blocks[:, reverse_indices, :, :, :]
        
        # Restore the feature map
        restored_feature_map = rearrange(restored_blocks, 'b (h_blocks w_blocks) c bh bw -> b c (h_blocks bh) (w_blocks bw)',
                                        h_blocks=h_blocks, w_blocks=w_blocks, bh=feature_block_size, bw=feature_block_size)
        
        return restored_feature_map
    
    def forward(self, x, shuffle=False, need_fp=False):
        if shuffle:
            # print('转换中')
            x, shuffle_indices = self.block_shuffle(x, block_size=self.cfg.SHUFFLE_SIZE)
        x = self.backbone(x)
        if shuffle:
            # print('encoder之后，转换回来')
            x = self.block_restore(x, block_size=self.cfg.SHUFFLE_SIZE,shuffle_indices=shuffle_indices, 
                                    original_h=self.cfg.MODEL.IMAGE_SIZE[0], original_w=self.cfg.MODEL.IMAGE_SIZE[1])
        if need_fp:
            x = nn.Dropout2d(0.5)(x)
        img_feat = self.deconv_layers(x) # 256 64 48
        ht = self.final_layer_1(img_feat) # 24 64 48
        seg_feat = self.deconv_layers_seg(x)
        return seg_feat, ht

    def init_weights(self, pretrained=''):
        if os.path.isfile(pretrained):
            # logger.info('=> init deconv weights from normal distribution')
            for name, m in self.deconv_layers.named_modules():
                if isinstance(m, nn.ConvTranspose2d):
                    # logger.info('=> init {}.weight as normal(0, 0.001)'.format(name))
                    # logger.info('=> init {}.bias as 0'.format(name))
                    nn.init.normal_(m.weight, std=0.001)
                    if self.deconv_with_bias:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    # logger.info('=> init {}.weight as 1'.format(name))
                    # logger.info('=> init {}.bias as 0'.format(name))
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

            for name, m in self.deconv_layers_seg.named_modules():
                if isinstance(m, nn.ConvTranspose2d):
                    # logger.info('=> init {}.weight as normal(0, 0.001)'.format(name))
                    # logger.info('=> init {}.bias as 0'.format(name))
                    nn.init.normal_(m.weight, std=0.001)
                    if self.deconv_with_bias:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    # logger.info('=> init {}.weight as 1'.format(name))
                    # logger.info('=> init {}.bias as 0'.format(name))
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

            # logger.info('=> init final conv weights from normal distribution')
            for m in self.final_layer_1.modules():
                if isinstance(m, nn.Conv2d):
                    # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    # logger.info('=> init {}.weight as normal(0, 0.001)'.format(name))
                    # logger.info('=> init {}.bias as 0'.format(name))
                    nn.init.normal_(m.weight, std=0.001)
                    nn.init.constant_(m.bias, 0)

            self.backbone.init_weights(pretrained)
        else:
            raise ValueError('MAE pretrained model does not exist')
        
if __name__ == '__main__':
    weight_path = "/mnt/cephfs/home/chenchuanshen/medical_rgpose/models/pytorch/mae_pretrain_vit_base.pth"
    vitpose = ViTPose()
    vitpose.init_weights(weight_path)
    input = torch.rand(4, 3, 256, 256)
    seg, ht = vitpose(input)
    print(seg.shape)
    print(ht.shape)



    

