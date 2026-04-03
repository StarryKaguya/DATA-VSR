# import torch
# from torch import nn as nn
# from torch.nn import functional as F

# from basicsr.utils.registry import ARCH_REGISTRY
# from .arch_util import ResidualBlockNoBN, flow_warp, make_layer
# from timm.models.layers import trunc_normal_, DropPath
# from .edvr_arch import PCDAlignment, TSAFusion
# from .spynet_arch import SpyNet
# from .GRootV_utils.tree_scanning import Tree_SSM
# import torch.utils.checkpoint as checkpoint

# @ARCH_REGISTRY.register()
# class MambaVSR(nn.Module):
#     """A recurrent network for video SR. Now only x4 is supported.

#     Args:
#         num_feat (int): Number of channels. Default: 64.
#         num_block (int): Number of residual blocks for each branch. Default: 15
#         spynet_path (str): Path to the pretrained weights of SPyNet. Default: None.
#     """

#     def __init__(self, num_feat=64, num_block=5, depths=[3, 3, 3], act_layer='GELU', norm_layer='LN', mlp_ratio=4, spynet_path=None):
#         super().__init__()
#         self.num_feat = num_feat
#         self.depths = depths
#         self.num_levels = len(depths)
#         self.mlp_ratio = mlp_ratio
#         # alignment
#         self.spynet = SpyNet(spynet_path)

#         # propagation
#         self.truck = ConvResidualBlocks(num_feat + 3, num_feat, num_block)
#         # self.forward_trunk = ConvResidualBlocks(num_feat + 3, num_feat, num_block)

#         self.levels = nn.ModuleList()
#         for i in range(self.num_levels):
#             level = GrootVBlock(
#                 channels=int(num_feat),
#                 depth=depths[i],
#                 downsample=False,
#                 mlp_ratio=self.mlp_ratio,
#                 drop=0,
#                 drop_path=0,
#                 act_layer=act_layer,
#                 norm_layer=norm_layer,
#                 post_norm=False,
#                 layer_scale=None,
#                 with_cp=False,
#             )
#             self.levels.append(level)
#         self.norm = build_norm_layer(num_feat, norm_layer, 'channels_first',
#                                       'channels_last')

#         # reconstruction
#         self.fusion = nn.Conv2d(num_feat * 2, num_feat, 1, 1, 0, bias=True)
#         self.upconv1 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1, bias=True)
#         self.upconv2 = nn.Conv2d(num_feat, 64 * 4, 3, 1, 1, bias=True)
#         self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
#         self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

#         self.pixel_shuffle = nn.PixelShuffle(2)

#         # activation functions
#         self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

#     def check_if_mirror_extended(self, lrs):
#         """Check whether the input is a mirror-extended sequence.

#         If mirror-extended, the i-th (i=0, ..., t-1) frame is equal to the
#         (t-1-i)-th frame.

#         Args:
#             lrs (tensor): Input LR images with shape (n, t, c, h, w)
#         """

#         self.is_mirror_extended = False
#         if lrs.size(1) % 2 == 0:
#             lrs_1, lrs_2 = torch.chunk(lrs, 2, dim=1)
#             if torch.norm(lrs_1 - lrs_2.flip(1)) == 0:
#                 self.is_mirror_extended = True

#     def compute_flow(self, lrs):
#         """Compute optical flow using SPyNet for feature warping.

#         Note that if the input is an mirror-extended sequence, 'flows_forward'
#         is not needed, since it is equal to 'flows_backward.flip(1)'.

#         Args:
#             lrs (tensor): Input LR images with shape (n, t, c, h, w)

#         Return:
#             tuple(Tensor): Optical flow. 'flows_forward' corresponds to the
#                 flows used for forward-time propagation (current to previous).
#                 'flows_backward' corresponds to the flows used for
#                 backward-time propagation (current to next).
#         """

#         n, t, c, h, w = lrs.size()
#         lrs_1 = lrs[:, :-1, :, :, :].reshape(-1, c, h, w)  # 除了最后一帧之外的所有帧
#         lrs_2 = lrs[:, 1:, :, :, :].reshape(-1, c, h, w)  # 除了第一帧之外的所有帧

#         flows_backward = self.spynet(lrs_1, lrs_2).view(
#             n, t - 1, 2, h, w
#         )  # lrs_1是ref，lrs_2是support，计算support到ref的光流

#         if self.is_mirror_extended:  # flows_forward = flows_backward.flip(1)
#             flows_forward = None
#         else:
#             flows_forward = self.spynet(lrs_2, lrs_1).view(n, t - 1, 2, h, w)

#         return flows_forward, flows_backward


#     def forward(self, x):

#         """Forward function of MambaVSR.

#         Args:
#             x: Input frames with shape (b, n, c, h, w). n is the temporal dimension / number of frames.
#         """

#         # check whether the input is an extended sequence
#         self.check_if_mirror_extended(x)
#         # compute optical flow
#         flows_forward, flows_backward = self.compute_flow(x)  # (b,n-1,2,h,w)
#         b, n, _, h, w = x.size()
#         # backward branch
#         out_l = []
#         feat_prop = x.new_zeros(b, self.num_feat, h, w)
#         for i in range(n - 1, -1, -1):
#             x_i = x[:, i, :, :, :]  # (b,c,h,w)
#             if i < n - 1:
#                 flow = flows_backward[:, i, :, :, :]    #(b,2,h,w)
#                 feat_prop = flow_warp(feat_prop, flow.permute(0, 2, 3, 1),padding_mode="border")    #(b, c_inner, h, w).
#             feat_prop = torch.cat([x_i, feat_prop], dim=1)  #(b,c+c_inner,h,w)
#             feat_prop = self.truck(feat_prop)   #(b, c_inner, h, w).
#             feat_prop = self.norm(feat_prop)    #(b, h, w, c_inner).
#             for level in self.levels:
#                 feat_prop = level(feat_prop)    #(b, h, w, c_inner).
#             feat_prop = feat_prop.permute(0, 3, 1, 2)   #(b, c_inner, h, w).
#             out_l.insert(0, feat_prop)

#         # forward branch
#         feat_prop = torch.zeros_like(feat_prop)
#         for i in range(0, n):
#             x_i = x[:, i, :, :, :]
#             if i > 0:
#                 if flows_forward is not None:
#                     flow = flows_forward[:, i - 1, :, :, :]
#                 else:
#                     flow = flows_backward[:, -i, :, :, :]
#                 feat_prop = flow_warp(feat_prop, flow.permute(0, 2, 3, 1),padding_mode="border")
#             feat_prop = torch.cat([x_i, feat_prop], dim=1)
#             feat_prop = self.truck(feat_prop)
#             feat_prop = self.norm(feat_prop)
#             for level in self.levels:
#                 feat_prop = level(feat_prop)
#             feat_prop = feat_prop.permute(0, 3, 1, 2)

#             # upsample
#             out = torch.cat([out_l[i], feat_prop], dim=1)
#             out = self.lrelu(self.fusion(out))
#             out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
#             out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
#             out = self.lrelu(self.conv_hr(out))
#             out = self.conv_last(out)
#             base = F.interpolate(x_i, scale_factor=4, mode='bilinear', align_corners=False)
#             out += base
#             out_l[i] = out
#         return torch.stack(out_l, dim=1)


# class GrootVBlock(nn.Module):

#     def __init__(self,
#                  channels,
#                  depth,
#                  downsample=False,
#                  mlp_ratio=4.,
#                  drop=0.,
#                  drop_path=0.,
#                  act_layer='GELU',
#                  norm_layer='LN',
#                  post_norm=False,
#                  layer_scale=None,
#                  with_cp=False,
#                  ):
#         super().__init__()
#         self.channels = channels
#         self.depth = depth
#         self.post_norm = post_norm

#         self.blocks = nn.ModuleList([
#             GrootVLayer(
#                 channels=channels,
#                 mlp_ratio=mlp_ratio,
#                 drop=drop,
#                 drop_path=drop_path[i] if isinstance(
#                     drop_path, list) else drop_path,
#                 act_layer=act_layer,
#                 norm_layer=norm_layer,
#                 post_norm=post_norm,
#                 layer_scale=layer_scale,
#                 with_cp=with_cp,
#         ) for i in range(depth)
#         ])
#         self.norm = build_norm_layer(channels, 'LN')
#         self.downsample = DownsampleLayer(
#             channels=channels, norm_layer=norm_layer) if downsample else None

#     def forward(self, x, return_wo_downsample=False):
#         for i, blk in enumerate(self.blocks):
#             x = blk(x)
#         if not self.post_norm or self.center_feature_scale:
#             x = self.norm(x)
#         if return_wo_downsample:
#             x_ = x
#         if self.downsample is not None:
#             x = self.downsample(x)

#         if return_wo_downsample:
#             return x, x_
#         return x

# class GrootVLayer(nn.Module):

#     def __init__(self,
#                  channels,
#                  mlp_ratio=4.,
#                  drop=0.,
#                  norm_layer='LN',
#                  drop_path=0.,
#                  act_layer='GELU',
#                  post_norm=False,
#                  layer_scale=None,
#                  with_cp=False,
#                  ):
#         super().__init__()
#         self.channels = channels
#         self.mlp_ratio = mlp_ratio
#         self.with_cp = with_cp

#         self.norm1 = build_norm_layer(channels, 'LN')
#         self.post_norm = post_norm
#         self.TreeSSM = Tree_SSM(
#                 d_model=channels,
#                 d_state=1,
#                 ssm_ratio=2,
#                 ssm_rank_ratio=2,
#                 dt_rank='auto',
#                 act_layer=nn.SiLU,
#                 # ==========================
#                 d_conv=3,
#                 conv_bias=False,
#                 # ==========================
#                 dropout=0.0,
#             )
#         self.drop_path = DropPath(drop_path) if drop_path > 0. \
#             else nn.Identity()
#         self.norm2 = build_norm_layer(channels, 'LN')
#         self.mlp = MLPLayer(in_features=channels,
#                             hidden_features=int(channels * mlp_ratio),
#                             act_layer=act_layer,
#                             drop=drop)
#         self.layer_scale = layer_scale is not None
#         if self.layer_scale:
#             self.gamma1 = nn.Parameter(layer_scale * torch.ones(channels),
#                                        requires_grad=True)
#             self.gamma2 = nn.Parameter(layer_scale * torch.ones(channels),
#                                        requires_grad=True)
#     def forward(self, x):

#         def _inner_forward(x):
#             if not self.layer_scale:
#                 if self.post_norm:
#                     x = x + self.drop_path(self.norm1(self.TreeSSM(x)))
#                     x = x + self.drop_path(self.norm2(self.mlp(x)))
#                 else:
#                     x = x + self.drop_path(self.TreeSSM(self.norm1(x)))
#                     x = x + self.drop_path(self.mlp(self.norm2(x)))
#                 return x
#             if self.post_norm:
#                 x = x + self.drop_path(self.gamma1 * self.norm1(self.TreeSSM(x)))
#                 x = x + self.drop_path(self.gamma2 * self.norm2(self.mlp(x)))
#             else:
#                 x = x + self.drop_path(self.gamma1 * self.TreeSSM(self.norm1(x)))
#                 x = x + self.drop_path(self.gamma2 * self.mlp(self.norm2(x)))
#             return x

#         if self.with_cp and x.requires_grad:
#             x = checkpoint.checkpoint(_inner_forward, x)
#         else:
#             x = _inner_forward(x)
#         return x

# class to_channels_first(nn.Module):

#     def __init__(self):
#         super().__init__()

#     def forward(self, x):
#         return x.permute(0, 3, 1, 2)


# class to_channels_last(nn.Module):

#     def __init__(self):
#         super().__init__()

#     def forward(self, x):
#         return x.permute(0, 2, 3, 1)

# class MLPLayer(nn.Module):
#     r""" MLP layer of GrootV
#     Args:
#         in_features (int): number of input features
#         hidden_features (int): number of hidden features
#         out_features (int): number of output features
#         act_layer (str): activation layer
#         drop (float): dropout rate
#     """

#     def __init__(self,
#                  in_features,
#                  hidden_features=None,
#                  out_features=None,
#                  act_layer='GELU',
#                  drop=0.):
#         super().__init__()
#         out_features = out_features or in_features
#         hidden_features = hidden_features or in_features
#         self.fc1 = nn.Linear(in_features, hidden_features)
#         self.act = build_act_layer(act_layer)
#         self.fc2 = nn.Linear(hidden_features, out_features)
#         self.drop = nn.Dropout(drop)

#     def forward(self, x):
#         x = self.fc1(x)
#         x = self.act(x)
#         x = self.drop(x)
#         x = self.fc2(x)
#         x = self.drop(x)
#         return x

# def build_act_layer(act_layer):
#     if act_layer == 'ReLU':
#         return nn.ReLU(inplace=True)
#     elif act_layer == 'SiLU':
#         return nn.SiLU(inplace=True)
#     elif act_layer == 'GELU':
#         return nn.GELU()

#     raise NotImplementedError(f'build_act_layer does not support {act_layer}')

# def build_norm_layer(dim,
#                      norm_layer,
#                      in_format='channels_last',
#                      out_format='channels_last',
#                      eps=1e-6):
#     layers = []
#     if norm_layer == 'BN':
#         if in_format == 'channels_last':
#             layers.append(to_channels_first())
#         layers.append(nn.BatchNorm2d(dim))
#         if out_format == 'channels_last':
#             layers.append(to_channels_last())
#     elif norm_layer == 'LN':
#         if in_format == 'channels_first':
#             layers.append(to_channels_last())
#         layers.append(nn.LayerNorm(dim, eps=eps))
#         if out_format == 'channels_first':
#             layers.append(to_channels_first())
#     else:
#         raise NotImplementedError(
#             f'build_norm_layer does not support {norm_layer}')
#     return nn.Sequential(*layers)

# class ConvResidualBlocks(nn.Module):
#     """Conv and residual block used in BasicVSR.

#     Args:
#         num_in_ch (int): Number of input channels. Default: 3.
#         num_out_ch (int): Number of output channels. Default: 64.
#         num_block (int): Number of residual blocks. Default: 15.
#     """

#     def __init__(self, num_in_ch=3, num_out_ch=64, num_block=15):
#         super().__init__()
#         self.main = nn.Sequential(
#             nn.Conv2d(num_in_ch, num_out_ch, 3, 1, 1, bias=True), nn.LeakyReLU(negative_slope=0.1, inplace=True),
#             make_layer(ResidualBlockNoBN, num_block, num_feat=num_out_ch))

#     def forward(self, fea):
#         return self.main(fea)

# class DownsampleLayer(nn.Module):
#     r""" Downsample layer of GrootV
#     Args:
#         channels (int): number of input channels
#         norm_layer (str): normalization layer
#     """

#     def __init__(self, channels, norm_layer='LN'):
#         super().__init__()
#         self.conv = nn.Conv2d(channels,
#                               2 * channels,
#                               kernel_size=3,
#                               stride=2,
#                               padding=1,
#                               bias=False)
#         self.norm = build_norm_layer(2 * channels, norm_layer,
#                                      'channels_first', 'channels_last')

#     def forward(self, x):
#         x = self.conv(x.permute(0, 3, 1, 2))
#         x = self.norm(x)
#         return x