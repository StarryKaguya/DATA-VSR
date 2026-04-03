import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.utils.registry import ARCH_REGISTRY
from .arch_util import ResidualBlockNoBN, flow_warp, make_layer
from .spynet_arch import SpyNet
import torch.fft as fft
import torch_dct as dct


@ARCH_REGISTRY.register()
class DATAVSR_Base_DDEB(nn.Module):
    """RSTE_version2
    compared with RSTE_version1, we add the DNN network for spatial nad temporal mask generation
    """

    def __init__(
        self,
        num_feat=64,
        stride=4,
        frame_stride=3,
        dct_threshold=150,
        shallow_num_block=5,
        ltam_num_block=5,
        sen_num_block=20,
        spynet_path=None,
        cab_scale=0.1,
    ):

        super().__init__()

        self.mid_channels = num_feat
        self.keyframe_stride = frame_stride
        # self.flow_threshold = flow_threshold
        self.dct_threshold = dct_threshold
        self.stride = stride
        self.dynamic_mask = AdaptiveMask(stride*stride*num_feat)
        # optical flow network for feature alignment
        self.spynet = SpyNet(load_path=spynet_path)
        self.feat_extractor = ShallowFeatureExtractor(in_channels=3, out_channels=num_feat, num_blocks=shallow_num_block,cab_scale=cab_scale)
        self.LTAM = LTAM(
            stride=self.stride,
            mid_channels=num_feat,
            num_blocks=ltam_num_block,
        )
        # spatial-enhancement module
        self.enhancement = SEN(
            stride=self.stride,
            mid_channels=self.mid_channels,
            cab_scale=cab_scale,
            num_blocks=sen_num_block,
        )
        # upsample
        self.fusion = nn.Conv2d(3 * num_feat, num_feat, 1, 1, 0, bias=True)
        self.upconv1 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(num_feat, 64 * 4, 3, 1, 1, bias=True)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

        self.pixel_shuffle = nn.PixelShuffle(2)

        self.img_upsample = nn.Upsample(
            scale_factor=4, mode="bilinear", align_corners=False
        )
        # activation function
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def check_if_mirror_extended(self, lrs):
        """Check whether the input is a mirror-extended sequence.

        If mirror-extended, the i-th (i=0, ..., t-1) frame is equal to the
        (t-1-i)-th frame.

        Args:
            lrs (tensor): Input LR images with shape (n, t, c, h, w)
        """

        self.is_mirror_extended = False
        if lrs.size(1) % 2 == 0:
            lrs_1, lrs_2 = torch.chunk(lrs, 2, dim=1)
            if torch.norm(lrs_1 - lrs_2.flip(1)) == 0:
                self.is_mirror_extended = True

    def compute_flow(self, lrs):
        """Compute optical flow using SPyNet for feature warping.

        Note that if the input is an mirror-extended sequence, 'flows_forward'
        is not needed, since it is equal to 'flows_backward.flip(1)'.

        Args:
            lrs (tensor): Input LR images with shape (n, t, c, h, w)

        Return:
        +-.......................................................................................................................+
            tuple(Tensor): Optical flow. 'flows_forward' corresponds to the
                flows used for forward-time propagation (current to previous).
                'flows_backward' corresponds to the flows used for
                backward-time propagation (current to next).
        """

        n, t, c, h, w = lrs.size()
        lrs_1 = lrs[:, :-1, :, :, :].reshape(-1, c, h, w)  # 除了最后一帧之外的所有帧
        lrs_2 = lrs[:, 1:, :, :, :].reshape(-1, c, h, w)  # 除了第一帧之外的所有帧

        flows_backward = self.spynet(lrs_1, lrs_2).view(
            n, t - 1, 2, h, w
        )  # lrs_1是ref，lrs_2是support，计算support到ref的光流

        if self.is_mirror_extended:  # flows_forward = flows_backward.flip(1)
            flows_forward = None
        else:
            flows_forward = self.spynet(lrs_2, lrs_1).view(n, t - 1, 2, h, w)

        return flows_forward, flows_backward

    def split_into_patches(self, frame, stride=8):
        """
        将低分辨率帧划分为16x16的patch
        Args:
            frame (torch.Tensor): 输入的低分辨率帧，shape为(n, C, height, width)
            patch_size (int): patch的大小，默认为64

        Returns:
            torch.Tensor: 划分好的patches，shape为(n, num_patches, C, patch_size, patch_size)
        """
        batch, channels, _, _ = frame.size()
        # (n, C, height, width)->(n, C, height//patch_size, width//patch_size,patch_size,patch_size)
        patches = frame.unfold(2, stride, stride).unfold(3, stride, stride)
        # (n, C, height//patch_size, width//patch_size,patch_size,patch_size)->(n, C, height//patch_size*width//patch_size,patch_size,patch_size)
        patches = patches.contiguous().view(batch, channels, -1, stride, stride)
        return patches.permute(0, 2, 1, 3, 4)

    def generate_TextureMask(self, frame, dct_threshold=150, stride=4):
        """
        判断patch是光滑的还是复杂纹理的，并生成掩码
        Args:
            frame (torch.Tensor): 输入的低分辨率帧，shape为(n, 3, height, width)
            frequency_threshold (float): 用于判断复杂度的阈值，默认为0.5

        Returns:
            torch.Tensor: 生成的(height // patch_size) x (width // patch_size)的纹理复杂度掩码，True代表对应Patch是复杂纹理
            shape为(n, height // patch_size, width // patch_size)
        """
        # (n, num_patches, C, patch_size, patch_size)
        patches = self.split_into_patches(frame, stride)
        # dct转换
        dct_result = dct.dct_2d(patches)
        # 计算频域能量
        energy = dct_result ** 2
        # 计算频率分量的平均值，shape为(n, num_patches)
        mean_energy = torch.mean(energy, dim=(-3, -2, -1))
        # 计算70%分位数的阈值
        # dct_threshold = torch.topk(mean_energy.view(-1), int(mean_energy.numel() * (100 - 99) / 100.0), largest=False).values[-1]
        # 根据阈值判断复杂度，shape为(n, num_patches)
        is_complex_texture = mean_energy <= dct_threshold
        # 将结果reshape成一个8x8的掩码，shape为(n, 4, 4)，一个训练集的默认情况
        mask = is_complex_texture.view(
            frame.size(0), frame.size(2) // stride, frame.size(3) // stride
        )
        # mask = torch.ones_like(mask).bool()
        return mask

    def generate_ReversedDynamicMask(self, feats):
        """
        通过AdaptiveMask类通过每个时间帧的Patch较下一时间帧的特征强度区别来判断当前时间帧的Patch是否为动态的
        Args:
            feats (torch.Tensor): 浅层提取后的特征(n, t, c, h, w)
        Returns:
            reversed_dynamic_mask, torch.Tensor: shape为(n, t-1, h // self.stride, w // self.stride)的掩码，True代表对应Patch是动态的
        """
        n, t, c, h, w = feats.shape
        # 计算相邻时间帧之间的特征差异
        diff = torch.abs(feats[:, :-1] - feats[:, 1:]).view(-1, c, h, w)  # shape=[n*(t-1),c,h,w]
        # 窗口大小为 4x4
        window_size = (self.stride, self.stride)
        # 调整 h 和 w 使其能被 window_size 整除
        new_h = (h // window_size[0]) * window_size[0]
        new_w = (w // window_size[1]) * window_size[1]
        # 裁剪 diff 的 h 和 w 维度
        diff = diff[:, :, :new_h, :new_w]
        # 重新调整形状以引入 4x4 的窗口
        diff = diff.view(-1, c, h // window_size[0], window_size[0], w // window_size[1], window_size[1])
        # 调整维度顺序，将窗口维度放在一起
        diff = diff.permute(0, 2, 4, 3, 5, 1).contiguous()  # 形状: (n*(t-1), h//4, w//4, 4, 4, c)
        # 将 h//4, w//4 和窗口维度合并，得到目标形状
        diff = diff.view(-1, (h // window_size[0]) * (w // window_size[1]), c * window_size[0] * window_size[1])  # 形状：(n*(t-1), h//4 * w//4, 4*4*c)
        # 通过AdaptiveMask生成动态掩码
        if self.training:
            mask, maskloss = self.dynamic_mask(diff)
        else:
            mask = self.dynamic_mask(diff)
        mask = mask.view(n, t-1, h // window_size[0], w // window_size[1], 1).squeeze(-1)
        if self.training:
            return mask, maskloss
        else:
            return mask

    def generate_DynamicMask(self, feats):
        """
        通过AdaptiveMask类通过每个时间帧的Patch较上一时间帧的特征强度区别来判断当前时间帧的Patch是否为动态的
        Args:
            feats (torch.Tensor): 浅层提取后的特征(n, t, c, h, w)
        Returns:
            dynamic_mask, torch.Tensor: shape为(n, t-1, h // self.stride, w // self.stride)的掩码，True代表对应Patch是动态的
        """
        n, t, c, h, w = feats.shape
        # 计算相邻时间帧之间的特征差异
        diff = torch.abs(feats[:, 1:] - feats[:, :-1]).view(-1,c,h,w) # shape=[n*(t-1),c,h,w]
        # 窗口大小为 4x4
        window_size = (self.stride, self.stride)
        # 调整 h 和 w 使其能被 window_size 整除
        new_h = (h // window_size[0]) * window_size[0]
        new_w = (w // window_size[1]) * window_size[1]
        # 裁剪 diff 的 h 和 w 维度
        diff = diff[:, :, :new_h, :new_w]
        # 重新调整形状以引入 4x4 的窗口
        diff = diff.view(-1, c, h // window_size[0], window_size[0], w // window_size[1], window_size[1])
        # 调整维度顺序，将窗口维度放在一起
        diff = diff.permute(0, 2, 4, 3, 5, 1).contiguous()  # 形状: (n*(t-1), h//4, w//4, 4, 4, c)
        # 将 h//4, w//4 和窗口维度合并，得到目标形状
        diff = diff.view(-1, (h // window_size[0]) * (w // window_size[1]), c * window_size[0] * window_size[1]) # 形状：(n*(t-1), h//4 * w//4, 4*4*c)
        # 通过AdaptiveMask生成动态掩码
        if self.training:
            mask, maskloss = self.dynamic_mask(diff)
        else:
            mask = self.dynamic_mask(diff)
        mask = mask.view(n, t-1, h // window_size[0], w // window_size[1], 1).squeeze(-1)
        if self.training:
            return mask,maskloss
        else:
            return mask

    def forward(self, lrs, to_cpu=False):
        """Forward function for RSTE-Net.
        Args:
            lrs (Tensor): Input LR sequence with shape (n, t, c, h, w).
        Returns:
            Tensor: Output HR sequence with shape (n, t, c, 4h, 4w).
        """
        n, t, c, h, w = lrs.size()
        assert h >= 64 and w >= 64, (
            "The height and width of inputs should be at least 64, "
            f"but got {h} and {w}."
        )
        # check whether the input is an extended sequence
        self.check_if_mirror_extended(lrs)
        # compute optical flow
        flows_forward, flows_backward = self.compute_flow(lrs)  # (1,29,2,64,64)
        # 初始化关键帧之间的光流累积
        flow_accumulate = torch.zeros(
            size=(n, 2, h // self.stride, w // self.stride),
            device=flows_backward.device,
            dtype=flows_backward.dtype,
        )
        outputs = self.feat_extractor(lrs.view(-1, c, h, w)).view(n, t, -1, h, w)
        # if self.training:
        #     dynamic_masks, maskloss = self.generate_DynamicMask(outputs) #(n, t-1, h // self.stride, w // self.stride)
        #     back_dynamic_masks ,back_maskloss = self.generate_ReversedDynamicMask(outputs)
        #     mask_loss = (maskloss + back_maskloss) / 2
        # else:
        #     dynamic_masks = self.generate_DynamicMask(outputs) #(n, t-1, h // self.stride, w // self.stride)
        #     back_dynamic_masks = self.generate_ReversedDynamicMask(outputs)
        outputs = torch.unbind(
            outputs, dim=1
        )
        outputs = list(outputs)  # 元组转为list
        keyframe_idx_forward = list(range(0, t, self.keyframe_stride))  # 关键帧
        keyframe_idx_backward = list(range(t - 1, 0, 0 - self.keyframe_stride))
        # backward-time propgation
        feat_buffers = []
        # 存储经过不同程度的特征分解（tokenization）后的稀疏特征。
        sparse_feat_buffers_s1 = []
        sparse_feat_buffers_s2 = []
        sparse_feat_buffers_s3 = []
        index_feat_buffers_s1 = []
        feat_prop = lrs.new_zeros(n, self.mid_channels, h, w)  # (1,64,64,64)
        grid_y, grid_x = torch.meshgrid(
            torch.arange(0, h // self.stride), torch.arange(0, w // self.stride)
        )  # patch_size为4x4,(16,16)
        location_update = (
            torch.stack([grid_x, grid_y], dim=0).type_as(lrs).expand(n, -1, -1, -1)
        )  # 扩大维度，值复制
        tmp_mask = torch.ones(n,self.stride,self.stride).bool()
        for i in range(t - 1, -1, -1):
            lr_curr = lrs[:, i, :, :, :]  # 低分辨率帧,(1,3,64,64)
            lr_curr_feat = outputs[i]  # LR帧提取后对应的特征,(1,64,64,64)
            if i < t - 1:  # no warping required for the last timestep
                flow = flows_backward[:, i, :, :, :]#(n,2,h,w)
                feat_prop = flow_warp(
                    feat_prop, flow.permute(0, 2, 3, 1), padding_mode="border"
                )
                flow = (
                    F.adaptive_avg_pool2d(flow, (h // self.stride, w // self.stride))
                    / self.stride
                )
                flow_accumulate += flow
                # dynamic_mask = back_dynamic_masks[:,i,:,:]
                location_update = flow_warp(
                    location_update,
                    flow_accumulate.permute(0, 2, 3, 1),
                    padding_mode="border",
                    interpolation="nearest",
                )  # n , 2t , h , w
                flow_accumulate = torch.where(flow_accumulate.abs() > 0.5, torch.zeros_like(flow_accumulate), flow_accumulate)
                # list 变 tensor
                sparse_feat_buffer_s1 = torch.stack(sparse_feat_buffers_s1, dim=1)
                sparse_feat_buffer_s2 = torch.stack(sparse_feat_buffers_s2, dim=1)
                sparse_feat_buffer_s3 = torch.stack(sparse_feat_buffers_s3, dim=1)
                index_feat_buffer_s1 = torch.stack(index_feat_buffers_s1, dim=1)

                # start_time_ltam = time.time()
                feat_prop = self.LTAM(
                    lr_curr_feat,
                    index_feat_buffer_s1,
                    feat_prop,
                    sparse_feat_buffer_s1,
                    sparse_feat_buffer_s2,
                    sparse_feat_buffer_s3,
                    location_update,
                    tmp_mask,
                )
                # init the location map
                if i in keyframe_idx_backward:
                    flow_accumulate.zero_()
                    # n , 2t , h , w
                    location_update = torch.cat(
                        [
                            location_update,
                            torch.stack([grid_x, grid_y], dim=0)
                            .type_as(lrs)
                            .expand(n, -1, -1, -1),
                        ],
                        dim=1,
                    )

            if i == t - 1:
                feat_prop = self.LTAM(
                    lr_curr_feat,
                    None,
                    feat_prop,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            # texture_mask = self.generate_TextureMask(
            #     lr_curr, dct_threshold=150, stride=self.stride
            # )
            texture_mask = torch.ones(n,self.stride,self.stride).bool()
            feat_prop = self.enhancement(feat_prop, texture_mask)
            feat_buffers.append(feat_prop)
            if i in keyframe_idx_backward:
                # feature tokenization *4
                # bs * c * h * w --> # bs * (c*4*4) * (h//4*w//4)
                sparse_feat_prop_s1 = F.unfold(
                    feat_prop,
                    kernel_size=(self.stride, self.stride),
                    padding=0,
                    stride=self.stride,
                )
                # bs * (c*4*4) * (h//4*w//4) -->  bs * (c*4*4) * h//4 * w//4
                sparse_feat_prop_s1 = F.fold(
                    sparse_feat_prop_s1,
                    output_size=(h // self.stride, w // self.stride),
                    kernel_size=(1, 1),
                    padding=0,
                    stride=1,
                )
                sparse_feat_buffers_s1.append(sparse_feat_prop_s1)

                # bs * c * h * w --> # bs * (c*4*4) * (h//4*w//4)
                index_feat_prop_s1 = F.unfold(
                    lr_curr_feat,
                    kernel_size=(self.stride, self.stride),
                    padding=0,
                    stride=self.stride,
                )
                # bs * (c*4*4) * (h//4*w//4) -->  bs * (c*4*4) * h//4 * w//4
                index_feat_prop_s1 = F.fold(
                    index_feat_prop_s1,
                    output_size=(h // self.stride, w // self.stride),
                    kernel_size=(1, 1),
                    padding=0,
                    stride=1,
                )
                index_feat_buffers_s1.append(index_feat_prop_s1)

                # feature tokenization *6
                # bs * c * h * w --> # bs * (c*6*6) * (h//4*w//4)
                sparse_feat_prop_s2 = F.unfold(
                    feat_prop,
                    kernel_size=(int(1.5 * self.stride), int(1.5 * self.stride)),
                    padding=int(0.25 * self.stride),
                    stride=self.stride,
                )
                # torch.fold大白话理解：kernel_size预设为unfold时的，剩余的就是通道数
                # bs * (c*6*6) * (h//4*w//4) -->  bs * c * (h*1.5) * (w*1.5)
                sparse_feat_prop_s2 = F.fold(
                    sparse_feat_prop_s2,
                    output_size=(int(1.5 * h), int(1.5 * w)),
                    kernel_size=(int(1.5 * self.stride), int(1.5 * self.stride)),
                    padding=0,
                    stride=int(1.5 * self.stride),
                )  # stride这样设置是为了保证最终output_side
                # bs * c * (h*1.5) * (w*1.5) -->  bs * c * h * w
                sparse_feat_prop_s2 = F.adaptive_avg_pool2d(sparse_feat_prop_s2, (h, w))
                # bs * c * h * w --> # bs * (c*4*4) * (h//4*w//4)
                sparse_feat_prop_s2 = F.unfold(
                    sparse_feat_prop_s2,
                    kernel_size=(self.stride, self.stride),
                    padding=0,
                    stride=self.stride,
                )
                # bs * (c*4*4) * (h//4*w//4) -->  bs * (c*4*4) * h//4 * w//4
                sparse_feat_prop_s2 = F.fold(
                    sparse_feat_prop_s2,
                    output_size=(h // self.stride, w // self.stride),
                    kernel_size=(1, 1),
                    padding=0,
                    stride=1,
                )
                sparse_feat_buffers_s2.append(sparse_feat_prop_s2)

                # feature tokenization * 8
                # bs * c * h * w --> # bs * (c*8*8) * (h//4*w//4)
                sparse_feat_prop_s3 = F.unfold(
                    feat_prop,
                    kernel_size=(int(2 * self.stride), int(2 * self.stride)),
                    padding=int(0.5 * self.stride),
                    stride=self.stride,
                )
                # bs * (c*8*8) * (h//4*w//4) -->  bs * c * (h*2) * (w*2)
                sparse_feat_prop_s3 = F.fold(
                    sparse_feat_prop_s3,
                    output_size=(int(2 * h), int(2 * w)),
                    kernel_size=(int(2 * self.stride), int(2 * self.stride)),
                    padding=0,
                    stride=int(2 * self.stride),
                )
                # bs * c * (h*2) * (w*2) -->  bs * c * h * w
                sparse_feat_prop_s3 = F.adaptive_avg_pool2d(sparse_feat_prop_s3, (h, w))
                # bs * c * h * w --> # bs * (c*4*4) * (h//4*w//4)
                sparse_feat_prop_s3 = F.unfold(
                    sparse_feat_prop_s3,
                    kernel_size=(self.stride, self.stride),
                    padding=0,
                    stride=self.stride,
                )
                # bs * (c*4*4) * (h//4*w//4) -->  bs * (c*4*4) * h//4 * w//4
                sparse_feat_prop_s3 = F.fold(
                    sparse_feat_prop_s3,
                    output_size=(h // self.stride, w // self.stride),
                    kernel_size=(1, 1),
                    padding=0,
                    stride=1,
                )
                sparse_feat_buffers_s3.append(sparse_feat_prop_s3)

        outputs_back = feat_buffers[::-1]
        flow_accumulate.zero_()
        del location_update
        del feat_buffers
        del sparse_feat_buffers_s1
        del sparse_feat_buffers_s2
        del sparse_feat_buffers_s3
        del index_feat_buffers_s1

        # forward-time propagation and upsampling
        final_out = []
        sparse_feat_buffers_s1 = []
        sparse_feat_buffers_s2 = []
        sparse_feat_buffers_s3 = []
        index_feat_buffers_s1 = []
        flow_accumulate.zero_()
        # start_time2 = time.time()
        feat_prop = torch.zeros_like(feat_prop)
        grid_y, grid_x = torch.meshgrid(
            torch.arange(0, h // self.stride), torch.arange(0, w // self.stride)
        )
        location_update = (
            torch.stack([grid_x, grid_y], dim=0).type_as(lrs).expand(n, -1, -1, -1)
        )
        for i in range(0, t):
            lr_curr = lrs[:, i, :, :, :]
            lr_curr_feat = outputs[i]
            if i > 0:  # no warping required for the first timestep
                if flows_forward is not None:
                    flow = flows_forward[:, i - 1, :, :, :]
                else:
                    flow = flows_backward[:, -i, :, :, :]
                feat_prop = flow_warp(
                    feat_prop, flow.permute(0, 2, 3, 1), padding_mode="border"
                )
                # update the location map
                flow = (
                    F.adaptive_avg_pool2d(flow, (h // self.stride, w // self.stride))
                    / self.stride
                )
                flow_accumulate += flow
                # dynamic_mask = dynamic_masks[:,i-1,:,:]
                # 原地操作，更加高效
                location_update = flow_warp(
                    location_update,
                    flow_accumulate.permute(0, 2, 3, 1),
                    padding_mode="border",
                    interpolation="nearest",
                )  # n , 2t , h , w
                flow_accumulate = torch.where(flow_accumulate.abs() > 0.5, torch.zeros_like(flow_accumulate), flow_accumulate)

                sparse_feat_buffer_s1 = torch.stack(sparse_feat_buffers_s1, dim=1)
                sparse_feat_buffer_s2 = torch.stack(sparse_feat_buffers_s2, dim=1)
                sparse_feat_buffer_s3 = torch.stack(sparse_feat_buffers_s3, dim=1)
                index_feat_buffer_s1 = torch.stack(index_feat_buffers_s1, dim=1)

                # start_time_ltam = time.time()
                feat_prop = self.LTAM(
                    lr_curr_feat,
                    index_feat_buffer_s1,
                    feat_prop,
                    sparse_feat_buffer_s1,
                    sparse_feat_buffer_s2,
                    sparse_feat_buffer_s3,
                    location_update,
                    tmp_mask,
                )
                # init the location map
                if i in keyframe_idx_forward:
                    flow_accumulate.zero_()
                    location_update = torch.cat(
                        [
                            location_update,
                            torch.stack([grid_x, grid_y], dim=0)
                            .type_as(lrs)
                            .expand(n, -1, -1, -1),
                        ],
                        dim=1,
                    )
            if i == 0:
                feat_prop = self.LTAM(
                    lr_curr_feat,
                    None,
                    feat_prop,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            # texture_mask = self.generate_TextureMask(
            #     lr_curr, dct_threshold=150, stride=self.stride
            # )
            texture_mask = torch.ones(n,self.stride,self.stride).bool()
            feat_prop = self.enhancement(feat_prop, texture_mask)
            if i in keyframe_idx_forward:
                # feature tokenization *4
                # bs * c * h * w --> # bs * (c*4*4) * (h//4*w//4)
                sparse_feat_prop_s1 = F.unfold(
                    feat_prop,
                    kernel_size=(self.stride, self.stride),
                    padding=0,
                    stride=self.stride,
                )
                # bs * (c*4*4) * (h//4*w//4) -->  bs * (c*4*4) * h//4 * w//4
                sparse_feat_prop_s1 = F.fold(
                    sparse_feat_prop_s1,
                    output_size=(h // self.stride, w // self.stride),
                    kernel_size=(1, 1),
                    padding=0,
                    stride=1,
                )
                sparse_feat_buffers_s1.append(sparse_feat_prop_s1)

                # bs * c * h * w --> # bs * (c*4*4) * (h//4*w//4)
                index_feat_prop_s1 = F.unfold(
                    lr_curr_feat,
                    kernel_size=(self.stride, self.stride),
                    padding=0,
                    stride=self.stride,
                )
                # bs * (c*4*4) * (h//4*w//4) -->  bs * (c*4*4) * h//4 * w//4
                index_feat_prop_s1 = F.fold(
                    index_feat_prop_s1,
                    output_size=(h // self.stride, w // self.stride),
                    kernel_size=(1, 1),
                    padding=0,
                    stride=1,
                )
                index_feat_buffers_s1.append(index_feat_prop_s1)

                # feature tokenization *6
                # bs * c * h * w --> # bs * (c*6*6) * (h//4*w//4)
                sparse_feat_prop_s2 = F.unfold(
                    feat_prop,
                    kernel_size=(int(1.5 * self.stride), int(1.5 * self.stride)),
                    padding=int(0.25 * self.stride),
                    stride=self.stride,
                )
                # bs * (c*6*6) * (h//4*w//4) -->  bs * c * (h*1.5) * (w*1.5)
                sparse_feat_prop_s2 = F.fold(
                    sparse_feat_prop_s2,
                    output_size=(int(1.5 * h), int(1.5 * w)),
                    kernel_size=(int(1.5 * self.stride), int(1.5 * self.stride)),
                    padding=0,
                    stride=int(1.5 * self.stride),
                )
                # bs * c * (h*1.5) * (w*1.5) -->  bs * c * h * w
                sparse_feat_prop_s2 = F.adaptive_avg_pool2d(sparse_feat_prop_s2, (h, w))
                # bs * c * h * w --> # bs * (c*4*4) * (h//4*w//4)
                sparse_feat_prop_s2 = F.unfold(
                    sparse_feat_prop_s2,
                    kernel_size=(self.stride, self.stride),
                    padding=0,
                    stride=self.stride,
                )
                # bs * (c*4*4) * (h//4*w//4) -->  bs * (c*4*4) * h//4 * w//4
                sparse_feat_prop_s2 = F.fold(
                    sparse_feat_prop_s2,
                    output_size=(h // self.stride, w // self.stride),
                    kernel_size=(1, 1),
                    padding=0,
                    stride=1,
                )
                sparse_feat_buffers_s2.append(sparse_feat_prop_s2)

                # feature tokenization *8
                # bs * c * h * w --> # bs * (c*8*8) * (h//4*w//4)
                sparse_feat_prop_s3 = F.unfold(
                    feat_prop,
                    kernel_size=(int(2 * self.stride), int(2 * self.stride)),
                    padding=int(0.5 * self.stride),
                    stride=self.stride,
                )
                # bs * (c*8*8) * (h//4*w//4) -->  bs * c * (h*2) * (w*2)
                sparse_feat_prop_s3 = F.fold(
                    sparse_feat_prop_s3,
                    output_size=(int(2 * h), int(2 * w)),
                    kernel_size=(int(2 * self.stride), int(2 * self.stride)),
                    padding=0,
                    stride=int(2 * self.stride),
                )
                # bs * c * (h*2) * (w*2) -->  bs * c * h * w
                sparse_feat_prop_s3 = F.adaptive_avg_pool2d(sparse_feat_prop_s3, (h, w))
                # bs * c * h * w --> # bs * (c*4*4) * (h//4*w//4)
                sparse_feat_prop_s3 = F.unfold(
                    sparse_feat_prop_s3,
                    kernel_size=(self.stride, self.stride),
                    padding=0,
                    stride=self.stride,
                )
                # bs * (c*4*4) * (h//4*w//4) -->  bs * (c*4*4) * h//4 * w//4
                sparse_feat_prop_s3 = F.fold(
                    sparse_feat_prop_s3,
                    output_size=(h // self.stride, w // self.stride),
                    kernel_size=(1, 1),
                    padding=0,
                    stride=1,
                )
                sparse_feat_buffers_s3.append(sparse_feat_prop_s3)

            out = torch.cat([outputs_back[i], lr_curr_feat, feat_prop], dim=1)
            out = self.lrelu(self.fusion(out))
            out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
            out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
            out = self.lrelu(self.conv_hr(out))
            out = self.conv_last(out)

            base = self.img_upsample(lr_curr)
            out += base
            if to_cpu:
                final_out.append(out.cpu())
            else:
                final_out.append(out)

        del location_update
        del sparse_feat_buffers_s1
        del sparse_feat_buffers_s2
        del sparse_feat_buffers_s3
        del index_feat_buffers_s1
        # end_time = time.time()
        # print(f"total time:{end_time - start_time}")
        if self.training:
            return torch.stack(final_out, dim=1)
        else:
            return torch.stack(final_out, dim=1)

class ShallowFeatureExtractor(nn.Module):
    def __init__(self, in_channels, out_channels=64, num_blocks=5,cab_scale=None):
        super().__init__()

        main = []
        # a convolution used to match the channels of the residual blocks
        main.append(nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True))
        main.append(nn.LeakyReLU(negative_slope=0.1, inplace=True))
        for i in range(num_blocks):
            main.append(RSFBlock(mid_channels=out_channels,cab_scale=cab_scale))

        self.main = nn.Sequential(*main)

    def forward(self, feat):
        """
        Forward function for ResidualBlocksWithInputConv.

        Args:
            feat (Tensor): Input feature with shape (n, in_channels, h, w)

        Returns:
            Tensor: Output feature with shape (n, out_channels, h, w)
        """
        out = self.main(feat)
        return out

class SEN(nn.Module):
    def __init__(self, stride=4, mid_channels=64,cab_scale=None, st_scale=None, aux_scale=None,num_blocks=25):
        super().__init__()
        self.stride = stride
        main = []
        main.append(make_layer(ResidualBlockNoBN, num_blocks-5, num_feat=mid_channels))
        main2 = []
        main2.append(make_layer(ResidualBlockNoBN, 5, num_feat=mid_channels))
        main3 = []
        for i in range(5):
            main3.append(RSFBlock(mid_channels=mid_channels,cab_scale=cab_scale))
        self.coarse_extract = nn.Sequential(*main)
        self.exact_extract = nn.Sequential(*main2)
        self.ddem = nn.Sequential(*main3)


    def base_forward(self, lr_curr_feat):
        coarse_feat = self.coarse_extract(lr_curr_feat)
        exact_feat = self.exact_extract(coarse_feat)
        exact_feat = self.ddem(exact_feat)
        return exact_feat

    def refine_forward(self, lr_curr_feat, texure_mask):
        n, c, h, w = lr_curr_feat.size()
        feat_len = int(c * self.stride * self.stride)
        feat_num = int((h // self.stride) * (w // self.stride))
        coarse_feat = self.coarse_extract(lr_curr_feat)
        indices_complex = torch.nonzero(texure_mask, as_tuple=True)
        # n * c * h * w --> # n * (c*4*4) * (h//4*w//4)
        coarse_feat = F.unfold(
            coarse_feat,
            kernel_size=(self.stride, self.stride),
            padding=0,
            stride=self.stride,
        )
        # n * (c*4*4) * (h//4*w//4) -> n * (c*4*4) * (h//4) * (w//4)
        coarse_feat = F.fold(
            coarse_feat,
            output_size=(h // self.stride, w // self.stride),
            kernel_size=(1, 1),
            padding=0,
            stride=1,
        )
        # n * (c*4*4) * (h//4) * (w//4) -> (n*valid_patch_num) * (c*4*4)
        exact_feat = coarse_feat[
            indices_complex[0], :, indices_complex[1], indices_complex[2]
        ]
        # exact feature extraction
        # (n*valid_patch_num) * (c*4*4) --> (n*valid_patch_num)*c*4*4
        exact_feat = self.exact_extract(
            exact_feat.view(-1, c, self.stride, self.stride)
        )
        coarse_feat[indices_complex[0], :, indices_complex[1], indices_complex[2]] = (
            exact_feat.view(-1, c * self.stride * self.stride)
        )
        # n * (c*4*4) * (h//4) * (w//4) --> n  * (c*4*4) * (h//4*w//4)
        coarse_feat = F.unfold(
            coarse_feat, kernel_size=(1, 1), padding=0, stride=1
        ).view(n, feat_len, feat_num)
        # n * (c*4*4) * (h//4*w//4) --> n * c * h * w
        coarse_feat = F.fold(
            coarse_feat,
            output_size=(h, w),
            kernel_size=(self.stride, self.stride),
            padding=0,
            stride=self.stride,
        )
        out = self.ddem(coarse_feat)
        return out

    def forward(self, lr_curr_feat, texure_mask=None):
        return self.base_forward(lr_curr_feat=lr_curr_feat)
        # return self.refine_forward(lr_curr_feat,texure_mask=texure_mask)

class LTAM(nn.Module):
    def __init__(self, stride=4, mid_channels=64, num_blocks=5):
        super().__init__()
        self.mid_channels = mid_channels
        self.stride = stride
        self.fusion = nn.Conv2d(3 * 64, 64, 3, 1, 1, bias=True)  # 融合不同尺度特征
        self.resblock_propagation = AlignmentFusion(
            2 * mid_channels, mid_channels, num_blocks
        )

    def forward(
        self,
        lr_curr_feat,
        index_feat_set_s1,
        anchor_feat,
        sparse_feat_set_s1,
        sparse_feat_set_s2,
        sparse_feat_set_s3,
        location_feat,
        dynamic_mask=None,
    ):
        if dynamic_mask is None:
            return self.resblock_propagation(torch.cat([lr_curr_feat, anchor_feat], dim=1))
        else:
            return self.base_forward(
                lr_curr_feat,
                index_feat_set_s1,
                anchor_feat,
                sparse_feat_set_s1,
                sparse_feat_set_s2,
                sparse_feat_set_s3,
                location_feat,
            )
            # return self.refine_forward(
            #     lr_curr_feat,
            #     index_feat_set_s1,
            #     anchor_feat,
            #     sparse_feat_set_s1,
            #     sparse_feat_set_s2,
            #     sparse_feat_set_s3,
            #     location_feat,
            #     dynamic_mask=dynamic_mask
            # )

    def base_forward(
        self,
        curr_feat,
        index_feat_set_s1,
        anchor_feat,
        sparse_feat_set_s1,
        sparse_feat_set_s2,
        sparse_feat_set_s3,
        location_feat,
    ):
        n, c, h, w = anchor_feat.size()
        t = sparse_feat_set_s1.size(1)
        feat_len = int(c * self.stride * self.stride)
        feat_num = int((h // self.stride) * (w // self.stride))
        curr_feat_origin = curr_feat
        # grid_flow [0,h-1][0,w-1] -> [-1,1][-1,1]
        grid_flow = (
            location_feat.contiguous()
            .view(n, t, 2, h // self.stride, w // self.stride)
            .permute(0, 1, 3, 4, 2)
        )
        grid_flow_x = (
            2.0 * grid_flow[:, :, :, :, 0] / max(w // self.stride - 1, 1) - 1.0
        )
        grid_flow_y = (
            2.0 * grid_flow[:, :, :, :, 1] / max(h // self.stride - 1, 1) - 1.0
        )
        grid_flow = torch.stack((grid_flow_x, grid_flow_y), dim=4)
        # grid_sample规定光流处于(-1,1)
        output_s1 = F.grid_sample(
            sparse_feat_set_s1.contiguous().view(
                -1,
                (c * self.stride * self.stride),
                (h // self.stride),
                (w // self.stride),
            ),
            grid_flow.contiguous().view(-1, (h // self.stride), (w // self.stride), 2),
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )  # (nt) * (c*4*4) * (h//4) * (w//4)
        output_s2 = F.grid_sample(
            sparse_feat_set_s2.contiguous().view(
                -1,
                (c * self.stride * self.stride),
                (h // self.stride),
                (w // self.stride),
            ),
            grid_flow.contiguous().view(-1, (h // self.stride), (w // self.stride), 2),
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )  # (nt) * (c*4*4) * (h//4) * (w//4)
        output_s3 = F.grid_sample(
            sparse_feat_set_s3.contiguous().view(
                -1,
                (c * self.stride * self.stride),
                (h // self.stride),
                (w // self.stride),
            ),
            grid_flow.contiguous().view(-1, (h // self.stride), (w // self.stride), 2),
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )  # (nt) * (c*4*4) * (h//4) * (w//4)
        index_output_s1 = F.grid_sample(
            index_feat_set_s1.contiguous().view(
                -1,
                (c * self.stride * self.stride),
                (h // self.stride),
                (w // self.stride),
            ),
            grid_flow.contiguous().view(-1, (h // self.stride), (w // self.stride), 2),
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )  # (nt) * (c*4*4) * (h//4) * (w//4)
        # n * c * h * w --> # n * (c*4*4) * (h//4*w//4)
        curr_feat = F.unfold(
            curr_feat,
            kernel_size=(self.stride, self.stride),
            padding=0,
            stride=self.stride,
        )
        # n * (c*4*4) * (h//4*w//4) --> n * (h//4*w//4) * (c*4*4)
        curr_feat = curr_feat.permute(0, 2, 1)
        curr_feat = F.normalize(curr_feat, dim=2).unsqueeze(
            3
        )  # n * (h//4*w//4) * (c*4*4) * 1

        # n * t * (c*4*4) * h//4 * w//4 --> nt * (c*4*4) * h//4 * w//4
        index_output_s1 = index_output_s1.contiguous().view(
            n * t,
            (c * self.stride * self.stride),
            (h // self.stride),
            (w // self.stride),
        )
        # nt * (c*4*4) * h//4 * w//4 --> n * t * (c*4*4) * (h//4*w//4)
        index_output_s1 = F.unfold(
            index_output_s1, kernel_size=(1, 1), padding=0, stride=1
        ).view(n, -1, feat_len, feat_num)
        # n * t * (c*4*4) * (h//4*w//4) --> n * (h//4*w//4) * t * (c*4*4)
        index_output_s1 = index_output_s1.permute(0, 3, 1, 2)
        index_output_s1 = F.normalize(
            index_output_s1, dim=3
        )  # n * (h//4*w//4) * t * (c*4*4)
        # [ n * (h//4*w//4) * t * (c*4*4) ]  *  [ n * (h//4*w//4) * (c*4*4) * 1 ]  -->  n * (h//4*w//4) * t
        matrix_index = torch.matmul(index_output_s1, curr_feat).squeeze(
            3
        )  # n * (h//4*w//4) * t
        matrix_index = matrix_index.view(
            n, feat_num, t
        )  # n * (h//4*w//4) * t 表示近似程度
        corr_soft, corr_index = torch.max(matrix_index, dim=2)  # n * (h//4*w//4)
        # n * (h//4*w//4) --> n * (c*4*4) * (h//4*w//4)
        corr_soft = corr_soft.unsqueeze(1).expand(-1, feat_len, -1)
        # n * (c*4*4) * (h//4*w//4) --> n * c * h * w
        corr_soft = F.fold(
            corr_soft,
            output_size=(h, w),
            kernel_size=(self.stride, self.stride),
            padding=0,
            stride=self.stride,
        )
        # Aggr
        # n * t * (c*4*4) * h//4 * w//4 --> nt * (c*4*4) * h//4 * w//4
        output_s1 = output_s1.contiguous().view(
            n * t,
            (c * self.stride * self.stride),
            (h // self.stride),
            (w // self.stride),
        )
        # nt * (c*4*4) * h//4 * w//4 --> n * t * (c*4*4) * (h//4*w//4)
        output_s1 = F.unfold(output_s1, kernel_size=(1, 1), padding=0, stride=1).view(
            n, -1, feat_len, feat_num
        )
        # n * t * (c*4*4) * (h//4*w//4) --> n * 1 * (c*4*4) * (h//4*w//4)
        # 在t选出feat_len个最相关轨迹
        output_s1 = torch.gather(
            output_s1.contiguous().view(n, t, feat_len, feat_num),
            1,
            corr_index.view(n, 1, 1, feat_num).expand(-1, -1, feat_len, -1),
        )  # n * 1 * (c*4*4) * (h//4*w//4)
        # n * 1 * (c*4*4) * (h//4*w//4)  --> n * (c*4*4) * (h//4*w//4)
        output_s1 = output_s1.squeeze(1)
        # n * (c*4*4) * (h//4*w//4) --> n * c * h * w
        output_s1 = F.fold(
            output_s1,
            output_size=(h, w),
            kernel_size=(self.stride, self.stride),
            padding=0,
            stride=self.stride,
        )

        # Aggr
        # n * t * (c*4*4) * h//4 * w//4 --> nt * (c*4*4) * h//4 * w//4
        output_s2 = output_s2.contiguous().view(
            n * t,
            (c * self.stride * self.stride),
            (h // self.stride),
            (w // self.stride),
        )
        # nt * (c*4*4) * h//4 * w//4 --> n * t * (c*4*4) * (h//4*w//4)
        output_s2 = F.unfold(output_s2, kernel_size=(1, 1), padding=0, stride=1).view(
            n, -1, feat_len, feat_num
        )
        # n * t * (c*4*4) * (h//4*w//4) --> n * 1 * (c*4*4) * (h//4*w//4)
        output_s2 = torch.gather(
            output_s2.contiguous().view(n, t, feat_len, feat_num),
            1,
            corr_index.view(n, 1, 1, feat_num).expand(-1, -1, feat_len, -1),
        )  # n * 1 * (c*4*4) * (h//4*w//4)
        # n * 1 * (c*4*4) * (h//4*w//4) --> n * (c*4*4) * (h//4*w//4)
        output_s2 = output_s2.squeeze(1)
        # n * (c*4*4) * (h//4*w//4) --> n * c * h * w
        output_s2 = F.fold(
            output_s2,
            output_size=(h, w),
            kernel_size=(self.stride, self.stride),
            padding=0,
            stride=self.stride,
        )

        # Aggr
        # n * t * (c*4*4) * h//4 * w//4 --> nt * (c*4*4) * h//4 * w//4
        output_s3 = output_s3.contiguous().view(
            n * t,
            (c * self.stride * self.stride),
            (h // self.stride),
            (w // self.stride),
        )
        # nt * (c*4*4) * h//4 * w//4 --> n * t * (c*4*4) * (h//4*w//4)
        output_s3 = F.unfold(output_s3, kernel_size=(1, 1), padding=0, stride=1).view(
            n, -1, feat_len, feat_num
        )
        # n * t * (c*4*4) * (h//4*w//4) --> n * 1 * (c*4*4) * (h//4*w//4)
        output_s3 = torch.gather(
            output_s3.contiguous().view(n, t, feat_len, feat_num),
            1,
            corr_index.view(n, 1, 1, feat_num).expand(-1, -1, feat_len, -1),
        )  # n * 1 * (c*4*4) * (h//4*w//4)
        # n * 1 * (c*4*4) * (h//4*w//4) --> n * (c*4*4) * (h//4*w//4)
        output_s3 = output_s3.squeeze(1)
        # n * (c*4*4) * (h//4*w//4) --> n * c * h * w
        output_s3 = F.fold(
            output_s3,
            output_size=(h, w),
            kernel_size=(self.stride, self.stride),
            padding=0,
            stride=self.stride,
        )

        out = torch.cat([output_s1, output_s2, output_s3], dim=1)
        out = self.fusion(out)
        out = out * corr_soft
        out += anchor_feat
        out = torch.cat(
            [curr_feat_origin, out],
            dim=1,
        )
        out = self.resblock_propagation(out)
        return out

    def refine_forward(
        self,
        lr_curr_feat,
        index_feat_set_s1,
        anchor_feat,
        sparse_feat_set_s1,
        sparse_feat_set_s2,
        sparse_feat_set_s3,
        location_feat,
        dynamic_mask=None,
    ):

        n, c, h, w = anchor_feat.size()  # feat_prop
        t = sparse_feat_set_s1.size(1)
        feat_len = int(c * self.stride * self.stride)
        feat_num = int((h // self.stride) * (w // self.stride))

        grid_flow = (
            location_feat.contiguous()
            .view(n, t, 2, h // self.stride, w // self.stride)
            .permute(0, 1, 3, 4, 2)
        )
        grid_flow_x = (
            2.0 * grid_flow[:, :, :, :, 0] / max(w // self.stride - 1, 1) - 1.0
        )
        grid_flow_y = (
            2.0 * grid_flow[:, :, :, :, 1] / max(h // self.stride - 1, 1) - 1.0
        )
        grid_flow = torch.stack(
            (grid_flow_x, grid_flow_y), dim=4
        )  # grid_flow指向了新的张量，很好地避免了对tensor参数进行修改

        output_s1 = F.grid_sample(
            sparse_feat_set_s1.contiguous().view(
                -1,
                (c * self.stride * self.stride),
                (h // self.stride),
                (w // self.stride),
            ),
            grid_flow.contiguous().view(-1, (h // self.stride), (w // self.stride), 2),
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )  # (nt) * (c*4*4) * (h//4) * (w//4)
        output_s2 = F.grid_sample(
            sparse_feat_set_s2.contiguous().view(
                -1,
                (c * self.stride * self.stride),
                (h // self.stride),
                (w // self.stride),
            ),
            grid_flow.contiguous().view(-1, (h // self.stride), (w // self.stride), 2),
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )  # (nt) * (c*4*4) * (h//4) * (w//4)
        output_s3 = F.grid_sample(
            sparse_feat_set_s3.contiguous().view(
                -1,
                (c * self.stride * self.stride),
                (h // self.stride),
                (w // self.stride),
            ),
            grid_flow.contiguous().view(-1, (h // self.stride), (w // self.stride), 2),
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )  # (nt) * (c*4*4) * (h//4) * (w//4)
        index_output_s1 = F.grid_sample(
            index_feat_set_s1.contiguous().view(
                -1,
                (c * self.stride * self.stride),
                (h // self.stride),
                (w // self.stride),
            ),
            grid_flow.contiguous().view(-1, (h // self.stride), (w // self.stride), 2),
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )  # (nt) * (c*4*4) * (h//4) * (w//4)
        # dynamic_mask_shape = (n, h // self.stride, w // self.stride)
        indices_dynamic = torch.nonzero(dynamic_mask, as_tuple=True) #indices_dynamic_shape = (3,idx_num)
        dynamic_patch_num = indices_dynamic[0].size(0) # dynamic_num
        # (nt) * (c*4*4) * (h//4) * (w//4) -> n * t * (c*4*4) * (h//4) * (w//4)
        # ->(n*dynamic_patch_num) * t * (c*4*4) -> n * dynamic_patch_num * t * (c*4*4)
        output_s1 = output_s1.view(
            -1,
            t,
            (c * self.stride * self.stride),
            (h // self.stride),
            (w // self.stride),
        )[indices_dynamic[0], :, :, indices_dynamic[1], indices_dynamic[2]].view(
            n, -1, t, (c * self.stride * self.stride)
        )
        output_s2 = output_s2.view(
            -1,
            t,
            (c * self.stride * self.stride),
            (h // self.stride),
            (w // self.stride),
        )[indices_dynamic[0], :, :, indices_dynamic[1], indices_dynamic[2]].view(
            n, -1, t, (c * self.stride * self.stride)
        )
        output_s3 = output_s3.view(
            -1,
            t,
            (c * self.stride * self.stride),
            (h // self.stride),
            (w // self.stride),
        )[indices_dynamic[0], :, :, indices_dynamic[1], indices_dynamic[2]].view(
            n, -1, t, (c * self.stride * self.stride)
        )
        index_output_s1 = index_output_s1.view(
            -1,
            t,
            (c * self.stride * self.stride),
            (h // self.stride),
            (w // self.stride),
        )[indices_dynamic[0], :, :, indices_dynamic[1], indices_dynamic[2]].view(
            n, -1, t, (c * self.stride * self.stride)
        )
        # n * c * h * w --> # n * (c*4*4) * (h//4*w//4)
        lr_curr_feat_dynamic = F.unfold(
            lr_curr_feat,
            kernel_size=(self.stride, self.stride),
            padding=0,
            stride=self.stride,
        )
        # n * (c*4*4) * (h//4*w//4) -> n * (c*4*4) * (h//4) * (w//4)
        lr_curr_feat_dynamic = F.fold(
            lr_curr_feat_dynamic,
            output_size=(h // self.stride, w // self.stride),
            kernel_size=(1, 1),
            padding=0,
            stride=1,
        )
        # n * (c*4*4) * (h//4) * (w//4) -> n * valid_num * (c*4*4)
        lr_curr_feat_dynamic = lr_curr_feat_dynamic[
            indices_dynamic[0], :, indices_dynamic[1], indices_dynamic[2]
        ].view(n, -1, (c * self.stride * self.stride))
        # n * valid_num * (c*4*4) -> n * valid_num * (c*4*4) * 1
        lr_curr_feat_dynamic_nor = F.normalize(lr_curr_feat_dynamic, dim=2).unsqueeze(3)
        # n * dynamic_patch_num * t * (c*4*4)
        index_output_s1 = F.normalize(index_output_s1, dim=3)

        # [n * dynamic_patch_num * t * (c*4*4) ]  *  [ n * dynamic_patch_num * (c*4*4) * 1 ]
        # -->  n * dynamic_patch_num * t
        matrix_index = torch.matmul(index_output_s1, lr_curr_feat_dynamic_nor).squeeze(
            3
        )
        # n * (dynamic_patch_num) * t --> n * (dynamic_patch_num)
        corr_soft, corr_index = torch.max(matrix_index, dim=2)

        # Aggr
        # n * (dynamic_patch_num) * t * (c*4*4) --> n * (dynamic_patch_num) * 1 * (c*4*4)，在t维度选出feat_len个最相关的patch
        output_s1 = torch.gather(
            output_s1,
            2,
            corr_index.view(n, dynamic_patch_num, 1, 1).expand(-1, -1, -1, feat_len),
        )  # n * 1 * (c*4*4) * (dynamic_patch_num)
        # n * (dynamic_patch_num) * 1 * (c*4*4) -- > n * (dynamic_patch_num) *(c*4*4) --> (n*dynamic_patch_num)*c*4*4
        output_s1 = output_s1.squeeze(2).view(-1, c, self.stride, self.stride)

        # Aggr
        # n * (dynamic_patch_num) * t * (c*4*4) --> n * (dynamic_patch_num) * 1 * (c*4*4)，在t维度选出feat_len个最相关的patch
        output_s2 = torch.gather(
            output_s2,
            2,
            corr_index.view(n, dynamic_patch_num, 1, 1).expand(-1, -1, -1, feat_len),
        )  # n * 1 * (c*4*4) * (dynamic_patch_num)
        # n * (dynamic_patch_num) * 1 * (c*4*4) -- > n * (dynamic_patch_num) *(c*4*4) --> (n*dynamic_patch_num)*c*4*4
        output_s2 = output_s2.squeeze(2).view(-1, c, self.stride, self.stride)

        # Aggr
        # n * (dynamic_patch_num) * t * (c*4*4) --> n * (dynamic_patch_num) * 1 * (c*4*4)，在t维度选出feat_len个最相关的patch
        output_s3 = torch.gather(
            output_s3,
            2,
            corr_index.view(n, dynamic_patch_num, 1, 1).expand(-1, -1, -1, feat_len),
        )  # n * 1 * (c*4*4) * (dynamic_patch_num)
        # n * (dynamic_patch_num) * 1 * (c*4*4) -- > n * (dynamic_patch_num) *(c*4*4) --> (n*dynamic_patch_num)*c*4*4
        output_s3 = output_s3.squeeze(2).view(-1, c, self.stride, self.stride)

        # (n*dynamic_patch_num)*c*4*4 --> (n*dynamic_patch_num)*(3*c)*4*4
        out = torch.cat([output_s1, output_s2, output_s3], dim=1)
        # (n*dynamic_patch_num)*(3*c)*4*4 --> (n*dynamic_patch_num)*c*4*4 -->n*dynamic_patch_num*c*4*4
        out = self.fusion(out)
        # (n*dynamic_patch_num)*(c*4*4)
        out = out.view(-1, (c * self.stride * self.stride))
        # n * (dynamic_patch_num) --> (n*dynamic_patch_num)*(c*4*4)
        corr_soft = (
            corr_soft.unsqueeze(2)
            .expand(-1, -1, (c * self.stride * self.stride))
            .view(-1, (c * self.stride * self.stride))
        )
        # (n*dynamic_patch_num)*(c*4*4)
        out = out * corr_soft
        # n * c * h * w --> # n * (c*4*4) * (h//4*w//4)
        anchor_feat = F.unfold(
            anchor_feat,
            kernel_size=(self.stride, self.stride),
            padding=0,
            stride=self.stride,
        )
        # n * (c*4*4) * (h//4*w//4) -> n * (c*4*4) * (h//4) * (w//4)
        anchor_feat = F.fold(
            anchor_feat,
            output_size=(h // self.stride, w // self.stride),
            kernel_size=(1, 1),
            padding=0,
            stride=1,
        )
        # (n*dynamic_patch_num)*(c*4*4)
        anchor_feat[
            indices_dynamic[0], :, indices_dynamic[1], indices_dynamic[2]
        ] += out
        # n * (c*4*4) * (h//4) * (w//4) --> n  * (c*4*4) * (h//4*w//4)
        anchor_feat = F.unfold(
            anchor_feat, kernel_size=(1, 1), padding=0, stride=1
        ).view(n, feat_len, feat_num)
        # n * (c*4*4) * (h//4*w//4) --> n * c * h * w
        anchor_feat = F.fold(
            anchor_feat,
            output_size=(h, w),
            kernel_size=(self.stride, self.stride),
            padding=0,
            stride=self.stride,
        )
        out = torch.cat(
            [lr_curr_feat, anchor_feat],
            dim=1,
        )
        out = self.resblock_propagation(out)

        return out

class ResidualBlocksWithInputConv(nn.Module):
    """Residual blocks with a convolution in front.

    Args:
        in_channels (int): Number of input channels of the first conv.
        out_channels (int): Number of channels of the residual blocks.
            Default: 64.
        num_blocks (int): Number of residual blocks. Default: 5.
    """

    def __init__(self, in_channels, out_channels=64, num_blocks=5):
        super().__init__()

        main = []

        # a convolution used to match the channels of the residual blocks
        main.append(nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True))
        main.append(nn.LeakyReLU(negative_slope=0.1, inplace=True))
        # residual blocks
        main.append(make_layer(ResidualBlockNoBN, num_blocks, num_feat=out_channels))

        self.main = nn.Sequential(*main)

    def forward(self, feat):
        """
        Forward function for ResidualBlocksWithInputConv.

        Args:
            feat (Tensor): Input feature with shape (n, in_channels, h, w)

        Returns:
            Tensor: Output feature with shape (n, out_channels, h, w)
        """
        return self.main(feat)

class AlignmentFusion(nn.Module):
    def __init__(self, in_channels, out_channels=64, num_blocks=5):
        super().__init__()

        main = []

        # a convolution used to match the channels of the residual blocks
        main.append(nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True))
        main.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
        main.append(make_layer(ResidualBlockNoBN, num_blocks, num_feat=out_channels))
        self.main = nn.Sequential(*main)

    def forward(self, feat):

        return self.main(feat)

class ResidualBlocksNoBN(nn.Module):
    """Residual blocks.

    Args:
        out_channels (int): Number of channels of the residual blocks.
            Default: 64.
        num_blocks (int): Number of residual blocks. Default: 50.
    """

    def __init__(self, num_feat=64, num_blocks=15):
        super().__init__()
        self.main = make_layer(ResidualBlockNoBN, num_blocks, num_feat=num_feat)

    def forward(self, feat):
        """
        Forward function for ResidualBlocksNoBN

        Args:
            feat (Tensor): Input feature with shape (n, num_feat, h, w)

        Returns:
            Tensor: Output feature with shape (n, num_feat, h, w)
        """
        return self.main(feat)


def flow_warp(
    x, flow, interpolation="bilinear", padding_mode="zeros", align_corners=True
):
    """Warp an image or a feature map with optical flow.

    Args:
        x (Tensor): Tensor with size (n, c, h, w).
        flow (Tensor): Tensor with size (n, h, w, 2). The last dimension is
            a two-channel, denoting the width and height relative offsets.
            Note that the values are not normalized to [-1, 1].
        interpolation (str): Interpolation mode: 'nearest' or 'bilinear'.
            Default: 'bilinear'.
        padding_mode (str): Padding mode: 'zeros' or 'border' or 'reflection'.
            Default: 'zeros'.
        align_corners (bool): Whether align corners. Default: True.

    Returns:
        Tensor: Warped image or feature map.
    """
    if x.size()[-2:] != flow.size()[1:3]:
        raise ValueError(
            f"The spatial sizes of input ({x.size()[-2:]}) and "
            f"flow ({flow.size()[1:3]}) are not the same."
        )
    _, _, h, w = x.size()
    # create mesh grid
    grid_y, grid_x = torch.meshgrid(torch.arange(0, h), torch.arange(0, w))
    grid = torch.stack((grid_x, grid_y), 2).type_as(x)  # (w, h, 2)
    grid.requires_grad = False

    grid_flow = grid + flow
    # scale grid_flow to [-1,1]
    grid_flow_x = 2.0 * grid_flow[:, :, :, 0] / max(w - 1, 1) - 1.0
    grid_flow_y = 2.0 * grid_flow[:, :, :, 1] / max(h - 1, 1) - 1.0
    grid_flow = torch.stack((grid_flow_x, grid_flow_y), dim=3)
    output = F.grid_sample(
        x,
        grid_flow,
        mode=interpolation,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
    return output


class Gumbel(nn.Module):
    '''
    Returns differentiable discrete outputs. Applies a Gumbel-Softmax trick on every element of x.
    '''
    def __init__(self, eps=1e-8):
        super(Gumbel, self).__init__()
        self.eps = eps

    def forward(self, x, gumbel_temp=1.0, gumbel_noise=True):#true
        if not self.training:  # no Gumbel noise during inference
            return (torch.sigmoid(x / gumbel_temp) >= 0.5).float()

        if gumbel_noise:
            eps = self.eps
            U1, U2 = torch.rand_like(x), torch.rand_like(x)
            g1, g2 = -torch.log(-torch.log(U1 + eps)+eps), - \
                torch.log(-torch.log(U2 + eps)+eps)
            x = x + g1 - g2

        soft = torch.sigmoid(x / gumbel_temp)
        hard = ((soft >= 0.5).float() - soft).detach() + soft
        #assert not torch.any(torch.isnan(hard))
        return hard

class AdaptiveMask(nn.Module):
    def __init__(self, dim):
        super(AdaptiveMask, self).__init__()
        self.rnn = nn.Linear(dim, 1)#1
        self.gumbel = Gumbel()

    def forward(self, x):
        '''
        x_shape = B_,N//3,C
        out_shape = B_,N//3,1,type boolean
        idx1 represents the index of the nodes that are kept, shape=(1,num_keep_node)
        idx2 represents the index of the nodes that are removed, shape=(1,B*N//3-num_keep_node)
        '''
        soft = self.rnn(x) #soft_shape=(B_,N//3,1)
        hard = self.gumbel(soft, gumbel_temp=2/3)#hard_shape=(B_,N//3,1)
        if self.training:
            maskloss = (hard.sum()/hard.numel()).float()  #maskloss_shape=(1)
            return hard, maskloss
        else:
            return hard
        # else:
        #     score= hard.reshape(1,-1) #score_shape=(1,B*N//3)
        #     num_keep_node = int(hard.sum()) #num_keep_node_shape=(1)
        #     idx = torch.argsort(score, dim=1, descending=True) #降序排序，idx_shape=(1,B*N//3)
        #     idx1 = idx[:, :num_keep_node] #idx1_shape=(1,num_keep_node)
        #     idx2 = idx[:, num_keep_node:] #idx2_shape=(1,B*N//3-num_keep_node)
        #     return hard, [idx1, idx2]

class RSFBlock(nn.Module):
    def __init__(
        self, mid_channels, compress_ratio=3, squeeze_factor=30, fft_norm="ortho", cab_scale = 0.01
    ):
        super(RSFBlock, self).__init__()
        self.cab_scale = cab_scale
        self.conv1 = nn.Conv2d(mid_channels , mid_channels // 2, 1, 1, 0)
        self.rb = ResBlock(mid_channels // 2)
        self.st = SpectralTransform(mid_channels // 2, fft_norm=fft_norm)
        self.conv2 = nn.Conv2d(mid_channels , mid_channels, 1, 1, 0)
        self.cab = CAB(mid_channels, compress_ratio, squeeze_factor)

    def forward(self, x):
        conv1_x = self.conv1(x)
        out = self.conv2(torch.cat([self.rb(conv1_x), self.st(conv1_x)], dim=1))
        cab_x = self.cab(x) * self.cab_scale
        out = out + x + cab_x
        return out

class CAB(nn.Module):
    def __init__(self, num_feat, compress_ratio=3, squeeze_factor=30):
        super(CAB, self).__init__()
        self.cab = nn.Sequential(
            nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
            ChannelAttention(num_feat, squeeze_factor),
        )

    def forward(self, x):
        return self.cab(x)


class ChannelAttention(nn.Module):
    """Channel attention used in RCAN.
    Args:
        num_feat (int): Channel number of intermediate features.
        squeeze_factor (int): Channel squeeze factor. Default: 16.
    """

    def __init__(self, num_feat, squeeze_factor=16):
        super(ChannelAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.attention(x)

class FourierUnit(nn.Module):
    def __init__(self, embed_dim, fft_norm="ortho"):
        super(FourierUnit, self).__init__()
        self.conv_layer = torch.nn.Conv2d(embed_dim * 2, embed_dim * 2, 1, 1, 0)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.fft_norm = fft_norm

    def forward(self, x):
        batch = x.shape[0]
        fft_dim = (-2, -1)
        ffted = torch.fft.rfftn(x, dim=fft_dim, norm=self.fft_norm)
        ffted = torch.stack((ffted.real, ffted.imag), dim=-1)  # (batch, c, h, w/2+1, 2)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()  # (batch, c, 2, h, w/2+1)
        ffted = ffted.view(
            (
                batch,
                -1,
            )
            + ffted.size()[3:]
        )
        ffted = self.conv_layer(ffted)  # (batch, c*2, h, w/2+1)
        ffted = self.lrelu(ffted)
        ffted = (
            ffted.view(
                (
                    batch,
                    -1,
                    2,
                )
                + ffted.size()[2:]
            )
            .permute(0, 1, 3, 4, 2)
            .contiguous()
        )  # (batch,c, t, h, w/2+1, 2)
        ffted = torch.complex(ffted[..., 0], ffted[..., 1])
        ifft_shape_slice = x.shape[-2:]
        output = torch.fft.irfftn(
            ffted, s=ifft_shape_slice, dim=fft_dim, norm=self.fft_norm
        )
        return output


class SpectralTransform(nn.Module):
    def __init__(self, embed_dim, fft_norm="ortho"):
        super(SpectralTransform, self).__init__()
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=False)
        self.fu = FourierUnit(embed_dim, fft_norm=fft_norm)

    def forward(self, x):
        x = self.lrelu(x)
        return x + self.fu(x)

class ResBlock(nn.Module):
    def __init__(self, embed_dim, compress_ratio=1):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(embed_dim, embed_dim // compress_ratio, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(embed_dim // compress_ratio, embed_dim, 3, 1, 1)

    def __call__(self, x):
        return self.conv2(self.relu(self.conv1(x)))