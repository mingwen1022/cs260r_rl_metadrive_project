"""Custom SB3 policies used by the racing trainer."""

from __future__ import annotations

from typing import Union

import gymnasium as gym
import torch as th
from torch import nn

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import get_device


def _build_branch_mlp(
    input_dim: int,
    layer_dims: list[int],
    activation_fn: type[nn.Module],
) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    last_dim = input_dim
    for curr_dim in layer_dims:
        layers.append(nn.Linear(last_dim, curr_dim))
        layers.append(activation_fn())
        last_dim = curr_dim
    return nn.Sequential(*layers), last_dim


def _build_conv_branch(
    input_dim: int,
    conv_channels: list[int],
    kernel_size: int,
    branch_output_dim: int,
    activation_fn: type[nn.Module],
) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    in_channels = 1
    padding = kernel_size // 2
    for out_channels in conv_channels:
        layers.append(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode="circular",
            )
        )
        layers.append(activation_fn())
        in_channels = out_channels
    layers.append(nn.Flatten())
    layers.append(nn.Linear(in_channels * input_dim, branch_output_dim))
    layers.append(activation_fn())
    return nn.Sequential(*layers), branch_output_dim


class BranchFeaturesExtractor(BaseFeaturesExtractor):
    """Semantic branch encoder for the fixed 161-dim racing state."""

    DEFAULT_SPLITS = {
        "side_detector": (0, 72),
        "ego_core": (72, 79),
        "navi": (79, 89),
        "lidar": (89, 161),
    }
    DEFAULT_BRANCH_HIDDEN_DIMS = {
        "side_detector": [64, 64],
        "ego_navi": [64, 64],
        "lidar": [64, 64],
    }
    DEFAULT_FUSED_DIM = 256

    def __init__(
        self,
        observation_space: gym.Space,
        features_dim: int = DEFAULT_FUSED_DIM,
        activation_fn: type[nn.Module] = nn.Tanh,
        activation_name: str | None = None,
        split_dims: dict[str, tuple[int, int]] | None = None,
        branch_hidden_dims: dict[str, list[int]] | None = None,
        fused_dim: int | None = None,
    ) -> None:
        if not isinstance(observation_space, gym.spaces.Box):
            raise ValueError("BranchFeaturesExtractor requires a Box observation space.")
        if len(observation_space.shape) != 1:
            raise ValueError("BranchFeaturesExtractor expects a flat 1D observation.")
        obs_dim = int(observation_space.shape[0])
        self.split_dims = dict(split_dims or self.DEFAULT_SPLITS)
        required_keys = {"side_detector", "ego_core", "navi", "lidar"}
        if set(self.split_dims) != required_keys:
            raise ValueError(
                "split_dims must contain exactly: side_detector, ego_core, navi, lidar."
            )
        if self.split_dims["side_detector"][0] != 0 or self.split_dims["lidar"][1] != obs_dim:
            raise ValueError(
                "BranchFeaturesExtractor split_dims must cover the full observation in order."
            )
        self.branch_hidden_dims = {
            key: list(value)
            for key, value in (branch_hidden_dims or self.DEFAULT_BRANCH_HIDDEN_DIMS).items()
        }
        if set(self.branch_hidden_dims) != {"side_detector", "ego_navi", "lidar"}:
            raise ValueError(
                "branch_hidden_dims must contain exactly: side_detector, ego_navi, lidar."
            )
        self.activation_name = activation_name or getattr(activation_fn, "__name__", "Tanh")
        if not issubclass(activation_fn, nn.Module):
            raise ValueError("activation_fn must be an nn.Module subclass.")
        self._activation_fn = activation_fn
        fused_dim = int(features_dim if fused_dim is None else fused_dim)
        super().__init__(observation_space, features_dim=fused_dim)
        self.fused_dim = fused_dim

        side_dim = self.split_dims["side_detector"][1] - self.split_dims["side_detector"][0]
        ego_dim = self.split_dims["ego_core"][1] - self.split_dims["ego_core"][0]
        navi_dim = self.split_dims["navi"][1] - self.split_dims["navi"][0]
        lidar_dim = self.split_dims["lidar"][1] - self.split_dims["lidar"][0]
        ego_navi_dim = ego_dim + navi_dim

        self.side_branch, side_out_dim = _build_branch_mlp(
            side_dim, self.branch_hidden_dims["side_detector"], activation_fn
        )
        self.ego_navi_branch, ego_navi_out_dim = _build_branch_mlp(
            ego_navi_dim, self.branch_hidden_dims["ego_navi"], activation_fn
        )
        self.lidar_branch, lidar_out_dim = _build_branch_mlp(
            lidar_dim, self.branch_hidden_dims["lidar"], activation_fn
        )
        fusion_in_dim = side_out_dim + ego_navi_out_dim + lidar_out_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, fused_dim),
            activation_fn(),
        )

    def forward(self, observations: th.Tensor) -> th.Tensor:
        side_slice = slice(*self.split_dims["side_detector"])
        ego_slice = slice(*self.split_dims["ego_core"])
        navi_slice = slice(*self.split_dims["navi"])
        lidar_slice = slice(*self.split_dims["lidar"])

        side_features = self.side_branch(observations[..., side_slice])
        ego_navi = th.cat(
            [observations[..., ego_slice], observations[..., navi_slice]], dim=-1
        )
        ego_navi_features = self.ego_navi_branch(ego_navi)
        lidar_features = self.lidar_branch(observations[..., lidar_slice])
        fused = th.cat([side_features, ego_navi_features, lidar_features], dim=-1)
        return self.fusion(fused)

    def export_metadata(self) -> dict[str, object]:
        return {
            "class_name": type(self).__name__,
            "split_dims": {key: list(value) for key, value in self.split_dims.items()},
            "branch_hidden_dims": {
                key: list(value) for key, value in self.branch_hidden_dims.items()
            },
            "fused_dim": self.fused_dim,
            "activation_name": self.activation_name,
        }


class ConvBranchFeaturesExtractor(BaseFeaturesExtractor):
    """Semantic extractor using lightweight 1D CNNs for 72-d ring inputs."""

    DEFAULT_SPLITS = BranchFeaturesExtractor.DEFAULT_SPLITS
    DEFAULT_EGO_NAVI_HIDDEN_DIMS = [64, 64]
    DEFAULT_CONV_CHANNELS = [16, 16]
    DEFAULT_KERNEL_SIZE = 5
    DEFAULT_BRANCH_OUTPUT_DIM = 64
    DEFAULT_FUSED_DIM = 256

    def __init__(
        self,
        observation_space: gym.Space,
        features_dim: int = DEFAULT_FUSED_DIM,
        activation_fn: type[nn.Module] = nn.Tanh,
        activation_name: str | None = None,
        split_dims: dict[str, tuple[int, int]] | None = None,
        ego_navi_hidden_dims: list[int] | None = None,
        conv_channels: list[int] | None = None,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
        branch_output_dim: int = DEFAULT_BRANCH_OUTPUT_DIM,
        fused_dim: int | None = None,
    ) -> None:
        if not isinstance(observation_space, gym.spaces.Box):
            raise ValueError("ConvBranchFeaturesExtractor requires a Box observation space.")
        if len(observation_space.shape) != 1:
            raise ValueError("ConvBranchFeaturesExtractor expects a flat 1D observation.")
        obs_dim = int(observation_space.shape[0])
        self.split_dims = dict(split_dims or self.DEFAULT_SPLITS)
        required_keys = {"side_detector", "ego_core", "navi", "lidar"}
        if set(self.split_dims) != required_keys:
            raise ValueError(
                "split_dims must contain exactly: side_detector, ego_core, navi, lidar."
            )
        if self.split_dims["side_detector"][0] != 0 or self.split_dims["lidar"][1] != obs_dim:
            raise ValueError(
                "ConvBranchFeaturesExtractor split_dims must cover the full observation in order."
            )
        if not issubclass(activation_fn, nn.Module):
            raise ValueError("activation_fn must be an nn.Module subclass.")
        self.activation_name = activation_name or getattr(activation_fn, "__name__", "Tanh")
        self.ego_navi_hidden_dims = list(
            ego_navi_hidden_dims or self.DEFAULT_EGO_NAVI_HIDDEN_DIMS
        )
        self.conv_channels = list(conv_channels or self.DEFAULT_CONV_CHANNELS)
        self.kernel_size = int(kernel_size)
        self.branch_output_dim = int(branch_output_dim)
        fused_dim = int(features_dim if fused_dim is None else fused_dim)
        super().__init__(observation_space, features_dim=fused_dim)
        self.fused_dim = fused_dim

        side_dim = self.split_dims["side_detector"][1] - self.split_dims["side_detector"][0]
        ego_dim = self.split_dims["ego_core"][1] - self.split_dims["ego_core"][0]
        navi_dim = self.split_dims["navi"][1] - self.split_dims["navi"][0]
        lidar_dim = self.split_dims["lidar"][1] - self.split_dims["lidar"][0]
        ego_navi_dim = ego_dim + navi_dim

        self.side_branch, side_out_dim = _build_conv_branch(
            side_dim,
            self.conv_channels,
            self.kernel_size,
            self.branch_output_dim,
            activation_fn,
        )
        self.ego_navi_branch, ego_navi_out_dim = _build_branch_mlp(
            ego_navi_dim,
            self.ego_navi_hidden_dims,
            activation_fn,
        )
        self.lidar_branch, lidar_out_dim = _build_conv_branch(
            lidar_dim,
            self.conv_channels,
            self.kernel_size,
            self.branch_output_dim,
            activation_fn,
        )
        fusion_in_dim = side_out_dim + ego_navi_out_dim + lidar_out_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, fused_dim),
            activation_fn(),
        )

    def forward(self, observations: th.Tensor) -> th.Tensor:
        side_slice = slice(*self.split_dims["side_detector"])
        ego_slice = slice(*self.split_dims["ego_core"])
        navi_slice = slice(*self.split_dims["navi"])
        lidar_slice = slice(*self.split_dims["lidar"])

        side_features = self.side_branch(
            observations[..., side_slice].unsqueeze(-2)
        )
        ego_navi = th.cat(
            [observations[..., ego_slice], observations[..., navi_slice]], dim=-1
        )
        ego_navi_features = self.ego_navi_branch(ego_navi)
        lidar_features = self.lidar_branch(
            observations[..., lidar_slice].unsqueeze(-2)
        )
        fused = th.cat([side_features, ego_navi_features, lidar_features], dim=-1)
        return self.fusion(fused)

    def export_metadata(self) -> dict[str, object]:
        return {
            "class_name": type(self).__name__,
            "split_dims": {key: list(value) for key, value in self.split_dims.items()},
            "ego_navi_hidden_dims": list(self.ego_navi_hidden_dims),
            "conv_channels": list(self.conv_channels),
            "kernel_size": self.kernel_size,
            "branch_output_dim": self.branch_output_dim,
            "fused_dim": self.fused_dim,
            "activation_name": self.activation_name,
        }


class LayerNormMlpExtractor(nn.Module):
    """MlpExtractor variant that inserts LayerNorm before each activation."""

    def __init__(
        self,
        feature_dim: int,
        net_arch: Union[list[int], dict[str, list[int]]],
        activation_fn: type[nn.Module],
        device: Union[th.device, str] = "auto",
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        device = get_device(device)

        if isinstance(net_arch, dict):
            pi_layers_dims = net_arch.get("pi", [])
            vf_layers_dims = net_arch.get("vf", [])
        else:
            pi_layers_dims = vf_layers_dims = net_arch

        self.policy_net, self.latent_dim_pi = self._build_branch(
            feature_dim,
            pi_layers_dims,
            activation_fn,
            layer_norm_eps,
        )
        self.value_net, self.latent_dim_vf = self._build_branch(
            feature_dim,
            vf_layers_dims,
            activation_fn,
            layer_norm_eps,
        )

        self.policy_net = self.policy_net.to(device)
        self.value_net = self.value_net.to(device)

    @staticmethod
    def _build_branch(
        input_dim: int,
        layer_dims: list[int],
        activation_fn: type[nn.Module],
        layer_norm_eps: float,
    ) -> tuple[nn.Sequential, int]:
        layers: list[nn.Module] = []
        last_dim = input_dim
        for curr_dim in layer_dims:
            layers.append(nn.Linear(last_dim, curr_dim))
            layers.append(nn.LayerNorm(curr_dim, eps=layer_norm_eps))
            layers.append(activation_fn())
            last_dim = curr_dim
        return nn.Sequential(*layers), last_dim

    def forward(self, features: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)


class LayerNormActorCriticPolicy(ActorCriticPolicy):
    """ActorCriticPolicy that swaps the default MLP extractor for LayerNorm MLP."""

    def __init__(self, *args, layer_norm_eps: float = 1e-5, **kwargs) -> None:
        self.layer_norm_eps = layer_norm_eps
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = LayerNormMlpExtractor(
            self.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
            layer_norm_eps=self.layer_norm_eps,
        )


class PlainActorCriticPolicy(ActorCriticPolicy):
    """Explicit plain MLP policy variant without LayerNorm in the trunk."""

    def __init__(self, *args, layer_norm_eps: float = 1e-5, **kwargs) -> None:
        self.layer_norm_eps = layer_norm_eps
        super().__init__(*args, **kwargs)
