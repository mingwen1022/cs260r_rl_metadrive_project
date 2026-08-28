"""Exported trained racing agent."""

import os
import numpy as np
import torch
import torch.nn as nn


def _build_policy_mlp(input_dim, hidden_sizes, activation_name, arch_type="mlp", layer_norm_eps=1e-5):
    activation_cls = getattr(nn, activation_name, None)
    if activation_cls is None:
        raise ValueError(f"Unsupported activation function: {activation_name}")
    layers = []
    in_dim = input_dim
    for hidden_dim in hidden_sizes:
        layers.append(nn.Linear(in_dim, hidden_dim))
        if arch_type == "layernorm_mlp":
            layers.append(nn.LayerNorm(hidden_dim, eps=layer_norm_eps))
        layers.append(activation_cls())
        in_dim = hidden_dim
    return nn.Sequential(*layers), in_dim


class BranchFeaturesExtractor(nn.Module):
    def __init__(self, metadata):
        super().__init__()
        self.split_dims = {
            key: tuple(value) for key, value in metadata["split_dims"].items()
        }
        self.branch_hidden_dims = {
            key: list(value) for key, value in metadata["branch_hidden_dims"].items()
        }
        self.fused_dim = int(metadata["fused_dim"])
        self.activation_name = metadata["activation_name"]
        activation_cls = getattr(nn, self.activation_name, None)
        if activation_cls is None:
            raise ValueError(f"Unsupported activation function: {self.activation_name}")

        side_dim = self.split_dims["side_detector"][1] - self.split_dims["side_detector"][0]
        ego_dim = self.split_dims["ego_core"][1] - self.split_dims["ego_core"][0]
        navi_dim = self.split_dims["navi"][1] - self.split_dims["navi"][0]
        lidar_dim = self.split_dims["lidar"][1] - self.split_dims["lidar"][0]

        self.side_branch, side_out_dim = _build_policy_mlp(
            side_dim,
            self.branch_hidden_dims["side_detector"],
            self.activation_name,
            arch_type="mlp",
        )
        self.ego_navi_branch, ego_navi_out_dim = _build_policy_mlp(
            ego_dim + navi_dim,
            self.branch_hidden_dims["ego_navi"],
            self.activation_name,
            arch_type="mlp",
        )
        self.lidar_branch, lidar_out_dim = _build_policy_mlp(
            lidar_dim,
            self.branch_hidden_dims["lidar"],
            self.activation_name,
            arch_type="mlp",
        )
        fusion_in_dim = side_out_dim + ego_navi_out_dim + lidar_out_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, self.fused_dim),
            activation_cls(),
        )

    def forward(self, obs):
        side_slice = slice(*self.split_dims["side_detector"])
        ego_slice = slice(*self.split_dims["ego_core"])
        navi_slice = slice(*self.split_dims["navi"])
        lidar_slice = slice(*self.split_dims["lidar"])
        side_features = self.side_branch(obs[..., side_slice])
        ego_navi = torch.cat([obs[..., ego_slice], obs[..., navi_slice]], dim=-1)
        ego_navi_features = self.ego_navi_branch(ego_navi)
        lidar_features = self.lidar_branch(obs[..., lidar_slice])
        fused = torch.cat([side_features, ego_navi_features, lidar_features], dim=-1)
        return self.fusion(fused)


class ConvBranchFeaturesExtractor(nn.Module):
    def __init__(self, metadata):
        super().__init__()
        self.split_dims = {
            key: tuple(value) for key, value in metadata["split_dims"].items()
        }
        self.ego_navi_hidden_dims = list(metadata["ego_navi_hidden_dims"])
        self.conv_channels = list(metadata["conv_channels"])
        self.kernel_size = int(metadata["kernel_size"])
        self.branch_output_dim = int(metadata["branch_output_dim"])
        self.fused_dim = int(metadata["fused_dim"])
        self.activation_name = metadata["activation_name"]
        activation_cls = getattr(nn, self.activation_name, None)
        if activation_cls is None:
            raise ValueError(f"Unsupported activation function: {self.activation_name}")

        side_dim = self.split_dims["side_detector"][1] - self.split_dims["side_detector"][0]
        ego_dim = self.split_dims["ego_core"][1] - self.split_dims["ego_core"][0]
        navi_dim = self.split_dims["navi"][1] - self.split_dims["navi"][0]
        lidar_dim = self.split_dims["lidar"][1] - self.split_dims["lidar"][0]

        self.side_branch = self._build_conv_branch(side_dim, activation_cls)
        self.ego_navi_branch, _ = _build_policy_mlp(
            ego_dim + navi_dim,
            self.ego_navi_hidden_dims,
            self.activation_name,
            arch_type="mlp",
        )
        self.lidar_branch = self._build_conv_branch(lidar_dim, activation_cls)
        self.fusion = nn.Sequential(
            nn.Linear(self.branch_output_dim * 3, self.fused_dim),
            activation_cls(),
        )

    def _build_conv_branch(self, input_dim, activation_cls):
        layers = []
        in_channels = 1
        padding = self.kernel_size // 2
        for out_channels in self.conv_channels:
            layers.append(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=self.kernel_size,
                    padding=padding,
                    padding_mode="circular",
                )
            )
            layers.append(activation_cls())
            in_channels = out_channels
        layers.append(nn.Flatten())
        layers.append(nn.Linear(in_channels * input_dim, self.branch_output_dim))
        layers.append(activation_cls())
        return nn.Sequential(*layers)

    def forward(self, obs):
        side_slice = slice(*self.split_dims["side_detector"])
        ego_slice = slice(*self.split_dims["ego_core"])
        navi_slice = slice(*self.split_dims["navi"])
        lidar_slice = slice(*self.split_dims["lidar"])
        side_features = self.side_branch(obs[..., side_slice].unsqueeze(-2))
        ego_navi = torch.cat([obs[..., ego_slice], obs[..., navi_slice]], dim=-1)
        ego_navi_features = self.ego_navi_branch(ego_navi)
        lidar_features = self.lidar_branch(obs[..., lidar_slice].unsqueeze(-2))
        fused = torch.cat([side_features, ego_navi_features, lidar_features], dim=-1)
        return self.fusion(fused)


class PolicyNetwork(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.obs_dim = int(checkpoint["obs_dim"])
        self.action_dim = int(checkpoint["action_dim"])
        self.arch_type = checkpoint.get("arch_type", "mlp")
        self.activation_name = checkpoint.get("activation_name", "Tanh")
        self.layer_norm_eps = checkpoint.get("layer_norm_eps", 1e-5)
        self.features_extractor_class = checkpoint.get("features_extractor_class", "FlattenExtractor")

        feature_dim = self.obs_dim
        self.features_extractor = None
        if self.features_extractor_class == "BranchFeaturesExtractor":
            metadata = checkpoint.get("features_extractor_metadata")
            if metadata is None:
                raise ValueError("Missing features_extractor_metadata for BranchFeaturesExtractor export.")
            self.features_extractor = BranchFeaturesExtractor(metadata)
            feature_dim = self.features_extractor.fused_dim
        elif self.features_extractor_class == "ConvBranchFeaturesExtractor":
            metadata = checkpoint.get("features_extractor_metadata")
            if metadata is None:
                raise ValueError("Missing features_extractor_metadata for ConvBranchFeaturesExtractor export.")
            self.features_extractor = ConvBranchFeaturesExtractor(metadata)
            feature_dim = self.features_extractor.fused_dim

        self.policy_features, last_dim = _build_policy_mlp(
            feature_dim,
            checkpoint["policy_hidden_sizes"],
            self.activation_name,
            arch_type=self.arch_type,
            layer_norm_eps=self.layer_norm_eps,
        )
        self.action_mean = nn.Linear(last_dim, self.action_dim)

        features_extractor_state = checkpoint.get("features_extractor_state_dict")
        if self.features_extractor is not None and features_extractor_state is not None:
            self.features_extractor.load_state_dict(features_extractor_state)
        self.policy_features.load_state_dict(checkpoint["policy_net_state_dict"])
        self.action_mean.load_state_dict(checkpoint["action_mean_state_dict"])

    def forward(self, obs):
        features = obs
        if self.features_extractor is not None:
            features = self.features_extractor(obs)
        latent = self.policy_features(features)
        return self.action_mean(latent)


class Policy:
    CREATOR_NAME = "mw"
    CREATOR_UID = "000000000"

    def __init__(self):
        model_path = os.path.join(os.path.dirname(__file__), "model.pt")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model = PolicyNetwork(checkpoint)
        self.model.eval()

    def reset(self):
        pass

    @torch.no_grad()
    def __call__(self, obs):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        action = self.model(obs_tensor).squeeze(0).numpy()
        return np.clip(action, -1.0, 1.0)
