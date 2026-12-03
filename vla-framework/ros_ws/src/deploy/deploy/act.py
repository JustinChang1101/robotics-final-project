import torch
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import build_inference_frame, make_robot_action, prepare_observation_for_inference

class ACT:
    def __init__(self, model, repo):
        self.device = torch.device("cuda")

        if Path(repo).is_dir():
            repo_id = "pseudo_repo_id"
            repo_root = repo
        else:
            repo_id = repo
            repo_root = None

        self.config = ACTConfig.from_pretrained(model)
        self.config.n_action_steps = 1
        self.config.temporal_ensemble_coeff = 0.01


        self.model = ACTPolicy.from_pretrained(model, config=self.config)
        self.model.reset()

        self.dataset_metadata = LeRobotDatasetMetadata(repo_id, repo_root)
        self.preprocess, self.postprocess = make_pre_post_processors(self.model.config, dataset_stats=self.dataset_metadata.stats)


    def inference(self, observation, task = None):
        # print(self.dataset_metadata.features)
        # obs_frame = build_inference_frame(
        #     observation=observation, ds_features=self.dataset_metadata.features, device=self.device
        # )

        obs_frame = prepare_observation_for_inference(observation, device=self.device)

        obs = self.preprocess(obs_frame)

        action = self.model.select_action(obs)
        action = self.postprocess(action)

        return action.detach().cpu().numpy().flatten()
