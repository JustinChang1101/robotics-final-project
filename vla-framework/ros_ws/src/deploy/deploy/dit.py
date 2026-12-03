import torch
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy
from lerobot.policies.multi_task_dit.configuration_multi_task_dit import MultiTaskDiTConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference

class DiT:
    def __init__(self, model, repo):
        self.device = torch.device("cuda")

        if Path(repo).is_dir():
            repo_id = "pseudo_repo_id"
            repo_root = repo
        else:
            repo_id = repo
            repo_root = None

        self.config = MultiTaskDiTConfig.from_pretrained(model)

        self.model = MultiTaskDiTPolicy.from_pretrained(model, config=self.config)
        self.model.to(self.device)
        self.model.eval()
        self.model.reset()

        self.dataset_metadata = LeRobotDatasetMetadata(repo_id, repo_root)
        self.preprocess, self.postprocess = make_pre_post_processors(self.model.config, dataset_stats=self.dataset_metadata.stats)


    def inference(self, observation, task = None):
        # print(self.dataset_metadata.features)
        # obs_frame = build_inference_frame(
        #     observation=observation, ds_features=self.dataset_metadata.features, device=self.device
        # )

        obs_frame = prepare_observation_for_inference(observation, device=self.device, task=task)

        obs = self.preprocess(obs_frame)

        action = self.model.select_action(obs)
        action = self.postprocess(action)

        return action.detach().cpu().numpy().flatten()
