import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import PI05Policy

from modeling_pi05_polar import PI05WithPolarization

# Load policy
model_id = "muacha/pi05_droid_polar"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

policy = PI05WithPolarization.from_pretrained(model_id)
policy = policy.to(dtype=torch.bfloat16)  
policy = policy.to(device).eval()

# FIX 1: Distinct source keys mapped to all 3 required policy visual inputs
# rename_map = {
#     "observation.images.exterior_1_left": "observation.images.base_0_rgb",
#     "observation.images.wrist_left": "observation.images.left_wrist_0_rgb",
#     "observation.images.exterior_2_left": "observation.images.right_wrist_0_rgb", 
# }

rename_map = {
    "observation.images.lucid_s0": "observation.images.base_0_rgb",
    "observation.images.wrist_rect": "observation.images.left_wrist_0_rgb",
    "observation.images.lucid_PA_colormap": "observation.images.virtual_polar", 
}

preprocess, postprocess = make_pre_post_processors(
    policy.config,
    model_id,
    preprocessor_overrides={"device_processor": {"device": str(device)}},
    rename_map=rename_map
)

# Load dataset
dataset = LeRobotDataset("muacha/glass2", episodes=[0], video_backend="pyav", revision="main")
episode_index = 0

from_idx = dataset.meta.episodes["dataset_from_index"][episode_index]
frame = dict(dataset[from_idx])

batched_frame = {}
for old_key, value in frame.items():
    # If the key is in our mapping, swap it to what the model expects
    new_key = rename_map.get(old_key, old_key)
    
    if isinstance(value, torch.Tensor):
        batched_frame[new_key] = value.unsqueeze(0)  # Adds batch dimension
    else:
        batched_frame[new_key] = [value]

# 5. Process and Run Inference
batch = preprocess(batched_frame)

with torch.inference_mode():
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        pred_action = policy.select_action(batch)
        pred_action = postprocess(pred_action)
        print("Action prediction successful! Action shape:", pred_action.shape)
        # print(pred_action[:, 0:7])
        # print(pred_action[:, 7:14])
