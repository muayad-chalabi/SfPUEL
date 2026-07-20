import torch
import torch.nn as nn
import torch.nn.functional as F
from models.sfpuel_utils.model import ImageEncoder, PolarEncoder
import models.sdm_utils.model as sdm
# from lerobot.policies import PI05Config, PI05Policy
from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.pi05 import (  # noqa: E402
    PI05Config,
    PI05Policy,
    make_pi05_pre_post_processors,  # noqa: E402
)
from modeling_pi05_polar import PI05WithPolarization, PolFEM
from lerobot.policies.factory import make_pre_post_processors


rename_map = {
    "observation.images.lucid_s0": "observation.images.base_0_rgb",
    "observation.images.wrist_rect": "observation.images.left_wrist_0_rgb",
    "observation.images.lucid_PA_colormap": "observation.images.virtual_polar", 
}

def get_test_batch(rename_map, preprocess):
    # Load dataset
    dataset = LeRobotDataset("muacha/glass2", episodes=[0], video_backend="pyav",revision="main")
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
    return batch

def test_model():
    # Load policy
    model_id = "muacha/pi05_droid"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy = PI05WithPolarization.from_pretrained(model_id)
    policy = policy.to(dtype=torch.bfloat16)  
    policy = policy.to(device).eval()


    ckpt = torch.load("data/checkpoints/ckpt.pth", map_location="cpu")
    full_state_dict = ckpt["state_dict"]     # confirmed key name, per model_utils.load_checkpoint

    polfem = PolFEM(img_ch=4, stokes_ch=6, canonical_resolution=256)

    wanted_prefixes = ("feature_extractor.polfe.", "feature_extractor.polar_encoder.", "feature_extractor.polfe_fusion.")
    filtered = {k: v for k, v in full_state_dict.items() if k.startswith(wanted_prefixes)}

    #remove feature_extractor prefix
    filtered = {k.replace("feature_extractor.", ""):v for k, v in filtered.items()}
    

    # for k, v in filtered.items():
    #     print(k)

    missing, unexpected = polfem.load_state_dict(filtered, strict=False)
    print("missing:", missing)       # expect empty
    print("unexpected:", unexpected) # expect empty -- if not, print full_state_dict.keys() and re-check prefixes


    if not missing and not unexpected:
        policy.model.polfem.load_state_dict(polfem.state_dict())
        print(hasattr(policy, "save_pretrained"))
        if hasattr(policy, "save_pretrained"):
            #policy.save_pretrained("data/checkpoints/pi05_droid_with_polarization")
            pass
        else:
            print("Policy does not have save_pretrained method")

    for k in polfem.state_dict():
        assert policy.model.polfem.state_dict()[k].shape == polfem.state_dict()[k].shape, k


    #
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        model_id,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    batch = get_test_batch(rename_map, preprocess)
    with torch.inference_mode():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred_action = policy.select_action(batch)
            pred_action = postprocess(pred_action)
            print("Action prediction successful! Action shape:", pred_action.shape)
    assert torch.isfinite(pred_action).all()
    assert pred_action.shape[1] == 32

    return policy

if __name__ == "__main__":

    policy = test_model()

    save = input("Do you want to save the model? (y/n): ")
    if save == "y":
        policy.save_pretrained("data/checkpoints/pi05_droid_with_polarization")
        print("Model saved successfully!")


    upload = input("Do you want to upload the model to Hugging Face? (y/n): ")
    if upload == "y":
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo("muacha/pi05_droid_polar", repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path="data/checkpoints/pi05_droid_with_polarization",
        repo_id="muacha/pi05_droid_polar",
    )