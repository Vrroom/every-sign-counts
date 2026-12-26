import torch

def load(model, ckpt_path, device='cuda', module_name=""):
    checkpoint = torch.load(ckpt_path, map_location='cpu')

    s = checkpoint["state_dict"]
    new_s = {}
    for k, v in s.items():
        new_s[k.replace(module_name, "")] = v

    model.load_state_dict(new_s, strict=False)
    return model
