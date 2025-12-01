import torch

ckpt = torch.load("../CHECKPOINTS/wavtokenizer_large_speech_320_24k.ckpt")

state_dict_raw = ckpt["state_dict"]

state_dict = dict()

for k, v in state_dict_raw.items():
    if k.startswith('backbone.') or k.startswith('head.') or k.startswith('feature_extractor.'):
        state_dict[k] = v.to("cuda").type(torch.bfloat16)

bf16_ckpt = dict()
bf16_ckpt["state_dict"] = state_dict

torch.save(bf16_ckpt, "../CHECKPOINTS/wavtokenizer_large_speech_320_24k_bf16_state_dict_only.ckpt")