import torch

ckpt = torch.load("../CHECKPOINTS/ckpt_english_minimal.pt")

model = ckpt["model"]

for k,v in model.items():

    model[k] = v.type(torch.bfloat16)

bf16_ckpt = dict()
bf16_ckpt["model_args"] = ckpt["model_args"]
bf16_ckpt["model"] = model

torch.save(bf16_ckpt, "../CHECKPOINTS/ckpt_english_bfloat16.pt")