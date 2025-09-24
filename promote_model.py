# %%
from swift.llm import get_model_tokenizer, load_dataset, get_template, EncodePreprocessor, LazyLLMDataset, save_checkpoint
from swift.utils import get_logger, find_all_linears, get_model_parameter_info, plot_images, seed_everything

import torch
logger = get_logger()

# %%
model_id_or_path = '/apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B'  # model_id or model_path

# %%
model, tokenizer = get_model_tokenizer(model_id_or_path, torch_dtype=torch.bfloat16,device_map='cuda',freeze_aligner = True, attn_impl='sdpa')

# %%
logger.info(f'model: {model}')

# %%
import torch

# 获取模型的state_dict
ckpt = model.state_dict()

# 设定thinker部分的层数
original_layers = 28  # thinker部分的原始层数
layers = 32  # 最终目标层数

# 计算每层的分割比例
split = int(original_layers / (layers - original_layers))

layer_cnt = 0

output = {}

# 只处理thinker部分
for i in range(original_layers):
    for k in ckpt:
        # 只对thinker部分的Qwen2_5OmniDecoderLayer进行拓展
        if ('thinker.model.layers.' + str(i) + '.') in k:
            output[k.replace(('thinker.model.layers.' + str(i) + '.'), ('thinker.model.layers.' + str(layer_cnt) + '.'))] = ckpt[k]
    
    layer_cnt += 1
    # 每split层进行拓展
    if (i + 1) % split == 0:
        for k in ckpt:
            if ('thinker.model.layers.' + str(i) + '.') in k:
                # 对某些特定层进行处理，保持与原始层结构一致
                if 'down_proj' in k or 'o_proj' in k:
                    output[k.replace(('thinker.model.layers.' + str(i) + '.'), ('thinker.model.layers.' + str(layer_cnt) + '.'))] = torch.zeros_like(ckpt[k])
                    # key = k.replace(('thinker.model.layers.' + str(i) + '.'), ('thinker.model.layers.' + str(layer_cnt) + '.'))
                    # print(f'key: {key}')
                else:
                    output[k.replace(('thinker.model.layers.' + str(i) + '.'), ('thinker.model.layers.' + str(layer_cnt) + '.'))] = ckpt[k]
        print(f'Copying layer: {layer_cnt}')
        layer_cnt += 1

# 确保拓展后的层数与目标层数一致
assert layer_cnt == layers
# 处理模型中非thinker部分的参数
for k in ckpt:
    if not 'thinker.model.layers' in k:
        output[k] = ckpt[k]

# print(f'{output["thinker.model.layers.7.self_attn.o_proj.weight"]}')


# %%
print(f'{output["thinker.model.layers.31.self_attn.o_proj.weight"]}')

# %%
for i in output.keys():
    print(i)

# %%
del model

# %%
expansion_id_or_path = '/apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B-expansion-config'  # model_id or model_path
expansion, tokenizer = get_model_tokenizer(expansion_id_or_path, torch_dtype=torch.bfloat16,device_map='cuda',freeze_aligner = True, attn_impl='sdpa')

# %%
logger.info(f'expansion: {expansion}')

# %%
expansion.load_state_dict(output, strict=True)

# %%
save_checkpoint(expansion, tokenizer, "/apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B-expansion2")

# %%
get_model_parameter_info(model)

# %%
get_model_parameter_info(expansion)

# %%
output['thinker.model.layers.7.mlp.down_proj.weight']


