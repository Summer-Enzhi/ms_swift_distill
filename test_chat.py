import soundfile as sf

from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info
import torch


ori_model_id = "/apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B"
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(ori_model_id, torch_dtype=torch.bfloat16, device_map="cuda:2")


processor = Qwen2_5OmniProcessor.from_pretrained(model_id)

conversation = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "北京49城指的是紫禁城吗？"},
            # {"type": "text", "text": "北京颐和园怎么样？详细的描绘一下，谢谢！"},
            # {"type": "text", "text": "我刚我刚80年代出生的人是几周岁上小学。"},
        ],
    },
]

# set use audio in video
USE_AUDIO_IN_VIDEO = False

# Preparation for inference
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
audios, images, videos = process_mm_info(conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO)
print(audios)
inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=USE_AUDIO_IN_VIDEO)
inputs = inputs.to(model.device).to(model.dtype)

# Inference: Generation of the output text and audio
text_ids, audio = model.generate(**inputs, use_audio_in_video=USE_AUDIO_IN_VIDEO, return_audio=True, temperature=0.5, top_p=0.8, do_sample=True)

text = processor.batch_decode(text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
print(text)

file_name = 'output' if use_origin else "output_distill"
sf.write(
    f"./result/{file_name}.wav",
    audio.reshape(-1).detach().cpu().numpy(),
    samplerate=24000,
)