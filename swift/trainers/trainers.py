# Copyright (c) Alibaba, Inc. and its affiliates.
# Part of the implementation is borrowed from huggingface/transformers.
import os
from contextlib import contextmanager, nullcontext
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple, Union

import random
import torch
from peft import PeftModel
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import EvalPrediction
from transformers import Seq2SeqTrainer as HfSeq2SeqTrainer
from transformers import Trainer as HfTrainer
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers.utils import is_peft_available

from swift.utils import JsonlWriter, Serializer, gc_collect, get_logger
from .arguments import Seq2SeqTrainingArguments, TrainingArguments
from .mixin import DataLoaderMixin, SwiftMixin
from trl.models.utils import prepare_deepspeed
# from swift.utils import empty_cache, unwrap_model_for_generation
from transformers.utils import is_torch_cuda_available, is_torch_mps_available, is_torch_npu_available
import torch.nn.functional as F


def empty_cache():
    if is_torch_npu_available():
        torch.npu.empty_cache()
    elif is_torch_mps_available():
        torch.mps.empty_cache()
    elif is_torch_cuda_available():
        torch.cuda.empty_cache()

@contextmanager
def unwrap_model_for_generation(
    model,
    accelerator,
    gather_deepspeed3_params=True,
    gather_parameters: List[nn.Parameter] = None,
):
    unwrapped_model = accelerator.unwrap_model(model)
    if accelerator.state.deepspeed_plugin is not None and accelerator.state.deepspeed_plugin.zero_stage == 3:
        if not gather_deepspeed3_params:
            yield accelerator.unwrap_model(model)
        else:
            import deepspeed
            parameters = [
                parameter for name, parameter in model.named_parameters()
                if not gather_parameters or name in gather_parameters
            ]
            with deepspeed.zero.GatheredParameters(parameters):
                from trl.models.utils import remove_hooks, add_hooks
                remove_hooks(model)
                yield accelerator.unwrap_model(model)
                add_hooks(model)
    else:
        yield unwrapped_model

logger = get_logger()


class Trainer(SwiftMixin, HfTrainer):
    args: TrainingArguments

    @contextmanager
    def _patch_loss_function(self):
        model = self.model
        if isinstance(model, PeftModel):
            model = model.model
        model_cls = model.__class__
        if not hasattr(model_cls, 'loss_function'):
            yield
            return

        loss_function = model.loss_function
        _old_loss_function = model_cls.loss_function

        @staticmethod
        @wraps(loss_function)
        def new_loss_function(logits, labels, **kwargs):
            labels = labels.to(logits.device)  # fix device_map
            return loss_function(logits=logits, labels=labels, **kwargs)

        model_cls.loss_function = new_loss_function
        try:
            yield
        finally:
            model_cls.loss_function = _old_loss_function

    def train(self, *args, **kwargs):
        with self._patch_loss_function():
            return super().train(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True)
        if inputs.get('labels') is not None:
            self._compute_acc(outputs, inputs['labels'])
        if num_items_in_batch is not None and self.model_accepts_loss_kwargs:
            loss /= self.args.gradient_accumulation_steps
        return (loss, outputs) if return_outputs else loss


class EmbeddingTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compute_metrics = self.calculate_metric
        self.preprocess_logits_for_metrics = None
        self.label_names = ['labels']

    def calculate_metric(self, eval_prediction: EvalPrediction) -> Dict[str, float]:
        from swift.plugin.loss import infonce_loss, calculate_paired_metrics, calculate_infonce_metrics
        if self.compute_loss_func is infonce_loss:
            return calculate_infonce_metrics(eval_prediction.predictions, eval_prediction.label_ids)
        else:
            return calculate_paired_metrics(eval_prediction.predictions, eval_prediction.label_ids)


class Seq2SeqTrainer(SwiftMixin, DataLoaderMixin, HfSeq2SeqTrainer):
    args: Seq2SeqTrainingArguments

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = True  # fix transformers>=4.46.2
        if self.args.predict_with_generate:
            from swift.llm import PtEngine
            self.infer_engine = PtEngine.from_model_template(
                self.model, self.template, max_batch_size=self.args.per_device_eval_batch_size)
        self.jsonl_writer = JsonlWriter(os.path.join(self.args.output_dir, 'predict.jsonl'))

    @staticmethod
    def _predict_data_collator(batch):
        return {'_data': batch}

    @contextmanager
    def _patch_predict_with_generate(self):
        origin_data_collator = self.data_collator
        self.data_collator = self._predict_data_collator
        try:
            yield
        finally:
            self.data_collator = origin_data_collator

    def evaluate(self, *args, **kwargs):
        context = self._patch_predict_with_generate() if self.args.predict_with_generate else nullcontext()
        with context:
            res = super().evaluate(*args, **kwargs)
            gc_collect()
            return res

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
        **gen_kwargs,
    ) -> Tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.args.predict_with_generate or prediction_loss_only:
            return super().prediction_step(
                model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys)
        from swift.llm import RequestConfig, InferRequest
        data_list = inputs['_data']
        labels_list = [InferRequest.remove_response(data['messages']) for data in data_list]
        with unwrap_model_for_generation(
                self.model_wrapped, self.accelerator,
                gather_deepspeed3_params=self.args.ds3_gather_for_generation), self.template.generate_context():
            resp_list = self.infer_engine.infer(
                data_list,
                RequestConfig(max_tokens=self.model.generation_config.max_new_tokens),
                use_tqdm=False,
                template=self.template)

        response_list = []
        jsonl_cache = []
        device = self.args.device
        for data, resp, labels in zip(data_list, resp_list, labels_list):
            response = resp.choices[0].message.content
            jsonl_cache.append({'response': response, 'labels': labels, **data})
            response_list.append(Serializer.to_tensor(resp.choices[0].message.content).to(device=device))
        self.jsonl_writer.append(jsonl_cache, gather_obj=True)
        labels_list = [Serializer.to_tensor(labels).to(device=device) for labels in labels_list]
        response_list = pad_sequence(response_list, batch_first=True, padding_value=0)
        labels_list = pad_sequence(labels_list, batch_first=True, padding_value=0)
        return None, response_list, labels_list

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        from swift.plugin.loss import get_loss_func
        loss_kwargs = {}
        labels = None
        compute_loss_func = self.compute_loss_func
        loss_scale = inputs.pop('loss_scale', None)
        if loss_scale is not None:
            loss_kwargs['loss_scale'] = loss_scale
            if compute_loss_func is None:
                compute_loss_func = get_loss_func('loss_scale')

        sample_channels = inputs.pop('channel', None)
        if sample_channels is not None and self.args.channels is not None:
            state = self.state
            setattr(state, 'local_step', getattr(state, 'local_step', 0))
            setattr(state, 'ch_loss_steps', getattr(state, 'ch_loss_steps', {}))

            loss_kwargs['sample_channels'] = sample_channels
            loss_kwargs['trainer'] = self

        if (self.label_smoother is not None or compute_loss_func is not None) and 'labels' in inputs:
            labels = inputs.pop('labels')

        use_logits_to_keep = self.get_use_logits_to_keep('labels' in inputs)
        if use_logits_to_keep:
            inputs['labels'], logits_to_keep = self.get_logits_to_keep(inputs['labels'])
            if logits_to_keep is not None:
                inputs['logits_to_keep'] = logits_to_keep
        with self.template.compute_loss_context(self.model, inputs):
            outputs = model(**inputs)
        # Save past state if it exists
        # TODO: this needs to be fixed and made cleaner later.
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        if labels is None:
            labels = inputs['labels']
            outputs.loss = outputs.loss.to(labels.device)
            # fix https://github.com/huggingface/transformers/issues/34263
            if num_items_in_batch is not None:
                outputs.loss = outputs.loss * ((labels[:, 1:] != -100).sum() / num_items_in_batch)

            if isinstance(outputs, dict) and 'loss' not in outputs:
                raise ValueError(
                    'The model did not return a loss from the inputs, only the following keys: '
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}.")
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            loss = outputs['loss'] if isinstance(outputs, dict) else outputs[0]
        else:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if is_peft_available() and isinstance(unwrapped_model, PeftModel):
                model_name = unwrapped_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            # User-defined compute_loss function
            if compute_loss_func is not None:
                loss = compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch, **loss_kwargs)
            elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)

        if self.template.sequence_parallel_size > 1:
            from swift.trainers.sequence_parallel import sequence_parallel
            loss = sequence_parallel.reduce_outputs(loss, labels)

        if getattr(self.args, 'average_tokens_across_devices', False) and self.model_accepts_loss_kwargs:
            loss *= self.accelerator.num_processes

        if outputs.logits is not None and labels is not None and not return_outputs:
            # Liger does not have logits
            self._compute_acc(outputs, labels)
        
        return (loss, outputs) if return_outputs else loss
    

class Seq2SeqTrainer_distill(SwiftMixin, DataLoaderMixin, HfSeq2SeqTrainer):
    args: Seq2SeqTrainingArguments

    def __init__(self, *args, **kwargs):
        teacher_model = kwargs.pop('teacher_model')
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = True  # fix transformers>=4.46.2
        if self.args.predict_with_generate:
            from swift.llm import PtEngine
            self.infer_engine = PtEngine.from_model_template(
                self.model, self.template, max_batch_size=self.args.per_device_eval_batch_size)
        self.jsonl_writer = JsonlWriter(os.path.join(self.args.output_dir, 'predict.jsonl'))

        if teacher_model != None:
            if self.is_deepspeed_enabled:
                self.teacher_model = prepare_deepspeed(teacher_model, self.accelerator)
            else:
                self.teacher_model = self.accelerator.prepare_model(teacher_model, evaluation_mode=True)
            self.teacher_model.eval()
    @staticmethod
    def _predict_data_collator(batch):
        return {'_data': batch}

    @contextmanager
    def _patch_predict_with_generate(self):
        origin_data_collator = self.data_collator
        self.data_collator = self._predict_data_collator
        try:
            yield
        finally:
            self.data_collator = origin_data_collator

    def evaluate(self, *args, **kwargs):
        context = self._patch_predict_with_generate() if self.args.predict_with_generate else nullcontext()
        with context:
            res = super().evaluate(*args, **kwargs)
            gc_collect()
            return res

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
        **gen_kwargs,
    ) -> Tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.args.predict_with_generate or prediction_loss_only:
            return super().prediction_step(
                model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys)
        from swift.llm import RequestConfig, InferRequest
        data_list = inputs['_data']
        labels_list = [InferRequest.remove_response(data['messages']) for data in data_list]
        with unwrap_model_for_generation(
                self.model_wrapped, self.accelerator,
                gather_deepspeed3_params=self.args.ds3_gather_for_generation), self.template.generate_context():
            resp_list = self.infer_engine.infer(
                data_list,
                RequestConfig(max_tokens=self.model.generation_config.max_new_tokens),
                use_tqdm=False,
                template=self.template)

        response_list = []
        jsonl_cache = []
        device = self.args.device
        for data, resp, labels in zip(data_list, resp_list, labels_list):
            response = resp.choices[0].message.content
            jsonl_cache.append({'response': response, 'labels': labels, **data})
            response_list.append(Serializer.to_tensor(resp.choices[0].message.content).to(device=device))
        self.jsonl_writer.append(jsonl_cache, gather_obj=True)
        labels_list = [Serializer.to_tensor(labels).to(device=device) for labels in labels_list]
        response_list = pad_sequence(response_list, batch_first=True, padding_value=0)
        labels_list = pad_sequence(labels_list, batch_first=True, padding_value=0)
        return None, response_list, labels_list


    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        from swift.plugin.loss import get_loss_func
        
        # 1. 首先计算原始损失（保持原有逻辑不变）
        loss_kwargs = {}
        labels = None
        compute_loss_func = self.compute_loss_func
        loss_scale = inputs.pop('loss_scale', None)
        if loss_scale is not None:
            loss_kwargs['loss_scale'] = loss_scale
            if compute_loss_func is None:
                compute_loss_func = get_loss_func('loss_scale')

        sample_channels = inputs.pop('channel', None)
        if sample_channels is not None and self.args.channels is not None:
            state = self.state
            setattr(state, 'local_step', getattr(state, 'local_step', 0))
            setattr(state, 'ch_loss_steps', getattr(state, 'ch_loss_steps', {}))

            loss_kwargs['sample_channels'] = sample_channels
            loss_kwargs['trainer'] = self

        if (self.label_smoother is not None or compute_loss_func is not None) and 'labels' in inputs:
            labels = inputs.pop('labels')

        use_logits_to_keep = self.get_use_logits_to_keep('labels' in inputs)
        if use_logits_to_keep:
            inputs['labels'], logits_to_keep = self.get_logits_to_keep(inputs['labels'])
            if logits_to_keep is not None:
                inputs['logits_to_keep'] = logits_to_keep
        
        with self.template.compute_loss_context(self.model, inputs):
            outputs = model(**{k:v for k,v in inputs.items() if "teacher" not in k})
        
        # Save past state if it exists
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        #  Here compute loss
        if labels is None:
            labels = inputs['labels']
            outputs.loss = outputs.loss.to(labels.device)
            if num_items_in_batch is not None:
                outputs.loss = outputs.loss * ((labels[:, 1:] != -100).sum() / num_items_in_batch)

            if isinstance(outputs, dict) and 'loss' not in outputs:
                raise ValueError(
                    'The model did not return a loss from the inputs, only the following keys: '
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}.")
            
            original_loss = outputs['loss'] if isinstance(outputs, dict) else outputs[0]
        else:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if is_peft_available() and isinstance(unwrapped_model, PeftModel):
                model_name = unwrapped_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            
            if compute_loss_func is not None:
                original_loss = compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch, **loss_kwargs)
            elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                original_loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                original_loss = self.label_smoother(outputs, labels)

        print(f'\n1. Original Loss: {original_loss.item()}')
        # print(f'inputs.keys():  {inputs.keys()}')
        # print(f'inputs.prompt_id:  {inputs["prompts_ids"]}')


        # 2. 计算蒸馏损失（新增部分）
        if hasattr(self, 'teacher_model') and "teacher_input_ids" in inputs:
            distill_loss = 0.0
            distill_alpha = 0.5    # oririnal loss
            temperature = 2
            scale = 0.2
            with torch.no_grad():
                teacher_inputs = {
                    k.replace('teacher_', ''):v for k,v in inputs.items() if 'teacher' in k and 'labels' not in k
                    }
                # for k,v in teacher_inputs.items():
                #     print(f'{k}\n{v.shape}')
                outputs_teacher = self.teacher_model(**teacher_inputs)

            shifted_labels = torch.roll(inputs['labels'], shifts=-1, dims=1)
            mask_student = shifted_labels != -100

            shifted_labels_teacher = torch.roll(inputs['teacher_labels'], shifts=-1, dims=1)
            mask_teacher = shifted_labels_teacher != -100

            # print(f'shifted_labels:{shifted_labels}')
            # print(f'shifted_labels_teacher:{shifted_labels_teacher}')

            # prompt_lengths = inputs['prompt'].shape[1]
            # shifted_student_logits = outputs.logits[mask_student][None]
            # shifted_teacher_logits = outputs_teacher.logits[mask_teacher][None]
            
            # print(f'mask_student: {mask_student.shape}')
            # print(f'outputs.logits: {outputs.logits.shape}')
            # print(f'shifted_student_logits: {shifted_student_logits.shape}')
            # print(f'shifted_teacher_logits: {shifted_teacher_logits.shape}')


            # # 获取argmax预测的token IDs
            # student_pred_ids = shifted_student_logits[0].argmax(dim=-1).squeeze()  # shape: [seq_len]
            # teacher_pred_ids = shifted_teacher_logits[0].argmax(dim=-1).squeeze()

            # print(f'student_pred_ids: \n{student_pred_ids}')
            # print(f'teacher_pred_ids: \n{teacher_pred_ids}')
            # print(f'student_pred_ids.shape: {student_pred_ids.shape}')
            # print(f'teacher_pred_ids.shape: {teacher_pred_ids.shape}')

            # # 解码为文本
            # student_text = self.template.tokenizer.decode(student_pred_ids, skip_special_tokens=False)
            # teacher_text = self.template.tokenizer.decode(teacher_pred_ids, skip_special_tokens=False)

            # # 打印对比
            # print("\n=== Logits解码对比 ===")
            # print(f"Student预测: {student_text}")
            # print(f"Teacher预测: {teacher_text}")


            # distill_loss = F.kl_div(
            #     F.log_softmax(shifted_student_logits / temperature, dim=-1),
            #     F.softmax(shifted_teacher_logits / temperature, dim=-1),
            #     reduction='mean'  # 不自动缩减
            # )  * scale * (temperature ** 2)  # 自定义缩减方式
            # / token_len

            # 清空缓存
            # empty_cache()

            # 确保学生和教师的非padding位置数量相同
            assert mask_student.sum() == mask_teacher.sum(), "Student and teacher should have same number of non-padding tokens"

            # 获取非padding位置的logits
            # 方法1：使用mask_select（更高效）
            batch_size = outputs.logits.size(0)
            vocab_size = outputs.logits.size(-1)
            
            # 展平batch和sequence维度
            flat_student_logits = outputs.logits.view(-1, vocab_size)  # [batch*seq_len, vocab_size]
            flat_teacher_logits = outputs_teacher.logits.view(-1, vocab_size)
            
            # 选择非padding位置的logits
            shifted_student_logits = flat_student_logits[mask_student.view(-1)]  # [num_non_pad_tokens, vocab_size]
            shifted_teacher_logits = flat_teacher_logits[mask_teacher.view(-1)]  # [num_non_pad_tokens, vocab_size]

            # print(f'shifted_student_logits: {shifted_student_logits.shape}')
            # print(f'shifted_teacher_logits: {shifted_teacher_logits.shape}')

            # 计算蒸馏损失（KL散度）
            loss_fct = nn.KLDivLoss(reduction='batchmean', log_target=True)
            distill_loss = loss_fct(
                nn.functional.log_softmax(shifted_student_logits / temperature, dim=-1),
                nn.functional.log_softmax(shifted_teacher_logits / temperature, dim=-1)
            ) * (temperature ** 2) * scale


            print(f'2. Distill_loss : {distill_loss.item()}')

            # 3. 组合损失（新增部分）
            alpha = getattr(self, 'distill_alpha', distill_alpha)  # 默认权重0.5
            print(f'self.alpha for distillion:  {alpha}')
            if alpha == 0:
                if outputs.logits is not None and labels is not None and not return_outputs:
                    self._compute_acc(outputs, labels)
                return (distill_loss, outputs) if return_outputs else distill_loss
            else:
                original_loss = alpha * original_loss + (1 -alpha) * distill_loss
            print(f'3. Total_loss : {original_loss.item()}\n\n')

        # 4. 处理序列并行和跨设备平均（保持原有逻辑）
        if self.template.sequence_parallel_size > 1:
            from swift.trainers.sequence_parallel import sequence_parallel
            original_loss = sequence_parallel.reduce_outputs(original_loss, labels)

        if getattr(self.args, 'average_tokens_across_devices', False) and self.model_accepts_loss_kwargs:
            original_loss *= self.accelerator.num_processes

        # 5. 计算准确率（保持原有逻辑）
        if outputs.logits is not None and labels is not None and not return_outputs:
            self._compute_acc(outputs, labels)
        return (original_loss, outputs) if return_outputs else original_loss
    


class Seq2SeqTrainer_distill_onPolicy(SwiftMixin, DataLoaderMixin, HfSeq2SeqTrainer):
    args: Seq2SeqTrainingArguments

    def __init__(self, *args, **kwargs):
        teacher_model = kwargs.pop('teacher_model')
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = True  # fix transformers>=4.46.2
        if self.args.predict_with_generate:
            from swift.llm import PtEngine
            self.infer_engine = PtEngine.from_model_template(
                self.model, self.template, max_batch_size=self.args.per_device_eval_batch_size)
        self.jsonl_writer = JsonlWriter(os.path.join(self.args.output_dir, 'predict.jsonl'))

        if teacher_model != None:
            if self.is_deepspeed_enabled:
                self.teacher_model = prepare_deepspeed(teacher_model, self.accelerator)
            else:
                self.teacher_model = self.accelerator.prepare_model(teacher_model, evaluation_mode=True)
            self.teacher_model.eval()
    @staticmethod
    def _predict_data_collator(batch):
        return {'_data': batch}

    @contextmanager
    def _patch_predict_with_generate(self):
        origin_data_collator = self.data_collator
        self.data_collator = self._predict_data_collator
        try:
            yield
        finally:
            self.data_collator = origin_data_collator

    def evaluate(self, *args, **kwargs):
        context = self._patch_predict_with_generate() if self.args.predict_with_generate else nullcontext()
        with context:
            res = super().evaluate(*args, **kwargs)
            gc_collect()
            return res

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
        **gen_kwargs,
    ) -> Tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.args.predict_with_generate or prediction_loss_only:
            return super().prediction_step(
                model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys)
        from swift.llm import RequestConfig, InferRequest
        data_list = inputs['_data']
        labels_list = [InferRequest.remove_response(data['messages']) for data in data_list]
        with unwrap_model_for_generation(
                self.model_wrapped, self.accelerator,
                gather_deepspeed3_params=self.args.ds3_gather_for_generation), self.template.generate_context():
            resp_list = self.infer_engine.infer(
                data_list,
                RequestConfig(max_tokens=self.model.generation_config.max_new_tokens),
                use_tqdm=False,
                template=self.template)

        response_list = []
        jsonl_cache = []
        device = self.args.device
        for data, resp, labels in zip(data_list, resp_list, labels_list):
            response = resp.choices[0].message.content
            jsonl_cache.append({'response': response, 'labels': labels, **data})
            response_list.append(Serializer.to_tensor(resp.choices[0].message.content).to(device=device))
        self.jsonl_writer.append(jsonl_cache, gather_obj=True)
        labels_list = [Serializer.to_tensor(labels).to(device=device) for labels in labels_list]
        response_list = pad_sequence(response_list, batch_first=True, padding_value=0)
        labels_list = pad_sequence(labels_list, batch_first=True, padding_value=0)
        return None, response_list, labels_list



    def generate_on_policy_outputs(self, model, inputs, generation_config, pad_token_id=None):
        # Initialize containers for all generated outputs
        all_generated_tokens = []
        all_new_attention_masks = []
        all_new_labels = []

        # print(f'inputs["labels"]:{inputs["labels"][0]}')

        # Iterate through each input sample and generate output
        for i in range(inputs['input_ids'].shape[0]):
            # 1. 提取当前样本的所有字段
            sample_inputs = {k: v[i:i+1] for k, v in inputs.items()}
            
            # 2. 获取有效 token 的掩码（labels == -100）
            valid_mask = ((sample_inputs['attention_mask'] == 1) & (sample_inputs['labels'] == -100)).squeeze(0)  # shape: [seq_len]

            filtered_inputs = {
                'input_ids': sample_inputs['input_ids'][:, valid_mask],
                'attention_mask': sample_inputs['attention_mask'][:, valid_mask],
                'input_features': sample_inputs['input_features'],
                'feature_attention_mask': sample_inputs['feature_attention_mask'],
            }

            position_ids = self.template._get_position_ids(filtered_inputs)

            filtered_inputs['position_ids'] = position_ids
            
            # 4. 生成时只使用有效部分
            generated_outputs = model.generate(
                **filtered_inputs,
                generation_config=generation_config,
                return_dict_in_generate=True
            )
            
            # 5. 获取生成的 token IDs
            generated_tokens = generated_outputs.sequences
            
            
            # Calculate the new attention mask for the current sample
            new_attention_mask = torch.ones_like(generated_tokens)
            new_labels = generated_tokens.clone()

            # If there's pad_token_id, set attention mask to 0 for padding tokens
            input_length = filtered_inputs['input_ids'].shape[1]
            if pad_token_id is not None:
                new_labels[:, :input_length] = -100
            
            # student_text = self.template.tokenizer.decode(generated_tokens[0], skip_special_tokens=False)
            # mask = new_labels[0] != -100
            # label_text = self.template.tokenizer.decode(new_labels[0][mask], skip_special_tokens=False)

            # 打印对比
            # print("\n=== Logits解码对比 ===")
            # print(f"Student预测: {student_text}")
            # print(f"label_text预测: {label_text}")

            # Append the outputs for the current sample to the respective lists
            all_generated_tokens.append(generated_tokens)
            all_new_attention_masks.append(new_attention_mask)
            all_new_labels.append(new_labels)

        # Find the maximum length of the generated sequences across all samples
        max_len = max(generated_tokens.shape[1] for generated_tokens in all_generated_tokens)

        # Pad each sample on the LEFT (序列左侧填充)
        padded_generated_tokens = torch.cat([
            torch.nn.functional.pad(
                tokens, 
                (0, max_len - tokens.shape[1]),  # (left_pad, right_pad) ← 关键修改
                value=pad_token_id
            ) for tokens in all_generated_tokens
        ], dim=0)

        padded_new_attention_mask = torch.cat([
            torch.nn.functional.pad(
                mask,
                (0, max_len - mask.shape[1]),    # 左侧填充
                value=0
            ) for mask in all_new_attention_masks
        ], dim=0)

        padded_new_labels = torch.cat([
            torch.nn.functional.pad(
                labels,
                (0, max_len - labels.shape[1]),  # 左侧填充
                value=-100
            ) for labels in all_new_labels
        ], dim=0)

        # Correct position_ids calculation (fixed version)
        res = {
            'input_ids': padded_generated_tokens,
            'attention_mask': padded_new_attention_mask,
            'labels': padded_new_labels,
            'input_features': sample_inputs['input_features'],
            'feature_attention_mask': sample_inputs['feature_attention_mask'],
        }
        new_position_ids = self.template._get_position_ids(res)

        return padded_generated_tokens, padded_new_attention_mask, padded_new_labels, new_position_ids
    


    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # print(f'inputs.keys(): {inputs.keys()}')
        temperature = 2 # 2 
        scale = 0.5    # 0.5
        lambd = 1.5    # 0.3


        from swift.plugin.loss import get_loss_func
        
        # 1. 首先计算原始损失（保持原有逻辑不变）
        loss_kwargs = {}
        labels = None
        compute_loss_func = self.compute_loss_func
        loss_scale = inputs.pop('loss_scale', None)
        if loss_scale is not None:
            loss_kwargs['loss_scale'] = loss_scale
            if compute_loss_func is None:
                compute_loss_func = get_loss_func('loss_scale')

        sample_channels = inputs.pop('channel', None)
        if sample_channels is not None and self.args.channels is not None:
            state = self.state
            setattr(state, 'local_step', getattr(state, 'local_step', 0))
            setattr(state, 'ch_loss_steps', getattr(state, 'ch_loss_steps', {}))

            loss_kwargs['sample_channels'] = sample_channels
            loss_kwargs['trainer'] = self

        if (self.label_smoother is not None or compute_loss_func is not None) and 'labels' in inputs:
            labels = inputs.pop('labels')

        use_logits_to_keep = self.get_use_logits_to_keep('labels' in inputs)
        if use_logits_to_keep:
            inputs['labels'], logits_to_keep = self.get_logits_to_keep(inputs['labels'])
            if logits_to_keep is not None:
                inputs['logits_to_keep'] = logits_to_keep
        
        with self.template.compute_loss_context(self.model, inputs):
            outputs = model(**{k:v for k,v in inputs.items() if "teacher" not in k})
        
        # Save past state if it exists
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        #  Here compute loss
        if labels is None:
            labels = inputs['labels']
            outputs.loss = outputs.loss.to(labels.device)
            if num_items_in_batch is not None:
                outputs.loss = outputs.loss * ((labels[:, 1:] != -100).sum() / num_items_in_batch)

            if isinstance(outputs, dict) and 'loss' not in outputs:
                raise ValueError(
                    'The model did not return a loss from the inputs, only the following keys: '
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}.")
            
            original_loss = outputs['loss'] if isinstance(outputs, dict) else outputs[0]
        else:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if is_peft_available() and isinstance(unwrapped_model, PeftModel):
                model_name = unwrapped_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            
            if compute_loss_func is not None:
                original_loss = compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch, **loss_kwargs)
            elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                original_loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                original_loss = self.label_smoother(outputs, labels)


        if hasattr(self, 'teacher_model') and "teacher_input_ids" in inputs:
            if random.random() <= lambd:
                print(f'Update response with student output')
                # 1. 逐个样本处理生成输出
                prompts_inputs = {}
                for k in inputs:
                    if not k.startswith('teacher_'):
                        prompts_inputs[k] = inputs[k]  # 不切片，保持整个batch

                # 2. 逐个样本生成并统一处理
                new_input_ids, new_attention_mask, new_labels, new_position_ids = self.generate_on_policy_outputs(
                    model, prompts_inputs, self.model.generation_config, pad_token_id=self.template.tokenizer.pad_token_id)

                # 更新输入，使用生成的输出
                inputs["input_ids"] = new_input_ids
                inputs["attention_mask"] = new_attention_mask
                inputs["labels"] = new_labels
                inputs["position_ids"] = new_position_ids

                # 3. 提取学生的 response（逐样本处理）
                all_response_input_ids = []
                all_response_attention_mask = []
                all_response_labels = []

                for i in range(new_input_ids.shape[0]):
                    response_mask = (new_labels[i] != -100)  # Mask only for the current sample
                    response_input_ids = new_input_ids[i][response_mask].unsqueeze(0)  # Unsqueeze for batch dimension
                    response_attention_mask = new_attention_mask[i][response_mask].unsqueeze(0)
                    response_labels = new_labels[i][response_mask].unsqueeze(0)

                    all_response_input_ids.append(response_input_ids)
                    all_response_attention_mask.append(response_attention_mask)
                    all_response_labels.append(response_labels)

                # 4. 合并 Prompt（教师） + Response（学生）逐样本处理
                all_teacher_input_ids = []
                all_teacher_attention_mask = []
                all_teacher_labels = []

                for i in range(inputs['teacher_input_ids'].shape[0]):
                    # Mask the teacher prompt tokens
                    prompt_mask = ((inputs['teacher_attention_mask'][i] == 1) & (inputs['teacher_labels'][i] == -100)).squeeze(0)

                    # 合并教师输入和学生生成的响应（逐样本）
                    teacher_input_ids = torch.cat([inputs['teacher_input_ids'][i][prompt_mask].unsqueeze(0), all_response_input_ids[i]], dim=1).cuda()
                    teacher_attention_mask = torch.cat([inputs['teacher_attention_mask'][i][prompt_mask].unsqueeze(0), all_response_attention_mask[i]], dim=1)
                    teacher_labels = torch.cat([inputs['teacher_labels'][i][prompt_mask].unsqueeze(0), all_response_labels[i]], dim=1)

                    all_teacher_input_ids.append(teacher_input_ids)
                    all_teacher_attention_mask.append(teacher_attention_mask)
                    all_teacher_labels.append(teacher_labels)

                    # 5. 对合并后的教师数据进行统一padding（左侧填充）
                    max_length = max(teacher_input_ids.size(1) for teacher_input_ids in all_teacher_input_ids)

                    # 使用 F.pad 进行左侧填充（更高效）
                    padded_teacher_input_ids = torch.stack([
                        F.pad(
                            teacher_input_ids,
                            (0, max_length - teacher_input_ids.size(1)),  # (left_pad, right_pad)
                            value=self.template.tokenizer.pad_token_id,
                        )
                        for teacher_input_ids in all_teacher_input_ids
                    ])

                    padded_teacher_attention_mask = torch.stack([
                        F.pad(
                            teacher_attention_mask,
                            (0, max_length - teacher_attention_mask.size(1)),  # 左侧填充0
                            value=0,
                        )
                        for teacher_attention_mask in all_teacher_attention_mask
                    ])

                    padded_teacher_labels = torch.stack([
                        F.pad(
                            teacher_labels,
                            (0, max_length - teacher_labels.size(1)),  # 左侧填充-100
                            value=-100,
                        )
                        for teacher_labels in all_teacher_labels
                    ])

                # 6. 更新 inputs（可选，取决于你的训练逻辑）
                inputs["teacher_input_ids"] = padded_teacher_input_ids.squeeze(1)
                inputs["teacher_attention_mask"] = padded_teacher_attention_mask.squeeze(1)
                inputs["teacher_labels"] = padded_teacher_labels.squeeze(1)

                # print(f'new_labels: {inputs["labels"][0]}')
                # print(f'teacher_labels: {inputs["teacher_labels"][0]}')
                
                # 1. 重新计算原始损失（保持原有逻辑不变）
                loss_kwargs = {}
                labels = None
                compute_loss_func = self.compute_loss_func
                loss_scale = inputs.pop('loss_scale', None)
                if loss_scale is not None:
                    loss_kwargs['loss_scale'] = loss_scale
                    if compute_loss_func is None:
                        compute_loss_func = get_loss_func('loss_scale')

                sample_channels = inputs.pop('channel', None)
                if sample_channels is not None and self.args.channels is not None:
                    state = self.state
                    setattr(state, 'local_step', getattr(state, 'local_step', 0))
                    setattr(state, 'ch_loss_steps', getattr(state, 'ch_loss_steps', {}))

                    loss_kwargs['sample_channels'] = sample_channels
                    loss_kwargs['trainer'] = self

                if (self.label_smoother is not None or compute_loss_func is not None) and 'labels' in inputs:
                    labels = inputs.pop('labels')

                use_logits_to_keep = self.get_use_logits_to_keep('labels' in inputs)
                if use_logits_to_keep:
                    inputs['labels'], logits_to_keep = self.get_logits_to_keep(inputs['labels'])
                    if logits_to_keep is not None:
                        inputs['logits_to_keep'] = logits_to_keep
                
                with self.template.compute_loss_context(self.model, inputs):
                    outputs = model(**{k:v for k,v in inputs.items() if "teacher" not in k})
                
                # Save past state if it exists
                if self.args.past_index >= 0:
                    self._past = outputs[self.args.past_index]

                #  Here compute loss
                if labels is None:
                    labels = inputs['labels']
                    outputs.loss = outputs.loss.to(labels.device)
                    if num_items_in_batch is not None:
                        outputs.loss = outputs.loss * ((labels[:, 1:] != -100).sum() / num_items_in_batch)

                    if isinstance(outputs, dict) and 'loss' not in outputs:
                        raise ValueError(
                            'The model did not return a loss from the inputs, only the following keys: '
                            f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}.")
                    
                    original_loss = outputs['loss'] if isinstance(outputs, dict) else outputs[0]


            with torch.no_grad():
                teacher_inputs = {
                    k.replace('teacher_', ''):v for k,v in inputs.items() if 'teacher' in k and 'labels' not in k
                    }
                # for k,v in teacher_inputs.items():
                #     print(f'{k}\n{v.shape}')
                with self.template.teacher_template.compute_loss_context(self.teacher_model, teacher_inputs):
                    outputs_teacher = self.teacher_model(**teacher_inputs)

            shifted_labels = torch.roll(inputs['labels'], shifts=-1, dims=1)
            mask_student = shifted_labels != -100

            shifted_labels_teacher = torch.roll(inputs['teacher_labels'], shifts=-1, dims=1)
            mask_teacher = shifted_labels_teacher != -100

            # print(f'shifted_labels:{shifted_labels}')
            # print(f'shifted_labels_teacher:{shifted_labels_teacher}')

            # prompt_lengths = inputs['prompt'].shape[1]
            # shifted_student_logits = outputs.logits[mask_student][None]
            # shifted_teacher_logits = outputs_teacher.logits[mask_teacher][None]
            
            # print(f'mask_student: {mask_student.shape}')
            # print(f'outputs.logits: {outputs.logits.shape}')
            # print(f'shifted_student_logits: {shifted_student_logits.shape}')
            # print(f'shifted_teacher_logits: {shifted_teacher_logits.shape}')


            # # 获取argmax预测的token IDs
            # student_pred_ids = shifted_student_logits[0].argmax(dim=-1).squeeze()  # shape: [seq_len]
            # teacher_pred_ids = shifted_teacher_logits[0].argmax(dim=-1).squeeze()

            # print(f'student_pred_ids: \n{student_pred_ids}')
            # print(f'teacher_pred_ids: \n{teacher_pred_ids}')
            # print(f'student_pred_ids.shape: {student_pred_ids.shape}')
            # print(f'teacher_pred_ids.shape: {teacher_pred_ids.shape}')

            # # 解码为文本
            # student_text = self.template.tokenizer.decode(student_pred_ids, skip_special_tokens=False)
            # teacher_text = self.template.tokenizer.decode(teacher_pred_ids, skip_special_tokens=False)

            # # 打印对比
            # print("\n=== Logits解码对比 ===")
            # print(f"Student预测: {student_text}")
            # print(f"Teacher预测: {teacher_text}")


            # distill_loss = F.kl_div(
            #     F.log_softmax(shifted_student_logits / temperature, dim=-1),
            #     F.softmax(shifted_teacher_logits / temperature, dim=-1),
            #     reduction='mean'  # 不自动缩减
            # )  * scale * (temperature ** 2)  # 自定义缩减方式
            # / token_len

            # 清空缓存
            # empty_cache()

            # 确保学生和教师的非padding位置数量相同
            assert mask_student.sum() == mask_teacher.sum(), "Student and teacher should have same number of non-padding tokens"

            # 假设 outputs.logits 的形状是 [batch_size, seq_len, vocab_size]
            # outputs_teacher.logits 形状相同
            # mask_student 和 mask_teacher 的形状是 [batch_size, seq_len]，值为True/False表示是否为非padding位置

            batch_size = outputs.logits.size(0)
            seq_size = outputs.logits.size(1)
            vocab_size = outputs.logits.size(-1)
            loss_fct = nn.KLDivLoss(reduction='sum', log_target=True)  # 使用sum而不是batchmean
            distill_loss = 0.0

            for i in range(batch_size):
                # 获取当前样本的logits和mask
                student_logits = outputs.logits[i]  # [seq_len, vocab_size]
                teacher_logits = outputs_teacher.logits[i]
                sample_mask_student = mask_student[i]  # [seq_len]
                sample_mask_teacher = mask_teacher[i]
                
                # 选择非padding位置的logits
                shifted_student_logits = student_logits[sample_mask_student]  # [num_non_pad_tokens, vocab_size]
                shifted_teacher_logits = teacher_logits[sample_mask_teacher]
                
                # 计算当前样本的KL散度
                sample_loss = loss_fct(
                    nn.functional.log_softmax(shifted_student_logits / temperature, dim=-1),
                    nn.functional.log_softmax(shifted_teacher_logits / temperature, dim=-1)
                ) * (temperature ** 2) * scale
                
                distill_loss += sample_loss

            # 如果需要平均而不是总和，可以除以batch_size
            distill_loss = distill_loss / seq_size


            if outputs.logits is not None and labels is not None and not return_outputs:
                self._compute_acc(outputs, labels)

            # 4. 处理序列并行和跨设备平均（保持原有逻辑）
            if self.template.sequence_parallel_size > 1:
                from swift.trainers.sequence_parallel import sequence_parallel
                distill_loss = sequence_parallel.reduce_outputs(distill_loss, labels)

            if getattr(self.args, 'average_tokens_across_devices', False) and self.model_accepts_loss_kwargs:
                distill_loss *= self.accelerator.num_processes

            print(f'Distill loss: {distill_loss}')
            return (distill_loss, outputs) if return_outputs else distill_loss
        else:
            if outputs.logits is not None and labels is not None and not return_outputs:
                self._compute_acc(outputs, labels)
                
            # 4. 处理序列并行和跨设备平均（保持原有逻辑）
            if self.template.sequence_parallel_size > 1:
                from swift.trainers.sequence_parallel import sequence_parallel
                original_loss = sequence_parallel.reduce_outputs(original_loss, labels)

            if getattr(self.args, 'average_tokens_across_devices', False) and self.model_accepts_loss_kwargs:
                original_loss *= self.accelerator.num_processes

            return (original_loss, outputs) if return_outputs else original_loss
