
from copy import deepcopy
from typing import Dict, List, Optional

from swift.plugin import ORM, orms
from typing import List

# %%
import math
import json
import torch

# %%
import json
import jiwer
import numpy as np

from collections import Counter, defaultdict
from packaging import version


import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, BertConfig, GPT2Tokenizer, RobertaTokenizer,AutoModelForMaskedLM
from transformers.modeling_utils import set_zero3_state

from bert_score import score
from transformers import __version__ as trans_version
import re
import json
import unicodedata
from transformers import logging
logging.set_verbosity_error()


def is_chinese(char):
    # 判断单个字符是否为中文（基本汉字区间）
    return '\u4e00' <= char <= '\u9fff'

def normalize_unicode(text):
    """
    一个综合性的文本清洗函数，可以处理多种特殊字符：
    - 去除拉丁字符上的变音符号（如 'ğ' -> 'g'）。
    - 将 Unicode 分数符号转换为十进制数（如 '¾' -> '0.75'）。
    - 完整保留中文字符。
    """
    cleaned_chars = []
    
    # 步骤1: 针对变音符号进行 Unicode 规范化和过滤
    # 'NFD' 模式将字符分解为基本字符和组合字符
    normalized_text = unicodedata.normalize('NFD', text)
    
    for char in normalized_text:
        # unicodedata.category() 获取字符的 Unicode 类别
        # 'Mn' 代表 Mark, nonspacing，即非间距标记（也就是变音符号）
        if unicodedata.category(char) != 'Mn':
            # 步骤2: 尝试将每个字符转换为数值
            try:
                # unicodedata.numeric() 可以将分数符号转为数值
                value = unicodedata.numeric(char)
                # 检查是否为整数，如果是则直接转换为 int，否则保留浮点数
                if value == int(value):
                    cleaned_chars.append(str(int(value)))
                else:
                    cleaned_chars.append(str(value))
            except ValueError:
                # 如果不是数字或分数，则保留原字符
                cleaned_chars.append(char)
                
    return "".join(cleaned_chars)


def get_model(model_type, num_layers, all_layers=None):
    if 'ModernBERT' in model_type:
        model = AutoModelForMaskedLM.from_pretrained(model_type)
    else:
        # with set_zero3_state():
        with torch.no_grad():
            model = AutoModel.from_pretrained(model_type, trust_remote_code=True, from_flax=False)
            model.eval()
    # with set_zero3_state():
    with torch.no_grad():
        if hasattr(model, "decoder") and hasattr(model, "encoder"):
            model = model.encoder

        # drop unused layers
        if not all_layers:
            if hasattr(model, "n_layers"):  # xlm
                assert (
                    0 <= num_layers <= model.n_layers
                ), f"Invalid num_layers: num_layers should be between 0 and {model.n_layers} for {model_type}"
                model.n_layers = num_layers
            elif hasattr(model, "layer"):  # xlnet
                assert (
                    0 <= num_layers <= len(model.layer)
                ), f"Invalid num_layers: num_layers should be between 0 and {len(model.layer)} for {model_type}"
                model.layer = torch.nn.ModuleList(
                    [layer for layer in model.layer[:num_layers]]
                )
            elif hasattr(model, "encoder"):  # albert
                if hasattr(model.encoder, "albert_layer_groups"):
                    assert (
                        0 <= num_layers <= model.encoder.config.num_hidden_layers
                    ), f"Invalid num_layers: num_layers should be between 0 and {model.encoder.config.num_hidden_layers} for {model_type}"
                    model.encoder.config.num_hidden_layers = num_layers
                elif hasattr(model.encoder, "block"):  # t5
                    assert (
                        0 <= num_layers <= len(model.encoder.block)
                    ), f"Invalid num_layers: num_layers should be between 0 and {len(model.encoder.block)} for {model_type}"
                    model.encoder.block = torch.nn.ModuleList(
                        [layer for layer in model.encoder.block[:num_layers]]
                    )
                else:  # bert, roberta
                    assert (
                        0 <= num_layers <= len(model.encoder.layer)
                    ), f"Invalid num_layers: num_layers should be between 0 and {len(model.encoder.layer)} for {model_type}"
                    model.encoder.layer = torch.nn.ModuleList(
                        [layer for layer in model.encoder.layer[:num_layers]]
                    )
            elif hasattr(model, "transformer"):  # bert, roberta
                assert (
                    0 <= num_layers <= len(model.transformer.layer)
                ), f"Invalid num_layers: num_layers should be between 0 and {len(model.transformer.layer)} for {model_type}"
                model.transformer.layer = torch.nn.ModuleList(
                    [layer for layer in model.transformer.layer[:num_layers]]
                )
            elif hasattr(model, "layers"):  # bart
                assert (
                    0 <= num_layers <= len(model.layers)
                ), f"Invalid num_layers: num_layers should be between 0 and {len(model.layers)} for {model_type}"
                model.layers = torch.nn.ModuleList(
                    [layer for layer in model.layers[:num_layers]]
                )
            else:
                raise ValueError("Not supported")
        else:
            if hasattr(model, "output_hidden_states"):
                model.output_hidden_states = True
            elif hasattr(model, "encoder"):
                model.encoder.output_hidden_states = True
            elif hasattr(model, "transformer"):
                model.transformer.output_hidden_states = True
            # else:
            #     raise ValueError(f"Not supported model architecture: {model_type}")

    return model

def get_tokenizer(model_type, use_fast=False):
  tokenizer = AutoTokenizer.from_pretrained(model_type, use_fast=use_fast)
  return tokenizer



class semaORMJSON(ORM):
    """
    Reward function that calculates a Weighted Word Error Rate (WWER)
    between completions and solutions, where keywords are penalized more heavily.
    The reward is 1 - WWER.
    """

    def __init__(self, keyword_weight: float = 1.0):
        super().__init__()
        self.keyword_weight = keyword_weight
        # Define the jiwer transformer
        self.transform = jiwer.Compose([
            jiwer.RemoveMultipleSpaces(),
            jiwer.RemovePunctuation(),
            jiwer.Strip(),
            jiwer.ExpandCommonEnglishContractions(),
            jiwer.ToLowerCase(),
            jiwer.ReduceToListOfListOfChars()
        ])
        self.model_type = '/apdcephfs_qy3/share_976139/users/summerewang/HF/model/gte-large-zh'
        self.num_layers = 12
        self.device = "cuda"
        self.idf_dict = defaultdict(lambda: 1.0)
        self.tokenizer = get_tokenizer(self.model_type, use_fast=False)
        self.model = get_model(self.model_type, self.num_layers).to(self.device)

    def padding(seflf, arr, pad_token, dtype=torch.long):
        lens = torch.LongTensor([len(a) for a in arr])
        max_len = lens.max().item()
        padded = torch.ones(len(arr), max_len, dtype=dtype) * pad_token
        mask = torch.zeros(len(arr), max_len, dtype=torch.long)
        for i, a in enumerate(arr):
            padded[i, : lens[i]] = torch.tensor(a, dtype=dtype)
            mask[i, : lens[i]] = 1
        return padded, lens, mask

    def collate_idf(self, arr, tokenizer, idf_dict, device="cuda:0"):
        """
        Helper function that pads a list of sentences to hvae the same length and
        loads idf score for words in the sentences.

        Args:
            - :param: `arr` (list of str): sentences to process.
            - :param: `tokenize` : a function that takes a string and return list
                    of tokens.
            - :param: `numericalize` : a function that takes a list of tokens and
                    return list of token indexes.
            - :param: `idf_dict` (dict): mapping a word piece index to its
                                inverse document frequency
            - :param: `pad` (str): the padding token.
            - :param: `device` (str): device to use, e.g. 'cpu' or 'cuda'
        """
        arr = [self.sent_encode(tokenizer, a) for a in arr]

        idf_weights = [[idf_dict[i] for i in a] for a in arr]

        pad_token = tokenizer.pad_token_id

        padded, lens, mask = self.padding(arr, pad_token, dtype=torch.long)
        padded_idf, _, _ = self.padding(idf_weights, 0, dtype=torch.float)

        padded = padded.to(device=device)
        mask = mask.to(device=device)
        lens = lens.to(device=device)
        return padded, padded_idf, lens, mask


    def bert_encode(self, model, x, attention_mask, all_layers=False):
        model.eval()
        # print(f'x: {x}')
        # print(f'x.dtype: {x.dtype}')
        # print(f'attention_mask: {attention_mask}')
        # print(f'attention_mask.type: {attention_mask.dtype}')
        # print(f'all_layers: {all_layers}')
        # print("--- 所有参数的数据类型 ---")
        # for name, param in model.named_parameters():
        #     print(f"参数: {name}, isnan: {torch.isnan(param).any()}")
        #     print(f"参数: {name}, isinf: {torch.isinf(param).any()}")

        # print(f'warning')
        # print(f"warning: torch.isnan(x).any() {torch.isnan(x).any()}")  # 检查输入是否含NaN
        # print(f"warning: torch.isnan(x).any() {torch.isinf(x).any()}")  # 检查输入是否含inf

        with torch.no_grad():
            out = model(x, output_hidden_states=all_layers) # attention_mask=attention_mask,
        # if all_layers:
        #     emb = torch.stack(out[-1], dim=2)
        # else:
        #     emb = out[0]
        emb = out.last_hidden_state
        # print(f'emb.shape: {emb.shape}')
        # print(f'emb: {emb}')
        # print(f'emb.dtype: {emb.dtype}')
        return emb

    def get_bert_embedding(
        self,
        all_sens,
        model,
        tokenizer,
        idf_dict,
        batch_size=-1,
        device="cuda:0",
        all_layers=False,
    ):
        """
        Compute BERT embedding in batches.

        Args:
            - :param: `all_sens` (list of str) : sentences to encode.
            - :param: `model` : a BERT model from `pytorch_pretrained_bert`.
            - :param: `tokenizer` : a BERT tokenizer corresponds to `model`.
            - :param: `idf_dict` (dict) : mapping a word piece index to its
                                inverse document frequency
            - :param: `device` (str): device to use, e.g. 'cpu' or 'cuda'
        """

        padded_sens, padded_idf, lens, mask = self.collate_idf(
            all_sens, tokenizer, idf_dict, device=device
        )
        # print(f'warning' * 10)
        # print(f'all_sens: {all_sens}')
        if batch_size == -1:
            batch_size = len(all_sens)

        embeddings = []
        with torch.no_grad():
            for i in range(0, len(all_sens), batch_size):
                batch_embedding = self.bert_encode(
                    model,
                    padded_sens[i : i + batch_size],
                    attention_mask=mask[i : i + batch_size],
                    all_layers=all_layers,
                )

                # print(f'batch_embedding: {batch_embedding}')
                embeddings.append(batch_embedding)
                del batch_embedding

        total_embedding = torch.cat(embeddings, dim=0)

        return total_embedding, mask, padded_idf

    def sent_encode(self, tokenizer, sent):
        "Encoding as sentence based on the tokenizer"
        sent = sent.strip()
        if sent == "":
            return tokenizer.build_inputs_with_special_tokens([])
        elif isinstance(tokenizer, GPT2Tokenizer) or isinstance(tokenizer, RobertaTokenizer):
            # for RoBERTa and GPT-2
            if version.parse(trans_version) >= version.parse("4.0.0"):
                return tokenizer.encode(
                    sent,
                    add_special_tokens=True,
                    add_prefix_space=True,
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                )
            elif version.parse(trans_version) >= version.parse("3.0.0"):
                return tokenizer.encode(
                    sent,
                    add_special_tokens=True,
                    add_prefix_space=True,
                    max_length=tokenizer.max_len,
                    truncation=True,
                )
            elif version.parse(trans_version) >= version.parse("2.0.0"):
                return tokenizer.encode(
                    sent,
                    add_special_tokens=True,
                    add_prefix_space=True,
                    max_length=tokenizer.max_len,
                )
            else:
                raise NotImplementedError(
                    f"transformers version {trans_version} is not supported"
                )
        else:
            if version.parse(trans_version) >= version.parse("4.0.0"):
                return tokenizer.encode(
                    sent,
                    add_special_tokens=True,
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                )
            elif version.parse(trans_version) >= version.parse("3.0.0"):
                return tokenizer.encode(
                    sent,
                    add_special_tokens=True,
                    max_length=tokenizer.max_len,
                    truncation=True,
                )
            elif version.parse(trans_version) >= version.parse("2.0.0"):
                return tokenizer.encode(
                    sent, add_special_tokens=True, max_length=tokenizer.max_len
                )
            else:
                raise NotImplementedError(
                    f"transformers version {trans_version} is not supported"
                )


    # Function to get the transformed ground truth after applying edit-distance
    def printChanges(self, s1, s2, dp):
        x=[]
        i = len(s1)
        j = len(s2)

    # Check till the end
        while(i > 0 and j > 0):

            # If characters are same
            if s1[i - 1] == s2[j - 1]:
                x.append(s1[i - 1])
                i -= 1
                j -= 1


            # Replace
            elif dp[i][j] == dp[i - 1][j - 1] + 1:
                # print("change", s1[i - 1],
                        #   "to", s2[j - 1])
                j -= 1
                i -= 1
                x.append('$')

            # Delete
            elif dp[i][j] == dp[i - 1][j] + 1:
                # print("Delete", s1[i - 1])
                i -= 1
                x.append('-')

            # Add
            elif dp[i][j] == dp[i][j - 1] + 1:
                # print("Add", s2[j - 1])
                j -= 1
                x.append('+')
        while i>0:
            x.append('-')
            # print("Add", s2[i - 1])
            i-=1
        while j>0:
            x.append('+')
            # print("Add", s2[j - 1])
            j-=1
        return x

    # Funtion to compute edit-distance
    def editDP(self, s1, s2):

        len1 = len(s1)
        len2 = len(s2)
        dp = [[0 for i in range(len2 + 1)]
                for j in range(len1 + 1)]

        # Initialize by the maximum edits possible
        for i in range(len1 + 1):
            dp[i][0] = i
        for j in range(len2 + 1):
            dp[0][j] = j

        # Compute the DP Matrix
        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):

                # If the characters are same
                # no changes required
                if s2[j - 1] == s1[i - 1]:
                    dp[i][j] = dp[i - 1][j - 1]

                # Minimum of three operations possible
                else:
                    dp[i][j] = 1 + min(dp[i][j - 1],
                                    dp[i - 1][j - 1],
                                    dp[i - 1][j])

        # Print the steps
        x= self.printChanges(s1, s2, dp)
        return x

    # FUnction to call the edit-distance function
    def hit_values(self, ref_li,hyp_li):
        x=[]
        x=self.editDP(hyp_li,ref_li)
        # print(ref_li)
        # print(hyp_li)
        aligned=x[::-1]
        aligned=''.join(map(str, aligned))
        # print(f"aligned: {aligned}")
        return aligned

    # Funtions to map the ground truth and hypothesis with the transformed ground truth
    def sub_sentence_mapper1(self, ground_truth,aligned):
        split_ground_truth_v1=[]
        split_aligned_v1=[]
        count=0
        index=0
        temp_str1,temp_str2='',''
        # print(f'ground_truth:{ground_truth}, aligned:{aligned}')
        while count<len(ground_truth) and index<len(aligned):
            if (ground_truth[count]==' ' and aligned[index]==' '):# or (ground_truth[count]==' ' and aligned[index]=='+'):
                split_ground_truth_v1.append(temp_str1)
                split_aligned_v1.append(temp_str2)
                temp_str1=''
                temp_str2=''
                count+=1
                index+=1
            else:
                if aligned[index]=='-':
                    temp_str2+=aligned[index]
                    index+=1
                else:
                    temp_str1+=ground_truth[count]
                    temp_str2+=aligned[index]
                    count+=1
                    index+=1

        while count<len(ground_truth):
            temp_str1+=ground_truth[count]
            count+=1

        while index<len(aligned):
            temp_str2+=aligned[index]
            index+=1
        split_ground_truth_v1.append(temp_str1)
        split_aligned_v1.append(temp_str2)
        # print(f'#{split_ground_truth_v1}')
        # print(f'#{split_aligned_v1}')
        return split_ground_truth_v1, len(split_ground_truth_v1)==len(split_aligned_v1)

    def sub_sentence_mapper2(self, ground_truth,aligned):
        split_ground_truth_v1=[]
        split_aligned_v1=[]
        count=0
        index=0
        temp_str1,temp_str2='',''
        while count<len(ground_truth) and index<len(aligned):
            if (ground_truth[count]==' ' and aligned[index]==' '):# or (ground_truth[count]==' ' and aligned[index]=='+'):
                split_ground_truth_v1.append(temp_str1)
                split_aligned_v1.append(temp_str2)
                temp_str1=''
                temp_str2=''
                count+=1
                index+=1
            else:
                if aligned[index]=='+':
                    temp_str2+=aligned[index]
                    index+=1
                else:
                    temp_str1+=ground_truth[count]
                    temp_str2+=aligned[index]
                    count+=1
                    index+=1

        while count<len(ground_truth):
            temp_str1+=ground_truth[count]
            count+=1

        while index<len(aligned):
            temp_str2+=aligned[index]
            index+=1
        split_ground_truth_v1.append(temp_str1)
        split_aligned_v1.append(temp_str2)
        # print(f'#{split_ground_truth_v1}')
        # print(f'#{split_aligned_v1}')
        # print(len(split_ground_truth_v1)==len(split_aligned_v1))
        return split_ground_truth_v1, len(split_ground_truth_v1)==len(split_aligned_v1)

    # Funtion to compute (1 - match error rate)
    def get_mer(self, ground_truth,inference):
        aligned=self.hit_values(ground_truth,inference)
        mismatches=0
        for i in aligned:
            if i in ('+','-','$'):
                mismatches+=1
        mer=mismatches/max(len(ground_truth),len(inference))
        return 1-mer

    # Function to get the aligned ground truth and aligned hypothesis along with (1 - match error rate)
    def mapped_sentence(self, ground_truth,inference):
        aligned=self.hit_values(ground_truth,inference)
        mismatches=0
        for i in aligned:
            if i in ('+','-','$'):
                mismatches+=1
        mer=mismatches/max(len(ground_truth),len(inference))
        # split_ground_truth=ground_truth.split(' ')
        split_ground_truth_v1=[]
        split_inference=inference.split(' ')
        split_aligned_v1=[]
        count=0
        index=0
        temp_str1,temp_str2='',''

        mapped_ground_truth,mapped_ground_truth_res=self.sub_sentence_mapper1(ground_truth,aligned)
        mapped_inference,mapped_inference_res=self.sub_sentence_mapper2(inference,aligned)
        if mapped_ground_truth_res and mapped_inference_res:
            return mapped_ground_truth,mapped_inference,aligned,mer
        else:
            return False, False, False, False

    # Function to compute cosine similarity
    def cos_sim(self, a,b):
        a=a.unsqueeze(0)
        b=b.unsqueeze(0)
        a_norm = torch.nn.functional.normalize(a, p=2, dim=1)
        b_norm = torch.nn.functional.normalize(b, p=2, dim=1)
        # print(a_norm.shape)
        # print(b_norm.shape)
        ss  =  torch.mm(a_norm, b_norm.transpose(0, 1)).item()
        #   print(f'SS:{ss}')
        return ss

    # Function to get the embeeddings for each segment of aligned ground truth
    def get_gt_embeddings_v1(self, ground_truth_v1,gt_embedding,gt_tokens):
        start,end,k=0,0,0
        gt_embeddings_v1=[]
        word=''
        test_gt=[]

        for j in range(len(ground_truth_v1)):
            if ground_truth_v1[j] == '':
                gt_embeddings_v1.append(torch.zeros(gt_embedding.shape[2]).to(self.device))
                continue
            # print(k)
            word=''
            start=k+1
            while k<len(gt_tokens):
                if '##' in gt_tokens[k]:
                    word+=gt_tokens[k].replace('##','')
                else:
                    if k == 0:
                        word += f"{gt_tokens[k]}"
                    else:
                        if is_chinese(gt_tokens[k]) or is_chinese(gt_tokens[k-1]):
                            word += f"{gt_tokens[k]}"
                        else:
                            word += f" {gt_tokens[k]}"
                    
                #   print(f'word:{word}, ground_truth total:{ground_truth_v1[j]}')
                if word.strip().replace(' ', '') == ground_truth_v1[j].strip().replace(' ', ''):
                    test_gt.append(word)
                    gt_embeddings_v1.append(torch.mean(gt_embedding[0][start:k+2],dim=0))
                    # print((start,k+2))
                    k+=1
                    break
                k+=1
            #   print(test_gt)
            #   print(len(gt_embeddings_v1),len(ground_truth_v1))
        return gt_embeddings_v1

    # Function to get the embeddings for each segment of aligned hypothesis
    def get_hyp_embeddings_v1(self, aligned_v1,hyp_embedding,hyp_tokens):

        start,end,k=0,0,0
        hyp_embeddings_v1=[]
        word=''
        test_hyp=[]
        #   print(f'len(aligned_v1) : {len(aligned_v1)}')
        for j in range(len(aligned_v1)):
            if aligned_v1[j] == '':
                hyp_embeddings_v1.append(torch.zeros(hyp_embedding.shape[2]).to(self.device))
                continue
            # print(k)
            word=''
            start=k+1
            while k<len(hyp_tokens):
                if '##' in hyp_tokens[k]:
                    word+=hyp_tokens[k].replace('##','')
                else:
                    if k == 0:
                        word += f"{hyp_tokens[k]}"
                    else:
                        if is_chinese(hyp_tokens[k]) or is_chinese(hyp_tokens[k-1]):
                            word += f"{hyp_tokens[k]}"
                        else:
                            word += f" {hyp_tokens[k]}"
                #   print(f'word:{word},  total:{aligned_v1[j]}')
                
                if word.strip().replace(' ', '') == aligned_v1[j].strip().replace(' ',''):
                    test_hyp.append(word)
                    hyp_embeddings_v1.append(torch.mean(hyp_embedding[0][start:k+2],dim=0))
                    # print((start,k+2))
                    k+=1
                    break
                k+=1
            #   print(test_hyp)
            #   print(len(hyp_embeddings_v1),len(aligned_v1))
        return hyp_embeddings_v1

    # Function to get generate semascore
    def generate_sema_score(self, ground_truth,hypothesis):
        ground_truth = re.sub(r'[^\w\s]', '', ground_truth.lower())
        hypothesis = re.sub(r'[^\w\s]', '', hypothesis.lower())
        # print(f'ground_truth_before: {ground_truth}')
        # print(f'hypothesis_before: {hypothesis}')
        global gt_tokens, hyp_tokens
        if 'Qwen3' in self.model_type:
            gt_tokens = list(ground_truth.replace(' ', ''))
            hyp_tokens = list(hypothesis.replace(' ', ''))
        else:
            gt_tokens = [self.tokenizer.decode([i]) for i in self.sent_encode(self.tokenizer, ground_truth)][1:-1]
            hyp_tokens = [self.tokenizer.decode([i]) for i in self.sent_encode(self.tokenizer, hypothesis)][1:-1]
        
        gt_tokens = [i for i in gt_tokens if i != '[UNK]']
        hyp_tokens = [i for i in hyp_tokens if i != '[UNK]']

        ground_truth = ''
        for i in gt_tokens:
            if '##' in i:
                ground_truth += i.replace('##', '')
            else:
                ground_truth += f" {i}"
        ground_truth = ground_truth.strip().lstrip()

        hypothesis = ''
        for i in hyp_tokens:
            if '##' in i:
                hypothesis += i.replace('##', '')
            else:
                hypothesis += f" {i}"
        hypothesis = hypothesis.strip().lstrip()
        # print(f'ground_truth_sema: {ground_truth}')
        # print(f'hypothesis_sema: {hypothesis}')
        
        gt_embedding, masks, padded_idf = self.get_bert_embedding([ground_truth], self.model, self.tokenizer, self.idf_dict, device=self.device, all_layers=False)
        hyp_embedding, masks, padded_idf = self.get_bert_embedding([hypothesis], self.model, self.tokenizer, self.idf_dict, device=self.device, all_layers=False)
        ground_truth_v1,aligned_v1,aligned,mer=self.mapped_sentence(ground_truth,hypothesis)

        # print(f'gt_embedding: {gt_embedding}')
        # print(f'hyp_embedding: {hyp_embedding}')

        gt_embeddings_v1=self.get_gt_embeddings_v1(ground_truth_v1,gt_embedding,gt_tokens)
        hyp_embeddings_v1=self.get_hyp_embeddings_v1(aligned_v1,hyp_embedding,hyp_tokens)
        total_gt_embedding=torch.mean(gt_embedding[0][1:-1],dim=0)
        ss_list=[]
        importance_list=[]
        multiplication_list=[]
        mer_list=[]
        average=0
        metric=0
        if len(gt_embeddings_v1) != len(hyp_embeddings_v1):
            print(f"length: {len(gt_embeddings_v1)} vs {len(hyp_embeddings_v1)},\n hyp_tokens: {hyp_tokens},\n aligned_v1:{aligned_v1},\n ground_truth_v1: {ground_truth_v1},\n gt_tokens:{gt_tokens}")

        for j in range(len(gt_embeddings_v1)):
            mer_word=0
            importance = self.cos_sim(gt_embeddings_v1[j], total_gt_embedding)
            ss = self.cos_sim(gt_embeddings_v1[j], hyp_embeddings_v1[j])
            importance=(importance+1)/2
            ss=(ss+1)/2
            mer_word=self.get_mer(ground_truth_v1[j],aligned_v1[j])
            mer_list.append(mer_word)
            metric+=importance*ss*mer_word
            average+=importance
            if math.isnan(importance) or np.isnan(importance):
                
                print(f'Importance:{importance},SS:{ss},MER_word:{mer_word}')
                print(f'gt_embeddings_v1: {gt_embeddings_v1[j]}]')
                print(f'total_gt_embedding: {total_gt_embedding}]')

            ss_list.append(round(ss,4))
            importance_list.append(round(importance,4))
            multiplication_list.append(round(importance*ss,4))
            #   print(f'{round(ss,4)}#{ground_truth_v1[j]}#{aligned_v1[j]}')
            #   print(f'{round(importance,4)}#{ground_truth_v1[j]}#{ground_truth}')
        metric/=average
        #   print(metric)
        return (metric,ground_truth_v1,aligned_v1,aligned,ss_list,importance_list,multiplication_list,mer_list)

    # Function to generate BERTScore
    def generate_bert_score_v1(self, ground_truth,hypothesis):
        with set_zero3_state():
            (P, R, F)= score([ground_truth], [hypothesis],model_type=self.model_type,idf=False, use_fast_tokenizer=False, num_layers = self.num_layers, device=self.device)
        # print(f"P={P.mean().item():.6f} R={R.mean().item():.6f} F={F.mean().item():.6f}")
        bert_score_v1 = F.mean().item()
        # print('Done with Bert_score_v1')
        return bert_score_v1

    # Function to generate BERTscore and SeMaScore
    def generate_Scores(self, ground_truth, hypothesis):

        # ground_truth= "who are you to say that i am not beautiful"
        # hypothesis= "who are you to say that i am pretty"
        # print(ground_truth,hypothesis)

        # bert_score_v1=self.generate_bert_score_v1(ground_truth,hypothesis)
        self.idf_dict = defaultdict(lambda: 1.0)
        if hypothesis == '' or ground_truth == '':
            print(f'return 0 for < {hypothesis} >')
            return 0.0

        # sema_score = self.generate_sema_score(ground_truth, hypothesis)

        try:
            sema_score = self.generate_sema_score(ground_truth, hypothesis)
            if not sema_score[3] or math.isnan(sema_score[0]) or np.isnan(sema_score[0]):
                print(f'Alignment failed for hypothesis: {hypothesis}')
                print(f'ground_truth: {ground_truth}')
                sema_score = []
                sema_score.append(self.generate_bert_score_v1(ground_truth,hypothesis))

                print(f'Using BERTScore as sema_score: {sema_score}')
                print(f'gt_tokens: {gt_tokens}')
                print(f'hyp_tokens: {hyp_tokens}')
                print(f'hypothesis: {hypothesis}')

        except:
            try:
                sema_score = []
                sema_score.append(self.generate_bert_score_v1(ground_truth,hypothesis))
                print(f'Using BERTScore as sema_score: {sema_score}')
                print(f'gt_tokens: {gt_tokens}')
                print(f'hyp_tokens: {hyp_tokens}')
                print(f'hypothesis: {hypothesis}')
            except:
                sema_score = [0.0]
                print(f'Error in both SeMaScore and BERTScore, return 0 for < {hypothesis} >')

        return float(sema_score[0])


    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        """
        Calculates 1 - WWER using jiwer with a keyword-based penalty.
        Args:
            completions (list[str]): Generated outputs (hypotheses).
            solution (list[str]): Ground Truths (references),
                                  which are JSON-formatted strings.

        Returns:
            list[float]: Reward scores (1 - WWER), ranging from 0.0 to 1.0.
        """
        rewards = []

        for hypothesis, ref in zip(completions, solution):
            # 1. Parse the JSON solution string
            ref_json = json.loads(ref)
            ground_truth = ref_json.get('transcription', '')
            
            self.idf_dict = defaultdict(lambda: 1.0)
            self.idf_dict[self.tokenizer.sep_token_id] = 0
            self.idf_dict[self.tokenizer.cls_token_id] = 0
            hypothesis = hypothesis.replace('_', ' ').replace('▁', ' ').lower().lstrip().strip()
            ground_truth = ground_truth.replace('_', ' ').replace('▁', ' ').lower().lstrip().strip()

            hypothesis = normalize_unicode(hypothesis)
            ground_truth = normalize_unicode(ground_truth)

            measures = jiwer.process_characters(
                ground_truth,
                hypothesis,
                reference_transform=self.transform,
                hypothesis_transform=self.transform
            )

            hyp_clean = ''.join(measures.hypotheses[0])
            ref_clean = ''.join(measures.references[0])

            sema_score = self.generate_Scores(ref_clean, hyp_clean)

                
            # 6. Calculate the reward: 1 - WWER, capped at [0, 1]
            reward = min(1.0, sema_score)
            reward = max(0.0, reward)
            rewards.append(reward)
            
        return rewards

# Register the new weighted WER reward function
orms['external_sema'] = semaORMJSON




class CERORMJSON(ORM):
    """
    Reward function that calculates a Weighted Word Error Rate (WWER)
    between completions and solutions, where keywords are penalized more heavily.
    The reward is 1 - WWER.
    """

    def __init__(self, keyword_weight: float = 1.0):
        super().__init__()
        self.keyword_weight = keyword_weight
        # Define the jiwer transformer
        self.transform_cer = jiwer.Compose([
            jiwer.RemoveMultipleSpaces(),
            jiwer.RemovePunctuation(),
            jiwer.Strip(),
            jiwer.ExpandCommonEnglishContractions(),
            jiwer.ToLowerCase(),
            jiwer.ReduceToListOfListOfChars()
        ])

        self.transform_wer = jiwer.Compose([
            jiwer.RemoveMultipleSpaces(),
            jiwer.RemovePunctuation(),
            jiwer.Strip(),
            jiwer.ExpandCommonEnglishContractions(),
            jiwer.ToLowerCase(),
            jiwer.ReduceToListOfListOfWords()
        ])
        self.model_type = '/apdcephfs_qy3/share_976139/users/summerewang/HF/model/gte-large-zh'
        self.tokenizer = get_tokenizer(self.model_type, use_fast=False)


    def sent_encode(self, tokenizer, sent):
        "Encoding as sentence based on the tokenizer"
        sent = sent.strip()
        if sent == "":
            return tokenizer.build_inputs_with_special_tokens([])
        elif isinstance(tokenizer, GPT2Tokenizer) or isinstance(tokenizer, RobertaTokenizer):
            # for RoBERTa and GPT-2
            if version.parse(trans_version) >= version.parse("4.0.0"):
                return tokenizer.encode(
                    sent,
                    add_special_tokens=True,
                    add_prefix_space=True,
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                )
            elif version.parse(trans_version) >= version.parse("3.0.0"):
                return tokenizer.encode(
                    sent,
                    add_special_tokens=True,
                    add_prefix_space=True,
                    max_length=tokenizer.max_len,
                    truncation=True,
                )
            elif version.parse(trans_version) >= version.parse("2.0.0"):
                return tokenizer.encode(
                    sent,
                    add_special_tokens=True,
                    add_prefix_space=True,
                    max_length=tokenizer.max_len,
                )
            else:
                raise NotImplementedError(
                    f"transformers version {trans_version} is not supported"
                )
        else:
            if version.parse(trans_version) >= version.parse("4.0.0"):
                return tokenizer.encode(
                    sent,
                    add_special_tokens=True,
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                )
            elif version.parse(trans_version) >= version.parse("3.0.0"):
                return tokenizer.encode(
                    sent,
                    add_special_tokens=True,
                    max_length=tokenizer.max_len,
                    truncation=True,
                )
            elif version.parse(trans_version) >= version.parse("2.0.0"):
                return tokenizer.encode(
                    sent, add_special_tokens=True, max_length=tokenizer.max_len
                )
            else:
                raise NotImplementedError(
                    f"transformers version {trans_version} is not supported"
                )
            
    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        """
        Calculates 1 - WWER using jiwer with a keyword-based penalty.
        Args:
            completions (list[str]): Generated outputs (hypotheses).
            solution (list[str]): Ground Truths (references),
                                  which are JSON-formatted strings.

        Returns:
            list[float]: Reward scores (1 - WWER), ranging from 0.0 to 1.0.
        """
        rewards = []

        for hyp, ref in zip(completions, solution):
            # 1. Parse the JSON solution string
            ref_json = json.loads(ref)
            transcription = ref_json.get('transcription', '')

            
            # 2. Get the word-level alignment using jiwer.process_words
            measures = jiwer.process_characters(
                transcription,
                hyp,
                reference_transform=self.transform_cer,
                hypothesis_transform=self.transform_cer
            )


            hyp_clean = ''.join(measures.hypotheses[0])
            ref_clean = ''.join(measures.references[0])

            gt_tokens = [self.tokenizer.decode([i]) for i in self.sent_encode(self.tokenizer, ref_clean)][1:-1]
            hyp_tokens = [self.tokenizer.decode([i]) for i in self.sent_encode(self.tokenizer, hyp_clean)][1:-1]
        
            gt_tokens = [i for i in gt_tokens if i != '[UNK]']
            hyp_tokens = [i for i in hyp_tokens if i != '[UNK]']

            ground_truth = ''
            for i in gt_tokens:
                if '##' in i:
                    ground_truth += i.replace('##', '')
                else:
                    ground_truth += f" {i}"
            ground_truth = ground_truth.strip().lstrip()

            hypothesis = ''
            for i in hyp_tokens:
                if '##' in i:
                    hypothesis += i.replace('##', '')
                else:
                    hypothesis += f" {i}"
            hypothesis = hypothesis.strip().lstrip()

            # print(f'ground_truth_wer: {ground_truth}')
            # print(f'hypothesis_wer: {hypothesis}')

            measures_wer = jiwer.process_words(
                ground_truth,
                hypothesis,
                reference_transform=self.transform_wer,
                hypothesis_transform=self.transform_wer
            )

            wer = measures_wer.wer
            
                
            # 6. Calculate the reward: 1 - WWER, capped at [0, 1]
            reward = max(0.0, 1.0 - wer)
            rewards.append(reward)
            
        return rewards

# Register the new weighted WER reward function
orms['external_cer'] = CERORMJSON

