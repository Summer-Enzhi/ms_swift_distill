import re
from copy import deepcopy
from typing import Dict, List, Optional

from swift.plugin import ORM, orms
from swift.utils import get_logger
from typing import List
import json

logger = get_logger()

try:
    import jiwer
except ImportError:
    raise ImportError("Please install jiwer to use WERORM: pip install jiwer")


class WERORM(ORM):
    """
    Reward function that calculates the Word Error Rate (WER) between completions and solutions
    using the jiwer library.
    A lower WER indicates a better match. The reward is 1 - WER.
    """

    def __init__(self, keyword_weight = 1.0):
        super().__init__()
        # 定义 jiwer 的转换器，与您提供的示例一致
        self.keyword_weight = keyword_weight
        self.transform = jiwer.Compose([
            jiwer.RemoveMultipleSpaces(),
            jiwer.RemovePunctuation(),
            jiwer.Strip(),
            jiwer.ExpandCommonEnglishContractions(),
            jiwer.ToLowerCase(),
            jiwer.ReduceToListOfListOfWords()
            ])

    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        """
        Reward function that calculates 1 - WER using jiwer.
        Args:
            completions (list[str]): Generated outputs (hypotheses).
            solution (list[str]): Ground Truths (references).

        Returns:
            list[float]: Reward scores (1 - WER), ranging from 0.0 to 1.0.
        """
        rewards = []

        for hyp, ref in zip(completions, solution):
            ref_json = json.loads(ref)
            transcription = ref_json['transcription']
            # 对单个样本计算 WER
            # jiwer.wer 也可以处理单个字符串，如果不是列表的话
            wer_score = jiwer.wer(transcription, hyp,
                                  reference_transform=self.transform,
                                  hypothesis_transform=self.transform)
            
            # jiwer.wer 返回的是总的 WER，而不是针对每个句子的独立 WER。
            # 如果想要每个句子的 WER，你需要调用 jiwer.process_words() 并计算其中的 `wer`.
            # 或者，更简单地，直接使用 jiwer.wer 对单个句子列表进行计算。

            # 计算奖励：1 - WER。由于 WER 可以大于1（例如，大量插入），我们将其限制在 [0, 1] 范围内。
            reward = max(0.0, 1.0 - wer_score)
            rewards.append(reward)
            
        return rewards

# 注册新的 WER 奖励函数
orms['external_wer'] = WERORM



class WWERORM(ORM):
    """
    Reward function that calculates the Word Error Rate (WER) between completions and solutions
    using the jiwer library.
    A lower WER indicates a better match. The reward is 1 - WER.
    """

    def __init__(self, keyword_weight: float = 1.0):
        super().__init__()
        # 定义 jiwer 的转换器，与您提供的示例一致
        self.keyword_weight = keyword_weight
        self.transform = jiwer.Compose([
            jiwer.RemoveMultipleSpaces(),
            jiwer.RemovePunctuation(),
            jiwer.Strip(),
            jiwer.ExpandCommonEnglishContractions(),
            jiwer.ToLowerCase(),
            jiwer.ReduceToListOfListOfWords()
            ])

    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        """
        Reward function that calculates 1 - WER using jiwer.
        Args:
            completions (list[str]): Generated outputs (hypotheses).
            solution (list[str]): Ground Truths (references).

        Returns:
            list[float]: Reward scores (1 - WER), ranging from 0.0 to 1.0.
        """
        rewards = []

        for hyp, ref in zip(completions, solution):
            try:
                ref_json = json.loads(ref)
                keywords = [kw.lower() for kw in ref_json.get('key_words', [])]
                unkeywords = [kw.lower() for kw in ref_json.get('unrelated_keywords', [])]
                transcription = ref_json.get('transcription', '')
            except (json.JSONDecodeError, KeyError):
                # Handle malformed JSON gracefully by falling back to standard WER
                print(f"Warning: Malformed JSON solution '{ref}'. Falling back to standard WER.")
                transcription = ref
                keywords = []
                unkeywords = []

            # 对单个样本计算 WER
            # jiwer.wer 也可以处理单个字符串，如果不是列表的话
            measures = jiwer.process_words(
                transcription,
                hyp,
                reference_transform=self.transform,
                hypothesis_transform=self.transform
            )


            # 3. Calculate the standard WER and initialize the weighted error
            weighted_error_count = measures.substitutions + measures.deletions + measures.insertions
            total_ref_words = len(measures.references[0])
            hyp_list = measures.hypotheses[0]
            ref_list = measures.references[0]


            for keyword_clean in keywords:
                if keyword_clean not in hyp_list and keyword_clean in ref_list:
                    print(f'hyp_list: {hyp_list}')
                    print(f'ref_list: {ref_list}')
                    print(f'keyword: {keyword_clean}')
                    weighted_error_count += len(keyword_clean) * self.keyword_weight
                    total_ref_words += len(keyword_clean) * self.keyword_weight
            
            print(f'='*100)
            for unkey in unkeywords:
                if unkey in hyp_list and unkey not in ref_list:
                    print(f'hyp_list: {hyp_list}')
                    print(f'ref_list: {ref_list}')
                    print(f'unkeyword: {unkey}')
                    weighted_error_count +=  self.keyword_weight
                    total_ref_words +=  self.keyword_weight
                    print(f'increasing the number of error words: {self.keyword_weight}')
                    print(f'total number of error words: {total_ref_words}')


            # 5. Calculate the final WWER
            weighted_wer_score = weighted_error_count / total_ref_words

                
            # 6. Calculate the reward: 1 - WWER, capped at [0, 1]
            reward = max(0.0, 1.0 - weighted_wer_score)
            rewards.append(reward)
            
        return rewards

# 注册新的 WER 奖励函数
orms['external_wwer'] = WWERORM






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
        self.transform = jiwer.Compose([
            jiwer.RemoveMultipleSpaces(),
            jiwer.RemovePunctuation(),
            jiwer.Strip(),
            jiwer.ExpandCommonEnglishContractions(),
            jiwer.ToLowerCase(),
            jiwer.ReduceToListOfListOfChars()
        ])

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
                reference_transform=self.transform,
                hypothesis_transform=self.transform
            )
            
            cer = measures.cer

                
            # 6. Calculate the reward: 1 - WWER, capped at [0, 1]
            reward = max(0.0, 1.0 - cer)
            rewards.append(reward)
            
        return rewards

# Register the new weighted WER reward function
orms['external_cer'] = CERORMJSON




class WCERORM(ORM):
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
            try:
                ref_json = json.loads(ref)
                keywords = [kw.lower() for kw in ref_json.get('key_words', [])]
                unkeywords = [kw.lower() for kw in ref_json.get('unrelated_keywords', [])]
                transcription = ref_json.get('transcription', '')
            except (json.JSONDecodeError, KeyError):
                # Handle malformed JSON gracefully by falling back to standard WER
                print(f"Warning: Malformed JSON solution '{ref}'. Falling back to standard WER.")
                transcription = ref
                keywords = []
                unkeywords = []
            
            # 2. Get the word-level alignment using jiwer.process_words
            measures = jiwer.process_characters(
                transcription,
                hyp,
                reference_transform=self.transform,
                hypothesis_transform=self.transform
            )
            
            # 3. Calculate the standard WER and initialize the weighted error
            weighted_error_count = measures.substitutions + measures.deletions + measures.insertions
            total_ref_words = len(measures.references[0])
            hyp_clean = ''.join(measures.hypotheses[0])
            ref_clean = ''.join(measures.references[0])

            for keyword_clean in keywords:
                if keyword_clean not in hyp_clean:
                    # print(f'ref: {ref_clean}')
                    # print(f'hyp: {hyp_clean}')
                    # print(f'keyword: {keyword_clean}')
                    weighted_error_count += len(keyword_clean) * self.keyword_weight * 2
                    total_ref_words += len(keyword_clean) * self.keyword_weight * 2
                    # print(f'Increasing the number of error count : {len(keyword_clean) * self.keyword_weight}')

            # print(f'=' * 100)

            for unkey_clean in unkeywords:
                if unkey_clean in hyp_clean:
                    # print(f'ref: {ref_clean}')
                    # print(f'hyp: {hyp_clean}')
                    # print(f'unkey: {unkey_clean}')
                    weighted_error_count += len(unkey_clean) * self.keyword_weight * 2
                    total_ref_words += len(unkey_clean) * self.keyword_weight * 2
                    # print(f'Increasing the number of error count : {len(unkey_clean) * self.keyword_weight * 2}')


            # 5. Calculate the final WWER
            weighted_wer_score = weighted_error_count / total_ref_words

                
            # 6. Calculate the reward: 1 - WWER, capped at [0, 1]
            reward = max(0.0, 1.0 - weighted_wer_score)
            rewards.append(reward)
            
        return rewards

# Register the new weighted WER reward function
orms['external_wcer'] = WCERORM







