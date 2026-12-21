# SPDX-License-Identifier: Apache-2.0
# Standard
import collections
import re
import string


def normalize_question(question):
    if not question.endswith("?"):
        question = question + "?"

    return question[0].lower() + question[1:]


def parse_generation(s):
    if not s or s.strip() == "":
        return ""

    s = s.lstrip("\n").split("\n")[0].strip()
    if s.startswith("Yes") or s.startswith("yes"):
        s = "Yes"
    words = s.split()
    if words:
        if words[0].startswith("No") or words[0].startswith("no"):
            s = "No"
    return s


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def build_qa_prompt(example, query_prompt):
    q = normalize_question(example["question"])
    doc_prompts = [f"{ctx['title']}{ctx['text']}" for ctx in example["ctxs"]]
    q_prompt = f"{query_prompt}{q}\nAnswer:"
    return doc_prompts, q_prompt


def compute_f1(a_pred, a_gold, tokenizer):
    a_pred = parse_generation(a_pred)
    gold_toks = tokenizer.encode(normalize_answer(a_gold), add_special_tokens=False)
    pred_toks = tokenizer.encode(normalize_answer(a_pred), add_special_tokens=False)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        # If either is no-answer, then F1 is 1 if they agree, 0 otherwise
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def build_rag_prompt_tokens(
    system_prompt_tokens,
    doc_tokens_list,
    query_prompt_tokens,
    separator_tokens,
):
    """Build RAG prompt using token IDs instead of strings for offline processing"""
    # Combine all tokens: system_prompt + separator + docs + separator + query_prompt
    all_tokens = system_prompt_tokens[:]

    for doc_tokens in doc_tokens_list:
        all_tokens += separator_tokens
        all_tokens += doc_tokens

    all_tokens += separator_tokens
    all_tokens += query_prompt_tokens

    return all_tokens
