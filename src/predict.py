# import json
# import argparse
# import torch
# from transformers import AutoTokenizer, AutoModelForTokenClassification
# from labels import ID2LABEL, label_is_pii
# import os


# def bio_to_spans(text, offsets, label_ids):
#     spans = []
#     current_label = None
#     current_start = None
#     current_end = None

#     for (start, end), lid in zip(offsets, label_ids):
#         if start == 0 and end == 0:
#             continue
#         label = ID2LABEL.get(int(lid), "O")
#         if label == "O":
#             if current_label is not None:
#                 spans.append((current_start, current_end, current_label))
#                 current_label = None
#             continue

#         prefix, ent_type = label.split("-", 1)
#         if prefix == "B":
#             if current_label is not None:
#                 spans.append((current_start, current_end, current_label))
#             current_label = ent_type
#             current_start = start
#             current_end = end
#         elif prefix == "I":
#             if current_label == ent_type:
#                 current_end = end
#             else:
#                 if current_label is not None:
#                     spans.append((current_start, current_end, current_label))
#                 current_label = ent_type
#                 current_start = start
#                 current_end = end

#     if current_label is not None:
#         spans.append((current_start, current_end, current_label))

#     return spans


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--model_dir", default="out")
#     ap.add_argument("--model_name", default=None)
#     ap.add_argument("--input", default="data/dev.jsonl")
#     ap.add_argument("--output", default="out/dev_pred.json")
#     ap.add_argument("--max_length", type=int, default=256)
#     ap.add_argument(
#         "--device", default="cuda" if torch.cuda.is_available() else "cpu")
#     args = ap.parse_args()

#     tokenizer = AutoTokenizer.from_pretrained(
#         args.model_dir if args.model_name is None else args.model_name)
#     model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
#     model.to(args.device)
#     model.eval()

#     results = {}

#     with open(args.input, "r", encoding="utf-8") as f:
#         for line in f:
#             obj = json.loads(line)
#             text = obj["text"]
#             uid = obj["id"]

#             enc = tokenizer(
#                 text,
#                 return_offsets_mapping=True,
#                 truncation=True,
#                 max_length=args.max_length,
#                 return_tensors="pt",
#             )
#             offsets = enc["offset_mapping"][0].tolist()
#             input_ids = enc["input_ids"].to(args.device)
#             attention_mask = enc["attention_mask"].to(args.device)

#             with torch.no_grad():
#                 out = model(input_ids=input_ids, attention_mask=attention_mask)
#                 logits = out.logits[0]
#                 pred_ids = logits.argmax(dim=-1).cpu().tolist()

#             spans = bio_to_spans(text, offsets, pred_ids)
#             ents = []
#             for s, e, lab in spans:
#                 ents.append(
#                     {
#                         "start": int(s),
#                         "end": int(e),
#                         "label": lab,
#                         "pii": bool(label_is_pii(lab)),
#                     }
#                 )
#             results[uid] = ents

#     os.makedirs(os.path.dirname(args.output), exist_ok=True)
#     with open(args.output, "w", encoding="utf-8") as f:
#         json.dump(results, f, ensure_ascii=False, indent=2)

#     print(f"Wrote predictions for {len(results)} utterances to {args.output}")


# if __name__ == "__main__":
#     main()



import json
import argparse
import torch
import re
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import ID2LABEL, label_is_pii
import os

# -----------------------------------------------------------
# CONFIG — no flags needed
# -----------------------------------------------------------
CONF_THRESHOLD = 0.80    # only keep spans with mean prob ≥ 0.80
PERSON_MIN_TOKENS = 2    # reduce false person names
BLACKLIST = {"and", "to", "two", "for", "four", "the", "a", "of", "in"}

DIGIT_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9"
}


# -----------------------------------------------------------
# Utility functions
# -----------------------------------------------------------

def words_to_digits(text):
    """Convert spelled-out digits ('one two three') -> '123'."""
    tokens = text.lower().split()
    digits = []
    for t in tokens:
        if t in DIGIT_WORDS:
            digits.append(DIGIT_WORDS[t])
    return "".join(digits)


def is_valid_credit_card(span_text):
    digits = words_to_digits(span_text)
    return len(digits) >= 13 and len(digits) <= 16


def is_valid_phone(span_text):
    digits = words_to_digits(span_text)
    return len(digits) >= 10


def is_valid_email(span_text):
    # STT-style noisy emails are like "john at gmail dot com"
    return (" at " in span_text) and (" dot " in span_text)


def is_valid_date(span_text):
    months = [
        "january","february","march","april","may","june",
        "july","august","september","october","november","december"
    ]
    span_lower = span_text.lower()
    # month-year or month-number-year etc.
    if any(m in span_lower for m in months):
        return True
    # fallback: has at least 2 digits
    digits = re.findall(r"\d", span_lower)
    return len(digits) >= 2


def pii_valid(label, text):
    """Apply entity-specific validators."""
    l = label.upper()
    if l == "CREDIT_CARD": return is_valid_credit_card(text)
    if l == "PHONE": return is_valid_phone(text)
    if l == "EMAIL": return is_valid_email(text)
    if l == "DATE": return is_valid_date(text)
    if l == "PERSON_NAME":
        # Require at least two tokens unless it is extremely confident
        return len(text.split()) >= PERSON_MIN_TOKENS
    return True  # CITY, LOCATION → no strict filtering


# -----------------------------------------------------------
# BIO decoding — same as your original
# -----------------------------------------------------------
def bio_to_spans(text, offsets, label_ids):
    spans = []
    current_label = None
    current_start = None
    current_end = None

    for (start, end), lid in zip(offsets, label_ids):
        if start == 0 and end == 0:
            continue
        label = ID2LABEL.get(int(lid), "O")
        if label == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
            continue

        prefix, ent_type = label.split("-", 1)
        if prefix == "B":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
            current_label = ent_type
            current_start = start
            current_end = end
        elif prefix == "I":
            if current_label == ent_type:
                current_end = end
            else:
                if current_label is not None:
                    spans.append((current_start, current_end, current_label))
                current_label = ent_type
                current_start = start
                current_end = end

    if current_label is not None:
        spans.append((current_start, current_end, current_label))

    return spans


# -----------------------------------------------------------
# MAIN
# -----------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir if args.model_name is None else args.model_name
    )
    # model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    from model import create_model
    import safetensors.torch

    # Load config to get model name
    config_path = os.path.join(args.model_dir, "config.json")
    with open(config_path, "r") as f:
        cfg = json.load(f)
    base_model_name = cfg["_name_or_path"]

    # Create model with correct architecture (dropout etc.)
    model = create_model(base_model_name, dropout=0.2)

    # Load safetensors weights
    weights_path = os.path.join(args.model_dir, "model.safetensors")
    state_dict = safetensors.torch.load_file(weights_path)
    model.load_state_dict(state_dict)

    model.to(args.device)
    model.eval()


    # model.to(args.device)
    # model.eval()

    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            uid = obj["id"]

            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            offsets = enc["offset_mapping"][0].tolist()
            input_ids = enc["input_ids"].to(args.device)
            attention_mask = enc["attention_mask"].to(args.device)

            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits[0]

            # Per-token probabilities
            probs = torch.softmax(logits, dim=-1)
            max_probs, pred_ids = torch.max(probs, dim=-1)

            pred_ids = pred_ids.cpu().tolist()
            max_probs = max_probs.cpu().tolist()

            # BIO → spans
            spans = bio_to_spans(text, offsets, pred_ids)

            ents = []
            for s, e, lab in spans:
                span_text = text[s:e].strip()

                # Remove trivial false positives
                if span_text.lower() in BLACKLIST:
                    continue

                # Confidence threshold: keep only if mean prob high
                token_indices = [
                    i for i, (st, ed) in enumerate(offsets) if st >= s and ed <= e
                ]
                if not token_indices:
                    continue

                mean_prob = sum(max_probs[i] for i in token_indices) / len(token_indices)
                if mean_prob < CONF_THRESHOLD:
                    continue

                # PII strict validation
                if label_is_pii(lab):
                    if not pii_valid(lab, span_text):
                        continue

                ents.append({
                    "start": int(s),
                    "end": int(e),
                    "label": lab,
                    "pii": bool(label_is_pii(lab)),
                })

            results[uid] = ents

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote predictions for {len(results)} utterances to {args.output}")


if __name__ == "__main__":
    main()
