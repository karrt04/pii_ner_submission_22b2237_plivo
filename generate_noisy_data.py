import json
import random
import re
from pathlib import Path

# -------------------------
# CONFIG
# -------------------------
TRAIN_SIZE = 800
DEV_SIZE = 150

OUTPUT_TRAIN = "data/train.jsonl"
OUTPUT_DEV = "data/dev.jsonl"

# Entities to generate
ENTITY_TYPES = [
    "CREDIT_CARD", "PHONE", "EMAIL", "PERSON_NAME",
    "DATE", "CITY", "LOCATION"
]

# Sample pools
FIRST_NAMES = ["john", "rahul", "anita", "karthik", "sita", "maria", "arjun"]
LAST_NAMES = ["sharma", "patel", "reddy", "kapoor", "singh", "fernandez"]

CITIES = ["mumbai", "delhi", "bangalore", "pune", "hyderabad", "chennai"]
LOCATIONS = ["andheri east", "powai", "bandra kurla", "hinjewadi", "whitefield"]

DOMAINS = ["gmail.com", "yahoo.com", "iitb.ac.in"]

DIGIT_WORDS = ["zero","one","two","three","four","five","six","seven","eight","nine"]

MONTHS = ["january","february","march","april","may","june",
          "july","august","september","october","november","december"]


# -------------------------
# UTILITY FUNCTIONS
# -------------------------

def spell_digits(num_str):
    """Convert 123 → 'one two three'"""
    return " ".join(DIGIT_WORDS[int(d)] for d in num_str if d.isdigit())


def apply_noise(text):
    """Simulate noisy STT behaviour."""
    text = text.lower()
    text = text.replace(".", " dot ")
    text = text.replace("@", " at ")
    text = re.sub(r"[^\w\s]", "", text)   # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()
    
    # Random homophone replacements
    replacements = {
        "to": "two",
        "for": "four",
        "too": "two"
    }
    words = text.split()
    noisy = [replacements.get(w, w) for w in words]
    return " ".join(noisy)


def insert_entity(base_sentence, entity_text, label):
    """
    Places entity text into the base sentence and returns:
    - final noisy text
    - entity span start/end
    """
    # Insert at random position
    words = base_sentence.split()
    idx = random.randint(0, len(words))

    new_words = words[:idx] + [entity_text] + words[idx:]
    clean_text = " ".join(new_words)

    noisy_text = apply_noise(clean_text)

    # Find entity in noisy text (first match)
    start = noisy_text.find(entity_text.lower())
    if start == -1:
        # fallback: try removing spaces
        start = noisy_text.replace(" ", "").find(entity_text.replace(" ", "").lower())
        if start == -1:
            raise ValueError("Could not align entity in noisy text")

    end = start + len(entity_text)
    return noisy_text, start, end


def generate_entity(label):
    """Generate entities for each type."""
    if label == "EMAIL":
        name = random.choice(FIRST_NAMES) + str(random.randint(10,99))
        domain = random.choice(DOMAINS)
        return f"{name} at {domain.replace('.', ' dot ')}"

    if label == "PHONE":
        digits = "".join(str(random.randint(0,9)) for _ in range(10))
        return spell_digits(digits)

    if label == "CREDIT_CARD":
        digits = "".join(str(random.randint(0,9)) for _ in range(16))
        return spell_digits(digits)

    if label == "PERSON_NAME":
        return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"

    if label == "DATE":
        return f"{random.choice(MONTHS)} {random.randint(1,28)} {random.randint(1990,2024)}"

    if label == "CITY":
        return random.choice(CITIES)

    if label == "LOCATION":
        return random.choice(LOCATIONS)

    raise ValueError("Unknown label")


def make_base_sentence():
    templates = [
        "the information you requested is as follows",
        "please note the details mentioned here",
        "you can find the required value below",
        "i am sharing the necessary data with you",
        "the user has provided some additional details",
    ]
    return random.choice(templates)


def create_dataset(n_samples):
    dataset = []

    for i in range(n_samples):
        label = random.choice(ENTITY_TYPES)
        entity_text = generate_entity(label)
        base = make_base_sentence()

        noisy_text, start, end = insert_entity(base, entity_text, label)

        sample = {
            "id": f"utt_{i:05d}",
            "text": noisy_text,
            "entities": [
                {"start": start, "end": end, "label": label}
            ]
        }
        dataset.append(sample)

    return dataset


def write_jsonl(path, data):
    with open(path, "w", encoding="utf8") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")


# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)

    train_data = create_dataset(TRAIN_SIZE)
    dev_data = create_dataset(DEV_SIZE)

    write_jsonl(OUTPUT_TRAIN, train_data)
    write_jsonl(OUTPUT_DEV, dev_data)

    print(f"Generated {TRAIN_SIZE} train examples → {OUTPUT_TRAIN}")
    print(f"Generated {DEV_SIZE} dev examples → {OUTPUT_DEV}")
    print("Done!")
