# from transformers import AutoModelForTokenClassification
# from labels import LABEL2ID, ID2LABEL


# def create_model(model_name: str):
#     model = AutoModelForTokenClassification.from_pretrained(
#         model_name,
#         num_labels=len(LABEL2ID),
#         id2label=ID2LABEL,
#         label2id=LABEL2ID,
#     )
#     return model


from transformers import AutoModelForTokenClassification
from labels import LABEL2ID, ID2LABEL
import torch.nn as nn

def create_model(model_name: str, dropout: float = 0.2):
    # Load base HF model
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # Add dropout layer BEFORE the classifier
    # Without changing classifier architecture
    original_classifier = model.classifier

    class ClassifierWithDropout(nn.Module):
        def __init__(self, original, dropout):
            super().__init__()
            self.dropout = nn.Dropout(dropout)
            self.classifier = original

        def forward(self, features):
            x = self.dropout(features)
            return self.classifier(x)

    model.classifier = ClassifierWithDropout(original_classifier, dropout)

    return model
