import torch.nn as nn
from transformers import BertModel
import config


class SentimentClassifier(nn.Module):
    def __init__(self, n_classes=2):
        super().__init__()
        self.bert = BertModel.from_pretrained(config.PRETRAINED_MODEL)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(self.bert.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output
        dropped = self.dropout(pooled)
        return self.fc(dropped)
