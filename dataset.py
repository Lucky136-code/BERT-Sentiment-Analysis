import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import config


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long)
        }


def load_imdb_data():
    raw = load_dataset("imdb", split="train")
    texts = raw["text"][:config.NUM_SAMPLES]
    labels = raw["label"][:config.NUM_SAMPLES]

    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels,
        test_size=(1 - config.TRAIN_SPLIT),
        random_state=config.SEED,
        stratify=labels
    )

    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels,
        test_size=0.5,
        random_state=config.SEED,
        stratify=temp_labels
    )

    return (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)


def build_loaders():
    tokenizer = BertTokenizer.from_pretrained(config.PRETRAINED_MODEL)
    (train_t, train_l), (val_t, val_l), (test_t, test_l) = load_imdb_data()

    train_ds = SentimentDataset(train_t, train_l, tokenizer, config.MAX_LEN)
    val_ds = SentimentDataset(val_t, val_l, tokenizer, config.MAX_LEN)
    test_ds = SentimentDataset(test_t, test_l, tokenizer, config.MAX_LEN)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader, test_loader, tokenizer
