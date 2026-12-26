import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class BertCNN(nn.Module):
    def __init__(self, model_name='bert-base-uncased', filters=128,
                 kernel_size=3, dropout=0.3, backbone_config_dir=None):
        super().__init__()
        if backbone_config_dir is None:
            self.bert = AutoModel.from_pretrained(model_name)
        else:
            config = AutoConfig.from_pretrained(str(backbone_config_dir))
            self.bert = AutoModel.from_config(config)
        self.conv = nn.Conv1d(
            in_channels=self.bert.config.hidden_size,
            out_channels=filters,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(filters, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        hidden = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        hidden = hidden * mask
        features = F.relu(self.conv(hidden.transpose(1, 2)))
        # Exclude padded positions when selecting the strongest features.
        valid = attention_mask.unsqueeze(1).bool()
        pooled = features.masked_fill(
            ~valid, torch.finfo(features.dtype).min
        ).amax(dim=-1)
        return self.classifier(self.dropout(pooled))
