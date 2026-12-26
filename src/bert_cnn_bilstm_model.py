import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoConfig, AutoModel


class BertCNNBiLSTM(nn.Module):
    def __init__(self, model_name='bert-base-uncased', filters=128,
                 kernel_size=3, hidden_size=64, dropout=0.3,
                 backbone_config_dir=None):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError('Use an odd CNN kernel size to preserve sequence length.')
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
        self.bilstm = nn.LSTM(
            input_size=filters,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        hidden = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        ).last_hidden_state

        # Avoid treating padded tokens as news content.
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        features = F.relu(self.conv((hidden * mask).transpose(1, 2)))
        features = features.transpose(1, 2) * mask
        lengths = attention_mask.sum(dim=1).to('cpu')
        packed = pack_padded_sequence(
            features, lengths, batch_first=True, enforce_sorted=False
        )
        encoded, _ = self.bilstm(packed)
        sequence, _ = pad_packed_sequence(
            encoded, batch_first=True, total_length=features.size(1)
        )
        valid = attention_mask.unsqueeze(-1).bool()
        pooled = sequence.masked_fill(
            ~valid, torch.finfo(sequence.dtype).min
        ).amax(dim=1)
        return self.classifier(self.dropout(pooled))
