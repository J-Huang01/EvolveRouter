# -*- coding: utf-8 -*-
from typing import List, Optional
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


class HFBertEmbedder:
    def __init__(self, model_name: str = "bert-base-uncased",
                 pooling: str = "mean",  # "mean" | "cls" | "first_last_avg"
                 max_length: int = 256, batch_size: int = 64,
                 device: Optional[str] = None):

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name,
                                               output_hidden_states=(pooling=="first_last_avg"))
        self.model.eval()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        self.pooling = pooling
        self.max_length = max_length
        self.batch_size = batch_size

    @torch.inference_mode()
    def encode(self, texts: List[str], normalize_embeddings: bool = True) -> np.ndarray:
        if isinstance(texts, str): texts = [texts]
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i+self.batch_size]
            tok = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt")
            tok = {k: v.to(self.device) for k,v in tok.items()}
            outp = self.model(**tok)
            if self.pooling == "cls":
                emb = outp.pooler_output if getattr(outp,"pooler_output",None) is not None \
                      else outp.last_hidden_state[:,0,:]
            elif self.pooling == "first_last_avg":
                hs = outp.hidden_states
                mask = tok["attention_mask"].unsqueeze(-1).float()
                first = (hs[1] * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)
                last  = (hs[-1]* mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)
                emb = 0.5*(first+last)
            else:
                mask = tok["attention_mask"].unsqueeze(-1).float()
                seq = outp.last_hidden_state
                emb = (seq * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)
            if normalize_embeddings:
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out.append(emb.cpu().numpy())
        return np.concatenate(out, axis=0)
