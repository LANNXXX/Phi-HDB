# -*- coding: utf-8 -*-
"""
k-mer 分词器 - 管理 k-mer 词汇表

迁移自: 0_past_project/project_0/utils/graph_dataset_enhanced.py
"""

from typing import List, Dict
from itertools import product
import logging


class KmerTokenizer:
    """
    k-mer 分词器
    
    功能:
    1. 从序列集合构建词汇表
    2. 序列 → k-mer ID 编码
    3. k-mer ID → k-mer 解码
    """
    
    # 特殊标记
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    
    def __init__(self, k: int = 5, full_vocab: bool = False):
        """
        初始化分词器
        
        Args:
            k: k-mer 大小
        """
        self.k = k
        self.full_vocab = full_vocab
        
        # 词汇表
        self.kmer2id: Dict[str, int] = {}
        self.id2kmer: List[str] = []
        self.vocab_size: int = 0
        
        # 标记是否已拟合
        self._fitted = False

        # OOV 聚合日志（限流）
        self._encode_calls = 0
        self._unk_seq_count = 0
        self._unk_token_count = 0
        self._unk_warn_every = 200
        self._logger = logging.getLogger(__name__)
    
    def fit(self, sequences: List[str]) -> 'KmerTokenizer':
        """
        从序列集合构建词汇表
        
        Args:
            sequences: DNA 序列列表
        
        Returns:
            self
        """
        # 初始化特殊标记
        self.kmer2id = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
        }
        self.id2kmer = [self.PAD_TOKEN, self.UNK_TOKEN]
        idx = len(self.id2kmer)
        
        if self.full_vocab:
            for chars in product("ACGT", repeat=self.k):
                kmer = "".join(chars)
                self.kmer2id[kmer] = idx
                self.id2kmer.append(kmer)
                idx += 1
        else:
            seen_kmers: set[str] = set()
            for seq in sequences:
                seq = seq.upper()
                for i in range(len(seq) - self.k + 1):
                    kmer = seq[i:i + self.k]
                    seen_kmers.add(kmer)
            for kmer in sorted(seen_kmers):
                if kmer not in self.kmer2id:
                    self.kmer2id[kmer] = idx
                    self.id2kmer.append(kmer)
                    idx += 1
        
        self.vocab_size = len(self.id2kmer)
        self._fitted = True
        
        return self
    
    def encode(self, sequence: str, return_stats: bool = False):
        """
        将序列编码为 k-mer ID 列表
        
        Args:
            sequence: DNA 序列
        
        Returns:
            k-mer ID 列表
        """
        if not self._fitted:
            raise ValueError("Tokenizer not fitted. Call fit() first.")
        
        sequence = sequence.upper()
        kmer_ids = []
        total_kmers = 0
        unk_kmers = 0
        non_acgt_kmers = 0
        unknown_examples = []

        for i in range(len(sequence) - self.k + 1):
            kmer = sequence[i:i + self.k]
            total_kmers += 1
            if any(ch not in "ACGT" for ch in kmer):
                non_acgt_kmers += 1
            kmer_id = self.kmer2id.get(kmer)

            if kmer_id is None:
                # 未知k-mer：使用UNK并做聚合限流日志
                kmer_id = self.kmer2id[self.UNK_TOKEN]
                unk_kmers += 1
                if len(unknown_examples) < 3:
                    unknown_examples.append(f"{kmer}@{i}")

            kmer_ids.append(kmer_id)

        self._encode_calls += 1
        if unk_kmers > 0:
            self._unk_seq_count += 1
            self._unk_token_count += unk_kmers
            if (
                self._unk_seq_count <= 5
                or self._unk_seq_count % self._unk_warn_every == 0
            ):
                unk_ratio = unk_kmers / max(total_kmers, 1)
                non_acgt_ratio = non_acgt_kmers / max(total_kmers, 1)
                self._logger.warning(
                    "Unknown k-mer aggregate: seq_unk=%d, seq_unk_ratio=%.2f%%, "
                    "non_acgt_ratio=%.2f%%, total_unk_tokens=%d, examples=%s",
                    unk_kmers,
                    100.0 * unk_ratio,
                    100.0 * non_acgt_ratio,
                    self._unk_token_count,
                    ",".join(unknown_examples) if unknown_examples else "-",
                )

        if not return_stats:
            return kmer_ids

        stats = {
            'total_kmers': total_kmers,
            'unk_kmers': unk_kmers,
            'unk_ratio': (unk_kmers / max(total_kmers, 1)),
            'non_acgt_kmers': non_acgt_kmers,
            'non_acgt_ratio': (non_acgt_kmers / max(total_kmers, 1)),
        }
        return kmer_ids, stats
    
    def __len__(self) -> int:
        return self.vocab_size
    
    def __repr__(self) -> str:
        return f"KmerTokenizer(k={self.k}, vocab_size={self.vocab_size})"
