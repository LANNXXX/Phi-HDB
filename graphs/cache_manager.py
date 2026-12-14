# -*- coding: utf-8 -*-
"""Signature-driven cache manager for DNAshape features."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from utils.time_utils import now_utc8_iso

logger = logging.getLogger(__name__)


class CacheManager:
    """Manage DNAshape cache with strict dataset/config/sequence signatures."""

    _DNASHAPE_KEYS = ('MGW', 'ProT', 'HelT', 'Roll')
    _PHYSICS_KEYS = ('melting_energy', 'local_stiffness', 'HelT', 'MGW', 'ProT', 'Roll')
    _EMBEDDING_KEY = 'embeddings'

    def __init__(self, cache_root: str = 'cache', dataset_name: str = 'default'):
        self.cache_root = str(cache_root)
        self.dataset_name = str(dataset_name)
        self.dataset_cache_dir = os.path.join(self.cache_root, self.dataset_name)
        self._dnashape_dir = os.path.join(self.dataset_cache_dir, 'dnashape')
        self._physics_dir = os.path.join(self.dataset_cache_dir, 'physics')
        self._embedding_dir = os.path.join(self.dataset_cache_dir, 'embeddings')
        os.makedirs(self._dnashape_dir, exist_ok=True)
        os.makedirs(self._physics_dir, exist_ok=True)
        os.makedirs(self._embedding_dir, exist_ok=True)

    def _hash_payload(self, payload: Any) -> str:
        serialized = json.dumps(payload, sort_keys=True, separators=(',', ':'))
        return hashlib.md5(serialized.encode('utf-8')).hexdigest()

    def _normalize_sequences(self, sequences: Sequence[str]) -> Tuple[str, ...]:
        return tuple(str(seq).upper() for seq in sequences)

    def build_signatures(
        self, config: Dict[str, Any], sequences: Sequence[str], unique_sorted: bool = False,
    ) -> Dict[str, Any]:
        seqs = self._normalize_sequences(sequences)
        seq_len = len(seqs[0]) if seqs else 0
        sig_seqs = tuple(sorted(set(seqs))) if unique_sorted else seqs
        sequence_signature = self._hash_payload({'sequences': sig_seqs})
        config_signature = self._hash_payload(config)
        return {
            'dataset_name': self.dataset_name,
            'config_signature': config_signature,
            'sequence_signature': sequence_signature,
            'n_samples': len(sig_seqs),
            'seq_len': seq_len,
        }

    def _cache_path(self, cache_dir: str, signatures: Dict[str, Any], extra_tag: str = '') -> str:
        file_name = (
            f"cfg_{signatures['config_signature'][:12]}_"
            f"seq_{signatures['sequence_signature'][:12]}"
            f"{extra_tag}.npz"
        )
        return os.path.join(cache_dir, file_name)

    def _load_cached(
        self,
        cache_dir: str,
        signatures: Dict[str, Any],
        label: str,
        extra_tag: str = '',
        extra_checks: Dict[str, str] | None = None,
    ) -> Optional[Dict[str, np.ndarray]]:
        cache_path = self._cache_path(cache_dir, signatures, extra_tag)
        if not os.path.exists(cache_path):
            return None

        data = np.load(cache_path, allow_pickle=False)
        metadata = json.loads(data['metadata'].item())
        for key in ('dataset_name', 'config_signature', 'sequence_signature', 'n_samples', 'seq_len'):
            if metadata.get(key) != signatures[key]:
                logger.info('%s cache signature mismatch: %s', label, cache_path)
                return None
        if extra_checks:
            for meta_key, expected in extra_checks.items():
                if metadata.get(meta_key) != expected:
                    logger.info('%s cache %s mismatch: %s', label, meta_key, cache_path)
                    return None

        logger.info('%s cache loaded: %s', label, cache_path)
        logger.info('  Created: %s', metadata.get('created_at', 'unknown'))
        logger.info('  Samples: %s', metadata.get('n_samples', 'unknown'))
        return dict(data)

    def _save_cached(
        self,
        cache_dir: str,
        signatures: Dict[str, Any],
        payload: Dict[str, np.ndarray],
        label: str,
        extra_tag: str = '',
        extra_metadata: Dict[str, str] | None = None,
    ) -> str:
        cache_path = self._cache_path(cache_dir, signatures, extra_tag)
        metadata = dict(signatures)
        metadata['created_at'] = now_utc8_iso()
        if extra_metadata:
            metadata.update(extra_metadata)
        payload['metadata'] = np.array(json.dumps(metadata), dtype=np.str_)
        np.savez_compressed(cache_path, **payload)
        logger.info('%s cache saved: %s', label, cache_path)
        return cache_path

    # --- DNAshape ---

    def load_dnashape(self, config: Dict[str, Any], sequences: Sequence[str]) -> Optional[Dict[str, np.ndarray]]:
        signatures = self.build_signatures(config=config, sequences=sequences, unique_sorted=True)
        result = self._load_cached(self._dnashape_dir, signatures, 'DNAshape')
        if result is None:
            return None
        return {name: result[name] for name in self._DNASHAPE_KEYS}

    def save_dnashape(
        self, config: Dict[str, Any], sequences: Sequence[str], features: Dict[str, np.ndarray],
    ) -> str:
        signatures = self.build_signatures(config=config, sequences=sequences, unique_sorted=True)
        payload = {name: features[name] for name in self._DNASHAPE_KEYS}
        return self._save_cached(self._dnashape_dir, signatures, payload, 'DNAshape')

    # --- Physics ---

    def load_physics(self, config: Dict[str, Any], sequences: Sequence[str]) -> Optional[Dict[str, Any]]:
        signatures = self.build_signatures(config=config, sequences=sequences, unique_sorted=True)
        result = self._load_cached(self._physics_dir, signatures, 'Physics')
        if result is None:
            return None
        return {
            'sequences': result['sequences'],
            'features': {name: result[name] for name in self._PHYSICS_KEYS},
        }

    def save_physics(
        self, config: Dict[str, Any], sequences: Sequence[str], features: Dict[str, np.ndarray],
    ) -> str:
        signatures = self.build_signatures(config=config, sequences=sequences, unique_sorted=True)
        normalized_sequences = self._normalize_sequences(sequences)
        payload = {name: np.asarray(features[name], dtype=np.float32) for name in self._PHYSICS_KEYS}
        payload['sequences'] = np.asarray(normalized_sequences, dtype=np.str_)
        return self._save_cached(self._physics_dir, signatures, payload, 'Physics')

    # --- Embeddings ---

    def load_embeddings(
        self, config: Dict[str, Any], sequences: Sequence[str], vocab_tokens: Sequence[str],
    ) -> Optional[np.ndarray]:
        signatures = self.build_signatures(config=config, sequences=sequences)
        vocab_signature = self._hash_payload(tuple(vocab_tokens))
        extra_tag = f'_vocab_{vocab_signature[:12]}'
        result = self._load_cached(
            self._embedding_dir, signatures, 'Embedding',
            extra_tag=extra_tag, extra_checks={'vocab_signature': vocab_signature},
        )
        if result is None:
            return None
        return result[self._EMBEDDING_KEY]

    def save_embeddings(
        self, config: Dict[str, Any], sequences: Sequence[str],
        vocab_tokens: Sequence[str], embeddings: np.ndarray,
    ) -> str:
        signatures = self.build_signatures(config=config, sequences=sequences)
        vocab_signature = self._hash_payload(tuple(vocab_tokens))
        extra_tag = f'_vocab_{vocab_signature[:12]}'
        payload = {self._EMBEDDING_KEY: np.asarray(embeddings, dtype=np.float32)}
        return self._save_cached(
            self._embedding_dir, signatures, payload, 'Embedding',
            extra_tag=extra_tag, extra_metadata={'vocab_signature': vocab_signature},
        )
