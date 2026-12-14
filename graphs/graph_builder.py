# -*- coding: utf-8 -*-
"""Graph builder for DNA sequence multiscale graphs."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import logging
import threading
from typing import Any, Dict, List, Sequence, Tuple

import dgl
import numpy as np
import torch
from dgl.nn.pytorch import EdgeWeightNorm
from gensim.models import FastText

from .feature_normalizer import PhysicsFeatureNormalizer
from .kmer_tokenizer import KmerTokenizer
from .physics_features import DNAShapeCalculator, compute_local_stiffness, compute_melting_energy


LOGGER = logging.getLogger(__name__)

# Physics feature keys used as model input (node features).
_INPUT_PHYSICS_KEYS = ('melting', 'stiffness', 'helt', 'mgw')
# Physics feature keys predicted by PINN head (not used as input).
_PINN_TARGET_KEYS = ('prot', 'roll')


class GraphBuilder:
    def __init__(
        self,
        kmer_size: int = 6,
        embed_dim: int = 128,
        cooccur_window: int = 3,
        use_dnashape: bool = True,
        use_multiscale: bool = True,
        full_kmer_vocab: bool = True,
    ):
        self.kmer_size = int(kmer_size)
        self.embed_dim = int(embed_dim)
        self.cooccur_window = int(cooccur_window)
        self.use_dnashape = bool(use_dnashape)
        self.use_multiscale = bool(use_multiscale)
        self.full_kmer_vocab = bool(full_kmer_vocab)

        self.edge_norm = EdgeWeightNorm(norm='both')
        self.tokenizer = None
        self.embeddings = None
        self.seq_len = None
        self.pos_table = None
        self.max_pos_len = 0

        self.shape_calc = DNAShapeCalculator() if self.use_dnashape else None
        self.dnashape_cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._raw_position_cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._normalized_position_cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._graph_template_cache: Dict[str, Any] = {}
        self._cache_lock = threading.RLock()
        self.physics_normalizer = PhysicsFeatureNormalizer()

        self._oov_stats = {}
        self.reset_oov_stats()

    def fit(self, sequences: list, cache_manager=None, cache_config: Dict[str, Any] | None = None):
        self.tokenizer = KmerTokenizer(k=self.kmer_size, full_vocab=self.full_kmer_vocab)
        self.tokenizer.fit(sequences)

        self._train_embeddings(sequences, cache_manager=cache_manager, cache_config=cache_config)

        self.seq_len = len(sequences[0]) if len(sequences) > 0 else 0
        max_seq_nodes = max(len(seq) - self.kmer_size + 1 for seq in sequences)

        if self.use_multiscale:
            max_len = max(max_seq_nodes, self.seq_len) + 64
        else:
            max_len = max_seq_nodes

        self.max_pos_len = max_len
        self.pos_table = self._build_pos_table(max_len, self.embed_dim)

    def _train_embeddings(self, sequences: list, cache_manager=None, cache_config: Dict[str, Any] | None = None):
        docs = []
        for seq in sequences:
            seq = str(seq).upper()
            docs.append([seq[i:i + self.kmer_size] for i in range(len(seq) - self.kmer_size + 1)])

        vocab_size = self.tokenizer.vocab_size
        if cache_manager is not None and cache_config is not None:
            cached_embeddings = cache_manager.load_embeddings(
                config=cache_config,
                sequences=sequences,
                vocab_tokens=self.tokenizer.id2kmer,
            )
            if cached_embeddings is not None:
                if cached_embeddings.shape[0] != vocab_size:
                    raise ValueError(
                        f'Cached embedding vocab size mismatch: {cached_embeddings.shape[0]} vs {vocab_size}'
                    )
                self.embeddings = cached_embeddings.astype(np.float32, copy=False)
                self.embed_dim = int(self.embeddings.shape[1])
                LOGGER.info('Embedding cache hit (vocab=%d, dim=%d)', vocab_size, self.embed_dim)
                return

        LOGGER.info('Training FastText embeddings (vocab=%d, dim=%d)', vocab_size, self.embed_dim)
        model = FastText(
            sentences=docs,
            vector_size=self.embed_dim,
            window=5,
            sg=1,
            workers=1,
            min_count=1,
        )
        self.embeddings = np.zeros((vocab_size, self.embed_dim), dtype=np.float32)
        special_tokens = {
            self.tokenizer.PAD_TOKEN,
            self.tokenizer.UNK_TOKEN,
        }
        for idx, kmer in enumerate(self.tokenizer.id2kmer):
            if kmer not in special_tokens:
                self.embeddings[idx] = model.wv.get_vector(kmer)
        if cache_manager is not None and cache_config is not None:
            cache_manager.save_embeddings(
                config=cache_config,
                sequences=sequences,
                vocab_tokens=self.tokenizer.id2kmer,
                embeddings=self.embeddings,
            )

    def _normalize_sequences(self, sequences: Sequence[str]) -> List[str]:
        return [str(seq).upper() for seq in sequences]

    def _build_full_dnashape(self, sequences: Sequence[str]) -> Dict[str, np.ndarray]:
        unique_sequences = list(dict.fromkeys(sequences))
        sequences_by_length = defaultdict(list)
        for seq in unique_sequences:
            sequences_by_length[len(seq)].append(seq)
        shapes_by_sequence = {}
        for same_length_sequences in sequences_by_length.values():
            shapes = self.shape_calc.compute_shapes(same_length_sequences)
            for idx, seq in enumerate(same_length_sequences):
                shapes_by_sequence[seq] = {key: values[idx] for key, values in shapes.items()}
        n_samples = len(sequences)
        seq_len = max(map(len, sequences), default=0)
        full_shapes = {
            key: np.zeros((n_samples, seq_len), dtype=np.float32)
            for key in ('MGW', 'ProT', 'HelT', 'Roll')
        }

        for row_idx, seq in enumerate(sequences):
            for key in full_shapes:
                full_shapes[key][row_idx, :len(seq)] = shapes_by_sequence[seq][key]

        return full_shapes

    def _index_dnashape_cache(self, sequences: Sequence[str], dnashape: Dict[str, np.ndarray]) -> None:
        self.dnashape_cache = {}
        for idx, seq in enumerate(sequences):
            if seq not in self.dnashape_cache:
                self.dnashape_cache[seq] = {
                    'MGW': dnashape['MGW'][idx, :len(seq)].astype(np.float32, copy=False),
                    'ProT': dnashape['ProT'][idx, :len(seq)].astype(np.float32, copy=False),
                    'HelT': dnashape['HelT'][idx, :len(seq)].astype(np.float32, copy=False),
                    'Roll': dnashape['Roll'][idx, :len(seq)].astype(np.float32, copy=False),
                }

        self._raw_position_cache.clear()
        self._normalized_position_cache.clear()

    def precompute_dnashape(self, sequences: list, cache_manager=None, cache_config: Dict[str, object] = None) -> None:
        if not self.use_dnashape or self.shape_calc is None:
            return

        normalized_sequences = self._normalize_sequences(sequences)
        if len(normalized_sequences) == 0:
            return

        if cache_manager is not None and cache_config is not None:
            cached = cache_manager.load_dnashape(config=cache_config, sequences=normalized_sequences)
            if cached is not None:
                self._index_dnashape_cache(normalized_sequences, cached)
                LOGGER.info('DNAshape cache loaded for %d sequences', cached['MGW'].shape[0])
                return

        all_shapes = self._build_full_dnashape(normalized_sequences)
        self._index_dnashape_cache(normalized_sequences, all_shapes)

        if cache_manager is not None and cache_config is not None:
            cache_manager.save_dnashape(config=cache_config, sequences=normalized_sequences, features=all_shapes)

        LOGGER.info('DNAshape precompute completed: %d sequences', all_shapes['MGW'].shape[0])

    def _build_raw_features_from_sequence(self, sequence: str) -> Dict[str, np.ndarray]:
        sequence = str(sequence).upper()
        seq_len = len(sequence)
        melting = compute_melting_energy(sequence)
        stiffness = compute_local_stiffness(sequence)

        if self.use_dnashape and self.shape_calc is not None:
            dnashape = self.dnashape_cache[sequence]
            helt = dnashape['HelT']
            mgw = dnashape['MGW']
            prot = dnashape['ProT']
            roll = dnashape['Roll']
        else:
            helt = np.zeros(seq_len, dtype=np.float32)
            mgw = np.zeros(seq_len, dtype=np.float32)
            prot = np.zeros(seq_len, dtype=np.float32)
            roll = np.zeros(seq_len, dtype=np.float32)

        return {
            'melting_energy': melting.astype(np.float32, copy=False),
            'local_stiffness': stiffness.astype(np.float32, copy=False),
            'HelT': helt.astype(np.float32, copy=False),
            'MGW': mgw.astype(np.float32, copy=False),
            'ProT': prot.astype(np.float32, copy=False),
            'Roll': roll.astype(np.float32, copy=False),
        }

    def precompute_raw_physics(
        self,
        sequences: Sequence[str],
        cache_manager=None,
        cache_config: Dict[str, object] | None = None,
        num_workers: int = 1,
    ) -> None:
        normalized = self._normalize_sequences(sequences)
        unique_sequences = list(dict.fromkeys(normalized))
        if len(unique_sequences) == 0:
            return

        if cache_manager is not None and cache_config is not None:
            cached = cache_manager.load_physics(config=cache_config, sequences=unique_sequences)
            if cached is not None:
                with self._cache_lock:
                    self._raw_position_cache = {}
                    seqs = [str(x) for x in cached['sequences'].tolist()]
                    for row_idx, seq in enumerate(seqs):
                        self._raw_position_cache[seq] = {
                            key: cached['features'][key][row_idx, :len(seq)].astype(np.float32, copy=False)
                            for key in self.physics_normalizer.FEATURE_ORDER
                        }
                    self._normalized_position_cache.clear()
                LOGGER.info('Physics raw cache loaded for %d sequences', len(self._raw_position_cache))
                return

        def _compute(seq: str):
            return seq, self._build_raw_features_from_sequence(seq)

        if int(num_workers) <= 1:
            computed = [_compute(seq) for seq in unique_sequences]
        else:
            with ThreadPoolExecutor(max_workers=int(num_workers)) as pool:
                computed = list(pool.map(_compute, unique_sequences))

        with self._cache_lock:
            self._raw_position_cache = {seq: raw for seq, raw in computed}
            self._normalized_position_cache.clear()

        if cache_manager is not None and cache_config is not None:
            max_len = max(map(len, unique_sequences))
            save_features = {
                key: np.stack([
                    np.pad(self._raw_position_cache[s][key], (0, max_len - len(s)))
                    for s in unique_sequences
                ], axis=0)
                for key in self.physics_normalizer.FEATURE_ORDER
            }
            cache_manager.save_physics(
                config=cache_config,
                sequences=unique_sequences,
                features=save_features,
            )
        LOGGER.info('Physics raw precompute completed: %d sequences', len(unique_sequences))

    def _compute_raw_position_features(self, sequence: str) -> Dict[str, np.ndarray]:
        sequence = str(sequence).upper()
        with self._cache_lock:
            cached = self._raw_position_cache.get(sequence)
            if cached is not None:
                return cached

        raw = self._build_raw_features_from_sequence(sequence)
        with self._cache_lock:
            self._raw_position_cache[sequence] = raw
        return raw

    def _to_position_features(self, features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {
            'melting': features['melting_energy'].astype(np.float32, copy=False),
            'stiffness': features['local_stiffness'].astype(np.float32, copy=False),
            'helt': features['HelT'].astype(np.float32, copy=False),
            'mgw': features['MGW'].astype(np.float32, copy=False),
            'prot': features['ProT'].astype(np.float32, copy=False),
            'roll': features['Roll'].astype(np.float32, copy=False),
        }

    def fit_physics_normalizer(self, sequences: list) -> None:
        normalized_sequences = self._normalize_sequences(sequences)
        raw_list = [self._compute_raw_position_features(seq) for seq in normalized_sequences]
        features = {
            key: np.concatenate([raw[key] for raw in raw_list])
            for key in self.physics_normalizer.FEATURE_ORDER
        }
        self.physics_normalizer.fit(features)
        self._normalized_position_cache = {}
        for seq in dict.fromkeys(normalized_sequences):
            self._normalized_position_cache[seq] = self.physics_normalizer.transform(
                self._raw_position_cache[seq]
            )
        LOGGER.info(self.physics_normalizer.get_stats_summary())

    def _build_pos_table(self, max_len: int, d_model: int):
        position = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))

        pe = np.zeros((max_len, d_model), dtype=np.float32)
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        pe *= 0.1
        return pe

    def _get_position_features(self, sequence: str) -> Dict[str, np.ndarray]:
        sequence = str(sequence).upper()
        if self.physics_normalizer.is_fitted:
            with self._cache_lock:
                cached = self._normalized_position_cache.get(sequence)
            if cached is None:
                raw = self._compute_raw_position_features(sequence)
                cached = self.physics_normalizer.transform(raw)
                with self._cache_lock:
                    self._normalized_position_cache[sequence] = cached
            return self._to_position_features(cached)

        raw = self._compute_raw_position_features(sequence)
        return self._to_position_features(raw)

    def _encode_kmers(self, sequence: str) -> Tuple[List[int], Dict[str, float]]:
        kmer_ids, token_stats = self.tokenizer.encode(sequence, return_stats=True)
        return kmer_ids, token_stats

    def _build_seq_nodes_from_ids(self, kmer_ids: Sequence[int], seq_len: int):

        vocab2node = {}
        node2vocab = []
        seq_node_ids = []
        node_positions = []

        for i, vocab_id in enumerate(kmer_ids):
            if vocab_id not in vocab2node:
                vocab2node[vocab_id] = len(node2vocab)
                node2vocab.append(vocab_id)
                node_positions.append([])
            node_id = vocab2node[vocab_id]
            seq_node_ids.append(node_id)
            node_positions[node_id].append(i)

        node_coverages = []
        for positions in node_positions:
            covered = set()
            for start in positions:
                end = min(start + self.kmer_size, seq_len)
                for p in range(start, end):
                    covered.add(p)
            node_coverages.append(sorted(covered))

        return seq_node_ids, node2vocab, node_coverages

    def _aggregate_all_physics(
        self, position_features: Dict[str, np.ndarray], node_coverages
    ) -> np.ndarray:
        """Aggregate 4 input physics features over node coverages in one vectorized pass.

        ProT and Roll are excluded from input features (predicted by PINN head instead).

        Returns: (n_nodes, 8) array — columns are
            melt_mean, melt_std, stiff_mean, stiff_std, helt_mean, helt_std,
            mgw_mean, mgw_std
        """
        feature_keys = _INPUT_PHYSICS_KEYS
        n_nodes = len(node_coverages)
        n_feats = len(feature_keys)

        if n_nodes == 0:
            return np.zeros((0, n_feats * 2), dtype=np.float32)

        # Stack all features: (4, seq_len)
        all_values = np.stack([position_features[k] for k in feature_keys], axis=0)

        # Build padded index array (once for all features)
        lengths = np.array([len(c) for c in node_coverages], dtype=np.int32)
        max_len = int(lengths.max())
        if max_len == 0:
            return np.zeros((n_nodes, n_feats * 2), dtype=np.float32)

        padded_idx = np.zeros((n_nodes, max_len), dtype=np.int64)
        mask = np.zeros((n_nodes, max_len), dtype=np.float32)
        for i, cov in enumerate(node_coverages):
            l = int(lengths[i])
            if l > 0:
                padded_idx[i, :l] = cov
                mask[i, :l] = 1.0

        # Gather: (4, n_nodes, max_len)
        gathered = all_values[:, padded_idx]
        mask_3d = mask[np.newaxis, :, :]  # (1, n_nodes, max_len)
        gathered_masked = gathered * mask_3d

        counts = mask.sum(axis=1)  # (n_nodes,)
        counts = np.maximum(counts, 1.0)

        # means / stds: (4, n_nodes)
        means = gathered_masked.sum(axis=2) / counts[np.newaxis, :]
        sq_means = (gathered_masked ** 2).sum(axis=2) / counts[np.newaxis, :]
        stds = np.sqrt(np.maximum(sq_means - means ** 2, 0.0))

        # Interleave means[i] / stds[i] → 8 columns
        result = np.empty((n_feats * 2, n_nodes), dtype=np.float32)
        result[0::2] = means
        result[1::2] = stds
        return result.T  # (n_nodes, 8)

    def _build_edges(self, seq_node_ids, num_seq_nodes, seq_len):
        edge_counter = defaultdict(int)
        L = len(seq_node_ids)

        for i in range(L - 1):
            u = seq_node_ids[i]
            v = seq_node_ids[i + 1]
            edge_counter[(u, v)] += 1
            edge_counter[(v, u)] += 1

        for i in range(L):
            u = seq_node_ids[i]
            end = min(i + self.cooccur_window, L)
            for j in range(i + 1, end):
                v = seq_node_ids[j]
                if u != v:
                    edge_counter[(u, v)] += 1
                    edge_counter[(v, u)] += 1

        if self.use_multiscale:
            for i in range(seq_len - 1):
                u_phys = num_seq_nodes + i
                v_phys = num_seq_nodes + i + 1
                edge_counter[(u_phys, v_phys)] += 1
                edge_counter[(v_phys, u_phys)] += 1

            for start, node_id in enumerate(seq_node_ids):
                end = min(start + self.kmer_size, seq_len)
                for p in range(start, end):
                    phys_id = num_seq_nodes + p
                    edge_counter[(node_id, phys_id)] += 1
                    edge_counter[(phys_id, node_id)] += 1

        return edge_counter

    def _build_pinn_target(self, features):
        """Build PINN supervision target from ProT and Roll statistics (4d).

        ProT and Roll are *not* used as model input features; they are only
        predicted by the PINN auxiliary heads.
        """
        for key in _PINN_TARGET_KEYS:
            if key not in features:
                raise ValueError(
                    f"PINN target requires feature '{key}' but it is missing. "
                    f"Available keys: {sorted(features.keys())}"
                )
        return torch.tensor(
            [
                float(np.mean(features['prot'])),
                float(np.std(features['prot'])),
                float(np.mean(features['roll'])),
                float(np.std(features['roll'])),
            ],
            dtype=torch.float32,
        )

    def _build_graph_template(self, sequence: str) -> Dict[str, Any]:
        sequence = str(sequence).upper()
        seq_len = len(sequence)
        kmer_ids, token_stats = self._encode_kmers(sequence)
        seq_node_ids, node2vocab, node_coverages = self._build_seq_nodes_from_ids(kmer_ids, seq_len)
        num_seq_nodes = len(node2vocab)

        if num_seq_nodes == 0:
            graph_template = dgl.graph(([], []), num_nodes=0)
            return {
                'token_stats': token_stats,
                'num_seq_nodes': 0,
                'num_phys_nodes': 0,
                'node2vocab': np.asarray([], dtype=np.int64),
                'node_coverages': [],
                'graph_template': graph_template,
            }

        num_phys_nodes = seq_len if self.use_multiscale else 0
        total_nodes = num_seq_nodes + num_phys_nodes

        edge_counter = self._build_edges(seq_node_ids, num_seq_nodes, seq_len)
        if len(edge_counter) == 0:
            graph_template = dgl.graph(([], []), num_nodes=total_nodes)
        else:
            edge_list = list(edge_counter.keys())
            src, dst = zip(*edge_list)
            graph_template = dgl.graph((src, dst), num_nodes=total_nodes)
            weights = torch.tensor([edge_counter[e] for e in edge_list], dtype=torch.float32)
            graph_template.edata['weight'] = self.edge_norm(graph_template, weights)

        node_coverages_arr = [np.asarray(cov, dtype=np.int64) for cov in node_coverages]

        return {
            'token_stats': token_stats,
            'num_seq_nodes': num_seq_nodes,
            'num_phys_nodes': num_phys_nodes,
            'node2vocab': np.asarray(node2vocab, dtype=np.int64),
            'node_coverages': node_coverages_arr,
            'graph_template': graph_template,
        }

    def _get_or_build_template(self, sequence: str) -> Dict[str, Any]:
        # 无锁读（GIL 保护 dict.get，线程安全）
        cached = self._graph_template_cache.get(sequence)
        if cached is not None:
            return cached
        # 无锁构建（耗时操作，不持锁，多线程并发）
        template = self._build_graph_template(sequence)
        # 加锁写入（double-check 防止重复写入）
        with self._cache_lock:
            existing = self._graph_template_cache.get(sequence)
            if existing is not None:
                return existing
            self._graph_template_cache[sequence] = template
        return template

    def build_graph(self, sequence: str, split_name: str = 'unknown'):
        sequence = str(sequence).upper()
        seq_len = len(sequence)

        position_features = self._get_position_features(sequence)
        pinn_target = self._build_pinn_target(position_features)

        template = self._get_or_build_template(sequence)
        self._update_oov_stats(split_name, template['token_stats'])

        num_seq_nodes = int(template['num_seq_nodes'])
        num_phys_nodes = int(template['num_phys_nodes'])
        node2vocab = template['node2vocab']
        node_coverages = template['node_coverages']

        if num_seq_nodes == 0:
            graph = template['graph_template'].clone()
            graph.ndata['node_type'] = torch.zeros((0,), dtype=torch.long)
            graph.pinn_target = pinn_target
            graph.num_seq_nodes = 0
            graph.num_phys_nodes = 0
            return graph

        seq_embeddings = self.embeddings[node2vocab]

        # Vectorized: aggregate 4 input physics features → (n_nodes, 8)
        seq_physics = self._aggregate_all_physics(position_features, node_coverages)

        seq_pos = self.pos_table[:num_seq_nodes]
        seq_features = np.concatenate([seq_embeddings, seq_pos, seq_physics], axis=1)

        if self.use_multiscale:
            # 向量化：用 index_add 累加后均值，避免 Python 逐位循环
            counts = np.zeros(seq_len, dtype=np.float32)
            phys_semantic = np.zeros((seq_len, self.embed_dim), dtype=np.float32)
            for node_id, cov in enumerate(node_coverages):
                if len(cov) > 0:
                    phys_semantic[cov] += seq_embeddings[node_id]
                    counts[cov] += 1.0
            zero_mask = counts == 0
            if zero_mask.any():
                phys_semantic[zero_mask] = seq_embeddings[-1]
                counts[zero_mask] = 1.0
            phys_semantic /= counts[:, np.newaxis]

            zeros = np.zeros(seq_len, dtype=np.float32)
            phys_physics = np.stack(
                [
                    position_features['melting'],
                    zeros,
                    position_features['stiffness'],
                    zeros,
                    position_features['helt'],
                    zeros,
                    position_features['mgw'],
                    zeros,
                ],
                axis=1,
            )
            phys_pos = self.pos_table[:seq_len]
            phys_features = np.concatenate([phys_semantic, phys_pos, phys_physics], axis=1)

            all_features = np.concatenate([seq_features, phys_features], axis=0)
        else:
            all_features = seq_features

        graph = template['graph_template'].clone()
        graph.ndata['attr'] = torch.from_numpy(all_features.astype(np.float32, copy=False))
        node_type = np.zeros((all_features.shape[0],), dtype=np.int64)
        if num_phys_nodes > 0:
            node_type[num_seq_nodes:] = 1
        graph.ndata['node_type'] = torch.from_numpy(node_type)
        graph.pinn_target = pinn_target
        graph.num_seq_nodes = num_seq_nodes
        graph.num_phys_nodes = num_phys_nodes

        return graph

    def reset_oov_stats(self):
        self._oov_stats = {
            'train': self._create_empty_oov_record(),
            'val': self._create_empty_oov_record(),
            'test': self._create_empty_oov_record(),
            'unknown': self._create_empty_oov_record(),
        }

    def _create_empty_oov_record(self):
        return {
            'sequences': 0,
            'total_kmers': 0,
            'unk_kmers': 0,
            'non_acgt_kmers': 0,
        }

    def _normalize_split_name(self, split_name: str):
        split = (split_name or 'unknown').lower()
        if split not in self._oov_stats:
            split = 'unknown'
        return split

    def _update_oov_stats(self, split_name: str, token_stats: dict):
        split = self._normalize_split_name(split_name)
        with self._cache_lock:
            record = self._oov_stats[split]
            record['sequences'] += 1
            record['total_kmers'] += int(token_stats.get('total_kmers', 0))
            record['unk_kmers'] += int(token_stats.get('unk_kmers', 0))
            record['non_acgt_kmers'] += int(token_stats.get('non_acgt_kmers', 0))

    def get_oov_summary(self):
        summary = {}
        for split, record in self._oov_stats.items():
            total = max(record['total_kmers'], 1)
            summary[split] = {
                'sequences': record['sequences'],
                'total_kmers': record['total_kmers'],
                'unk_kmers': record['unk_kmers'],
                'unk_ratio': record['unk_kmers'] / total,
                'non_acgt_kmers': record['non_acgt_kmers'],
                'non_acgt_ratio': record['non_acgt_kmers'] / total,
            }
        return summary
