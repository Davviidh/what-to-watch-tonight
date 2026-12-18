import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from embedding_cache import plot_vectors


class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "cache" / "films.npz"
        self.model = Mock(max_seq_length=256)
        self.model.get_embedding_dimension.return_value = 2
        self.model.encode.return_value = np.eye(2, dtype=np.float32)
        self.plots = ["railway mystery", "space adventure"]

    def load(self):
        return plot_vectors(self.model, self.plots, self.path)

    def test_reuse_across_loads(self):
        first = self.load()
        np.testing.assert_array_equal(self.load(), first)
        self.model.encode.assert_called_once()

    def test_rebuild_on_changed_text_order_or_model(self):
        self.load()
        self.plots.reverse()
        self.load()
        self.plots[0] = "different plot"
        self.load()
        with patch("embedding_cache.REVISION", "updated"):
            self.load()
        self.assertEqual(self.model.encode.call_count, 4)

    def test_recover_from_interrupted_file(self):
        self.load()
        self.path.write_bytes(b"partial")
        self.load()
        self.load()
        self.assertEqual(self.model.encode.call_count, 2)

    def test_read_only_storage_still_returns_vectors(self):
        with patch("embedding_cache.NamedTemporaryFile", side_effect=PermissionError):
            np.testing.assert_array_equal(self.load(), self.model.encode.return_value)
