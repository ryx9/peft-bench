import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.colab_entry import _configure_huggingface_caches


class TestColabCacheConfiguration(unittest.TestCase):
    def test_model_cache_is_local_and_dataset_cache_is_under_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            artifacts = root / 'drive' / 'adalora-bench'
            hub_cache = root / 'local-hf-cache'
            with patch.dict(os.environ, {'ADALORA_HF_HUB_CACHE': str(hub_cache)}):
                _configure_huggingface_caches(artifacts)

                self.assertEqual(os.environ['HF_HOME'], str(hub_cache))
                self.assertEqual(os.environ['HF_HUB_CACHE'], str(hub_cache / 'hub'))
                self.assertEqual(os.environ['HF_DATASETS_CACHE'], str(artifacts / 'hf-cache' / 'datasets'))
                self.assertTrue((hub_cache / 'hub').exists())
                self.assertTrue((artifacts / 'hf-cache' / 'datasets').exists())


if __name__ == '__main__':
    unittest.main()
