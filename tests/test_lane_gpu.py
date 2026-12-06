"""Local synthetic artifact tests; no camera, real credentials, GPU, or active cache."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import lane_gpu as gpu


class PreparedGpuTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / gpu.FILENAME
        self.core = Mock()
        self.core.compile_model.return_value.export_model.side_effect = lambda stream: stream.write(b'compiled fixture')
        self.environment = self.start(patch.object(gpu, '_environment', return_value=('GPU.0', b'a' * 32)))
        self.start(patch.object(gpu, '_check_ports'))
        self.crypt = Mock()
        self.crypt.CryptProtectData.return_value = b'sealed fixture'
        self.crypt.CryptUnprotectData.return_value = ('fixture', b'compiled fixture')
        self.start(patch.dict(sys.modules, win32crypt=self.crypt,
                              win32cryptcon=SimpleNamespace(CRYPTPROTECT_UI_FORBIDDEN=1)))

    def start(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def prepare(self, **kw):
        return gpu.prepare(self.core, self.path, b'fixture model', 'fixture-backend', 'fixture-hash', **kw)

    def load(self, detector):
        return gpu.load(self.core, self.path, detector, 'fixture-backend', 'fixture-hash')

    def test_missing_is_cpu_but_invalid_header_is_not(self):
        self.assertEqual(gpu.detector_id(self.path, 'cpu'), 'cpu')
        self.path.write_bytes(b'incomplete')
        self.assertEqual(gpu.detector_id(self.path, 'cpu'), gpu.INVALID_ID)
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual(self.path.read_bytes(), b'incomplete')
        self.core.compile_model.assert_not_called()

    def test_reuse_loads_authenticated_export_without_compiling_again(self):
        detector = self.prepare()
        self.assertNotEqual(detector, 'fixture-backend')
        self.assertEqual(self.prepare(), detector)
        self.assertEqual(self.core.compile_model.call_count, 1)
        self.assertIs(self.load(detector), self.core.import_model.return_value)
        self.assertEqual(self.core.import_model.call_args.args[:2], (b'compiled fixture', 'GPU.0'))
        protect = self.crypt.CryptProtectData.call_args.args
        unprotect = self.crypt.CryptUnprotectData.call_args.args
        self.assertEqual((protect[2], protect[-1]), (unprotect[1], 1))
        self.assertEqual(unprotect[-1], 1)

    def test_wrong_binding_wrong_identity_and_corruption_stop_before_import(self):
        detector = self.prepare()
        self.core.import_model.reset_mock()
        with self.assertRaises(ValueError):
            self.load('other-detector')
        self.environment.return_value = ('GPU.0', b'b' * 32)
        with self.assertRaises(ValueError):
            self.load(detector)
        self.environment.return_value = ('GPU.0', b'a' * 32)
        data = bytearray(self.path.read_bytes())
        data[-1] ^= 1
        self.path.write_bytes(data)
        with self.assertRaises(ValueError):
            self.load(detector)
        self.core.import_model.assert_not_called()

    def test_failing_candidate_never_replaces_published_artifact(self):
        self.prepare()
        original = self.path.read_bytes()
        self.crypt.CryptUnprotectData.return_value = ('fixture', b'different bytes')
        self.core.import_model.reset_mock()
        with self.assertRaises(ValueError):
            self.prepare(replace=True)
        self.assertEqual(self.path.read_bytes(), original)
        self.core.import_model.assert_not_called()
