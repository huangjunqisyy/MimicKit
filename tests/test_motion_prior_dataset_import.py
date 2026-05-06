import importlib
import sys
import unittest


class MotionPriorDatasetImportTests(unittest.TestCase):
    def test_motion_prior_dataset_import_does_not_require_retargeter(self):
        sys.modules.pop("tools.util.char_vis_util", None)
        sys.modules.pop("tools.diffusion_model.motion_prior_dataset", None)
        sys.modules.pop("tools.retargeter", None)
        sys.modules.pop("tools.retargeter.retargeter", None)

        module = importlib.import_module("tools.diffusion_model.motion_prior_dataset")

        self.assertTrue(hasattr(module, "MotionPriorData"))


if __name__ == "__main__":
    unittest.main()
