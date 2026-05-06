import importlib
import sys
import types
import unittest


class _FakePrim:
    def __init__(self, instanceable):
        self._instanceable = instanceable
        self.set_instanceable_calls = []

    def IsInstanceable(self):
        return self._instanceable

    def SetInstanceable(self, value):
        self._instanceable = value
        self.set_instanceable_calls.append(value)


class IsaacLabEngineCompatTests(unittest.TestCase):
    def tearDown(self):
        for module_name in [
            "carb",
            "engines.isaac_lab_engine",
            "engines.isaac_lab_recorder",
            "isaaclab",
            "isaaclab.app",
            "isaaclab.sim",
            "isaacsim",
            "isaacsim.core",
            "isaacsim.core.utils",
            "isaacsim.core.utils.stage",
            "torch",
            "util.logger",
            "util.torch_util",
        ]:
            sys.modules.pop(module_name, None)

    def _install_import_stubs(self):
        isaaclab_pkg = types.ModuleType("isaaclab")
        isaaclab_pkg.__path__ = []

        app_mod = types.ModuleType("isaaclab.app")
        app_mod.AppLauncher = type("AppLauncher", (), {})

        sim_mod = types.ModuleType("isaaclab.sim")

        isaaclab_pkg.app = app_mod
        isaaclab_pkg.sim = sim_mod

        sys.modules["isaaclab"] = isaaclab_pkg
        sys.modules["isaaclab.app"] = app_mod
        sys.modules["isaaclab.sim"] = sim_mod

        carb_mod = types.ModuleType("carb")
        carb_mod.input = types.SimpleNamespace(KeyboardInput=types.SimpleNamespace())
        sys.modules["carb"] = carb_mod

        sys.modules["engines.isaac_lab_recorder"] = types.ModuleType("engines.isaac_lab_recorder")
        sys.modules["torch"] = types.ModuleType("torch")

        logger_mod = types.ModuleType("util.logger")
        logger_mod.Logger = type("Logger", (), {})
        sys.modules["util.logger"] = logger_mod
        sys.modules["util.torch_util"] = types.ModuleType("util.torch_util")

        return sim_mod

    def test_disable_prim_collisions_supports_old_isaaclab_signature(self):
        sim_mod = self._install_import_stubs()
        calls = {}
        prims = [_FakePrim(instanceable=True), _FakePrim(instanceable=False)]

        def get_all_matching_child_prims(prim_path):
            calls["prim_path"] = prim_path
            return prims

        class CollisionPropertiesCfg:
            def __init__(self, collision_enabled):
                self.collision_enabled = collision_enabled

        def modify_collision_properties(prim_path, collision_props):
            calls["collision_props"] = (prim_path, collision_props.collision_enabled)

        sim_mod.get_all_matching_child_prims = get_all_matching_child_prims
        sim_mod.CollisionPropertiesCfg = CollisionPropertiesCfg
        sim_mod.schemas = types.SimpleNamespace(modify_collision_properties=modify_collision_properties)

        module = importlib.import_module("engines.isaac_lab_engine")
        engine = object.__new__(module.IsaacLabEngine)

        engine._disable_prim_collisions("/World/envs/env_0/obj_0")

        self.assertEqual(calls["prim_path"], "/World/envs/env_0/obj_0")
        self.assertEqual(prims[0].set_instanceable_calls, [False])
        self.assertEqual(prims[1].set_instanceable_calls, [])
        self.assertEqual(calls["collision_props"], ("/World/envs/env_0/obj_0", False))

    def test_disable_prim_collisions_uses_traverse_flag_when_supported(self):
        sim_mod = self._install_import_stubs()
        calls = {}

        def get_all_matching_child_prims(prim_path, traverse_instance_prims=True):
            calls["args"] = (prim_path, traverse_instance_prims)
            return []

        class CollisionPropertiesCfg:
            def __init__(self, collision_enabled):
                self.collision_enabled = collision_enabled

        def modify_collision_properties(prim_path, collision_props):
            calls["collision_props"] = (prim_path, collision_props.collision_enabled)

        sim_mod.get_all_matching_child_prims = get_all_matching_child_prims
        sim_mod.CollisionPropertiesCfg = CollisionPropertiesCfg
        sim_mod.schemas = types.SimpleNamespace(modify_collision_properties=modify_collision_properties)

        module = importlib.import_module("engines.isaac_lab_engine")
        engine = object.__new__(module.IsaacLabEngine)

        engine._disable_prim_collisions("/World/envs/env_1/obj_3")

        self.assertEqual(calls["args"], ("/World/envs/env_1/obj_3", True))
        self.assertEqual(calls["collision_props"], ("/World/envs/env_1/obj_3", False))

    def test_create_simulator_increases_physx_aggregate_pair_capacities(self):
        sim_mod = self._install_import_stubs()
        calls = {}

        class AppLauncher:
            def __init__(self, config):
                calls["app_launcher_config"] = config

        class SimulationCfg:
            def __init__(self, device, dt, render_interval):
                self.device = device
                self.dt = dt
                self.render_interval = render_interval
                self.physx = types.SimpleNamespace(
                    bounce_threshold_velocity=None,
                    max_position_iteration_count=None,
                    max_velocity_iteration_count=None,
                    gpu_max_rigid_contact_count=None,
                    gpu_found_lost_pairs_capacity=None,
                    gpu_total_aggregate_pairs_capacity=None,
                )
                self.physics_material = types.SimpleNamespace(
                    static_friction=None,
                    dynamic_friction=None,
                )

        class SimulationContext:
            def __init__(self, cfg):
                calls["simulation_cfg"] = cfg

        app_mod = sys.modules["isaaclab.app"]
        app_mod.AppLauncher = AppLauncher

        sim_mod.SimulationCfg = SimulationCfg
        sim_mod.SimulationContext = SimulationContext

        isaacsim_pkg = types.ModuleType("isaacsim")
        isaacsim_pkg.__path__ = []
        isaacsim_core_pkg = types.ModuleType("isaacsim.core")
        isaacsim_core_pkg.__path__ = []
        isaacsim_core_utils_pkg = types.ModuleType("isaacsim.core.utils")
        isaacsim_core_utils_pkg.__path__ = []
        stage_mod = types.ModuleType("isaacsim.core.utils.stage")
        stage_mod.get_current_stage = lambda: "stage"

        sys.modules["isaacsim"] = isaacsim_pkg
        sys.modules["isaacsim.core"] = isaacsim_core_pkg
        sys.modules["isaacsim.core.utils"] = isaacsim_core_utils_pkg
        sys.modules["isaacsim.core.utils.stage"] = stage_mod

        settings_calls = {}

        class _Settings:
            def set_bool(self, key, value):
                settings_calls[key] = value

        carb_mod = sys.modules["carb"]
        carb_mod.settings = types.SimpleNamespace(get_settings=lambda: _Settings())

        module = importlib.import_module("engines.isaac_lab_engine")
        module.AppLauncher = AppLauncher

        engine = object.__new__(module.IsaacLabEngine)
        engine._device = "cuda:0"
        engine._sim_steps = 4

        engine._create_simulator(sim_timestep=1.0 / 120.0, visualize=False, record_video=False)

        sim_cfg = calls["simulation_cfg"]
        self.assertEqual(sim_cfg.physx.gpu_found_lost_pairs_capacity, 2**23)
        self.assertEqual(sim_cfg.physx.gpu_total_aggregate_pairs_capacity, 2**23)
        self.assertEqual(settings_calls["/app/runLoops/main/rateLimitEnabled"], False)


if __name__ == "__main__":
    unittest.main()
