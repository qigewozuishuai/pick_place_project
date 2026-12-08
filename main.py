import os
import sys

# --------------------------------------------------
# 1. Launch Isaac Sim
# This must be executed before importing other omni or isaacsim modules.
# --------------------------------------------------
from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": False
})

try:
    print("Isaac Sim started successfully.")

    # --------------------------------------------------
    # 2. Configure project paths
    # --------------------------------------------------
    project_dir = os.path.dirname(os.path.abspath(__file__))
    usd_path = os.path.join(project_dir, "pick_place_project.usd")
    py_path = os.path.join(project_dir, "pick_place_done.py")

    if not os.path.isfile(usd_path):
        raise FileNotFoundError(f"USD file not found: {usd_path}")

    if not os.path.isfile(py_path):
        raise FileNotFoundError(f"Python file not found: {py_path}")

    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)

    # --------------------------------------------------
    # 3. Open the USD scene
    # --------------------------------------------------
    import omni.usd

    usd_context = omni.usd.get_context()

    print(f"Opening USD stage: {usd_path}")

    if not usd_context.open_stage(usd_path):
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    print("USD stage opened successfully.")

    # --------------------------------------------------
    # 3.5 Remove the broken ground and recreate it
    # --------------------------------------------------
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.storage.native import get_assets_root_path

    stage = usd_context.get_stage()

    # Remove the existing ground prim if it is valid.
    old_ground = stage.GetPrimAtPath("/World/ground")

    if old_ground and old_ground.IsValid():
        stage.RemovePrim("/World/ground")
        print("Removed broken ground.")

    # Load a new ground environment from the official Isaac Sim assets.
    assets_root = get_assets_root_path()

    stage_utils.add_reference_to_stage(
        usd_path=assets_root + "/Isaac/Environments/Grid/default_environment.usd",
        path="/World/ground"
    )

    print("Recreated a new solid ground.")

    # --------------------------------------------------
    # 4. Wait for scene initialization
    # Warm up the physics engine for 60 application updates.
    # --------------------------------------------------
    print("Warming up physics engine (60 frames)...")

    for _ in range(60):
        simulation_app.update()

    print("Scene initialization completed.")

    # --------------------------------------------------
    # 5. Import the robot pick-and-place controller
    # --------------------------------------------------
    print("Loading pick_place_done.py...")

    import pick_place_done

    print("Robot trajectory controller loaded.")

    # --------------------------------------------------
    # 6. Keep Isaac Sim running
    # --------------------------------------------------
    print("Simulation is running.")

    while simulation_app.is_running():
        simulation_app.update()

except KeyboardInterrupt:
    print("Simulation interrupted by user.")

except Exception as e:
    print(f"Program error: {e}")
    raise

finally:
    # --------------------------------------------------
    # 7. Close Isaac Sim
    # --------------------------------------------------
    simulation_app.close()
    print("Isaac Sim closed.")
