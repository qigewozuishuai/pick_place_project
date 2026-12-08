import numpy as np
import omni.usd
import omni.timeline
import omni.kit.app
import omni.replicator.core as rep
import os
import math
import asyncio

from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents


# ==========================================
# Clear callbacks left by previous runs.
# ==========================================
try:
    SimulationManager.deregister_all_callbacks()
    print("Previous callbacks cleared.")
except Exception:
    pass


class KukaTrajectoryTest:

    def __init__(self):
        self.step_counter = 0
        self.phase = 0
        self.is_finished = False
        self.wait_timer = 0
        self.sdg = None

        # ==========================================
        # Core prim paths.
        # ==========================================
        self.robot = Articulation("/World/kr210_l150")

        self.tool0_path = "/World/gripper_pick"
        self.workpiece_path = "/World/part_pick"
        self.grasp_joint_path = "/World/part_pick/AttachJoint"

        stage = omni.usd.get_context().get_stage()

        self.part_prim = stage.GetPrimAtPath(self.workpiece_path)
        self.tool_prim = stage.GetPrimAtPath(self.tool0_path)

        self.part_xform = XformPrim(
            self.workpiece_path,
            reset_xform_op_properties=True
        )

        self.tool_xform = XformPrim(
            self.tool0_path,
            reset_xform_op_properties=True
        )

        # ==========================================
        # Validate required prims.
        # ==========================================
        if not self.part_prim or not self.part_prim.IsValid():
            raise RuntimeError(
                f"Workpiece Prim not found: {self.workpiece_path}"
            )

        if not self.tool_prim or not self.tool_prim.IsValid():
            raise RuntimeError(
                f"Tool Prim not found: {self.tool0_path}"
            )

        # ==========================================
        # Validate rigid body APIs.
        # ==========================================
        if not self.part_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI.Apply(self.part_prim)

        if not self.tool_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(
                "Tool Prim does not have RigidBodyAPI. "
                "Please set tool0_path to the actual rigid body Prim."
            )

        # ==========================================
        # Lock the workpiece during initialization.
        # ==========================================
        part_rigid_api = UsdPhysics.RigidBodyAPI(self.part_prim)
        part_rigid_api.CreateKinematicEnabledAttr().Set(True)

        print("Workpiece locked: Kinematic=True.")

        # ==========================================
        # Configure trajectory waypoints.
        # ==========================================
        self.pose_phase0_new = np.array([
            [-0.6279, -0.3327, -0.0321, -3.2029, -1.3556, 3.7020]
        ])

        self.pose_phase1_new = np.array([
            [-1.4730, -0.5172, 0.5041, -3.1841, -1.4020, 3.6014]
        ])

        self.pose_phase2_new = np.array([
            [-1.8491, -0.6370, 0.4625, -3.1972, -1.4851, 3.6788]
        ])

        self.pose_phase3_insert = np.array([
            [-2.0989, 0.2867, -0.4887, -3.2022, -1.4391, 3.7079]
        ])

        self.pose_2 = np.array([
            [-2.1315, 0.5783, -0.4359, -3.2018, -1.3588, 3.6997]
        ])

        self.pose_3 = np.array([
            [-2.1315, 0.6584, -0.3177, -3.2056, -1.1612, 3.7125]
        ])

        self.pose_4 = np.array([
            [-2.1315, 0.5783, -0.4359, -3.2018, -1.3588, 3.6997]
        ])

        self.pose_5 = np.array([
            [-2.1315, 0.5783, -0.4359, -3.2018, -1.3588, 3.6997]
        ])

        self.pose_phase6_new = np.array([
            [-0.6855, 0.4338, -0.3020, -3.2004, -1.3405, 3.6840]
        ])

        self.pose_phase7_new = np.array([
            [-0.6090, 0.8387, -0.5891, -3.2488, -1.2488, 3.7814]
        ])

        self.pose_phase8_new = np.array([
            [-0.6283, -0.3752, -0.0175, -3.2018, -1.3588, 3.6997]
        ])

        # ==========================================
        # Build the waypoint list.
        # ==========================================
        self.waypoints = [
            self.pose_phase0_new,    # Phase 0
            self.pose_phase1_new,    # Phase 1
            self.pose_phase2_new,    # Phase 2
            self.pose_phase3_insert, # Phase 3
            self.pose_2,             # Phase 4
            self.pose_3,             # Phase 5: grasp waypoint.
            self.pose_4,             # Phase 6
            self.pose_5,             # Phase 7
            self.pose_phase6_new,    # Phase 8
            self.pose_phase7_new,    # Phase 9: release waypoint.
            self.pose_phase8_new     # Phase 10
        ]

    # ==========================================
    # Check whether the trajectory is complete.
    # ==========================================
    def is_done(self):
        return self.is_finished

    # ==========================================
    # Create the FixedJoint.
    # ==========================================
    def attach_workpiece(self, stage):

        if not self.tool_prim.IsValid():
            raise RuntimeError("Tool Prim is invalid.")

        if not self.part_prim.IsValid():
            raise RuntimeError("Workpiece Prim is invalid.")

        # Remove the previous joint.
        old_joint = stage.GetPrimAtPath(self.grasp_joint_path)

        if old_joint and old_joint.IsValid():
            stage.RemovePrim(self.grasp_joint_path)

        # Get world transforms of both rigid bodies.
        cache = UsdGeom.XformCache()

        tool_world = cache.GetLocalToWorldTransform(
            self.tool_prim
        )

        part_world = cache.GetLocalToWorldTransform(
            self.part_prim
        )

        # Use the current workpiece world transform as the joint world transform.
        joint_world = part_world

        # Convert the joint transform into each rigid body's local frame.
        tool_local_joint = (
            joint_world * tool_world.GetInverse()
        )

        part_local_joint = (
            joint_world * part_world.GetInverse()
        )

        tool_frame = Gf.Transform(tool_local_joint)
        part_frame = Gf.Transform(part_local_joint)

        tool_quat_d = tool_frame.GetRotation().GetQuat()
        part_quat_d = part_frame.GetRotation().GetQuat()

        tool_quat = Gf.Quatf(
            float(tool_quat_d.GetReal()),
            Gf.Vec3f(tool_quat_d.GetImaginary())
        )

        part_quat = Gf.Quatf(
            float(part_quat_d.GetReal()),
            Gf.Vec3f(part_quat_d.GetImaginary())
        )

        # Create the FixedJoint.
        grasp_joint = UsdPhysics.FixedJoint.Define(
            stage,
            self.grasp_joint_path
        )

        grasp_joint.CreateBody0Rel().SetTargets([
            self.tool0_path
        ])

        grasp_joint.CreateBody1Rel().SetTargets([
            self.workpiece_path
        ])

        # Local joint frame on the gripper.
        grasp_joint.CreateLocalPos0Attr().Set(
            Gf.Vec3f(tool_frame.GetTranslation())
        )

        grasp_joint.CreateLocalRot0Attr().Set(
            tool_quat
        )

        # Local joint frame on the workpiece.
        grasp_joint.CreateLocalPos1Attr().Set(
            Gf.Vec3f(part_frame.GetTranslation())
        )

        grasp_joint.CreateLocalRot1Attr().Set(
            part_quat
        )

        print("FixedJoint created.")
        print("Tool local joint position:", tool_frame.GetTranslation())
        print("Part local joint position:", part_frame.GetTranslation())

    # ==========================================
    # Main execution function.
    # ==========================================
    def forward(self):

        self.step_counter += 1
        stage = omni.usd.get_context().get_stage()

        # ==========================================
        # Joint motion control.
        # ==========================================
        def move_to(target_pose, base_speed=0.3):

            current_pos = self.robot.get_dof_positions()

            curr = (
                current_pos.numpy()[0]
                if hasattr(current_pos, "numpy")
                else current_pos[0]
            )

            target = target_pose[0]
            error = np.linalg.norm(target - curr)

            # Decelerate near the grasp and release waypoints.
            if self.phase == 5 or self.phase == 9:
                speed = base_speed * (error / 0.5)
                speed = max(speed, 0.01)
            else:
                speed = base_speed

            step = (target - curr) * speed

            self.robot.set_dof_position_targets([
                curr + step
            ])

            if error < 0.05:
                self.robot.set_dof_position_targets(target_pose)
                return True

            return False

        # ==========================================
        # Execute the waypoint sequence.
        # ==========================================
        if self.phase < len(self.waypoints):

            target_pose = self.waypoints[self.phase]

            if move_to(target_pose):

                # Capture at the waypoint immediately before the grasp point (Phase 4).
                if self.sdg is not None and self.phase == 4:
                    if self.sdg.request_capture(self.phase):
                        return


                # ==========================================
                # Phase 5: grasp waypoint.
                # Wait for two seconds after reaching the grasp pose, then attach the workpiece.
                # ==========================================
                if self.phase == 5:

                    if self.wait_timer == 0:
                        print(
                            "Phase 5: Reached pick pose. "
                            "Waiting 2 seconds..."
                        )

                    # Hold the robot at the grasp pose.
                    self.robot.set_dof_position_targets(
                        self.pose_3
                    )

                    self.wait_timer += 1

                    # 120 frames are approximately two seconds at 60 Hz.
                    if self.wait_timer < 120:
                        return

                    # Attach the workpiece once on frame 120.
                    if self.wait_timer == 120:

                        print(
                            "2 seconds elapsed. "
                            "Attaching workpiece..."
                        )

                        part_rigid_api = UsdPhysics.RigidBodyAPI(
                            self.part_prim
                        )

                        part_rigid_api.CreateKinematicEnabledAttr().Set(
                            False
                        )

                        # Clear the workpiece's existing velocities.
                        self.part_prim.GetAttribute(
                            "physics:velocity"
                        ).Set(Gf.Vec3f(0, 0, 0))

                        self.part_prim.GetAttribute(
                            "physics:angularVelocity"
                        ).Set(Gf.Vec3f(0, 0, 0))

                        self.attach_workpiece(stage)

                    # Wait another 30 frames after attachment.
                    if self.wait_timer < 150:
                        return

                # ==========================================
                # Phase 9: release waypoint.
                # Wait for two seconds after release.
                # ==========================================
                elif self.phase == 9:

                    if self.wait_timer == 0:

                        print(
                            "Phase 9: Reached release pose. "
                            "Releasing workpiece..."
                        )

                        old_joint = stage.GetPrimAtPath(
                            self.grasp_joint_path
                        )

                        if old_joint and old_joint.IsValid():
                            stage.RemovePrim(
                                self.grasp_joint_path
                            )

                            print("AttachJoint removed.")

                        # Keep the workpiece at its current world position after release.
                        if self.part_prim.IsValid():

                            part_rigid_api = UsdPhysics.RigidBodyAPI(
                                self.part_prim
                            )

                            part_rigid_api.CreateKinematicEnabledAttr().Set(
                                True
                            )

                            print(
                                "Workpiece released and locked: "
                                "Kinematic=True."
                            )

                    self.wait_timer += 1

                    # 120 frames are approximately two seconds at 60 Hz.
                    if self.wait_timer < 120:
                        return

                # ==========================================
                # Finish the current phase and advance to the next one.
                # ==========================================
                print(
                    f"Phase {self.phase}: Reached waypoint."
                )

                self.phase += 1
                self.wait_timer = 0

        else:

            self.is_finished = True
            print("Trajectory Test Completed.")




# ============================================================
# Pick & Place Synthetic Data Generation
# ============================================================

class PickPlaceSDG:

    def __init__(
        self,
        workpiece_path="/World/part_pick",
        output_dir=None,
        target_images=5,
        capture_phase=4,
        resolution=(640, 480),
        rt_subframes=16,
        seed=42,
    ):
        self.workpiece_path = workpiece_path
        self.output_dir = output_dir or os.path.join(
            os.getcwd(), "pick_place_sdg_single_camera_25_images"
        )
        # Number of images per viewing direction.
        self.target_images = int(target_images)
        self.capture_phase = int(capture_phase)
        self.resolution = tuple(resolution)
        self.rt_subframes = int(rt_subframes)
        self.seed = int(seed)

        # Ordered camera offsets in meters along world axes.
        self.camera_offsets = {
            "Positive_Z": (0.0, 0.0, 2.0),
            "Negative_Y": (0.0, -2.0, 0.0),
            "Positive_X": (1.5, 0.0, 0.0),
            "Positive_Y": (0.0, 1.5, 0.0),
            "Negative_X": (-1.5, 0.0, 0.0),
        }
        self.stage = omni.usd.get_context().get_stage()
        self.timeline = omni.timeline.get_timeline_interface()
        self.meters_per_unit = UsdGeom.GetStageMetersPerUnit(self.stage)
        self.camera = None
        self.render_product = None
        self.total_images = self.target_images * len(self.camera_offsets)

        self.writer = None
        self.backend = None

        self.image_count = 0
        self.busy = False
        self.started = False
        self.closed = False
        self.captured = False
        self.capture_task = None

        os.makedirs(self.output_dir, exist_ok=True)

    def _get_workpiece_world_position(self):
        workpiece = self.stage.GetPrimAtPath(self.workpiece_path)
        if not workpiece or not workpiece.IsValid():
            raise RuntimeError(
                f"Workpiece Prim not found: {self.workpiece_path}"
            )

        # Read the workpiece root position in world coordinates.
        xform_cache = UsdGeom.XformCache()
        world_transform = xform_cache.GetLocalToWorldTransform(workpiece)
        translation = world_transform.ExtractTranslation()

        return (
            float(translation[0]),
            float(translation[1]),
            float(translation[2]),
        )

    def _update_camera_pose_from_workpiece(self, name, offset):
        target = self._get_workpiece_world_position()
        position = tuple(
            target[i] + offset[i] / self.meters_per_unit
            for i in range(3)
        )
        # Avoid a parallel up vector for the overhead view.
        up_axis = (0.0, 1.0, 0.0) if name == "Positive_Z" else (0.0, 0.0, 1.0)
        rep.functional.modify.pose(
            self.camera,
            position_value=position,
            look_at_value=target,
            look_at_up_axis=up_axis,
            write_to_usd=True,
        )
        print(f"[PickPlaceSDG] {name}: {position}, target: {target}")

    def start(self):
        if self.started:
            return

        workpiece = self.stage.GetPrimAtPath(self.workpiece_path)
        if not workpiece or not workpiece.IsValid():
            raise RuntimeError(
                f"Workpiece Prim not found: {self.workpiece_path}"
            )

        rep.set_global_seed(self.seed)
        rep.orchestrator.set_capture_on_play(False)

        self._build_randomization_graph()

        # Reuse one camera and one Render Product for every direction.
        self.camera = rep.functional.create.camera(name="PickPlaceCamera")
        self._update_camera_pose_from_workpiece(
            "Positive_Z", self.camera_offsets["Positive_Z"]
        )
        self.render_product = rep.create.render_product(
            self.camera, self.resolution, name="PickPlaceRenderProduct"
        )
        self.render_product.hydra_texture.set_updates_enabled(False)

        self.backend = rep.backends.get("DiskBackend")
        self.backend.initialize(output_dir=self.output_dir)

        self.writer = rep.WriterRegistry.get("BasicWriter")
        self.writer.initialize(
            backend=self.backend,
            rgb=True,
            instance_segmentation=True,
            colorize_instance_segmentation=True,
            bounding_box_2d_tight=True,
        )
        # Attach the single camera output.
        self.writer.attach(self.render_product)

        self.started = True
        print("[PickPlaceSDG] Initialized.")
        print("[PickPlaceSDG] Output directory:", self.output_dir)
        print("[PickPlaceSDG] Capture trigger phase:", self.capture_phase)

    def _build_randomization_graph(self):
        # Use the workpiece root path as the randomization target.
        # If the root is only an Xform, replace this with its visible Mesh child path.
        workpiece_node = rep.get.prim_at_path([self.workpiece_path])

        # Keep randomized lights near the workpiece instead of around the world origin.
        light_center = self._get_workpiece_world_position()
        light_min = (
            light_center[0] - 1.5,
            light_center[1] - 1.5,
            light_center[2] + 0.5,
        )
        light_max = (
            light_center[0] + 1.5,
            light_center[1] + 1.5,
            light_center[2] + 2.0,
        )

        color_palette = [
            (0.20, 0.25, 0.75),
            (0.75, 0.25, 0.20),
            (0.25, 0.65, 0.30),
            (0.75, 0.65, 0.20),
            (0.65, 0.35, 0.70),
        ]

        def randomize_lighting():
            lights = rep.create.light(
                light_type="Sphere",
                temperature=rep.distribution.normal(6500, 1200),
                intensity=rep.distribution.uniform(2500.0, 6500.0),
                position=rep.distribution.uniform(
                    light_min,
                    light_max,
                ),
                scale=rep.distribution.uniform(0.5, 1.2),
                color=rep.distribution.choice(color_palette),
                count=2,
            )
            return lights.node

        rep.randomizer.register(randomize_lighting)

        materials = rep.create.material_omnipbr(
            diffuse=rep.distribution.uniform(
                (0.15, 0.15, 0.15),
                (0.85, 0.85, 0.85),
            ),
            roughness=rep.distribution.uniform(0.25, 0.85),
            metallic=rep.distribution.uniform(0.0, 0.15),
            count=5,
        )

        with rep.trigger.on_frame():
            rep.randomizer.randomize_lighting()

            with workpiece_node:
                rep.randomizer.materials(materials)

    def request_capture(self, phase):
        if not self.started or self.closed:
            return False

        if phase != self.capture_phase:
            return False

        if self.busy:
            return True

        if self.captured:
            return False

        if self.image_count >= self.total_images:
            return False

        self.busy = True
        self.timeline.pause()

        self.capture_task = asyncio.ensure_future(
            self._capture_async(phase)
        )
        return True

    async def _capture_async(self, phase):
        try:
            await omni.kit.app.get_app().next_update_async()

            print(f"[PickPlaceSDG] Capturing {self.total_images} images at Phase {phase}.")
            for name, offset in self.camera_offsets.items():
                if self.closed:
                    break
                # Move the same camera before capturing this direction.
                self._update_camera_pose_from_workpiece(name, offset)
                await omni.kit.app.get_app().next_update_async()
                for frame in range(self.target_images):
                    if self.closed:
                        break
                    self.render_product.hydra_texture.set_updates_enabled(True)
                    try:
                        await rep.orchestrator.step_async(
                            rt_subframes=self.rt_subframes,
                            delta_time=0.0,
                        )
                    finally:
                        self.render_product.hydra_texture.set_updates_enabled(False)
                    self.image_count += 1
                    print(
                        f"[PickPlaceSDG] {name}: {frame + 1}/{self.target_images}; "
                        f"total: {self.image_count}/{self.total_images}"
                    )

            await rep.orchestrator.wait_until_complete_async()
            self.captured = self.image_count == self.total_images and not self.closed
            print(f"[PickPlaceSDG] Capture steps completed: {self.image_count}")

        except Exception as exc:
            print(f"[PickPlaceSDG] Capture failed: {exc}")
            raise

        finally:
            self.busy = False
            self.capture_task = None

            # Resume the robot only if the capture finished successfully.
            if self.captured and not self.closed:
                self.timeline.play()

    def close(self):
        if self.closed:
            return

        self.closed = True

        try:
            if self.writer:
                self.writer.detach()
        except Exception as exc:
            print("[PickPlaceSDG] Writer detach warning:", exc)

        try:
            if self.render_product is not None:
                self.render_product.destroy()
        except Exception as exc:
            print("[PickPlaceSDG] Render product cleanup warning:", exc)

        self.writer = None
        self.render_product = None
        self.camera = None
        self.started = False

        print(
            f"[PickPlaceSDG] Closed. Capture steps: {self.image_count}"
        )



# ==========================================
# Execution entry point.
# ==========================================
controller = KukaTrajectoryTest()

# Initialize the SDG module. Capture is triggered only at Phase 4,
# immediately before the grasp point at Phase 5.
sdg = PickPlaceSDG(
    workpiece_path=controller.workpiece_path,
    output_dir=os.path.join(os.getcwd(), "pick_place_sdg_single_camera_25_images"),
    target_images=5,
    capture_phase=4,
    resolution=(640, 480),
    rt_subframes=16,
    seed=42,
)

sdg.start()
controller.sdg = sdg


def physics_step_callback(dt, context):

    if sdg.busy:
        return

    if not controller.is_done():
        controller.forward()

    else:
        SimulationManager.deregister_callback(global_callback_id)

        omni.timeline.get_timeline_interface().pause()

        sdg.close()

        print("=== Pick & Place SDG completed ===")


global_callback_id = SimulationManager.register_callback(
    physics_step_callback,
    IsaacEvents.POST_PHYSICS_STEP
)

omni.timeline.get_timeline_interface().play()

print("=== KUKA Pick & Place SDG started ===")
