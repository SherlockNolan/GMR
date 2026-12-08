"""Segment-aware Q1 IK with estimated human support phases and fixed contacts.

This extends the kinematic, two-stage IK approach used by GMR. It does not
establish dynamic balance or supply ground-truth contact labels.
"""

import json
from pathlib import Path

import mink
import mujoco as mj
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation as R


SIDES = (("left", "Left"), ("right", "Right"))

# The reference qpos is a T-pose used to initialize Q1's IK.  It must not
# dominate the arm endpoint targets: the source G1 motion keeps both upper
# arms angled down during the kick.  These weights make the endpoint geometry
# authoritative while retaining a small orientation regularizer for smoothness.
ARM_POINT_COST = 20.0
ARM_ORIENTATION_COST = 0.25
POSTURE_COST = 0.1

# Small lateral target margins help IK without erasing the kick's forward
# component. The displacement collision limit uses the imported URDF shapes
# when RoboNaldo supplies q1_contact_urdf.xml.
LEG_KNEE_CLEARANCE = 0.10
LEG_ANKLE_CLEARANCE = 0.09
LEG_CROSS_CLEARANCE = 0.10
SELF_COLLISION_BIT = 16


def measure_human(frames, geometry):
    positions = {bone: np.array([frame[bone][0] for frame in frames]) for bone in frames[0]}
    pairs = {"pelvis_to_torso": ("Hips", "Spine2"), "torso_to_head": ("Spine2", "Head")}
    for side, human in SIDES:
        pairs.update({f"{side}_thigh": (human+"UpLeg", human+"Leg"),
                      f"{side}_shank": (human+"Leg", human+"Foot"),
                      f"{side}_upperarm": (human+"Arm", human+"ForeArm"),
                      f"{side}_forearm": (human+"ForeArm", human+"Hand"),
                      f"{side}_foot_to_toe": (human+"Foot", human+"Toe")})
    lengths = {key: float(np.median(np.linalg.norm(positions[b]-positions[a], axis=1)))
               for key, (a, b) in pairs.items()}
    ratios = {key: geometry["lengths_m"][key]/lengths[key] for key in geometry["lengths_m"]}
    root_scale = sum(geometry["lengths_m"][f"{side}_{part}"] for side, _ in SIDES for part in ("thigh", "shank")) / sum(
        lengths[f"{side}_{part}"] for side, _ in SIDES for part in ("thigh", "shank"))
    return positions, {"source_lengths_m": lengths, "robot_lengths_m": geometry["lengths_m"],
                       "segment_ratios": ratios, "root_translation_scale": root_scale,
                       "source_landmarks": {k: list(v) for k, v in pairs.items()},
                       "definition": "median FK landmark distances over this clip; separate segment lengths, not global arm/leg constants"}


def detect_support(positions, mapping, fps=30):
    n = len(positions["Hips"])
    labels = np.zeros((n, 2, 2), dtype=bool)
    heights = np.zeros((n, 2, 2))
    speeds = np.zeros_like(heights)
    baselines = np.zeros((2, 2))
    parameters = []
    for side_index, (side, human) in enumerate(SIDES):
        leg = mapping["source_lengths_m"][f"{side}_thigh"] + mapping["source_lengths_m"][f"{side}_shank"]
        enter_h, exit_h = .04*leg, .065*leg
        enter_v, exit_v = .20*leg/.86, .40*leg/.86
        parameters.append({"side": side, "enter_height_m": enter_h, "exit_height_m": exit_h,
                           "enter_horizontal_speed_m_s": enter_v, "exit_horizontal_speed_m_s": exit_v})
        for patch, bone in enumerate((human+"Heel" if human+"Heel" in positions else human+"Foot", human+"Toe")):
            points = positions[bone]
            baseline = float(np.quantile(points[:, 2], .02))
            height = median_filter(points[:, 2]-baseline, size=3, mode="nearest")
            velocity = np.linalg.norm(np.gradient(points, 1/fps, axis=0)[:, :2], axis=1)
            velocity = median_filter(velocity, size=3, mode="nearest")
            current = False
            for i in range(n):
                if current:
                    current = height[i] < exit_h and velocity[i] < exit_v
                else:
                    current = height[i] < enter_h and velocity[i] < enter_v
                labels[i, side_index, patch] = current
            # Only remove isolated contact pulses; keep short running flight phases.
            bits = labels[:, side_index, patch]
            singleton = bits[1:-1] & ~bits[:-2] & ~bits[2:]
            bits[np.flatnonzero(singleton)+1] = False
            heights[:, side_index, patch], speeds[:, side_index, patch] = height, velocity
            baselines[side_index, patch] = baseline
    foot = labels.any(axis=2)
    report = {"method": "Foot ankle-marker heel proxy + Toe; per-marker 2% height baseline; horizontal speed/height hysteresis; 3-frame median",
              "parameters": parameters, "marker_baselines_m": baselines.tolist(),
              "heel_is_proxy": True, "flat_ground_only": True,
              "left_support_fraction": float(foot[:, 0].mean()), "right_support_fraction": float(foot[:, 1].mean()),
              "double_support_fraction": float(foot.all(axis=1).mean()), "flight_fraction": float((~foot.any(axis=1)).mean()),
              "left_support_phases": int(np.sum(foot[:, 0] & ~np.r_[False, foot[:-1, 0]])),
              "right_support_phases": int(np.sum(foot[:, 1] & ~np.r_[False, foot[:-1, 1]]))}
    return labels, heights, speeds, report


class WorldPoint(mink.Task):
    def __init__(self, model, name, cost, site=False):
        super().__init__(np.broadcast_to(cost, (3,)).copy(), lm_damping=.01)
        self.site = site
        self.index = model.site(name).id if site else model.body(name).id
        self.target = np.zeros(3)
        self.jac = np.empty((3, model.nv))

    def compute_error(self, configuration):
        data = configuration.data
        return (data.site_xpos if self.site else data.xpos)[self.index] - self.target

    def compute_jacobian(self, configuration):
        fn = mj.mj_jacSite if self.site else mj.mj_jacBody
        fn(configuration.model, configuration.data, self.jac, None, self.index)
        return self.jac


class FrameBounds(mink.Limit):
    """Bounds remain anchored to the previous OUTPUT frame during all IK iterations."""
    def __init__(self, model, metadata, fps):
        hinges = [i for i in range(model.njnt) if model.jnt_type[i] == mj.mjtJoint.mjJNT_HINGE]
        self.qids = model.jnt_qposadr[hinges]
        self.projection = np.eye(model.nv)[model.jnt_dofadr[hinges]]
        self.ranges = model.jnt_range[hinges]
        self.vmax = np.array([metadata["urdf_joint_limits"][model.joint(i).name]["velocity"] for i in hinges])
        self.fps = fps
        self.previous = None
        self.previous_root_velocity = np.zeros(6)
        self.trust = np.r_[np.full(3, .06), np.full(3, .20), np.full(model.nv-6, .25)]
        self.eye = np.eye(model.nv)

    def compute_qp_inequalities(self, configuration, dt):
        low, high = self.ranges[:, 0].copy(), self.ranges[:, 1].copy()
        if self.previous is not None:
            low = np.maximum(low, self.previous[self.qids]-self.vmax/self.fps)
            high = np.minimum(high, self.previous[self.qids]+self.vmax/self.fps)
        current = configuration.q[self.qids]
        rows = [self.projection, -self.projection, self.eye, -self.eye]
        bounds = [high-current, current-low, self.trust, self.trust]
        if self.previous is not None:
            delta = np.zeros(configuration.model.nv)
            mj.mj_differentiatePos(configuration.model, delta, 1., self.previous, configuration.q)
            # Per-output-frame bounds, independent of the number of IK iterations.
            root_step = np.r_[np.full(3, 1.0/self.fps), np.full(3, 3.0/self.fps)]
            rows.extend((self.eye[:6], -self.eye[:6]))
            acceleration_step = np.r_[np.full(3, 25.0), np.full(3, 30.0)] / self.fps**2
            predicted_step = self.previous_root_velocity / self.fps
            root_low = np.r_[np.maximum(-root_step[:3], predicted_step[:3]-acceleration_step[:3]), -root_step[3:]]
            root_high = np.r_[np.minimum(root_step[:3], predicted_step[:3]+acceleration_step[:3]), root_step[3:]]
            bounds.extend((root_high-delta[:6], delta[:6]-root_low))
        return mink.Constraint(G=np.vstack(rows), h=np.concatenate(bounds))


class DisplacementCollisionLimit(mink.CollisionAvoidanceLimit):
    """Mink's QP variable is delta-q; collision bounds must be displacements.

    The installed Mink collision limit divides by dt although build_ik stacks
    its inequality directly into the displacement QP. Evaluate at dt=1 to
    avoid that extra factor, and require separation when inside the margin.
    """
    def compute_qp_inequalities(self, configuration, dt):
        constraint = super().compute_qp_inequalities(configuration, 1.0)
        for index, (a, b) in enumerate(self.geom_id_pairs):
            if not np.isfinite(constraint.h[index]):
                continue
            distance = mj.mj_geomDistance(self.model, configuration.data, a, b,
                                          self.collision_detection_distance, None)
            if distance < self.minimum_distance_from_collisions:
                constraint.h[index] = self.gain * (distance-self.minimum_distance_from_collisions)
        return constraint


class ContactBounds(mink.Limit):
    def __init__(self, model, sites, radii):
        self.model, self.sites, self.radii = model, sites, radii
        self.anchors = {}
        self.tolerance = .0004
        self.floor_tolerance = .00005
        self.jac = np.empty((3, model.nv))

    def compute_qp_inequalities(self, configuration, dt):
        rows, bounds = [], []
        for site, radius in zip(self.sites, self.radii):
            mj.mj_jacSite(self.model, configuration.data, self.jac, None, site)
            rows.append(-self.jac[2].copy())
            bounds.append(configuration.data.site_xpos[site, 2]-radius+self.floor_tolerance)
            if site in self.anchors:
                delta = self.anchors[site]-configuration.data.site_xpos[site]
                rows.extend(self.jac.copy())
                bounds.extend(delta+self.tolerance)
                rows.extend(-self.jac.copy())
                bounds.extend(-delta+self.tolerance)
        return mink.Constraint(G=np.array(rows), h=np.array(bounds))


class Q1ContactRetargeter:
    def __init__(self, metadata, mapping, positions, fps=30):
        self.metadata, self.mapping, self.fps = metadata, mapping, fps
        self.model = mj.MjModel.from_xml_path(metadata["model"])
        # q1_contact_v2 uses separate collision masks for floor and robot
        # contacts.  Add a private bit for the IK self-collision limit without
        # changing the floor/contact semantics used by the source model.
        for geom_id in range(self.model.ngeom):
            if self.model.geom_contype[geom_id] and self.model.geom_conaffinity[geom_id]:
                self.model.geom_contype[geom_id] |= SELF_COLLISION_BIT
                self.model.geom_conaffinity[geom_id] |= SELF_COLLISION_BIT
        self.configuration = mink.Configuration(self.model)
        self.configuration.update(np.array(metadata["reference_qpos"]))
        old_cfg = json.loads((Path(__file__).parent/"ik_configs/bvh_lafan1_to_q1.json").read_text())
        self.offsets = {body: (human, R.from_quat(item[4], scalar_first=True))
                        for body, item in old_cfg["ik_match_table2"].items() for human in [item[0]]}
        self.point_tasks = {}
        self.orientation_tasks = {}
        self.stage1, self.stage2 = [], []
        def point(body, cost, first=False):
            task = WorldPoint(self.model, body, cost)
            self.point_tasks[body] = task
            self.stage2.append(task)
            if first:
                self.stage1.append(task)
        point("pelvis", [4, 4, 1], True)
        point("torso_link", 2)
        for side, _ in SIDES:
            point(f"{side}_hip_pitch_link", 1)
            point(f"{side}_knee_link", 4)
            point(f"{side}_ankle_pitch_link", 5, True)
            point(f"{side}_shoulder_roll_link", ARM_POINT_COST)
            point(f"{side}_elbow_link", ARM_POINT_COST)
            point(f"{side}_hand_mocap", ARM_POINT_COST, True)
        for body in self.offsets:
            if "hand" in body:
                continue
            if "shoulder" in body or "elbow" in body:
                cost = ARM_ORIENTATION_COST
            else:
                cost = 5 if body in ("pelvis", "torso_link") else 2
            task = mink.FrameTask(body, "body", position_cost=0, orientation_cost=cost, lm_damping=.01)
            self.orientation_tasks[body] = task
            self.stage1.append(task)
            self.stage2.append(task)
        self.posture = mink.PostureTask(self.model, cost=POSTURE_COST)
        self.stage1.append(self.posture)
        self.stage2.append(self.posture)
        self.frame_bounds = FrameBounds(self.model, metadata, fps)
        self.sites = [[self.model.site(f"{side}_contact_{i}").id for i in range(4)] for side, _ in SIDES]
        self.radius = metadata.get("contact_radius_m", .008)
        self.contacts = ContactBounds(self.model, sum(self.sites, []), [self.radius]*8)
        self.contact_points = {site: WorldPoint(self.model, site, 40., site=True) for site in sum(self.sites, [])}
        self.polish_posture = mink.PostureTask(self.model, cost=POSTURE_COST)
        self.selected = {}
        self.anchor_origin = {}
        self.z_offset = metadata["reference_root_height_m"]-positions["Hips"][0, 2]*mapping["root_translation_scale"]
        self.previous = None
        self.relaxed_frames = 0
        self.leg_clearance_adjustment = {"left": np.zeros(3), "right": np.zeros(3)}
        self.leg_clearance_events = 0
        lower_bodies = {
            self.model.body(name).id
            for name in (
                "left_hip_roll_link", "left_hip_yaw_link", "left_knee_link",
                "left_ankle_pitch_link", "left_ankle_roll_link",
                "right_hip_roll_link", "right_hip_yaw_link", "right_knee_link",
                "right_ankle_pitch_link", "right_ankle_roll_link",
            )
        }
        lower_geoms = [
            index for index in range(self.model.ngeom)
            if self.model.geom_bodyid[index] in lower_bodies
            and self.model.geom_contype[index] != 0
        ]
        self.lower_geoms = lower_geoms
        self.self_collision = DisplacementCollisionLimit(
            self.model,
            [(lower_geoms, lower_geoms)],
            gain=0.5,
            minimum_distance_from_collisions=0.002,
            collision_detection_distance=0.18,
        )

    @staticmethod
    def _supported(labels, side_index):
        return bool(np.asarray(labels[side_index], dtype=bool).any())

    def _project_leg_pair(self, desired, frame, labels, left_name, right_name,
                          left_source, right_source, clearance):
        """Project a pair of lower-limb targets apart in the horizontal plane."""
        left = desired[left_name]
        right = desired[right_name]
        delta = right[:2] - left[:2]
        # Keep the source kick direction in the unprojected target, but use
        # Q1's lateral leg axis for the separation correction.  The source
        # world horizontal vector includes its initial yaw and can point
        # forward during the kick; moving a swing leg along that vector does
        # not separate Q1's overlapping knee boxes.
        direction = self.target_root_rotation.apply(np.array([0.0, -1.0, 0.0]))[:2]
        direction /= max(np.linalg.norm(direction), 1e-9)
        left_supported = self._supported(labels, 0)
        right_supported = self._supported(labels, 1)
        if np.linalg.norm(delta) >= clearance:
            return
        forward = delta - direction * np.dot(delta, direction)
        correction = max(0., np.sqrt(max(0., clearance**2 - np.dot(forward, forward))) - np.dot(delta, direction))
        if left_supported and not right_supported:
            old = right.copy()
            right[:2] += direction * correction
            side, adjustment = "right", right - old
        elif right_supported and not left_supported:
            old = left.copy()
            left[:2] -= direction * correction
            side, adjustment = "left", left - old
        else:
            old_left, old_right = left.copy(), right.copy()
            left[:2] -= direction * correction * 0.5
            right[:2] += direction * correction * 0.5
            side, adjustment = "left", left - old_left
            self.leg_clearance_adjustment["right"] += right - old_right
        self.leg_clearance_adjustment[side] += adjustment
        self.leg_clearance_events += 1

    def _project_knee_from_opposite_hip(self, desired, labels, hip_name,
                                        knee_name, knee_side):
        """Keep a swing knee clear of the opposite hip collision proxy."""
        if self._supported(labels, 0 if knee_side == "left" else 1):
            return
        hip = desired[hip_name]
        knee = desired[knee_name]
        delta = knee[:2] - hip[:2]
        if np.linalg.norm(delta) >= LEG_CROSS_CLEARANCE:
            return
        # Q1 left is +lateral-y and right is -lateral-y in the calibrated root
        # frame.  Preserve the kick's forward component and move only sideways.
        direction = self.target_root_rotation.apply(
            np.array([0.0, 1.0 if knee_side == "left" else -1.0, 0.0])
        )[:2]
        direction /= max(np.linalg.norm(direction), 1e-9)
        old = knee.copy()
        forward = delta - direction * np.dot(delta, direction)
        correction = max(0., np.sqrt(max(0., LEG_CROSS_CLEARANCE**2 - np.dot(forward, forward))) - np.dot(delta, direction))
        knee[:2] += direction * correction
        self.leg_clearance_adjustment[knee_side] += knee - old
        self.leg_clearance_events += 1

    def targets(self, frame, labels=None):
        if labels is None:
            labels = getattr(self, "_current_labels", np.zeros((2, 2), dtype=bool))
        rotations = {body: R.from_quat(frame[human][1], scalar_first=True)*offset
                     for body, (human, offset) in self.offsets.items()}
        # Source link positions are expressed in the G1 world frame, while the
        # calibrated Q1 root rotation removes the source clip's initial yaw.
        # Map segment directions through the source pelvis frame so a kick
        # toward the G1 front remains a kick toward the Q1 front.
        source_root_rotation = R.from_quat(frame["Hips"][1], scalar_first=True)
        target_root_rotation = rotations["pelvis"]
        self.target_root_rotation = target_root_rotation
        root = frame["Hips"][0]*self.mapping["root_translation_scale"]
        root = root.copy()
        root[2] += self.z_offset
        desired = {"pelvis": root}
        reference = self.metadata["body_positions_relative_pelvis_m"]
        lengths = self.metadata["lengths_m"]
        def vector(a, b, length):
            delta = source_root_rotation.inv().apply(frame[b][0]-frame[a][0])
            delta = target_root_rotation.apply(delta)
            return delta/max(np.linalg.norm(delta), 1e-9)*length
        desired["torso_link"] = root+vector("Hips", "Spine2", lengths["pelvis_to_torso"])
        for side, human in SIDES:
            hip = f"{side}_hip_pitch_link"
            desired[hip] = root+rotations["pelvis"].apply(reference[hip])
            knee, ankle = f"{side}_knee_link", f"{side}_ankle_pitch_link"
            desired[knee] = desired[hip]+vector(human+"UpLeg", human+"Leg", lengths[f"{side}_thigh"])
            desired[ankle] = desired[knee]+vector(human+"Leg", human+"Foot", lengths[f"{side}_shank"])
            shoulder, elbow, hand = (f"{side}_{part}" for part in ("shoulder_roll_link", "elbow_link", "hand_mocap"))
            offset = np.array(reference[shoulder])-reference["torso_link"]
            desired[shoulder] = desired["torso_link"]+rotations["torso_link"].apply(offset)
            desired[elbow] = desired[shoulder]+vector(human+"Arm", human+"ForeArm", lengths[f"{side}_upperarm"])
            desired[hand] = desired[elbow]+vector(human+"ForeArm", human+"Hand", lengths[f"{side}_forearm"])
        self.leg_clearance_adjustment = {"left": np.zeros(3), "right": np.zeros(3)}
        self.leg_clearance_events = 0
        self._project_leg_pair(
            desired, frame, labels, "left_knee_link", "right_knee_link",
            "LeftLeg", "RightLeg", LEG_KNEE_CLEARANCE,
        )
        self._project_leg_pair(
            desired, frame, labels, "left_ankle_pitch_link", "right_ankle_pitch_link",
            "LeftFoot", "RightFoot", LEG_ANKLE_CLEARANCE,
        )
        self._project_knee_from_opposite_hip(
            desired, labels, "left_hip_pitch_link", "right_knee_link", "right"
        )
        self._project_knee_from_opposite_hip(
            desired, labels, "right_hip_pitch_link", "left_knee_link", "left"
        )
        for body, task in self.point_tasks.items():
            task.target = desired[body]
        for body, task in self.orientation_tasks.items():
            task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rotations[body].as_quat(scalar_first=True)), np.zeros(3)))
        return desired, rotations

    def update_contacts(self, labels):
        for key in list(self.selected):
            if not labels[key]:
                self.contacts.anchors.pop(self.selected.pop(key))
                self.anchor_origin.pop(key)
        data = self.configuration.data
        for side in range(2):
            for patch in range(2):
                key = (side, patch)
                if not labels[key] or key in self.selected:
                    continue
                candidates = self.sites[side][patch*2:patch*2+2]
                site = min(candidates, key=lambda i: data.site_xpos[i, 2])
                # Source support is an estimate. Do not teleport a Q1 foot
                # down to the ground when its corresponding patch is still
                # airborne; acquire a fixed anchor only near actual touchdown.
                if data.site_xpos[site, 2] - self.radius > .006:
                    continue
                anchor = data.site_xpos[site].copy()
                # Freeze touchdown XY at the selected physical foot contact point.
                # When the other patch already supports, create a consistent flat-foot anchor.
                other = self.selected.get((side, 1-patch))
                if other is not None:
                    rotation = data.xmat[self.model.body(f"{SIDES[side][0]}_ankle_roll_link").id].reshape(3, 3)
                    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
                    offset = R.from_euler("z", yaw).apply(self.model.site_pos[site]-self.model.site_pos[other])
                    anchor = self.contacts.anchors[other]+offset
                anchor[2] = self.radius
                self.selected[key] = site
                self.contacts.anchors[site] = anchor
                self.anchor_origin[key] = anchor.copy()

    def residuals(self):
        data = self.configuration.data
        penetration = max(0., self.radius-min(data.site_xpos[site, 2] for site in sum(self.sites, [])))
        errors = [np.max(np.abs(data.site_xpos[site]-target)) for site, target in self.contacts.anchors.items()]
        return penetration, max(errors, default=0.)

    def lower_collision_distance(self):
        """Return the closest non-neighbor lower-body collision distance."""
        data = self.configuration.data
        minimum = np.inf
        for first, geom_a in enumerate(self.lower_geoms):
            body_a = self.model.geom_bodyid[geom_a]
            for geom_b in self.lower_geoms[first + 1:]:
                body_b = self.model.geom_bodyid[geom_b]
                if body_a == body_b or self.model.body_parentid[body_a] == body_b \
                        or self.model.body_parentid[body_b] == body_a:
                    continue
                minimum = min(minimum, mj.mj_geomDistance(
                    self.model, data, geom_a, geom_b, .18, None
                ))
        return minimum

    def retarget(self, frame, labels, first=False):
        self._current_labels = labels
        desired, rotations = self.targets(frame, labels)
        if first:
            q = self.configuration.q.copy()
            q[:3] = desired["pelvis"]
            q[3:7] = rotations["pelvis"].as_quat(scalar_first=True)
            self.configuration.update(q)
        self.posture.set_target(self.configuration.q.copy())
        self.frame_bounds.previous = self.previous
        self.update_contacts(labels)
        self.contacts.tolerance = .0004
        relaxed = False
        iteration_count = 0
        for tasks, count in ((self.stage1, 4 if not first else 10), (self.stage2, 5 if not first else 14)):
            for _ in range(count):
                try:
                    velocity = mink.solve_ik(self.configuration, tasks, 1/self.fps, "daqp", damping=.005,
                                             limits=[self.frame_bounds, self.contacts, self.self_collision])
                except mink.NoSolutionFound:
                    # Preserve temporal/joint/floor bounds; explicitly mark relaxed contact frames.
                    self.contacts.tolerance = max(.002, self.contacts.tolerance*2)
                    if self.contacts.tolerance > .04:
                        raise
                    continue
                self.configuration.integrate_inplace(velocity, 1/self.fps)
                # Two points on a rigid foot cannot exactly reach a newly flattened
                # target in one linearization. Tighten a continuation relaxation
                # after each step, rather than retaining it for the output frame.
                self.contacts.tolerance = max(.0004, self.contacts.tolerance/2)
                iteration_count += 1
                penetration, contact_error = self.residuals()
                if np.linalg.norm(velocity)/self.fps < 1e-4 and penetration < .0001 and contact_error < self.contacts.tolerance+.0001:
                    break
        # Re-linearize contact and floor constraints until geometric residuals settle.
        self.polish_posture.set_target(self.configuration.q.copy())
        polish_tasks = [self.polish_posture]
        for site, target in self.contacts.anchors.items():
            self.contact_points[site].target = target
            polish_tasks.append(self.contact_points[site])
        old_trust = self.frame_bounds.trust.copy()
        self.frame_bounds.trust = np.minimum(old_trust, .06)
        for _ in range(24):
            penetration, contact_error = self.residuals()
            if penetration < .00012 and contact_error < .00052 and self.contacts.tolerance <= .0004:
                break
            try:
                    velocity = mink.solve_ik(self.configuration, polish_tasks, 1/self.fps, "daqp", damping=.01,
                                             limits=[self.frame_bounds, self.contacts, self.self_collision])
            except mink.NoSolutionFound:
                self.contacts.tolerance = max(.002, self.contacts.tolerance*2)
                continue
            self.configuration.integrate_inplace(velocity, 1/self.fps)
            self.contacts.tolerance = max(.0004, self.contacts.tolerance/2)
            iteration_count += 1
        self.frame_bounds.trust = old_trust
        collision_recovery_iterations = 0
        q = self.configuration.q.copy()
        if self.previous is not None:
            velocity = np.zeros(self.model.nv)
            mj.mj_differentiatePos(self.model, velocity, 1/self.fps, self.previous, q)
            self.frame_bounds.previous_root_velocity = velocity[:6].copy()
        self.previous = q.copy()
        relaxed = self.contacts.tolerance > .0004 or self.residuals()[1] > .0006
        self.relaxed_frames += int(relaxed)
        anchors = np.full((2, 2, 3), np.nan)
        actual = anchors.copy()
        site_ids = np.full((2, 2), -1, dtype=int)
        for key, site in self.selected.items():
            anchors[key] = self.contacts.anchors[site]
            actual[key] = self.configuration.data.site_xpos[site]
            site_ids[key] = site
        return q, {"anchors": anchors, "actual": actual, "site_ids": site_ids,
                   "relaxed": relaxed, "tolerance": self.contacts.tolerance,
                   "iterations": iteration_count, "pelvis_adjustment": q[:3]-desired["pelvis"],
                   "leg_clearance_adjustment": {
                       side: value.copy() for side, value in self.leg_clearance_adjustment.items()
                   }, "leg_clearance_event": self.leg_clearance_events,
                   "collision_recovery_iterations": collision_recovery_iterations,
                   "penetration": self.residuals()[0], "contact_error": self.residuals()[1]}
