"""BONES/SOMA adapter for Q1 using GMR's two-stage weighted Mink IK.

Source axes are calibrated with the dataset's neutral rig. World heading is
preserved. Support labels are kinematic estimates, and outputs are references.
"""
import mink
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .q1_contact import ContactBounds, WorldPoint


BODY_SOURCE = {
    'pelvis': 'Hips', 'torso_link': 'Spine2',
    'left_hip_yaw_link': 'LeftLeg', 'left_knee_link': 'LeftShin',
    'left_ankle_roll_link': 'LeftFoot',
    'right_hip_yaw_link': 'RightLeg', 'right_knee_link': 'RightShin',
    'right_ankle_roll_link': 'RightFoot',
}
SIDES = (('left', 'Left'), ('right', 'Right'))


def anatomical_basis(positions, indices):
    """Return neutral +X forward, +Y left, +Z anatomical up in source world."""
    up = positions[indices['Spine2']] - positions[indices['Hips']]
    up /= np.linalg.norm(up)
    left = positions[indices['LeftLeg']] - positions[indices['RightLeg']]
    left -= np.dot(left, up) * up
    left /= np.linalg.norm(left)
    forward = np.cross(left, up)
    return np.column_stack((forward, left, up))


class OutputJointBounds(mink.Limit):
    """URDF joint speeds bound the complete output frame, root is unrestricted."""
    def __init__(self, model, metadata, fps):
        hinges = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_HINGE)
        self.qids = model.jnt_qposadr[hinges]
        self.projection = np.eye(model.nv)[model.jnt_dofadr[hinges]]
        self.ranges = model.jnt_range[hinges]
        self.step = np.array([metadata['urdf_joint_limits'][model.joint(int(j)).name]['velocity']
                              for j in hinges]) / fps
        self.previous = None
        self.eye = np.eye(model.nv)
        self.trust = np.r_[np.full(3, .1), np.full(3, .25), np.full(model.nv-6, .35)]

    def compute_qp_inequalities(self, configuration, dt):
        lower, upper = self.ranges.T.copy()
        if self.previous is not None:
            lower = np.maximum(lower, self.previous[self.qids] - self.step)
            upper = np.minimum(upper, self.previous[self.qids] + self.step)
        current = configuration.q[self.qids]
        return mink.Constraint(G=np.vstack((self.projection, -self.projection, self.eye, -self.eye)),
                               h=np.r_[upper-current, current-lower, self.trust, self.trust])


class BodyFloorBounds(mink.Limit):
    """Keep the Q1 collision boxes and spheres above a flat ground plane."""
    def __init__(self, model):
        self.model = model
        self.geoms = [g for g in range(model.ngeom)
                      if model.geom_bodyid[g] and model.geom_contype[g]
                      and int(model.geom_type[g]) in (int(mj.mjtGeom.mjGEOM_BOX), int(mj.mjtGeom.mjGEOM_SPHERE))]
        self.jacobian = np.zeros((3, model.nv))

    def lowest_point(self, data, geom):
        point = data.geom_xpos[geom].copy()
        if self.model.geom_type[geom] == mj.mjtGeom.mjGEOM_SPHERE:
            point[2] -= self.model.geom_size[geom, 0]
        else:
            rotation = data.geom_xmat[geom].reshape(3, 3)
            corner = -np.sign(rotation[2]) * self.model.geom_size[geom]
            point += rotation @ corner
        return point

    def penetration(self, data):
        return max(0., -min(self.lowest_point(data, g)[2] for g in self.geoms))

    def compute_qp_inequalities(self, configuration, dt):
        rows, bounds = [], []
        for geom in self.geoms:
            point = self.lowest_point(configuration.data, geom)
            mj.mj_jac(self.model, configuration.data, self.jacobian, None,
                      point, int(self.model.geom_bodyid[geom]))
            rows.append(-self.jacobian[2].copy())
            bounds.append(point[2] + .001)
        return mink.Constraint(G=np.asarray(rows), h=np.asarray(bounds))


class BonesQ1Retargeter:
    def __init__(self, metadata, motion, neutral, iterations=6, model=None):
        self.model = model if model is not None else mj.MjModel.from_xml_path(metadata['model'])
        self.configuration = mink.Configuration(self.model)
        reference = np.asarray(metadata['reference_qpos'], dtype=float)
        self.configuration.update(reference)
        self.metadata = metadata
        self.fps = motion.fps
        self.iterations = iterations
        self.indices = {name: i for i, name in enumerate(motion.joint_names)}
        neutral_ids = {name: i for i, name in enumerate(neutral.joint_names)}
        self.neutral_basis = anatomical_basis(neutral.positions[0], neutral_ids)
        self.neutral_root_rotation = Rotation.from_matrix(self.neutral_basis)
        self.orientation_offsets = {}
        for body, source in BODY_SOURCE.items():
            robot_rotation = self.configuration.data.xmat[self.model.body(body).id].reshape(3, 3)
            source_rotation = Rotation.from_quat(neutral.rotations_wxyz[0, neutral_ids[source]], scalar_first=True).as_matrix()
            self.orientation_offsets[body] = source_rotation.T @ self.neutral_basis @ robot_rotation
        source_leg = sum(np.linalg.norm(neutral.positions[0, neutral_ids[human+'Leg']]
                         - neutral.positions[0, neutral_ids[human+'Shin']])
                         + np.linalg.norm(neutral.positions[0, neutral_ids[human+'Shin']]
                         - neutral.positions[0, neutral_ids[human+'Foot']]) for _, human in SIDES)
        target_leg = sum(metadata['lengths_m'][side+'_'+part] for side, _ in SIDES for part in ('thigh', 'shank'))
        self.scale = target_leg / source_leg
        neutral_hip = neutral.positions[0, neutral_ids['Hips'], 2]
        self.height_offset = metadata['reference_root_height_m'] - self.scale * neutral_hip
        self.origin_xy = motion.positions[0, self.indices['Hips'], :2].copy()
        self.stage1, self.stage2 = [], []
        self.points = {}
        for body in ('pelvis', 'torso_link'):
            self.add_point(body, 10. if body == 'pelvis' else 8., first=True)
        for side, _ in SIDES:
            for suffix, cost in (('hip_pitch_link', 2.), ('knee_link', 8.), ('ankle_pitch_link', 18.),
                                 ('shoulder_roll_link', 8.), ('elbow_link', 12.), ('hand_mocap', 18.)):
                self.add_point(side+'_'+suffix, cost, first=suffix in ('ankle_pitch_link', 'hand_mocap'))
        self.orientations = {}
        for body in BODY_SOURCE:
            cost = 10. if body == 'pelvis' else (4. if body == 'torso_link' else 1.)
            task = mink.FrameTask(body, 'body', position_cost=0., orientation_cost=cost, lm_damping=.01)
            self.orientations[body] = task
            self.stage1.append(task)
            self.stage2.append(task)
        self.posture = mink.PostureTask(self.model, cost=.05)
        self.stage1.append(self.posture)
        self.stage2.append(self.posture)
        self.joint_bounds = OutputJointBounds(self.model, metadata, motion.fps)
        self.radius = metadata.get('contact_radius_m', .008)
        self.sites = [[self.model.site(f'{side}_contact_{i}').id for i in range(4)] for side, _ in SIDES]
        self.floor = ContactBounds(self.model, sum(self.sites, []), [self.radius]*8)
        self.floor.floor_tolerance = .001
        self.body_floor = BodyFloorBounds(self.model)
        self.previous = None

    def add_point(self, body, cost, first=False):
        task = WorldPoint(self.model, body, cost)
        self.points[body] = task
        self.stage2.append(task)
        if first:
            self.stage1.append(task)

    def targets(self, positions, quaternions):
        ids = self.indices
        root = positions[ids['Hips']].copy()
        root[:2] -= self.origin_xy
        root *= self.scale
        root[2] += self.height_offset
        rotations = {body: Rotation.from_quat(quaternions[ids[source]], scalar_first=True).as_matrix() @ self.orientation_offsets[body]
                     for body, source in BODY_SOURCE.items()}
        lengths = self.metadata['lengths_m']
        reference = self.metadata['body_positions_relative_pelvis_m']
        def segment(start, end, length):
            direction = positions[ids[end]] - positions[ids[start]]
            return direction * (length / max(np.linalg.norm(direction), 1e-8))
        desired = {'pelvis': root}
        desired['torso_link'] = root + segment('Hips', 'Spine2', lengths['pelvis_to_torso'])
        for side, human in SIDES:
            hip, knee, ankle = [side+'_'+suffix for suffix in ('hip_pitch_link', 'knee_link', 'ankle_pitch_link')]
            desired[hip] = root + rotations['pelvis'] @ reference[hip]
            desired[knee] = desired[hip] + segment(human+'Leg', human+'Shin', lengths[side+'_thigh'])
            desired[ankle] = desired[knee] + segment(human+'Shin', human+'Foot', lengths[side+'_shank'])
            shoulder, elbow, hand = [side+'_'+suffix for suffix in ('shoulder_roll_link', 'elbow_link', 'hand_mocap')]
            offset = np.asarray(reference[shoulder])-reference['torso_link']
            desired[shoulder] = desired['torso_link'] + rotations['torso_link'] @ offset
            desired[elbow] = desired[shoulder] + segment(human+'Arm', human+'ForeArm', lengths[side+'_upperarm'])
            desired[hand] = desired[elbow] + segment(human+'ForeArm', human+'Hand', lengths[side+'_forearm'])
        for body, task in self.points.items():
            task.target = desired[body]
        for body, task in self.orientations.items():
            task.set_target(mink.SE3.from_rotation_and_translation(
                mink.SO3(Rotation.from_matrix(rotations[body]).as_quat(scalar_first=True)), np.zeros(3)))
        return desired, rotations

    def retarget(self, positions, rotations_wxyz):
        desired, rotations = self.targets(positions, rotations_wxyz)
        if self.previous is None:
            q = self.configuration.q.copy()
            q[:3] = desired['pelvis']
            q[3:7] = Rotation.from_matrix(rotations['pelvis']).as_quat(scalar_first=True)
            self.configuration.update(q)
            # Start the linearized solver from a floor-feasible pose even for
            # clips beginning prone or crouched. Subsequent IK targets retain
            # the source height relative to the calibrated neutral rig.
            q[2] += self.body_floor.penetration(self.configuration.data)
            self.configuration.update(q)
        self.joint_bounds.previous = self.previous
        self.posture.set_target(self.configuration.q.copy())
        stage_iterations = (max(2, self.iterations//2), max(2, self.iterations-self.iterations//2))
        if self.previous is None:
            stage_iterations = (15, 20)
        for tasks, count in zip((self.stage1, self.stage2), stage_iterations):
            for _ in range(count):
                velocity = mink.solve_ik(self.configuration, tasks, 1./self.fps, 'daqp', damping=.01,
                                         limits=[self.joint_bounds, self.floor, self.body_floor])
                self.configuration.integrate_inplace(velocity, 1./self.fps)
                if np.linalg.norm(velocity) / self.fps < 2e-4:
                    break
        q = self.configuration.q.copy()
        # Exact geometry check after the linearized IK. A vertical translation
        # preserves joint limits and is recorded for quality filtering.
        floor_correction = max(0., self.body_floor.penetration(self.configuration.data)-.001)
        q[2] += floor_correction
        self.configuration.update(q)
        self.previous = q.copy()
        data = self.configuration.data
        errors = [np.linalg.norm(data.xpos[self.model.body(body).id]-point) for body, point in desired.items()]
        penetration = max(0., self.radius-min(data.site_xpos[s, 2] for s in sum(self.sites, [])))
        return q, {'position_rmse_m': float(np.sqrt(np.mean(np.square(errors)))),
                   'foot_penetration_m': float(penetration),
                   'body_penetration_m': float(self.body_floor.penetration(data)),
                   'floor_correction_m': float(floor_correction)}
