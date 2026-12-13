
#!/usr/bin/env python
from __future__ import division
from threading import Lock
import numpy as np
import rospy

from std_msgs.msg import Float64
from vesc_msgs.msg import VescStateStamped


class KinematicCarMotionModel:
    """The kinematic car motion model."""

    def __init__(self, car_length, **kwargs):
        """Initialize the kinematic car motion model.

        Args:
            car_length: the length of the car
            **kwargs (object): any number of optional keyword arguments:
                vel_std (float): std dev of the control velocity noise
                delta_std (float): std dev of the control delta noise
                x_std (float): std dev of the x position noise
                y_std (float): std dev of the y position noise
                theta_std (float): std dev of the theta noise
        """
        defaults = {
            "vel_std": 0.05,
            "delta_std": 0.5,
            "x_std": 0.05,
            "y_std": 0.05,
            "theta_std": 0.05,
        }
        if not set(kwargs).issubset(set(defaults)):
            raise ValueError("Invalid keyword argument provided")
        self.__dict__.update(defaults)
        self.__dict__.update(kwargs)

        if car_length <= 0.0:
            raise ValueError(
                "The model is only defined for a positive, non-zero car length"
            )
        self.car_length = car_length

    def compute_changes(self, states, controls, dt, delta_threshold=1e-2):
        """Integrate the deterministic kinematic car model.

        Args:
            states: np.array of shape (M, 3), containing x, y, theta
            controls: np.array of shape (M, 2), containing velocity, steering
            dt (float): control duration
            delta_threshold (float): steering angle threshold in radians

        Returns:
            np.array of shape (M, 3), containing dx, dy, dtheta
        """
        # BEGIN QUESTION 1.1
        deltas = np.zeros((len(states), 3))

        if dt == 0:
            return deltas

        v = controls[:, 0]
        steering = controls[:, 1]
        theta = states[:, 2]
        L = self.car_length

        # Separate turning and approximately straight motion.
        turning_mask = np.abs(steering) >= delta_threshold

        v_turn = v[turning_mask]
        steering_turn = steering[turning_mask]
        theta_turn = theta[turning_mask]

        # Exact kinematic bicycle-model integration for turning particles.
        delta_theta = (v_turn / L) * np.tan(steering_turn) * dt
        delta_x = (L / np.tan(steering_turn)) * (
            np.sin(theta_turn + delta_theta) - np.sin(theta_turn)
        )
        delta_y = (L / np.tan(steering_turn)) * (
            -np.cos(theta_turn + delta_theta) + np.cos(theta_turn)
        )

        deltas[turning_mask, 0] = delta_x
        deltas[turning_mask, 1] = delta_y
        deltas[turning_mask, 2] = delta_theta

        # Straight-line approximation for small steering angles.
        straight_mask = ~turning_mask
        v_straight = v[straight_mask]
        theta_straight = theta[straight_mask]

        deltas[straight_mask, 0] = v_straight * np.cos(theta_straight) * dt
        deltas[straight_mask, 1] = v_straight * np.sin(theta_straight) * dt

        return deltas
        # END QUESTION 1.1

    def apply_motion_model(self, states, vel, delta, dt):
        """Propagate particles using noisy velocity, steering, and state changes.

        This method updates states in-place.

        Args:
            states: np.array of states with shape (M, 3)
            vel (float): nominal control velocity
            delta (float): nominal control steering angle
            dt (float): control duration
        """
        n_particles = states.shape[0]

        # Do not propagate particles for zero, negative, or invalid time steps.
        if not np.isfinite(dt) or dt <= 0:
            return

        noisyControls = np.zeros((n_particles, 2))

        # BEGIN QUESTION 1.2
        noisyV = np.random.normal(vel, self.vel_std, size=n_particles)
        noisySteering = np.random.normal(delta, self.delta_std, size=n_particles)
        noisyControls[:, 0] = noisyV
        noisyControls[:, 1] = noisySteering

        noisyStateChange = self.compute_changes(states, noisyControls, dt)

        # Experimental time-dependent process noise.
        # The configured std values are interpreted at a 0.02 s reference step.
        reference_dt = 0.02
        noise_scale = np.sqrt(dt / reference_dt)
        deviations = np.array([
            self.x_std,
            self.y_std,
            self.theta_std,
        ]) * noise_scale

        stateChange = np.random.normal(noisyStateChange, deviations)
        states[:] = states + stateChange

        # Keep all headings in (-pi, pi].
        states[:, 2] = np.pi - np.mod(np.pi - states[:, 2], 2 * np.pi)
        # END QUESTION 1.2


class KinematicCarMotionModelROS:
    """A ROS subscriber that applies the motion model to particles.

    The model processes VESC motor and steering messages and updates the
    shared particle array in place while holding the shared state lock.
    """

    def __init__(self, particles, noise_params=None, state_lock=None, **kwargs):
        """Initialize the ROS motion-model wrapper.

        Args:
            particles: particles to update in place
            noise_params: a dictionary of parameters for the motion model
            state_lock: synchronization lock for the shared particles
            **kwargs: must include speed/steering conversion parameters
                      and car_length
        """
        self.particles = particles
        required_keyword_args = {
            "speed_to_erpm_offset",
            "speed_to_erpm_gain",
            "steering_to_servo_offset",
            "steering_to_servo_gain",
            "car_length",
        }
        if not required_keyword_args.issubset(set(kwargs)):
            raise ValueError("Missing required keyword argument")
        self.__dict__.update(kwargs)

        self.state_lock = state_lock or Lock()
        noise_params = {} if noise_params is None else noise_params
        self.motion_model = KinematicCarMotionModel(self.car_length, **noise_params)

        self.last_servo_cmd = None
        self.last_vesc_stamp = None

        self.servo_subscriber = rospy.Subscriber(
            "servo_state", Float64, self.servo_callback, queue_size=1
        )

        self.motion_subscriber = rospy.Subscriber(
            "vesc/sensors/core", VescStateStamped, self.motion_callback, queue_size=1
        )

        self.initialized = False

    def start(self):
        self.initialized = True

    def servo_callback(self, msg):
        """Cache the most recent servo position command."""
        self.last_servo_cmd = msg.data

    def motion_callback(self, msg):
        """Convert VESC readings to velocity and steering and update particles."""
        if self.last_servo_cmd is None:
            rospy.logwarn_throttle(5, "No servo command received")
            return

        if self.last_vesc_stamp is None:
            rospy.loginfo("Motion information received for the first time")
            self.last_vesc_stamp = msg.header.stamp
            return

        # Keep the last timestamp current even before pose initialization.
        # This prevents an abnormally large dt on the first initialized update.
        if not self.initialized:
            self.last_vesc_stamp = msg.header.stamp
            return

        curr_speed = (
            msg.state.speed - self.speed_to_erpm_offset
        ) / self.speed_to_erpm_gain

        curr_steering_angle = (
            self.last_servo_cmd - self.steering_to_servo_offset
        ) / self.steering_to_servo_gain

        dt = (msg.header.stamp - self.last_vesc_stamp).to_sec()

        with self.state_lock:
            self.motion_model.apply_motion_model(
                self.particles, curr_speed, curr_steering_angle, dt
            )

        self.last_vesc_stamp = msg.header.stamp