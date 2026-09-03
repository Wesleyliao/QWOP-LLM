# Observation contract

## Source and timing

The environment reads `globalgamestate` and `globalbodystate` once per control tick and converts browser values into a flat mapping of finite numeric features. The transition decision at tick `t` uses the observation available at the beginning of that tick; the selected keys are then applied for the following control interval. Event records must preserve this ordering.

QWOP physics coordinates use positive `x` toward the finish and positive `y` downward. Angles are normalized to `[-pi, pi]`. Derived angular velocity uses the shortest wrapped difference over game time, not wall time.

Body angles are the game engine's raw Box2D body angles. Zero is the engine body's local zero, not a calibrated upright pose, and the sign must not be called “forward” or “backward” without a recorded calibration. For example, `pose.torso_angle > 0.35` is a valid numeric guard but is not, by itself, a proven forward-lean guard.

## Feature families

For each available body part—`torso`, `head`, arms, forearms, thighs, calves, and feet—the flattened mapping may expose:

- `<part>.angle`, `<part>.angular_velocity`
- `<part>.x`, `<part>.y`, `<part>.vx`, `<part>.vy`
- `<part>.rel_x`, `<part>.rel_y`, `<part>.rel_vx`, `<part>.rel_vy` relative to the torso

Joint angles use `joint.<name>` for neck, shoulders, elbows, hips, knees, and ankles.

Stable derived pose signals use the `pose.` namespace, including torso angle/velocity, torso velocity, foot separation and height difference, straight-line torso-center-to-foot-center leg extension, which foot is ahead, approximate support candidates, and torso height. `pose.support_x` is the support-candidate centroid relative to the torso (positive means support is ahead); `pose.torso_support_offset_x` is its inverse.

## Restrictions

- The game hook does not expose authoritative foot-ground contact. Any `pose.*_support` feature is explicitly a kinematic approximation and must not be described as a collision sensor.
- Missing, malformed, NaN, or infinite browser values must never enter the controller. The feature builder supplies a documented finite fallback and tests it.
- A controller may reference only the runtime's exported feature registry. Validation rejects unknown names.
- Privileged body features are acceptable for the state-controller experiment but must be reported as such. Pixels-only, body-state-only, and combined conditions are separate experiments.
- Offline replay must feed the same flat feature mapping and ordering used online.
