# Implementation decisions

- [x] Verify the official arm model, rendering, bilateral pinch, lift and hold labels.
- [x] Run the smoke dataset, learners and paired policy evaluations.
- [x] Verify the repository tests and demonstration from real simulations.
- [x] Archive the research run and audit its reported results.

The grasp frame is top-down, with fixed yaw and a closing axis along world Y. The
controller receives the nominal object center and height. Object placement is
jittered around that pose. Mass and friction are policy inputs with configurable
measurement error.

Gripping force denotes the commanded force in newtons per finger. The prior
assumes symmetric contact and uses the capacity ratio 2μF/(mg). The simulator
assigns each fingertip–payload contact pair its explicit friction coefficient.
The two finger motors replace the upstream tendon actuator at load time. Both
finger sliders retain the upstream symmetry constraint. Arm gravity compensation
and smooth position targets provide the scripted motion. Finger-pad geometry
supplies the contact surfaces.

The profile parameters are design choices for a bounded CPU study. The command
ladder ranges from 1.5 to 38 N per finger. The validation target is 85% observed
success. The research configuration uses 9, 24 and 60 training objects per seed,
24 validation objects and 24 cases per test condition. Training subsets are
nested within each seed. Prediction scores use the complete force ladder on IID
and noisy held-out observations. Closed-loop metrics include unseen ellipsoids
and a combined gravity and contact-time shift.

The upstream Franka Emika Panda model is vendored from Menagerie commit
0b8773ab17a2472e819ac366cd9f73d4df352435 with its Apache-2.0 license.
The Panda XML and referenced meshes preserve their upstream bytes. The scene
and controller adapt the model at load time. When the GitHub listing API returned
a rate-limit response, the vendoring step read the immutable XML and downloaded
its referenced mesh files and license directly from the pinned commit.

Verification used Python 3.12.9, MuJoCo 3.3.7, PyTorch 2.12.0+cpu and Windows
GLFW. The reference box failed at 4 N per finger and passed at 12 N per finger.
A separate control varied friction at the same command and checked that the
binary label changed in the expected direction. The rendered GIF shows the
reference force comparison.

See [research results](results.md) for the measured comparisons.
