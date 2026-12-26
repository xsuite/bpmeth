import numpy as np
import pytest

import bpmeth


@pytest.mark.parametrize("batch", [False, True])
def test_native_solenoid_tracking(batch):
    tracker = bpmeth.Hamiltonian(0.25, 0, bpmeth.SolenoidVectorPotential(0.4))
    beta0 = 0.8
    qp0 = [0.01, -0.02, 0.03, 0.04, 0.02, 0.001]
    if batch:
        particle = bpmeth.MultiParticle(2, *qp0, beta0=beta0)
    else:
        particle = bpmeth.NumpyParticle(qp0, beta0=beta0)

    # The solver takes canonical momenta inside the solenoid.
    initial = qp0.copy()
    initial[3] -= 0.4 * qp0[1] / 2
    initial[4] += 0.4 * qp0[0] / 2
    expected = tracker.solve(initial, beta0=beta0).y[:, -1]
    tracker.track(particle)
    for name, value in zip(("x", "y", "tau", "px", "py", "ptau"), expected):
        np.testing.assert_allclose(getattr(particle, name), value)
    np.testing.assert_allclose(particle.zeta, expected[2] * beta0)
    np.testing.assert_allclose(particle.s, 0.25)

    if batch:
        particle = particle.copy()
    tracker.track(particle, backtrack=True)
    # Subtract the entrance potential to recover the initial kinetic momenta.
    recovered = (particle.x, particle.y, particle.tau, particle.px - particle.ax,
                 particle.py - particle.ay, particle.ptau)
    for value, start in zip(recovered, qp0):
        np.testing.assert_allclose(value, start, atol=1e-9)
    np.testing.assert_allclose(particle.s, 0)


def test_native_drift_tracking():
    tracker = bpmeth.Hamiltonian(0.5, 0, bpmeth.DriftVectorPotential())
    px = np.array([0.1, -0.2])
    particle = bpmeth.MultiParticle(2, px=px)

    tracker.track(particle)

    np.testing.assert_allclose(particle.x, 0.5 * px / np.sqrt(1 - px**2))
    np.testing.assert_array_equal(particle.ax, np.zeros(2))
    np.testing.assert_array_equal(particle.ay, np.zeros(2))
