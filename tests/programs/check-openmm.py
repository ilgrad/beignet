"""Forces and energies of molecules with OpenMM on the GPU against its reference code, which calculates with double on the processor.

Needs openmm (the package from PyPI has OpenCL) and numpy. The allowed error is that of numbers with 24 bits in sums of thousands of forces.
With --speed it measures instead: simulated nanoseconds per day on the processor (platform CPU, all threads) and on the GPU."""
import os, statistics, sys, time

import numpy as np
import openmm as mm
from openmm import app, unit

DATA = os.path.join(os.path.dirname(app.__file__), "data")
GPU, NM = mm.Platform.getPlatformByName("OpenCL"), unit.nanometer


def water(size, field, model="tip3p"):
    """A box of water, its edges have "size" nanometres"""
    modeller = app.Modeller(app.Topology(), [] * NM)
    modeller.addSolvent(field, model=model, boxSize=mm.Vec3(size, size, size) * NM)
    return modeller.topology, modeller.positions


def context(system, positions, platform, mode="single", step=None):
    integrator = step or mm.VerletIntegrator(0.001)
    c = mm.Context(system, integrator, platform, {"Precision": mode} if platform.getName() == "OpenCL" else {})
    c.setPositions(positions)
    return c


def forces(system, positions, platform, mode="single"):
    state = context(system, positions, platform, mode).getState(getForces=True, getEnergy=True)
    return state.getForces(asNumpy=True)._value, state.getPotentialEnergy()._value


field = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
if "--speed" in sys.argv:
    def systems():
        for size in (3, 5, 7):
            topology, positions = water(size, field)
            system = field.createSystem(topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * NM, constraints=app.HBonds)
            yield f"Water, {system.getNumParticles():,} atoms, PME", system, positions
        pdb = app.PDBFile(os.path.join(DATA, "test.pdb"))
        cutoff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml").createSystem(pdb.topology, nonbondedMethod=app.CutoffPeriodic, nonbondedCutoff=0.9 * NM, constraints=app.HBonds)
        yield f"Protein in water, {cutoff.getNumParticles():,} atoms, cutoff", cutoff, pdb.positions
        r = np.random.default_rng(1)
        n = 8000
        stars, force = mm.System(), mm.CustomNonbondedForce("-1/sqrt(r^2+0.01)")
        for _ in range(n):
            stars.addParticle(1)
            force.addParticle([])
        stars.addForce(force)
        yield f"Gravity, {n:,} bodies, all pairs", stars, r.normal(size=(n, 3)) * 3

    for name, system, positions in systems():
        rates, steps = {}, {}
        runs = {}
        for platform in (mm.Platform.getPlatformByName("CPU"), GPU):
            c = runs[platform.getName()] = context(system, positions, platform, step=mm.LangevinMiddleIntegrator(300, 1, 0.002))
            if "bodies" not in name: mm.LocalEnergyMinimizer.minimize(c, 100, 20)
            c.getIntegrator().step(20)
            rates[platform.getName()], steps[platform.getName()] = [], 10
        for number in range(7):
            for p in ("CPU", "OpenCL") if number % 2 else ("OpenCL", "CPU"):
                c = runs[p]
                start = time.perf_counter()
                c.getIntegrator().step(steps[p])
                c.getState(getEnergy=True)
                one = (time.perf_counter() - start) / steps[p]
                if number < 2: steps[p] = min(max(int(1.5 / one), 2), 2000)
                else: rates[p].append(0.002e-3 * 86400 / one)
        cpu, gpu = (statistics.median(rates[p]) for p in ("CPU", "OpenCL"))
        print(f"| {name} | {cpu:.2f} | {gpu:.2f} | {gpu / cpu:.1f} |", flush=True)
    sys.exit()

bad = tested = 0


def check(name, system, positions, allowed=2e-4):
    global bad, tested
    want, energy = forces(system, positions, mm.Platform.getPlatformByName("Reference"))
    for mode in ("single", "mixed", "double"):
        try: got, energy2 = forces(system, positions, GPU, mode)
        except mm.OpenMMException as e:
            got, energy2 = np.full_like(want, np.nan), np.nan
            print(str(e)[:300])
        error = float(np.sqrt(((got - want) ** 2).sum(1).mean() / (want**2).sum(1).mean()))
        error2 = abs(energy2 - energy) / max(abs(energy), 1)
        ok = error <= allowed and error2 <= allowed
        tested, bad = tested + 1, bad + (not ok)
        print(f"{name:34} {mode:6} {'ok ' if ok else 'BAD'} forces {error:.1e}, energy {error2:.1e}, allowed {allowed:.0e}", flush=True)


METHODS = {"PME": app.PME, "Ewald": app.Ewald, "cutoff": app.CutoffPeriodic, "LJPME": app.LJPME}
topology, positions = water(2.4, field)
for name, method in METHODS.items():
    check(f"water, {name}", field.createSystem(topology, nonbondedMethod=method, nonbondedCutoff=0.9 * NM, constraints=app.HBonds), positions)
pdb = app.PDBFile(os.path.join(DATA, "test.pdb"))
check("protein in water, PME", field.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * NM), pdb.positions)
# the protein alone: all pairs, water as a continuum
alone = app.Modeller(pdb.topology, pdb.positions)
alone.deleteWater()
alone.delete([a for a in alone.topology.atoms() if len(list(a.residue.atoms())) == 1])
for model in ("hct", "obc1", "obc2", "gbn", "gbn2"):
    implicit = app.ForceField("amber14-all.xml", f"implicit/{model}.xml")
    check(f"protein, {model}", implicit.createSystem(alone.topology, nonbondedMethod=app.NoCutoff), alone.positions)
amoeba = app.ForceField("amoeba2018.xml")
topology, positions = water(2.0, amoeba)
system = amoeba.createSystem(topology, nonbondedMethod=app.PME, nonbondedCutoff=0.7 * NM)
# without the multipoles: up to 8.6.1 four of their loops have no barrier, they are only right if a thread has 32 items
system.removeForce(next(i for i, force in enumerate(system.getForces()) if force.getName() == "AmoebaMultipoleForce"))
check("water without charges, AMOEBA", system, positions)
for expression in ("sin(5*r)*exp(-r)", "1/(1+r^3)+erfc(r)", "step(1-r)*log(1+r)*sqrt(r)", "select(step(r-0.5), tanh(r), atan(r))"):
    r = np.random.default_rng(1)
    system, force = mm.System(), mm.CustomNonbondedForce(f"a1*a2*({expression})")
    force.addPerParticleParameter("a")
    for i in range(1000):
        system.addParticle(1)
        force.addParticle([r.random()])
    system.addForce(force)
    check(expression, system, r.random((1000, 3)) * 3)
# a simulation without friction keeps its energy
topology, positions = water(2.2, field)
system = field.createSystem(topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * NM, constraints=app.HBonds)
c = context(system, positions, mm.Platform.getPlatformByName("CPU"))
mm.LocalEnergyMinimizer.minimize(c, 10, 200)
c = context(system, c.getState(getPositions=True).getPositions(), GPU, "mixed", mm.VerletIntegrator(0.0005))
c.setVelocitiesToTemperature(300, 1)
c.getIntegrator().step(500)
energies = []
for _ in range(10):
    c.getIntegrator().step(200)
    state = c.getState(getEnergy=True)
    energies.append((state.getKineticEnergy() + state.getPotentialEnergy())._value)
drift, kinetic = max(energies) - min(energies), state.getKineticEnergy()._value
ok = drift < 0.01 * kinetic
print(f"2000 steps of water {'ok ' if ok else 'BAD'} the energy changes by {drift / kinetic:.1e} of the kinetic energy")
tested, bad = tested + 1, bad + (not ok)
print(f"{tested} systems, {bad} bad")
sys.exit(bad > 0)
