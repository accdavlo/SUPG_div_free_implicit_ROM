"""Regression test and tolerance study for the Coriolis source in the GF--SUPG MOR solver.

Test cases (flag ``test_case``):
- "vortex": ``CoriolisVortexTestCase`` (geostrophic vortex: the pressure gradient balances the Coriolis
  force) with the Coriolis coefficient as parameter.  Without perturbation the solution is steady; with
  ``perturbation = True`` an analytic pressure perturbation generates acoustic waves.  Optionally, Dirichlet
  conditions (static lifting) and a non-uniform part beta*(y - 0.5) of the Coriolis coefficient.
- "stommel": ``StommelGyreTestCase`` (Dirichlet conditions, constant wind source, friction and
  non-uniform Coriolis coefficient c(x, y) = cor_f_0*y + cor_phi_0), with parameters [wind_F, cor_f_0].

In the reduced model the Coriolis term couples the two velocity components, which live in different
reduced spaces (split u,v,p: bases U and V; split uv,p: the rotation [v; -u] of the basis of uv):
- explicit residual (define_sources_MOR*): after the time summation, the other velocity is projected
  onto the basis of the equation, with op["u"]["v"]["proj"] = (U^T L U)^{-1} U^T L V (u,v,p) or
  op["uv"]["uv"]["perp"] (uv,p);
- implicit source matrix (define_matrix_sources_implicit_MOR): exact cross operators U^T M V in the
  u,v,p split, perp in the uv,p split.
The non-uniform part c(x) uses the same projections, with c(x) at the nodes (proj_cnu, perp_cnu; exact
cross operators in the implicit u,v,p matrix).  c(x; mu) = sum_q theta_q(mu) c_q(x) is given in affine form
(problem.set_coriolis_non_uniform): the matrices of each c_q are assembled offline
(Scipy2DFEM.build_coriolis_matrices_MOR) and combined online with the theta_q (update_coriolis_matrices_MOR),
so the online solve does not depend on n_dof.
The projection is exact only if the Coriolis image of one velocity basis lies in the other basis.
For the vortex u and v are almost L^2-orthogonal, so with plain POD bases the projection loses a large
part of the Coriolis term (all of it with one mode per velocity).  With ``coriolis_snapshots = True``
the Coriolis images of the snapshots (-(cor + c) v for u, (cor + c) u for v, computed with the coefficient
of each offline parameter) are appended to the snapshots before the SVD (MOR.coriolis_snapshot_images):
the image of the velocity basis then lies in the other basis, exactly for the vortex with beta = 0 (the
coefficient only scales with the parameter), approximately if the shape of c(x) depends on the parameter.

1. Complete basis (regression): on a state of the reduced space, the reduced explicit residual and the
   reduced implicit source matrix are compared with the projection of the FOM ones.  All the other terms
   of the residual are exact projections, so the difference is the error of the reduced Coriolis term;
   it is printed relative to the projected Coriolis part.  It must be round-off where the reduced
   assembly is exact (implicit matrix, u,v,p split; all checks with the Coriolis snapshots for the vortex
   with beta = 0), otherwise it measures the error of the projection.
   The reduced matrices are assembled with the last offline parameter and updated online: the online
   matrices of c(x; mu) must coincide (round-off) with their direct assembly with the nodal c(x; mu_online).
2. Tolerance study: for each POD tolerance, number of reduced modes, error of the reduced Coriolis term,
   error w.r.t. the FOM and the exact solution, and speedup.

The settings are in the "Flags" section below.
"""

import os

import numpy as np
import matplotlib.pyplot as plt

from gfsupg.MOR import MOR

from gfsupg.problem import CoriolisVortexTestCase, StommelGyreTestCase

from gfsupg.solver import (
    CartesianGeometry, FiniteElement1D, Scipy2DFEM, \
    DeC, DeCSpaceTimeSUPGSolver, \
    define_sources, \
    define_sources_MOR, define_sources_MOR_uv_p, \
    define_residuals, define_GF_residuals, \
    define_residuals_MOR, define_GF_residuals_MOR, \
    define_residuals_MOR_uv_p, define_GF_residuals_MOR_uv_p, \
    SUPG_stabilization, SUPG_GF_stabilization, \
    SUPG_stabilization_MOR, SUPG_GF_stabilization_MOR, \
    SUPG_stabilization_MOR_uv_p, SUPG_GF_stabilization_MOR_uv_p
)
from gfsupg.ImplicitSolvers import ImplicitEuler, ImplicitDec

from gfsupg.plotting import plot_sol, plot_all_sols

################### Flags and parameters ###############################
time_integrator = DeCSpaceTimeSUPGSolver # ImplicitEuler # ImplicitDec
GF = True
variable_split = "u,v,p" # "uv,p"
CFL = 0.1 # explicit DeC; the implicit integrators allow larger values
n_cells = 64
degree = 2

test_case = "vortex" # "stommel": Stommel gyre (Dirichlet, constant wind source, friction, c(x, y) = cor_f_0*y + cor_phi_0)
# Coriolis vortex only
perturbation = True # False: steady geostrophic vortex; True: analytic pressure perturbation (acoustic waves)
pert_coeff = 0.1
dirichlet = False # Dirichlet conditions on the whole boundary (static lifting): explicit DeC only
beta = 0.0 # Non-uniform Coriolis c(x, y) = beta*(y - 0.5) added to the constant coefficient (beta plane)

coriolis_snapshots = False # Append the Coriolis images of the snapshots before the SVD (switch of MOR)

T_fin = 0.35
Nt_save = 21

# Parameters used to compute the snapshots and online: vortex [Coriolis coefficient]; stommel [wind_F, cor_f_0]
mu_offline = {"vortex": [[0.1], [0.2], [0.3]],
              "stommel": [[F, f0] for F in (0.05, 0.15) for f0 in (0.005, 0.015)]}[test_case]
online_params = {"vortex": [0.25], "stommel": [0.1, 0.01]}[test_case]
# Tolerances for the truncation of the reduced basis (convergence study of the MOR solver)
tols = np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-6])
rank_tol = 1e-10 # Complete basis: modes with singular value below rank_tol*s_0 are numerical null space

load_sol = False
fom_tol = None # If not None, fail when the complete-basis ROM vs FOM final-time error exceeds it
plot = False # True: save (and show) the figures of the report

################### Test-specific routines (Coriolis checks) ###############################
# State of the reduced space: projection of consecutive (homogenized) FOM states, one per DeC sub-node
def reduced_states(rom, q_fom, n_sub):
    """Reduced coefficients and their (homogeneous) FOM reconstruction for n_sub consecutive saved states."""
    k0 = min(q_fom["p"].shape[0] // 2, q_fom["p"].shape[0] - n_sub)
    q_sub = {var: q_fom[var][k0:k0 + n_sub, :] for var in ("u", "v", "p")}
    q_rb = rom.project_onto_ROM(q_sub, apply_lifting=True)
    q_rec = rom.reconstruct_from_ROM(q_rb, apply_lifting=False)
    return q_rb, {var: q_rec[var] for var in ("u", "v", "p")}

def check_explicit_coriolis_residual(solver, rom, fem, q_rb, q_rec, cor_nu):
    """Error of the Coriolis term in the reduced explicit DeC residual.

    For a state of the reduced space, the reduced Galerkin residual and SUPG stabilization are the
    projection of the FOM ones except for the Coriolis term, which needs the projection of one velocity
    basis onto the other.  We compute, for every DeC sub-node m:
      1. V^T L2_FOM(q): FOM routines on the reconstructed state, projected onto the reduced basis;
      2. L2_ROM(q_rb): MOR routines on the reduced coefficients;
    and return max_m ||L2_ROM - V^T L2_FOM|| / ||V^T (L2_FOM - L2_FOM without Coriolis)||.
    """
    problem = solver.problem
    n_sub = solver.DeC.n_subNodes
    n_dof = fem.n_dof_tot
    zero_cor_nu = np.zeros(n_dof)

    fom_residual, fom_stab = (define_GF_residuals, SUPG_GF_stabilization) if solver.GF \
                             else (define_residuals, SUPG_stabilization)
    if rom.variable_split == "uv,p":
        rom_sources = define_sources_MOR_uv_p
        rom_residual, rom_stab = (define_GF_residuals_MOR_uv_p, SUPG_GF_stabilization_MOR_uv_p) if solver.GF \
                                 else (define_residuals_MOR_uv_p, SUPG_stabilization_MOR_uv_p)
    else:
        rom_sources = define_sources_MOR
        rom_residual, rom_stab = (define_GF_residuals_MOR, SUPG_GF_stabilization_MOR) if solver.GF \
                                 else (define_residuals_MOR, SUPG_stabilization_MOR)

    zero_fom = {var: np.zeros((n_sub, n_dof)) for var in problem.vars}
    zero_rom = {var: np.zeros((n_sub, rom.n_rb[var])) for var in rom.vars}

    def fom_L2(m, cor, cnu):
        theta_m = solver.DeC.theta[m, :]
        args = (problem.c, fem.geom.dx_min, solver.stab_coeff, theta_m, 1.0)
        src, gal, stab = ({var: np.empty(n_dof) for var in problem.vars} for _ in range(3))
        define_sources(src, q_rec, zero_fom, theta_m, cor, cnu, problem.friction)
        fom_residual(gal, q_rec, src, m, fem.operator, *args)
        fom_stab(stab, q_rec, src, m, fem.operator, *args)
        return rom.project_onto_ROM({var: gal[var] + stab[var] for var in problem.vars})

    def rom_L2(m):
        theta_m = solver.DeC.theta[m, :]
        args = (problem.c, fem.geom.dx_min, solver.stab_coeff, theta_m, 1.0)
        src, gal, stab = ({var: np.empty(rom.n_rb[var]) for var in rom.vars} for _ in range(3))
        rom_sources(fem.operator_MOR, src, q_rb, zero_rom, theta_m, problem.coriolis, cor_nu, problem.friction)
        rom_residual(gal, q_rb, src, m, fem.operator_MOR, *args)
        rom_stab(stab, q_rb, src, m, fem.operator_MOR, *args)
        return {var: gal[var] + stab[var] for var in rom.vars}

    worst = 0.0
    for m in range(1, n_sub):
        projected = fom_L2(m, problem.coriolis, cor_nu)
        projected_no_cor = fom_L2(m, 0.0, zero_cor_nu)
        reduced = rom_L2(m)
        error = np.sqrt(sum(np.linalg.norm(reduced[var] - projected[var])**2 for var in rom.vars))
        coriolis_part = np.sqrt(sum(np.linalg.norm(projected[var] - projected_no_cor[var])**2 for var in rom.vars))
        worst = max(worst, error / max(coriolis_part, 1e-14))
    return worst

def check_implicit_coriolis_matrix(solver, rom, fem, q_rb, q_rec, cor_nu):
    """Error of the reduced implicit source matrix: ||S_ROM q_rb - V^T S_FOM q|| / ||V^T S_FOM q||.
    With zero friction (CoriolisVortexTestCase) the source matrix contains only the Coriolis term."""
    problem = solver.problem
    n_dof = fem.n_dof_tot
    S_fom = solver.define_matrix_sources_implicit(problem.coriolis, cor_nu, problem.friction,
                                                  fem.operator, solver.stab_coeff, fem.geom.dx_min)
    S_rom = solver.define_matrix_sources_implicit_MOR(rom, problem.coriolis, cor_nu, problem.friction,
                                                      fem.operator_MOR, solver.stab_coeff, fem.geom.dx_min)
    q_fom_vec = np.concatenate([q_rec[var][-1] for var in ("u", "v", "p")]) # FOM vector is ordered (u, v, p)
    S_q = S_fom @ q_fom_vec
    projected = rom.project_onto_ROM({var: S_q[i*n_dof:(i + 1)*n_dof] for i, var in enumerate(("u", "v", "p"))})
    reduced = S_rom @ np.concatenate([q_rb[var][-1] for var in rom.vars]) # MOR vector is ordered as rom.vars
    projected_vec = np.concatenate([projected[var] for var in rom.vars])
    return relative_norm(reduced - projected_vec, projected_vec)

def check_affine_coriolis_matrices(rom, fem, cor_nu):
    """Online matrices of the non-uniform Coriolis term (sum_q theta_q(mu) M_q, from the affine decomposition
    assembled offline) vs their direct assembly with the nodal coefficient c(x; mu) of the current parameters:
    maximum relative difference, round-off if the online update is consistent."""
    direct = fem.coriolis_matrices_MOR(rom, cor_nu)
    return max(relative_norm(fem.operator_MOR[var][var_bis][name] - matrix, matrix)
               for (var, var_bis, name), matrix in direct.items())

def coriolis_checks(solver, rom, fem, q_fom, cor_nu, is_implicit):
    """All the Coriolis checks on a state of the reduced space built from the FOM solution q_fom."""
    q_rb, q_rec = reduced_states(rom, q_fom, solver.DeC.n_subNodes)
    errors = {"explicit_residual": check_explicit_coriolis_residual(solver, rom, fem, q_rb, q_rec, cor_nu)}
    if is_implicit:
        errors["implicit_matrix"] = check_implicit_coriolis_matrix(solver, rom, fem, q_rb, q_rec, cor_nu)
    return errors

################### Generic utilities ###############################
# Relative error used by all the checks and ROM vs FOM comparisons
def relative_norm(error, reference):
    """Relative Euclidean norm of error w.r.t. reference (safe for a vanishing reference)."""
    return np.linalg.norm(error) / max(np.linalg.norm(reference), 1e-14)

# ROM vs FOM comparison on the reconstructed solution
def compare_with_fom(rom, q_rom, q_fom):
    """Relative ROM vs FOM errors at the final time and maximum over the saved times."""
    q_rec = rom.reconstruct_from_ROM(q_rom, apply_lifting=True)
    n_times = min(q_rec["p"].shape[0], q_fom["p"].shape[0])
    final = {var: relative_norm(q_rec[var][-1] - q_fom[var][-1], q_fom[var][-1]) for var in ("u", "v", "p")}
    max_in_time = {
        var: max(relative_norm(q_rec[var][i] - q_fom[var][i], q_fom[var][i]) for i in range(n_times))
        for var in ("u", "v", "p")
    }
    return final, max_in_time

################### Set the problem data ###############################
if test_case == "stommel":
    problem = StommelGyreTestCase() # Dirichlet conditions on the whole boundary
else:
    problem = CoriolisVortexTestCase(pert_type="an" if perturbation else None,
                                     pert_coeff=pert_coeff if perturbation else None,
                                     is_dirichlet=dirichlet)
    if beta != 0.0:
        # Independent of the parameter: one term with theta = beta
        problem.set_coriolis_non_uniform([(lambda: beta, lambda x, y: y - 0.5)])
problem.T_fin = T_fin
if problem.dirichlet is not None and time_integrator is not DeCSpaceTimeSUPGSolver:
    raise ValueError("Dirichlet conditions in the MOR solvers are available only for the explicit DeC")

FEM1Dx = FiniteElement1D(degree, "gaussLobatto", "gaussLobatto")
FEM1Dy = FiniteElement1D(degree, "gaussLobatto", "gaussLobatto")
geom = CartesianGeometry(problem.xL, problem.xR, np.array([n_cells, n_cells]), problem.geometry_folder, BC=problem.BC)
FEM2D = Scipy2DFEM(geom, FEM1Dx, FEM1Dy, folder=problem.folderName)
dec = DeC(2, 3, "gaussLobatto")

################### Set the time integrator ###############################
solver = time_integrator(problem, FEM2D, dec, GF=GF, stab="SUPG", trick_second_der=False)
solver.set_CFL(CFL)
solver.set_save_slabs(Nt_save)
is_implicit = isinstance(solver, ImplicitEuler) # ImplicitDec derives from ImplicitEuler

####################### Perform the offline phase #########################
MOR_instance = MOR(problem, FEM2D, dec, solver, GF=GF, stab="SUPG", variable_split=variable_split,
                   coriolis_snapshots=coriolis_snapshots)
MOR_instance.run_offline(mu_offline, load_sol=load_sol)

####################### Complete basis: offline assembly #########################
# Complete basis = numerical rank of the snapshots: the numerical null-space modes are arbitrary
# directions, whose Coriolis image is not represented by the other basis.
# The reduced matrices are assembled here, with the last offline parameter: solve_MOR updates the
# Coriolis matrices to the online one through the affine decomposition.
MOR_instance.truncate_basis(n_rb={var: int(np.sum(MOR_instance.Sigma_svd[var] > rank_tol*MOR_instance.Sigma_svd[var][0]))
                                  for var in MOR_instance.vars})

############## Compute the reference FOM solution for the online parameters #####################
problem.set_parameters(online_params)
solver.set_ic()
MOR_instance.set_dirichlet_lifting(solver.ic_vect)
qGF, ttGF, comp_timeGF_FOM, error_FOM, _ = solver.solve(save_sol=None, with_error=True)
if problem.coriolis_non_uniform is not None:
    cor_nu = FEM2D.evaluate_function(problem.coriolis_non_uniform)
else:
    cor_nu = np.zeros(FEM2D.n_dof_tot)

####################### Complete basis: regression checks #########################
qGF_MOR, _, _, _, _ = solver.solve_MOR(MOR_instance, save_sol=None, with_error=False)
affine_error = check_affine_coriolis_matrices(MOR_instance, FEM2D, cor_nu)
coriolis_errors = coriolis_checks(solver, MOR_instance, FEM2D, qGF, cor_nu, is_implicit)
full_final, full_max = compare_with_fom(MOR_instance, qGF_MOR, qGF)

print("\nTest case:", problem.name, "| time integrator:", time_integrator.__name__, "| GF:", GF,
      "| variable split:", variable_split, "| Dirichlet:", problem.dirichlet is not None,
      "| non-uniform Coriolis:", problem.coriolis_non_uniform is not None, "| Coriolis snapshots:", coriolis_snapshots)
print("Complete basis, reduced dimensions:", {var: MOR_instance.n_rb[var] for var in MOR_instance.vars})
print(f"Online (affine) vs direct c(x) matrices: {affine_error:.3e}")
print("Error of the reduced Coriolis term (relative to the projected Coriolis part):")
for name, value in coriolis_errors.items():
    print(f"  {name:28s} {value:.3e}")
print("Relative Error MOR w.r.t. FOM (final time / max over saved times):")
for var in problem.vars:
    print(f"  {var:28s} {full_final[var]:.3e} / {full_max[var]:.3e}")

# The online combination of the affine terms must reproduce the matrices of c(x; mu_online)
if affine_error > 1e-12:
    raise AssertionError(f"Online Coriolis matrices differ from the direct assembly (relative error {affine_error:.3e})")
# The implicit u,v,p matrix uses the exact cross operators: it must be the projection of the FOM one
if is_implicit and variable_split == "u,v,p" and coriolis_errors["implicit_matrix"] > 1e-10:
    raise AssertionError(f"Reduced implicit Coriolis matrix is inconsistent "
                         f"(relative error {coriolis_errors['implicit_matrix']:.3e})")
# With the Coriolis images in the snapshots and a coefficient that only scales with the parameter, the
# image of the complete velocity basis lies in the other basis: the projection is exact
if coriolis_snapshots and test_case == "vortex" and beta == 0.0 and max(coriolis_errors.values()) > 1e-8:
    raise AssertionError(f"Reduced Coriolis term is not exact with the Coriolis snapshots "
                         f"(max relative error {max(coriolis_errors.values()):.3e})")
if fom_tol is not None and max(full_final.values()) > fom_tol:
    raise AssertionError(f"Complete-basis ROM differs from the FOM (max relative error {max(full_final.values()):.3e})")

####################### Perform the online phase for each tolerance #########################
n_rb_tols = {var: np.zeros(len(tols), dtype=int) for var in MOR_instance.vars}
err_vs_FOM_tols = {var: np.zeros(len(tols)) for var in problem.vars}
err_tols = {var: np.zeros(len(tols)) for var in problem.vars}
coriolis_tols = np.zeros(len(tols))
speedup_tols = np.zeros(len(tols))

for i, tol in enumerate(tols):
    MOR_instance.truncate_basis(tol=tol)
    for var in MOR_instance.vars:
        n_rb_tols[var][i] = MOR_instance.n_rb[var]

    qGF_MOR, _, comp_timeGF_MOR, error_MOR, _ = solver.solve_MOR(MOR_instance, save_sol=None, with_error=True)
    final, _ = compare_with_fom(MOR_instance, qGF_MOR, qGF)
    for ivar, var in enumerate(problem.vars):
        err_vs_FOM_tols[var][i] = final[var]
        err_tols[var][i] = error_MOR[ivar]
    coriolis_tols[i] = coriolis_checks(solver, MOR_instance, FEM2D, qGF, cor_nu, False)["explicit_residual"]
    speedup_tols[i] = comp_timeGF_FOM/comp_timeGF_MOR

print("\nTolerance study (cor_expl: error of the reduced Coriolis term in the explicit residual;"
      " errors w.r.t. exact: time average (as in the solvers))")
print(f"  Relative Error FOM (u, v, p): {error_FOM[0]:.3e}  {error_FOM[1]:.3e}  {error_FOM[2]:.3e}")
print("  tol       n_rb(" + ",".join(MOR_instance.vars) + ")" + \
      " "*max(1, 12 - 4*len(MOR_instance.vars)) + "cor_expl   " + "  ".join(f"vsFOM_{var}   " for var in problem.vars) \
      + "  " + "  ".join(f"vsEx_{var}    " for var in problem.vars) + "  speedup")
for i, tol in enumerate(tols):
    row = f"  {tol:.1e}   " + " ".join(f"{n_rb_tols[var][i]:4d}" for var in MOR_instance.vars) + f"   {coriolis_tols[i]:.2e}   "
    row += "  ".join(f"{err_vs_FOM_tols[var][i]:.2e}  " for var in problem.vars) + "  "
    row += "  ".join(f"{err_tols[var][i]:.2e}  " for var in problem.vars)
    row += f"  {speedup_tols[i]:6.2f}"
    print(row)

####################### Post-processing #########################
if plot:
    # Figures are saved in <problem folder>/figures, tagged with integrator, GF and split
    fig_folder = os.path.join(problem.folderName, "figures")
    os.makedirs(fig_folder, exist_ok=True)
    fig_tag = f"{time_integrator.__name__}_{'GF' if GF else 'noGF'}_{variable_split.replace(',', '')}"
    def save_figure(fig, name):
        fig.savefig(os.path.join(fig_folder, f"{name}_{fig_tag}.pdf"), bbox_inches="tight")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for var in problem.vars:
        ax[0].loglog(tols, err_vs_FOM_tols[var], "o-", label=var)
        ax[1].loglog(tols, err_tols[var], "o-", label=var)
    ax[0].loglog(tols, coriolis_tols, "k--", label="Coriolis term")
    for var in MOR_instance.vars:
        ax[2].semilogx(tols, n_rb_tols[var], "o-", label=var)
    ax[0].set_title("Error w.r.t. FOM (final time)")
    ax[1].set_title("Error w.r.t. exact solution")
    ax[2].set_title("Number of reduced modes")
    for a in ax:
        a.set_xlabel("Tolerance")
        a.invert_xaxis()
        a.legend()
    fig.suptitle(f"{problem.name}, {time_integrator.__name__}, GF = {GF}, split {variable_split}")
    plt.tight_layout()
    save_figure(plt.gcf(), "convergence_tolerance")

    # Compare MOR (smallest tolerance), FOM and exact solution at the final time
    it = -1
    qGF_MOR_recon = MOR_instance.reconstruct_from_ROM(qGF_MOR, apply_lifting=True)
    q_exact = {var: FEM2D.evaluate_function(lambda x, y, var=var: problem.exact[var](x, y, ttGF[it]))
               for var in problem.vars}
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for col, (lab, q) in enumerate([("MOR", {var: qGF_MOR_recon[var][it,:] for var in problem.vars}),
                                    ("FOM", {var: qGF[var][it,:] for var in problem.vars}),
                                    ("Exact (steady)", q_exact)]):
        plot_sol(FEM2D, q["u"]**2 + q["v"]**2, axs[0,col], fig, levels=21)
        plot_sol(FEM2D, q["p"], axs[1,col], fig, levels=21)
        axs[0,col].set_title(f"{lab}: |u|^2")
        axs[1,col].set_title(f"{lab}: p")
    fig.suptitle(f"Final time, tol = {tols[-1]:g}")
    plt.tight_layout()
    save_figure(plt.gcf(), "comparison_final_time")

    # Relative error MOR w.r.t. FOM in time (smallest tolerance)
    n_times = min(qGF_MOR_recon["p"].shape[0], qGF["p"].shape[0])
    plt.figure()
    for var in problem.vars:
        err_time = [relative_norm(qGF_MOR_recon[var][i] - qGF[var][i], qGF[var][i]) for i in range(n_times)]
        plt.semilogy(ttGF[:n_times], err_time, "o-", label=var)
    plt.xlabel("Time")
    plt.ylabel("Relative Error MOR w.r.t. FOM")
    plt.title(f"tol = {tols[-1]:g}")
    plt.legend()
    plt.tight_layout()
    save_figure(plt.gcf(), "error_in_time")
    plt.show()
