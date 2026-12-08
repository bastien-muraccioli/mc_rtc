/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <vector>
#include <cmath>

namespace mc_solver::internal
{

struct JointFrictionParams
{
  double K = 1000.0;    // Presliding stiffness [Nm/rad]
  double B = 50.0;      // Presliding damping [Nms/rad]
  double F_S = 15.0;    // Static friction / breakaway torque [Nm]
  double F_C = 10.0;    // Coulomb friction [Nm]
  double v_S = 0.05;    // Stribeck velocity [rad/s]
  double D = 5.0;       // Viscous damping [Nms/rad]

  double h = 0.001;     // Timestep [s]
  double Z = 0.0;       // Z = 1 / (K * h + B)
  double r = 0.0;       // Uniqueness slope (F_S - F_C) / v_S - D
  double delta = 0.05;  // Stribeck velocity v_S
  double alpha = 0.0;   // D * delta + F_C
  double beta = 0.0;    // F_S * delta
  double a = 0.0;       // Quadratic coefficient D * Z^2 + Z

  void initialize(double timestep)
  {
    h = std::max(1e-6, timestep);
    double safe_vs = std::max(1e-6, v_S);
    double safe_fc = std::min(std::max(0.0, F_C), F_S);
    double safe_d = std::max(0.0, D);

    Z = 1.0 / std::max(1e-9, K * h + B);
    r = (F_S - safe_fc) / safe_vs - safe_d;
    delta = safe_vs;
    alpha = safe_d * delta + safe_fc;
    beta = F_S * delta;
    a = safe_d * Z * Z + Z;
  }
};

class CisnerosFrictionElement
{
public:
  CisnerosFrictionElement() = default;
  explicit CisnerosFrictionElement(const JointFrictionParams & params) : params_(params) {}

  double evaluate_force(double v_star, int & regime) const
  {
    const double stick_threshold = params_.Z * params_.F_S;
    if (std::abs(v_star) <= stick_threshold)
    {
      regime = 0; // STICK
      return v_star / params_.Z;
    }

    const double x = std::abs(v_star);
    const double b_p = -(x + params_.delta + 2.0 * params_.D * params_.Z * x + params_.alpha * params_.Z);
    const double c_p = params_.D * x * x + params_.alpha * x + params_.beta;
    const double disc = b_p * b_p - 4.0 * params_.a * c_p;
    const double sqrt_disc = (disc > 0.0) ? std::sqrt(disc) : 0.0;
    const double y_pos = (-b_p - sqrt_disc) / (2.0 * params_.a);

    if (v_star > stick_threshold)
    {
      regime = 1; // SLIDE+
      return y_pos;
    }
    regime = -1; // SLIDE-
    return -y_pos;
  }

  double evaluate_derivative(double v_star) const
  {
    const double stick_threshold = params_.Z * params_.F_S;
    if (std::abs(v_star) <= stick_threshold)
    {
      return 1.0 / params_.Z;
    }

    const double x = std::abs(v_star);
    const double b_p = -(x + params_.delta + 2.0 * params_.D * params_.Z * x + params_.alpha * params_.Z);
    const double c_p = params_.D * x * x + params_.alpha * x + params_.beta;
    const double disc = b_p * b_p - 4.0 * params_.a * c_p;
    const double sqrt_disc = (disc > 0.0) ? std::sqrt(disc) : 1e-12;

    const double db_p = -(1.0 + 2.0 * params_.D * params_.Z);
    const double dc_p = 2.0 * params_.D * x + params_.alpha;
    const double num = b_p * db_p - 2.0 * params_.a * dc_p;

    return (-db_p - num / sqrt_disc) / (2.0 * params_.a);
  }

  void update_deformation(double e_prev, double f_current)
  {
    e_ = params_.Z * (params_.B * e_prev + params_.h * f_current);
  }

  void reset() { e_ = 0.0; }
  double deformation() const { return e_; }
  void set_timestep(double ts) { params_.initialize(ts); }
  const JointFrictionParams & params() const { return params_; }

private:
  JointFrictionParams params_;
  double e_ = 0.0;
};

struct ReductionResults
{
  int N = 0;              // Total DOFs
  int n = 0;              // Actuated DOFs
  int m = 0;              // Contact constraints
  int rank = 0;           // Numerical rank of J_c
  int nr = 0;             // Reduced dimensions N - rank

  Eigen::MatrixXd S;      // Joint selection matrix (n x N)
  Eigen::MatrixXd M0;     // Mass matrix with reflected motor inertias (N x N)
  Eigen::MatrixXd Z;      // Contact null-space orthonormal basis (N x nr)
  Eigen::MatrixXd Mc;     // Reduced mass matrix (nr x nr)
  Eigen::MatrixXd A;      // Joint mapping matrix S * Z (n x nr)
  Eigen::MatrixXd Jm_A_Mc_inv; // Motor shock projector: diag(J_m) * A * Mc^-1 (n x nr)
  Eigen::MatrixXd P_tau;  // Presliding reaction projector: I - J_m * A * Mc^-1 * A^T (n x n)
};

class ModelReduction
{
public:
  explicit ModelReduction(double svd_threshold = 1e-10) : svd_threshold_(svd_threshold) {}

  bool reduce(
      const Eigen::MatrixXd & M_robot,
      const Eigen::VectorXd & J_m,
      const Eigen::MatrixXd & J_c,
      int total_dofs,
      int actuated_dofs,
      ReductionResults & out) const;

private:
  double svd_threshold_ = 1e-10;
};

struct SensitivityOutput
{
  Eigen::VectorXd tau_r_peak;    ///< (n x 1) Peak absolute reaction torques [Nm]
  Eigen::MatrixXd dTauMax_dvpre; ///< (n x N) Sensitivity Jacobian w.r.t pre-impact generalized velocity
  double omega_min = 0.0;        ///< Smallest positive presliding eigenfrequency [rad/s]
  double T_sim_0 = 0.0;          ///< Quarter-period modal horizon pi / (2 * omega_min) [s]
  double effective_horizon = 0.0; ///< Horizon actually integrated [s]
  bool success = false;
};

class PeakTorqueSensitivitySolver
{
public:
  PeakTorqueSensitivitySolver(
      const ReductionResults & red,
      const Eigen::VectorXd & J_m,
      const std::vector<JointFrictionParams> & joint_params,
      double delta_t = 0.005,
      double c_res = 1.0);

  /**
   * @brief Compute modal minimal horizon via generalized eigenvalue problem Kc * phi = omega^2 * Mc * phi.
   *
   * Returns H_min = clamp(max(delta_t + 0.010, 0.5 * delta_t + pi / (2 * omega_min)), delta_t + 0.010, 0.250).
   */
  double computeMinimalHorizon(double & omega_min_out, double & T_sim_0_out) const;

  SensitivityOutput solve(
      const Eigen::VectorXd & v_pre,
      const Eigen::VectorXd & J_imp,
      double horizon = 0.085,
      bool auto_horizon = true);

private:
  ReductionResults red_;
  Eigen::VectorXd J_m_;
  std::vector<JointFrictionParams> joint_params_;
  double delta_t_ = 0.005;
  double c_res_ = 1.0;
};

} // namespace mc_solver::internal
