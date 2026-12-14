/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tvm/api.h>
#include <mc_tvm/fwd.h>

#include <mc_rbdyn/fwd.h>

#include <tvm/function/abstract/LinearFunction.h>

#include <RBDyn/CoM.h>
#include <RBDyn/Jacobian.h>

#include <SpaceVecAlg/SpaceVecAlg>

namespace mc_tvm
{

/** Static wrench function: the wrench F at a frame produced by the actuated joint torques through the static
 * (kinematic) relation tau = J^T F (Siciliano & Khatib, Handbook of Robotics, Sec. 1.10 and Eq. 26.2).
 *
 * The function is
 *
 *   f(tau) = (J_a J_a^T + lambda^2 I)^{-1} J_a tau_a - F_target
 *
 * where J_a holds the actuated columns of the frame Jacobian (world orientation, origin at the frame) and lambda is
 * a damping factor (damped least squares). Every tau = J_a^T F + (I - J_a^T J_a^{+T}) tau_0 zeroes the function, so
 * the remaining torque space is left to the other tasks. With lambda = 0 and rank(J_a) = 6, J_a^{+T} J_a^T = I.
 *
 * Differences with WrenchFunction (dynamically consistent, Lambda J M^{-1}):
 * - no mass matrix: the null-space torques are the minimum-norm ones, not the kinetic-energy-minimizing ones;
 * - floating-base columns are excluded: on a floating-base robot, tau_a = J_a^T F is the torque that produces F when
 *   the base is held, and the base part of J^T F must come from the contact forces (handled by the dynamics
 *   constraint of the QP).
 *
 * F is the wrench exerted by the robot at the frame, expressed in the world orientation at the frame origin.
 *
 * Compensation (off by default), the static counterpart of TorqueFunction's options. The function becomes
 *
 *   f(tau) = J_a^{+T} tau_a - (F_target + [gravity] J_a^{+T} g(q) - [external forces] J_a^{+T} tau_ext)
 *
 * i.e. the task-space part of tau = J^T F_target + g(q) - tau_ext; the null-space part of g(q) and tau_ext is left
 * to the other tasks. Only gravity g(q) = m J_com^T g0 is compensated, not the Coriolis/centrifugal torques that
 * TorqueFunction's C also contains: the static relation has no velocity terms, and leaving them out keeps the
 * PD + gravity compensation law built on this function (CartesianImpedanceTask) passive.
 */
class MC_TVM_DLLAPI StaticWrenchFunction : public tvm::function::abstract::LinearFunction
{
public:
  using Output = tvm::function::abstract::LinearFunction::Output;
  DISABLE_OUTPUTS(Output::JDot)
  SET_UPDATES(StaticWrenchFunction, B, Jacobian)

  /** Constructor, set the objective to the current static wrench at the frame
   *
   * \param frame Controlled frame
   *
   * \param damping Damping factor lambda of the damped pseudo-inverse
   */
  StaticWrenchFunction(const mc_rbdyn::RobotFrame & frame, double damping = 1e-2);

  /** Set the target wrench to the current static wrench */
  void reset();

  /** Static wrench produced by the current joint torques: J_a^{+T} tau_a */
  sva::ForceVecd currentWrench();

  /** Get the current objective */
  const sva::ForceVecd & targetWrench() const noexcept { return wrench_; }

  /** Set the objective (world orientation, origin at the frame) */
  void targetWrench(const sva::ForceVecd & wrench) noexcept
  {
    wrench_ = wrench;
    hasTorqueTarget_ = false;
  }

  /** Set the objective as a joint torque: the target wrench is \f$J^{+T} \tau\f$, computed at every update with the
   * same Jacobian as the function (no delay). \p tau is a full dof vector in RBDyn order (floating-base entries
   * ignored). Cleared by targetWrench(const sva::ForceVecd &) and reset(). */
  void targetTorque(const Eigen::VectorXd & tau);

  /** True if the objective is a joint torque (see targetTorque) */
  bool hasTorqueTarget() const noexcept { return hasTorqueTarget_; }

  /** Joint torque objective, meaningful only if hasTorqueTarget() */
  const Eigen::VectorXd & targetTorque() const noexcept { return torque_; }

  /** Damping factor of the pseudo-inverse */
  double damping() const noexcept { return damping_; }
  void damping(double damping) noexcept { damping_ = damping; }

  /** Get the frame */
  const mc_rbdyn::RobotFrame & frame() const noexcept { return *frame_; }

  /** Add J_a^{+T} g(q) (gravity only) to the target */
  void setCompensateGravity(bool compensate) noexcept { compensateGravity_ = compensate; }
  bool isCompensatingGravity() const noexcept { return compensateGravity_; }

  /** Subtract J_a^{+T} tau_ext (estimated external torques, M qddot + C = tau + tau_ext) from the target */
  void setCompensateExternalForces(bool compensate) noexcept { compensateExternalForces_ = compensate; }
  bool isCompensatingExternalForces() const noexcept { return compensateExternalForces_; }

  /** J_a^{+T} g(q), computed at every update whether or not it is compensated */
  const sva::ForceVecd & gravityWrench() const noexcept { return gravityWrench_; }

  /** J_a^{+T} tau_ext, computed at every update whether or not it is compensated */
  const sva::ForceVecd & externalWrench() const noexcept { return externalWrench_; }

  /** Wrench enforced by the function: target plus the enabled compensation terms */
  sva::ForceVecd commandedWrench() const noexcept
  {
    sva::ForceVecd w = wrench_;
    if(compensateGravity_) { w += gravityWrench_; }
    if(compensateExternalForces_) { w -= externalWrench_; }
    return w;
  }

  /** Static Jacobian transpose pseudo-inverse J^{+T} (6 x nrDof, zero on the floating-base columns) */
  const Eigen::MatrixXd & staticJacobianTranspose() const noexcept { return staticJacMatTranspose_; }

protected:
  void updateb();
  void updateJacobian();
  void computeStaticJacobian();

  mc_rbdyn::ConstRobotFramePtr frame_;
  const mc_rbdyn::Robot & robot_;
  const mc_tvm::Robot & tvm_robot_;

  /** Number of floating-base dofs (6 or 0) */
  Eigen::DenseIndex nFb_;
  /** Damping factor lambda */
  double damping_;

  /** Body Jacobian helper and intermediates */
  rbd::Jacobian frameJac_;
  Eigen::MatrixXd shortJacMat_;
  Eigen::MatrixXd jacMat_;

  /** J^{+T} over the full torque vector */
  Eigen::MatrixXd staticJacMatTranspose_;

  /** Target */
  sva::ForceVecd wrench_;

  /** True if the objective is the joint torque torque_ */
  bool hasTorqueTarget_ = false;
  Eigen::VectorXd torque_;

  /** Compensation */
  bool compensateGravity_ = false;
  bool compensateExternalForces_ = false;
  rbd::CoMJacobian comJac_;
  double mass_ = 0.0;
  sva::ForceVecd gravityWrench_ = sva::ForceVecd::Zero(); // J^{+T} g(q)
  sva::ForceVecd externalWrench_ = sva::ForceVecd::Zero(); // J^{+T} tau_ext
};

} // namespace mc_tvm
