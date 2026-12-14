/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tvm/api.h>
#include <mc_tvm/fwd.h>

#include <mc_rbdyn/fwd.h>

#include <tvm/function/abstract/LinearFunction.h>

#include <RBDyn/Jacobian.h>

#include <SpaceVecAlg/SpaceVecAlg>

namespace mc_tvm
{

/** Dynamically consistent wrench function of a frame (Khatib 1987):
 *
 *   f(tau) = Jbar^T tau - F_target,   Jbar^T = Lambda J M^{-1},   Lambda = (J M^{-1} J^T + lambda^2 I)^{-1}
 *
 * With lambda = 0 (default), Lambda is the exact operational space inertia, which goes to infinity in the singular
 * directions near a kinematic singularity. A positive lambda (damping()) caps the eigenvalues of Lambda at
 * 1 / lambda^2, as the damped pseudo-inverse of StaticWrenchFunction. lambda^2 is added to Lambda^{-1}, whose
 * eigenvalues are in 1/kg (translation) and 1/(kg m^2) (rotation).
 *
 * Compensation (off by default), the operational space counterpart of TorqueFunction's options. Projecting the joint
 * dynamics M qddot + C = tau + tau_ext with Jbar^T gives Lambda xddot + mu + p = Jbar^T tau + Jbar^T tau_ext, with
 * mu + p = Jbar^T C - Lambda Jdot qdot. The function becomes
 *
 *   f(tau) = Jbar^T tau - (F_target + [gravity] (mu + p) - [external forces] Jbar^T tau_ext)
 *
 * so that, as tau = tau_target + C - tau_ext in TorqueFunction, the frame follows Lambda xddot = F_target: the
 * gravity option removes gravity and the Coriolis/centrifugal wrench (C includes both, as in TorqueFunction) and the
 * external forces option cancels the estimated external torques (tau_ext, Robot::tauExternal) seen at the frame.
 */
class MC_TVM_DLLAPI WrenchFunction : public tvm::function::abstract::LinearFunction
{
public:
  using Output = tvm::function::abstract::LinearFunction::Output;
  DISABLE_OUTPUTS(Output::JDot)
  SET_UPDATES(WrenchFunction, B, Jacobian)

  /** Constructor
   *
   * Set the objective to the current frame wrench
   *
   */
  WrenchFunction(const mc_rbdyn::RobotFrame & frame);

  /** Set the target wrench to the current frame wrench */
  void reset();

  /** Get the current wrench estimated */
  sva::ForceVecd currentWrench();

  /** Get the current objective */
  sva::ForceVecd targetWrench() const { return wrench_; }

  /** Set the objective */
  void targetWrench(const sva::ForceVecd & wrench) noexcept
  {
    wrench_ = wrench;
    hasTorqueTarget_ = false;
  }

  /** Set the objective as a joint torque: the target wrench is \f$\bar{J}^T \tau\f$, computed at every update with the
   * same Jacobian as the function (no delay). \p tau is a full dof vector in RBDyn order (floating-base entries used as
   * given, usually zero). Cleared by targetWrench(const sva::ForceVecd &) and reset(). */
  void targetTorque(const Eigen::VectorXd & tau);

  /** True if the objective is a joint torque (see targetTorque) */
  bool hasTorqueTarget() const noexcept { return hasTorqueTarget_; }

  /** Joint torque objective, meaningful only if hasTorqueTarget() */
  const Eigen::VectorXd & targetTorque() const noexcept { return torque_; }

  /** Get the frame */
  const mc_rbdyn::RobotFrame & frame() const noexcept { return *frame_; }

  /** Get the current Transpose Dynamic Jacobian */
  const Eigen::MatrixXd & dynamicJacobianTranspose() const { return dynamicJacMatTranspose_; }

  const Eigen::Matrix6d & cartesianInertia() const { return cartesianInertiaMat_; }

  /** Add mu + p = Jbar^T C - Lambda Jdot qdot (gravity, Coriolis and centrifugal) to the target */
  void setCompensateGravity(bool compensate) noexcept { compensateGravity_ = compensate; }
  bool isCompensatingGravity() const noexcept { return compensateGravity_; }

  /** Subtract Jbar^T tau_ext (estimated external torques, M qddot + C = tau + tau_ext) from the target */
  void setCompensateExternalForces(bool compensate) noexcept { compensateExternalForces_ = compensate; }
  bool isCompensatingExternalForces() const noexcept { return compensateExternalForces_; }

  /** mu + p = Jbar^T C - Lambda Jdot qdot, computed at every update whether or not it is compensated */
  const sva::ForceVecd & gravityWrench() const noexcept { return gravityWrench_; }

  /** Jbar^T tau_ext, computed at every update whether or not it is compensated */
  const sva::ForceVecd & externalWrench() const noexcept { return externalWrench_; }

  /** Wrench enforced by the function: target plus the enabled compensation terms */
  sva::ForceVecd commandedWrench() const noexcept
  {
    sva::ForceVecd w = wrench_;
    if(compensateGravity_) { w += gravityWrench_; }
    if(compensateExternalForces_) { w -= externalWrench_; }
    return w;
  }

  /** Damping lambda added as lambda^2 I to Lambda^{-1} before the inversion (0: exact Lambda) */
  double damping() const noexcept { return damping_; }
  void damping(double lambda) noexcept { damping_ = lambda; }

protected:
  void updateb();
  void updateJacobian();
  void computeDynamicJacobian();

  mc_rbdyn::ConstRobotFramePtr frame_;
  mc_tvm::RobotFrame & tvm_frame_;
  const mc_rbdyn::Robot & robot_;
  const mc_tvm::Robot & tvm_robot_;

  /** Computation intermediate */
  rbd::Jacobian frameJac_;
  Eigen::MatrixXd shortJacMat_;
  Eigen::MatrixXd jacMat_;
  Eigen::MatrixXd dynamicJacMatTranspose_; // (J^#)^T = Λ J M^{-1}
  Eigen::Matrix6d cartesianInertiaMat_; // Λ = (J M^{-1} J^T)^{-1}

  /** Inversion options */
  double damping_ = 0.0;

  /** Target */
  sva::ForceVecd wrench_;

  /** True if the objective is the joint torque torque_ */
  bool hasTorqueTarget_ = false;
  Eigen::VectorXd torque_;

  /** Compensation */
  bool compensateGravity_ = false;
  bool compensateExternalForces_ = false;
  sva::ForceVecd gravityWrench_ = sva::ForceVecd::Zero(); // mu + p
  sva::ForceVecd externalWrench_ = sva::ForceVecd::Zero(); // Jbar^T tau_ext
};

} // namespace mc_tvm
