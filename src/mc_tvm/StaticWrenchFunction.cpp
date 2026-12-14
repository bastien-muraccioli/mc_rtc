/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_tvm/StaticWrenchFunction.h>

#include <mc_tvm/Robot.h>

#include <mc_rbdyn/Robot.h>
#include <mc_rbdyn/RobotFrame.h>
#include <mc_rbdyn/hat.h>
#include <mc_rtc/logging.h>

#include <RBDyn/MultiBodyConfig.h>

#include <Eigen/Cholesky>

namespace mc_tvm
{

StaticWrenchFunction::StaticWrenchFunction(const mc_rbdyn::RobotFrame & frame, double damping)
: tvm::function::abstract::LinearFunction(6), frame_(frame), robot_(frame.robot()), tvm_robot_(robot_.tvmRobot()),
  nFb_(tvm_robot_.qFloatingBase()->space().tSize()), damping_(damping), frameJac_(robot_.mb(), frame.body()),
  shortJacMat_(6, frameJac_.dof()), jacMat_(6, robot_.mb().nrDof()),
  staticJacMatTranspose_(Eigen::MatrixXd::Zero(6, robot_.mb().nrDof())), wrench_(sva::ForceVecd::Zero()),
  comJac_(robot_.mb())
{
  for(const auto & b : robot_.mb().bodies()) { mass_ += b.inertia().mass(); }
  registerUpdates(Update::B, &StaticWrenchFunction::updateb);
  registerUpdates(Update::Jacobian, &StaticWrenchFunction::updateJacobian);
  addOutputDependency<StaticWrenchFunction>(Output::B, Update::B);
  addOutputDependency<StaticWrenchFunction>(Output::Jacobian, Update::Jacobian);
  auto & tvm_robot = frame_->robot().tvmRobot();
  addInputDependency<StaticWrenchFunction>(Update::Jacobian, tvm_robot, Robot::Output::FV);
  // B uses the Jacobian of the same update when the objective is a joint torque
  addInternalDependency<StaticWrenchFunction>(Update::B, Update::Jacobian);
  addInputDependency<StaticWrenchFunction>(Update::B, tvm_robot, Robot::Output::ExternalForces);

  // Only tau is a variable: the jacobian of every declared variable is then defined
  addVariable(tvm_robot_.tau(), true);
  reset();
}

void StaticWrenchFunction::computeStaticJacobian()
{
  // World-oriented Jacobian at the frame origin, over the full dof vector (floating base first).
  // Same construction as mc_tvm::RobotFrame::updateJacobian: body-origin Jacobian in world orientation, then the
  // linear rows are shifted to the frame origin (v_f = v_b + omega x r_bf).
  const auto & bodyPos = robot_.mbc().bodyPosW[frame_->bodyMbcIndex()];
  const Eigen::Matrix3d h = -mc_rbdyn::hat(bodyPos.rotation().transpose() * frame_->X_b_f().translation());
  shortJacMat_ = frameJac_.jacobian(robot_.mb(), robot_.mbc());
  shortJacMat_.bottomRows<3>() += h * shortJacMat_.topRows<3>();
  frameJac_.fullJacobian(robot_.mb(), shortJacMat_, jacMat_);

  const Eigen::DenseIndex nA = jacMat_.cols() - nFb_;
  const auto Ja = jacMat_.rightCols(nA);

  // J_a^{+T} = (J_a J_a^T + lambda^2 I)^{-1} J_a
  Eigen::Matrix6d JJt = Ja * Ja.transpose();
  JJt.diagonal().array() += damping_ * damping_;
  staticJacMatTranspose_.leftCols(nFb_).setZero();
  staticJacMatTranspose_.rightCols(nA) = JJt.ldlt().solve(Ja);
}

void StaticWrenchFunction::updateJacobian()
{
  computeStaticJacobian();
  splitJacobian(staticJacMatTranspose_, tvm_robot_.tau());
}

void StaticWrenchFunction::updateb() // A tau + b = 0
{
  if(hasTorqueTarget_) { wrench_ = sva::ForceVecd(Eigen::Vector6d(staticJacMatTranspose_ * torque_)); }

  // g(q) = dU/dq with U = m g0^T c(q): g(q) = m J_com^T g0 (g0 = mbc.gravity, upward as used by RBDyn)
  const Eigen::MatrixXd & Jcom = comJac_.jacobian(robot_.mb(), robot_.mbc());
  const Eigen::VectorXd gravityTorque = mass_ * Jcom.transpose() * robot_.mbc().gravity;
  // J^{+T} is zero on the floating-base columns: only the actuated part of g(q) and tau_ext is mapped
  gravityWrench_ = sva::ForceVecd(Eigen::Vector6d(staticJacMatTranspose_ * gravityTorque));
  externalWrench_ = sva::ForceVecd(Eigen::Vector6d(staticJacMatTranspose_ * tvm_robot_.tauExternal()));

  b_ = -commandedWrench().vector();
}

void StaticWrenchFunction::targetTorque(const Eigen::VectorXd & tau)
{
  if(tau.size() != robot_.mb().nrDof())
  {
    mc_rtc::log::error_and_throw("[StaticWrenchFunction] Torque target has size {} but {} (nrDof) is expected",
                                 tau.size(), robot_.mb().nrDof());
  }
  torque_ = tau;
  hasTorqueTarget_ = true;
}

sva::ForceVecd StaticWrenchFunction::currentWrench()
{
  computeStaticJacobian();
  Eigen::VectorXd tau = rbd::dofToVector(robot_.mb(), robot_.mbc().jointTorque);
  return sva::ForceVecd(Eigen::Vector6d(staticJacMatTranspose_ * tau));
}

void StaticWrenchFunction::reset()
{
  hasTorqueTarget_ = false;
  wrench_ = currentWrench();
}

} // namespace mc_tvm
